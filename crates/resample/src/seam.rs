use std::simd::Simd;
use std::simd::cmp::SimdOrd;
use std::simd::num::SimdUint;

use blanket_core::buffers::{buffer, copy, output, reserved, reserved_buffer};
use blanket_core::pixels::{load, load_sample_bytes};
use blanket_core::progress::Progress;
use blanket_core::{Image, PixelMode};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

#[pyfunction(signature = (image, size, progress=None))]
pub(crate) fn ops_seam_carve(py: Python<'_>, image: &Image, size: (u32, u32), progress: Option<Py<PyAny>>) -> PyResult<Image> {
    if image.palette().is_some() || !matches!(image.pixel_mode(), PixelMode::L | PixelMode::La | PixelMode::Rgb | PixelMode::Rgba) {
        return Err(PyValueError::new_err("seam carving supports L, LA, RGB, and RGBA images"));
    }
    if size.0 == 0 || size.1 == 0 || image.width() == 0 || image.height() == 0 {
        return Err(PyValueError::new_err("seam carving requires positive image dimensions"));
    }
    let progress = Progress::new(py, progress)?;
    progress.checkpoint()?;
    if size == image.size() {
        let result = image.copy(py)?;
        progress.checkpoint()?;
        return Ok(result);
    }
    // Validate the final allocation before starting the iterative work.
    let channels = image.pixel_mode().channels();
    let stride = image.raw_bytes_per_pixel();
    drop(reserved_buffer(size, stride)?);
    let mut raster = Raster {
        pixels: copy(image.raw_data()?)?,
        width: image.width() as usize,
        height: image.height() as usize,
        channels,
        sample_bytes: stride / channels,
        maximum: (1_u32 << image.bit_depth()) - 1,
    };
    py.detach(|| {
        let mut scratch = SeamScratch::default();
        raster.resize_width(size.0 as usize, &mut scratch, &progress)?;
        if raster.height != size.1 as usize {
            raster.transpose()?;
            raster.resize_width(size.1 as usize, &mut scratch, &progress)?;
            raster.transpose()?;
        }
        let result = output(image, size, raster.pixels)?;
        progress.checkpoint()?;
        Ok(result)
    })
}

#[derive(Default)]
struct SeamScratch {
    costs: [Vec<u64>; 2],
    distances: [Vec<u32>; 3],
    parents: Vec<u8>,
    seam: Vec<usize>,
}

fn reserve_scratch<T>(values: &mut Vec<T>, length: usize) -> PyResult<()> {
    if values.capacity() < length {
        *values = reserved(length)?;
    }
    Ok(())
}

struct Raster {
    pixels: Vec<u8>,
    width: usize,
    height: usize,
    channels: usize,
    sample_bytes: usize,
    maximum: u32,
}

impl Raster {
    fn stride(&self) -> usize {
        self.channels * self.sample_bytes
    }

    fn distances(&self, a: &[u8], b: &[u8], output: &mut [u32]) {
        match (self.channels, self.sample_bytes) {
            (1, 1) => distances::<1, false>(a, b, output, self.maximum),
            (2, 1) => distances::<2, false>(a, b, output, self.maximum),
            (3, 1) => distances::<3, false>(a, b, output, self.maximum),
            (4, 1) => distances::<4, false>(a, b, output, self.maximum),
            (1, 2) => distances::<1, true>(a, b, output, self.maximum),
            (3, 2) => distances::<3, true>(a, b, output, self.maximum),
            (4, 2) => distances::<4, true>(a, b, output, self.maximum),
            _ => unreachable!("validated seam-carving pixel layout"),
        }
    }

    fn seam<'a>(&self, scratch: &'a mut SeamScratch, progress: &Progress) -> PyResult<&'a [usize]> {
        let [mut costs, mut next] = scratch.costs.each_mut();
        for row in [&mut *costs, &mut *next] {
            reserve_scratch(row, self.width)?;
            row.resize(self.width, 0);
        }
        costs.fill(0);
        let [right, mut above, mut below] = scratch.distances.each_mut();
        for row in [&mut *right, &mut *above, &mut *below] {
            reserve_scratch(row, self.width)?;
            row.resize(self.width, 0);
        }
        right[self.width - 1] = 0;
        above.fill(0);
        let parents = &mut scratch.parents;
        reserve_scratch(parents, self.width * self.height)?;
        parents.clear();
        let stride = self.stride();
        let row_bytes = self.width * stride;
        for (y, row) in self.pixels.chunks_exact(row_bytes).enumerate() {
            self.distances(row, &row[stride..], &mut right[..self.width - 1]);
            if y + 1 < self.height {
                self.distances(row, &self.pixels[(y + 1) * row_bytes..], below);
            } else {
                below.fill(0);
            }
            let mut left = 0;
            for (x, (((cost, &right), &above), &below)) in next.iter_mut().zip(right.iter()).zip(above.iter()).zip(below.iter()).enumerate() {
                let energy = u64::from(left + right + above + below);
                left = right;
                let mut parent = x;
                if x > 0 && costs[x - 1] < costs[parent] {
                    parent = x - 1;
                }
                if x + 1 < self.width && costs[x + 1] < costs[parent] {
                    parent = x + 1;
                }
                parents.push((parent + 1 - x) as u8);
                *cost = energy + costs[parent];
            }
            std::mem::swap(&mut costs, &mut next);
            std::mem::swap(&mut above, &mut below);
            if (y + 1) % 16 == 0 {
                progress.checkpoint()?;
            }
        }
        let seam = &mut scratch.seam;
        reserve_scratch(seam, self.height)?;
        seam.resize(self.height, 0);
        let mut x = costs.iter().enumerate().min_by_key(|&(_, cost)| cost).unwrap().0;
        for y in (0..self.height).rev() {
            seam[y] = x;
            x = x + usize::from(parents[y * self.width + x]) - 1;
        }
        Ok(seam)
    }

    fn resize_width(&mut self, target: usize, scratch: &mut SeamScratch, progress: &Progress) -> PyResult<()> {
        while self.width > target {
            let seam = self.seam(scratch, progress)?;
            let stride = self.stride();
            remove_seam(&mut self.pixels, self.width, stride, seam);
            self.width -= 1;
            progress.checkpoint()?;
        }
        while self.width < target {
            self.insert_seams((target - self.width).min(self.width.saturating_sub(1).max(1)), scratch, progress)?;
        }
        Ok(())
    }

    fn insert_seams(&mut self, count: usize, scratch: &mut SeamScratch, progress: &Progress) -> PyResult<()> {
        let stride = self.stride();
        let mut selected = reserved::<bool>(self.width * self.height)?;
        selected.resize(self.width * self.height, false);
        if self.width == 1 {
            selected.fill(true);
        } else {
            let mut indices = reserved(self.width * self.height)?;
            indices.extend((0..self.height).flat_map(|_| 0..self.width));
            let mut work = Self { pixels: copy(&self.pixels)?, ..*self };
            for _ in 0..count {
                let seam = work.seam(scratch, progress)?;
                for (y, &x) in seam.iter().enumerate() {
                    selected[y * self.width + indices[y * work.width + x]] = true;
                }
                remove_seam(&mut indices, work.width, 1, seam);
                remove_seam(&mut work.pixels, work.width, stride, seam);
                work.width -= 1;
                progress.checkpoint()?;
            }
        }
        let mut pixels = reserved_buffer(((self.width + count) as u32, self.height as u32), stride)?;
        for (pixel, &insert) in self.pixels.chunks_exact(stride).zip(&selected) {
            pixels.extend_from_slice(pixel);
            if insert {
                pixels.extend_from_slice(pixel);
            }
        }
        self.pixels = pixels;
        self.width += count;
        progress.checkpoint()
    }

    fn transpose(&mut self) -> PyResult<()> {
        let stride = self.stride();
        let mut pixels = buffer((self.height as u32, self.width as u32), stride)?;
        use blanket_image_ops::geometry::transpose;
        match stride {
            1 => transpose::<1>(&self.pixels, &mut pixels, self.width, self.height, 5),
            2 => transpose::<2>(&self.pixels, &mut pixels, self.width, self.height, 5),
            3 => transpose::<3>(&self.pixels, &mut pixels, self.width, self.height, 5),
            4 => transpose::<4>(&self.pixels, &mut pixels, self.width, self.height, 5),
            6 => transpose::<6>(&self.pixels, &mut pixels, self.width, self.height, 5),
            8 => transpose::<8>(&self.pixels, &mut pixels, self.width, self.height, 5),
            _ => unreachable!("validated seam-carving pixel layout"),
        }
        self.pixels = pixels;
        std::mem::swap(&mut self.width, &mut self.height);
        Ok(())
    }
}

fn distances<const C: usize, const WIDE: bool>(a: &[u8], b: &[u8], output: &mut [u32], maximum: u32) {
    const LANES: usize = 16;
    let stride = C * if WIDE { 2 } else { 1 };
    let shift = Simd::splat(maximum.count_ones());
    let read = |bytes| -> [Simd<u32, LANES>; C] {
        if WIDE { load_sample_bytes::<C>(bytes).map(SimdUint::cast) } else { load::<C>(bytes).map(SimdUint::cast) }
    };
    let add = |distance: Simd<u32, LANES>, a: Simd<u32, LANES>, b: Simd<u32, LANES>| distance + (a.simd_max(b) - a.simd_min(b));
    let (blocks, tail) = output.as_chunks_mut::<LANES>();
    for (block, dst) in blocks.iter_mut().enumerate() {
        let start = block * LANES * stride;
        let (a, b) = (read(&a[start..]), read(&b[start..]));
        let mut distance = Simd::splat(0);
        if matches!(C, 2 | 4) {
            let (alpha_a, alpha_b) = (a[C - 1], b[C - 1]);
            distance = add(distance, alpha_a, alpha_b);
            // For products bounded by (2^depth - 1)^2 this is exact floor division.
            let scale = |value| (value + Simd::splat(1) + (value >> shift)) >> shift;
            for c in 0..C - 1 {
                distance = add(distance, scale(a[c] * alpha_a), scale(b[c] * alpha_b));
            }
        } else {
            for c in 0..C {
                distance = add(distance, a[c], b[c]);
            }
        }
        *dst = distance.to_array();
    }
    let start = blocks.len() * LANES * stride;
    for ((dst, a), b) in tail.iter_mut().zip(a[start..].chunks_exact(stride)).zip(b[start..].chunks_exact(stride)) {
        let read = |pixel: &[u8], c| {
            if WIDE { u32::from(u16::from_le_bytes([pixel[c * 2], pixel[c * 2 + 1]])) } else { u32::from(pixel[c]) }
        };
        *dst = (0..C)
            .map(|c| {
                let (av, bv) = (read(a, c), read(b, c));
                if matches!(C, 2 | 4) && c < C - 1 {
                    (av * read(a, C - 1) / maximum).abs_diff(bv * read(b, C - 1) / maximum)
                } else {
                    av.abs_diff(bv)
                }
            })
            .sum();
    }
}

fn remove_seam<T: Copy>(pixels: &mut Vec<T>, width: usize, stride: usize, seam: &[usize]) {
    for (y, &x) in seam.iter().enumerate() {
        let source = y * width * stride;
        let dest = y * (width - 1) * stride;
        pixels.copy_within(source..source + x * stride, dest);
        pixels.copy_within(source + (x + 1) * stride..source + width * stride, dest + x * stride);
    }
    pixels.truncate((width - 1) * seam.len() * stride);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check_distances<const C: usize, const WIDE: bool>(maximum: u32) {
        let stride = C * if WIDE { 2 } else { 1 };
        for count in [0, 1, 15, 16, 17, 31, 32, 33] {
            let samples = |seed| {
                let mut bytes = vec![42];
                for i in 0..count * C {
                    let sample = match i % 7 {
                        0 => 0,
                        1 => maximum,
                        _ => (i as u32 * 7919 + seed) & maximum,
                    };
                    bytes.extend_from_slice(&sample.to_le_bytes()[..stride / C]);
                }
                bytes
            };
            let (a, b) = (samples(123), samples(41213));
            let mut actual = vec![u32::MAX; count + 2];
            distances::<C, WIDE>(&a[1..], &b[1..], &mut actual[1..=count], maximum);
            for (i, (a, b)) in a[1..].chunks_exact(stride).zip(b[1..].chunks_exact(stride)).enumerate() {
                let mut expected = [0];
                distances::<C, WIDE>(a, b, &mut expected, maximum);
                assert_eq!(actual[i + 1], expected[0]);
            }
            assert_eq!((actual[0], actual[count + 1]), (u32::MAX, u32::MAX));
        }
    }

    #[test]
    fn neighbor_vectors_match_scalar_for_unaligned_rows() {
        check_distances::<1, false>(255);
        check_distances::<2, false>(255);
        check_distances::<3, false>(255);
        check_distances::<4, false>(255);
        for maximum in [1023, 4095, 65535] {
            check_distances::<1, true>(maximum);
            check_distances::<3, true>(maximum);
            check_distances::<4, true>(maximum);
        }
    }

    #[test]
    fn unchanged_size_shares_storage_until_mutation() {
        Python::initialize();
        Python::attach(|py| {
            for (mode, depth) in [(PixelMode::L, 8), (PixelMode::La, 8), (PixelMode::Rgb, 10), (PixelMode::Rgba, 16)] {
                let bytes = 6 * mode.channels() * if depth == 8 { 1 } else { 2 };
                let image = Image::from_raw_bytes(3, 2, mode, vec![0; bytes], depth).unwrap();
                let mut result = ops_seam_carve(py, &image, image.size(), None).unwrap();
                assert_eq!(image.raw_data().unwrap().as_ptr(), result.raw_data().unwrap().as_ptr());
                result.pixels_mut().unwrap()[0] = 1;
                assert_eq!(image.raw_data().unwrap()[0], 0);
            }
        });
    }
}
