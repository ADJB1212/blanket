use std::simd::cmp::SimdPartialOrd;
use std::simd::num::SimdFloat;
use std::simd::{Select, Simd, ToBytes};

use blanket_core::buffers::{copy, output, reserved, reserved_buffer};
use blanket_core::parallel::{CHUNK_PIXELS, chunks_mut};
use blanket_core::samples::{self, SampleReader};
use blanket_core::{Image, PixelMode};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::simd::{F64, LANES, bands};

pub(super) type Color = [f64; 3];

pub(super) fn zeros<T: Default + Clone>(len: usize) -> PyResult<Vec<T>> {
    let mut values = reserved(len)?;
    values.resize(len, T::default());
    Ok(values)
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct Grid {
    pub(super) width: usize,
    pub(super) height: usize,
}

impl Grid {
    pub(super) fn new(size: (u32, u32)) -> Self {
        Self { width: size.0 as usize, height: size.1 as usize }
    }

    pub(super) fn len(self) -> usize {
        self.width * self.height
    }

    pub(super) fn xy(self, i: usize) -> (usize, usize) {
        (i % self.width, i / self.width)
    }

    pub(super) fn index(self, x: usize, y: usize) -> usize {
        y * self.width + x
    }

    pub(super) fn clamp(self, x: isize, y: isize) -> usize {
        self.index(x.clamp(0, self.width as isize - 1) as usize, y.clamp(0, self.height as isize - 1) as usize)
    }

    pub(super) fn source_coords(self, output: Self, i: usize) -> (f64, f64) {
        let (x, y) = output.xy(i);
        ((x as f64 + 0.5) * self.width as f64 / output.width as f64 - 0.5, (y as f64 + 0.5) * self.height as f64 / output.height as f64 - 0.5)
    }

    pub(super) fn bilinear<const N: usize>(self, x: f64, y: f64, read: impl Fn(usize) -> [f64; N]) -> [f64; N] {
        let (left, top) = (x.floor() as isize, y.floor() as isize);
        let (tx, ty) = (x - x.floor(), y - y.floor());
        let row = |y| {
            let a = read(self.clamp(left, y));
            if tx == 0.0 {
                return a;
            }
            let b = read(self.clamp(left + 1, y));
            std::array::from_fn(|i| a[i] * (1.0 - tx) + b[i] * tx)
        };
        let top_row = row(top);
        if ty == 0.0 {
            return top_row;
        }
        let bottom_row = row(top + 1);
        std::array::from_fn(|i| top_row[i] * (1.0 - ty) + bottom_row[i] * ty)
    }
}

pub(super) struct Raster<'a> {
    image: &'a Image,
    reader: SampleReader<'a>,
    pub(super) grid: Grid,
    pub(super) colors: usize,
    channels: usize,
    maximum: f64,
}

impl<'a> Raster<'a> {
    pub(super) fn new(image: &'a Image) -> PyResult<Self> {
        let grid = Grid::new(image.size());
        if grid.width == 0 || grid.height == 0 {
            return Err(PyValueError::new_err("restoration requires nonempty images"));
        }
        let mode = image.pixel_mode();
        if image.palette().is_some()
            || !matches!(
                mode,
                PixelMode::L
                    | PixelMode::La
                    | PixelMode::Rgb
                    | PixelMode::Rgba
                    | PixelMode::I16
                    | PixelMode::I16L
                    | PixelMode::I16B
                    | PixelMode::I16N
                    | PixelMode::F
                    | PixelMode::RgbF
                    | PixelMode::RgbaF
            )
        {
            return Err(PyValueError::new_err("restoration requires L, LA, RGB, RGBA, I;16, F, RGB;F, or RGBA;F samples"));
        }
        let channels = mode.channels();
        Ok(Self {
            image,
            reader: SampleReader::new(image)?,
            grid,
            colors: if channels < 3 { 1 } else { 3 },
            channels,
            maximum: if mode.is_float() { 1.0 } else { f64::from(samples::maximum(image)) },
        })
    }

    pub(super) fn read(&self) -> PyResult<Vec<Color>> {
        let mut result = reserved(self.grid.len())?;
        self.visit(|pixels| result.extend_from_slice(pixels))?;
        Ok(result)
    }

    pub(super) fn sample(&self, i: usize, channel: usize) -> f64 {
        self.reader.get_f64(i * self.channels + channel) / self.maximum
    }

    // Call validate before random access so invalid pixels outside a crop are rejected too.
    pub(super) fn color(&self, i: usize) -> Color {
        let mut result = [0.0; 3];
        for (channel, sample) in result[..self.colors].iter_mut().enumerate() {
            *sample = self.sample(i, channel);
        }
        result
    }

    pub(super) fn validate(&self) -> PyResult<()> {
        if self.image.pixel_mode().is_float() {
            self.visit(|_| {})?;
        }
        Ok(())
    }

    fn visit(&self, mut consume: impl FnMut(&[Color])) -> PyResult<()> {
        let end = self.grid.len() / 16 * 16;
        let scale = Simd::<f64, 16>::splat(self.maximum);
        let minimum = Simd::splat(0.0);
        let maximum = Simd::splat(1.0);
        let invalid = || PyValueError::new_err("restoration requires finite float color samples in [0, 1]");
        let float = self.image.pixel_mode().is_float();
        for i in (0..end).step_by(16) {
            let mut bands = [minimum; 3];
            for (c, samples) in bands[..self.colors].iter_mut().enumerate() {
                let value = self.reader.band_f64(i, c);
                if float {
                    if !(value.simd_ge(minimum) & value.simd_le(maximum)).all() {
                        return Err(invalid());
                    }
                    *samples = value;
                } else {
                    *samples = value / scale;
                }
            }
            let pixels: [Color; 16] = std::array::from_fn(|j| std::array::from_fn(|c| bands[c][j]));
            consume(&pixels);
        }
        for i in end..self.grid.len() {
            let mut color = [0.0; 3];
            for (c, sample) in color[..self.colors].iter_mut().enumerate() {
                *sample = self.reader.get_f64(i * self.channels + c) / self.maximum;
                if !(0.0..=1.0).contains(sample) {
                    return Err(invalid());
                }
            }
            consume(&[color]);
        }
        Ok(())
    }

    pub(super) fn write(&self, size: (u32, u32), colors: &[Color]) -> PyResult<Image> {
        self.write_region(size, colors, None)
    }

    pub(super) fn write_region(&self, size: (u32, u32), colors: &[Color], origin: Option<(usize, usize)>) -> PyResult<Image> {
        let mode = self.image.pixel_mode();
        let stride = self.image.raw_bytes_per_pixel();
        let same_size = size == self.image.size();
        let grid = Grid::new(size);
        let mut bytes = if same_size && self.colors < self.channels {
            copy(self.reader.bytes())?
        } else {
            let mut bytes = reserved_buffer(size, stride)?;
            bytes.resize(grid.len() * stride, 0);
            bytes
        };
        let sample_bytes = stride / self.channels;
        if matches!(mode, PixelMode::F | PixelMode::RgbF) {
            chunks_mut(&mut bytes, CHUNK_PIXELS * stride, |chunk, output| {
                let start = chunk * CHUNK_PIXELS;
                write_float_colors(&colors[start..start + output.len() / stride], output, self.colors);
            });
            return output(self.image, size, bytes);
        }
        let write = |data: &mut [u8], sample: f64| match sample_bytes {
            1 => data[0] = sample.round() as u8,
            2 => {
                let sample = sample.round() as u16;
                data.copy_from_slice(&if mode.is_big_endian() { sample.to_be_bytes() } else { sample.to_le_bytes() });
            }
            _ => data.copy_from_slice(&(sample as f32).to_le_bytes()),
        };
        chunks_mut(&mut bytes, CHUNK_PIXELS * stride, |chunk, pixels| {
            for (j, pixel) in pixels.chunks_exact_mut(stride).enumerate() {
                let i = chunk * CHUNK_PIXELS + j;
                for (data, sample) in pixel.chunks_exact_mut(sample_bytes).zip(&colors[i][..self.colors]) {
                    write(data, sample.clamp(0.0, 1.0) * self.maximum);
                }
                if !same_size && self.colors < self.channels {
                    let alpha = &mut pixel[self.colors * sample_bytes..];
                    if let Some((ox, oy)) = origin {
                        let (x, y) = grid.xy(i);
                        let start = self.grid.index(x + ox, y + oy) * stride + self.colors * sample_bytes;
                        alpha.copy_from_slice(&self.reader.bytes()[start..start + sample_bytes]);
                    } else {
                        let (x, y) = self.grid.source_coords(grid, i);
                        let [sample] = self.grid.bilinear(x, y, |j| [self.reader.get_f64(j * self.channels + self.colors)]);
                        write(alpha, sample);
                    }
                }
            }
        });
        output(self.image, size, bytes)
    }
}

fn write_float_colors(colors: &[Color], output: &mut [u8], channels: usize) {
    let (output, tail) = output.as_chunks_mut::<{ LANES * 4 }>();
    let lo = F64::splat(0.0);
    let hi = F64::splat(1.0);
    let bytes = |value: F64| {
        let value = value.simd_lt(lo).select(lo, value);
        value.simd_gt(hi).select(hi, value).cast::<f32>().to_le_bytes().to_array()
    };
    if channels == 3 {
        let (colors, last) = colors.as_flattened().as_chunks::<LANES>();
        for (output, &color) in output.iter_mut().zip(colors) {
            *output = bytes(F64::from_array(color));
        }
        for (output, &color) in tail.as_chunks_mut::<4>().0.iter_mut().zip(last) {
            *output = (color.clamp(0.0, 1.0) as f32).to_le_bytes();
        }
    } else {
        let (colors, last) = colors.as_chunks::<LANES>();
        for (output, color) in output.iter_mut().zip(colors) {
            *output = bytes(bands(color)[0]);
        }
        for (output, color) in tail.as_chunks_mut::<4>().0.iter_mut().zip(last) {
            *output = (color[0].clamp(0.0, 1.0) as f32).to_le_bytes();
        }
    }
}

pub(super) fn luma([r, g, b]: Color, colors: usize) -> f64 {
    if colors == 1 { r } else { 0.299 * r + 0.587 * g + 0.114 * b }
}

fn horizontal_mean<const N: usize>(source: &[[f64; N]], target: &mut [[f64; N]], radius: usize) {
    let mut begin = 0;
    let mut end = 0;
    let mut sum = [0.0; N];
    for (i, pixel) in target.iter_mut().enumerate() {
        let limit = i.saturating_add(radius).saturating_add(1).min(source.len());
        while end < limit {
            for (total, value) in sum.iter_mut().zip(source[end]) {
                *total += value;
            }
            end += 1;
        }
        let left = i.saturating_sub(radius);
        while begin < left {
            for (total, value) in sum.iter_mut().zip(source[begin]) {
                *total -= value;
            }
            begin += 1;
        }
        *pixel = sum.map(|v| v / (end - begin) as f64);
    }
}

pub(super) fn update_sum<const SUBTRACT: bool>(sum: &mut [f64], row: &[f64]) {
    let (blocks, tail) = sum.as_chunks_mut::<LANES>();
    let (rows, last) = row.as_chunks::<LANES>();
    for (sum, &src) in blocks.iter_mut().zip(rows) {
        let (a, b) = (F64::from_array(*sum), F64::from_array(src));
        *sum = (if SUBTRACT { a - b } else { a + b }).to_array();
    }
    for (sum, &src) in tail.iter_mut().zip(last) {
        if SUBTRACT {
            *sum -= src;
        } else {
            *sum += src;
        }
    }
}

const TILE_WIDTH: usize = 64;

pub(super) fn mean_scratch<const N: usize>(grid: Grid, radius: usize) -> PyResult<Vec<[f64; N]>>
where [f64; N]: Default {
    if radius == 0 {
        return Ok(Vec::new());
    }
    zeros(grid.width.max(grid.height * grid.width.min(TILE_WIDTH)))
}

fn vertical_mean<const N: usize>(grid: Grid, scratch: &mut [[f64; N]], target: &mut [[f64; N]], radius: usize) {
    for x in (0..grid.width).step_by(TILE_WIDTH) {
        let count = (grid.width - x).min(TILE_WIDTH);
        // Retain only these columns until their outgoing rows leave the rolling sum.
        for (row, tile) in target.chunks_exact(grid.width).zip(scratch.chunks_exact_mut(count)) {
            tile.copy_from_slice(&row[x..x + count]);
        }
        let mut sum = [[0.0; N]; TILE_WIDTH];
        let sum = sum[..count].as_flattened_mut();
        let (mut begin, mut end) = (0, 0);
        for y in 0..grid.height {
            let limit = y.saturating_add(radius).saturating_add(1).min(grid.height);
            while end < limit {
                let start = end * count;
                update_sum::<false>(sum, scratch[start..start + count].as_flattened());
                end += 1;
            }
            let top = y.saturating_sub(radius);
            while begin < top {
                let start = begin * count;
                update_sum::<true>(sum, scratch[start..start + count].as_flattened());
                begin += 1;
            }
            let start = grid.index(x, y);
            let output = target[start..start + count].as_flattened_mut();
            let denominator = (end - begin) as f64;
            let (blocks, tail) = output.as_chunks_mut::<LANES>();
            let (sums, last) = sum.as_chunks::<LANES>();
            for (out, &sum) in blocks.iter_mut().zip(sums) {
                *out = (F64::from_array(sum) / F64::splat(denominator)).to_array();
            }
            for (out, &sum) in tail.iter_mut().zip(last) {
                *out = sum / denominator;
            }
        }
    }
}

pub(super) fn box_mean<const N: usize>(grid: Grid, values: &mut [[f64; N]], scratch: &mut [[f64; N]], radius: usize) {
    if radius == 0 {
        return;
    }
    for row in values.chunks_exact_mut(grid.width) {
        let temporary = &mut scratch[..grid.width];
        horizontal_mean(row, temporary, radius);
        row.copy_from_slice(temporary);
    }
    vertical_mean(grid, scratch, values, radius);
}

pub(super) fn mean<const N: usize>(grid: Grid, values: &mut [[f64; N]], radius: usize) -> PyResult<()>
where [f64; N]: Default {
    let mut scratch = mean_scratch(grid, radius)?;
    box_mean(grid, values, &mut scratch, radius);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn compare_box<const N: usize>(width: usize, radius: usize)
    where [f64; N]: Default {
        let grid = Grid { width, height: 9 };
        let source: Vec<[f64; N]> = (0..grid.len()).map(|i| std::array::from_fn(|c| ((i * 677 + c * 83) % 997) as f64 / 997.0)).collect();
        let mut scratch = mean_scratch(grid, radius).unwrap();
        let mut horizontal = vec![[0.0; N]; grid.len()];
        for (input, output) in source.chunks_exact(width).zip(horizontal.chunks_exact_mut(width)) {
            horizontal_mean(input, output, radius);
        }
        let mut guarded = vec![[4.25; N]; grid.len() + 3];
        let output = &mut guarded[1..1 + grid.len()];
        output.copy_from_slice(&source);
        box_mean(grid, output, &mut scratch, radius);
        for x in 0..width {
            let input: Vec<_> = (0..grid.height).map(|y| horizontal[grid.index(x, y)]).collect();
            let mut expected = vec![[0.0; N]; grid.height];
            horizontal_mean(&input, &mut expected, radius);
            for (y, values) in expected.into_iter().enumerate() {
                assert_eq!(output[grid.index(x, y)].map(f64::to_bits), values.map(f64::to_bits));
            }
        }
        assert_eq!(guarded[0], [4.25; N]);
        assert_eq!(guarded[grid.len() + 1..], [[4.25; N]; 2]);
    }

    #[test]
    fn rolling_simd_windows_preserve_scalar_order_and_guards() {
        for width in [1, 3, 4, 5, 19, 63, 64, 65, 127, 128, 129, 133] {
            for radius in [1, 5, 12, usize::MAX] {
                compare_box::<1>(width, radius);
                compare_box::<2>(width, radius);
                compare_box::<3>(width, radius);
                compare_box::<4>(width, radius);
                compare_box::<6>(width, radius);
            }
        }
    }
}
