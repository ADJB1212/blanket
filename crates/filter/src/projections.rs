use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::simd::cmp::{SimdPartialEq, SimdPartialOrd};
use std::simd::num::{SimdFloat, SimdInt, SimdUint};
use std::simd::{Simd, StdFloat, ToBytes};

use blanket_core::parallel::{CHUNK_PIXELS, MIN_PARALLEL_BYTES, should_parallel};
use blanket_core::raster::{Image, PixelMode};
use blanket_core::samples::SampleReader;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

const MAX_CELLS: usize = 4_194_304;
const MAX_WORK: usize = 134_217_728;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(filter_radon, module)?)?;
    module.add_function(wrap_pyfunction!(filter_hough_lines, module)?)?;
    module.add_function(wrap_pyfunction!(filter_hough_circles, module)?)
}

fn invalid(message: &'static str) -> PyErr {
    PyValueError::new_err(message)
}

fn check_work(size: usize, steps: usize, cells: usize) -> PyResult<()> {
    if cells > MAX_CELLS || size.saturating_mul(steps) > MAX_WORK {
        return Err(invalid("projection exceeds the accumulator or voting work limit"));
    }
    Ok(())
}

struct Detector {
    width: usize,
    cx: f64,
    cy: f64,
    radius: usize,
}

impl Detector {
    fn new(image: &Image) -> PyResult<Self> {
        if image.width() == 0 || image.height() == 0 {
            return Err(invalid("projection requires a nonempty image"));
        }
        let cx = f64::from(image.width() - 1) * 0.5;
        let cy = f64::from(image.height() - 1) * 0.5;
        Ok(Self { width: image.width() as usize, cx, cy, radius: cx.hypot(cy).ceil() as usize })
    }

    fn project<const BYTE: bool>(&self, source: &SampleReader<'_>, height: usize, angle: f64, row: &mut [f64]) {
        let bins = row.len();
        let x_lanes = Simd::<f64, 16>::from_array(std::array::from_fn(|i| i as f64));
        let end = self.width / 16 * 16;

        row.fill(0.);
        let direction = angle.rem_euclid(360.).to_radians().sin_cos();
        for y in 0..height {
            let start = y * self.width;
            let projected_y = (y as f64 - self.cy) * direction.0;
            for x in (0..end).step_by(16) {
                let (values, mut active) = if BYTE {
                    let bytes = Simd::<u8, 16>::from_slice(&source.bytes()[start + x..]);
                    let active = bytes.simd_ne(Simd::splat(0)).to_bitmask();
                    if active == 0 {
                        continue;
                    }
                    (bytes.cast::<f64>(), active)
                } else {
                    let values = source.band_f64(start + x, 0);
                    let active = values.is_finite() & values.simd_ne(Simd::splat(0.));
                    if !active.any() {
                        continue;
                    }
                    (values, active.to_bitmask())
                };
                let cols = (Simd::splat(x as f64) + x_lanes - Simd::splat(self.cx)) * Simd::splat(direction.1);
                let positions =
                    (cols + Simd::splat(projected_y) + Simd::splat(self.radius as f64)).simd_clamp(Simd::splat(0.), Simd::splat((bins - 1) as f64));
                let indices = positions.cast::<usize>();
                let fractions = positions - indices.cast::<f64>();
                let left = (values * (Simd::splat(1.) - fractions)).to_array();
                let right = (values * fractions).to_array();
                let indices = indices.to_array();
                // Update in raster order even when multiple lanes share a bin.
                while active != 0 {
                    let lane = active.trailing_zeros() as usize;
                    active &= active - 1;
                    let bin = indices[lane];
                    row[bin] += left[lane];
                    row[(bin + 1).min(bins - 1)] += right[lane];
                }
            }
            for x in end..self.width {
                let value = source.get_f64(start + x);
                if value.is_finite() && value != 0. {
                    let projected_x = (x as f64 - self.cx) * direction.1;
                    let position = (projected_x + projected_y + self.radius as f64).clamp(0., (bins - 1) as f64);
                    let left = position as usize;
                    let fraction = position.fract();
                    row[left] += value * (1. - fraction);
                    row[(left + 1).min(bins - 1)] += value * fraction;
                }
            }
        }
    }

    fn bins(&self) -> usize {
        self.radius * 2 + 1
    }

    fn position(&self, index: usize, (sin, cos): (f64, f64)) -> f64 {
        let x = (index % self.width) as f64 - self.cx;
        let y = (index / self.width) as f64 - self.cy;
        (x * cos + y * sin + self.radius as f64).clamp(0., (self.bins() - 1) as f64)
    }
}

#[pyfunction]
fn filter_radon(py: Python<'_>, image: &Image, angles: Vec<f64>) -> PyResult<Image> {
    let detector = Detector::new(image)?;
    py.detach(|| {
        if angles.is_empty() || angles.iter().any(|angle| !angle.is_finite()) {
            return Err(invalid("angles must be a nonempty sequence of finite degrees"));
        }
        let source = SampleReader::scalar(image)?;
        let bins = detector.bins();
        let cells = bins.saturating_mul(angles.len());
        check_work(source.sample_count(), angles.len(), cells)?;
        let mut output = blanket_core::raster::alloc_pixels(cells * 4)?;
        let group = CHUNK_PIXELS.div_ceil(source.sample_count());
        let project = |row: &mut Vec<f64>, (i, dst): (usize, &mut [u8])| {
            for (angle, output) in angles[i * group..].iter().zip(dst.chunks_exact_mut(bins * 4)) {
                if image.pixel_mode() == PixelMode::L && image.bit_depth() == 8 {
                    detector.project::<true>(&source, image.height() as usize, *angle, row);
                } else {
                    detector.project::<false>(&source, image.height() as usize, *angle, row);
                }
                for (target, &value) in output.as_chunks_mut::<4>().0.iter_mut().zip(&row) {
                    *target = (value as f32).to_le_bytes();
                }
            }
        };
        let work = source.sample_count() * angles.len();
        if should_parallel(work, group * source.sample_count(), MIN_PARALLEL_BYTES) {
            output.par_chunks_mut(group * bins * 4).enumerate().for_each_init(|| vec![0.; bins], project);
        } else {
            project(&mut vec![0.; bins], (0, &mut output));
        }
        Image::from_float_bytes(bins as u32, angles.len() as u32, output)
    })
}

fn edge_mask(image: &Image) -> PyResult<SampleReader<'_>> {
    if !matches!(image.pixel_mode(), PixelMode::One | PixelMode::L) {
        return Err(invalid("Hough detection requires a 1 or L edge mask"));
    }
    SampleReader::scalar(image)
}

fn edge_count(mask: &SampleReader<'_>) -> usize {
    if mask.bytes().len() != mask.sample_count() {
        let (blocks, tail) = mask.bytes().as_chunks::<64>();
        let count = blocks
            .iter()
            .map(|&block| {
                let samples = Simd::<u16, 32>::from_ne_bytes(Simd::from_array(block));
                samples.simd_ne(Simd::splat(0)).to_bitmask().count_ones() as usize
            })
            .sum::<usize>();
        return count + tail.as_chunks::<2>().0.iter().filter(|&&sample| sample != [0; 2]).count();
    }
    let (blocks, tail) = mask.bytes().as_chunks::<64>();
    let count = blocks.iter().map(|&block| Simd::from_array(block).simd_ne(Simd::splat(0)).to_bitmask().count_ones() as usize).sum::<usize>();
    count + tail.iter().filter(|&&value| value != 0).count()
}

fn edges<'source>(source: &'source SampleReader<'_>) -> impl Iterator<Item = usize> + 'source {
    let count = source.sample_count();
    let bytes = source.bytes();
    let byte_mask = bytes.len() == count;
    let lanes = if byte_mask { 64 } else { 32 };
    let (blocks, tail) = bytes.as_chunks::<64>();
    let mut blocks = blocks.iter().enumerate();
    let mut active = 0_u64;
    let mut start = 0;
    let end = count - if byte_mask { tail.len() } else { tail.len() / 2 };
    std::iter::from_fn(move || {
        while active == 0 {
            let (index, &block) = blocks.next()?;
            start = index * lanes;
            let packed = Simd::from_array(block);
            active = if byte_mask {
                packed.simd_ne(Simd::splat(0)).to_bitmask()
            } else {
                Simd::<u16, 32>::from_ne_bytes(packed).simd_ne(Simd::splat(0)).to_bitmask()
            };
        }
        let lane = active.trailing_zeros() as usize;
        active &= active - 1;
        Some(start + lane)
    })
    .chain((end..count).filter(|&i| source.get(i) != 0.))
}

fn check_detection(min_votes: u32, max_results: usize) -> PyResult<()> {
    if min_votes == 0 || !(1..=128).contains(&max_results) {
        return Err(invalid("min_votes must be positive and max_results must be between 1 and 128"));
    }
    Ok(())
}

fn collect_peaks(votes: &[u32], offset: usize, minimum: u32, peaks: &mut Vec<(u32, Reverse<u32>)>) {
    let (blocks, tail) = votes.as_chunks::<16>();
    for (i, &block) in blocks.iter().enumerate() {
        let mut active = Simd::from_array(block).simd_ge(Simd::splat(minimum)).to_bitmask();
        while active != 0 {
            let lane = active.trailing_zeros() as usize;
            active &= active - 1;
            peaks.push((block[lane], Reverse((offset + i * 16 + lane) as u32)));
        }
    }
    let start = offset + blocks.len() * 16;
    peaks.extend(tail.iter().enumerate().filter_map(|(i, &value)| (value >= minimum).then_some((value, Reverse((start + i) as u32)))));
}

#[test]
fn peaks_preserve_indices_at_unaligned_block_boundaries() {
    for n in [0, 1, 15, 16, 17, 31, 32, 33, 101] {
        let votes: Vec<u32> = (0..=n).map(|i| i % 5).collect();
        for minimum in [1, 4, 5] {
            let mut peaks = Vec::new();
            collect_peaks(&votes[1..], 53, minimum, &mut peaks);
            let expected: Vec<_> = (1..=n).filter(|i| i % 5 >= minimum).map(|i| (i % 5, Reverse(52 + i))).collect();
            assert_eq!(peaks, expected);
        }
    }
}

fn line_votes(detector: &Detector, votes: &mut [u32], directions: &[(f64, f64)], indices: impl Iterator<Item = usize>) {
    let bins = detector.bins();
    let (blocks, tail) = directions.as_chunks::<4>();
    let blocks: Vec<_> = blocks.iter().map(|block| (Simd::from_array(block.map(|d| d.0)), Simd::from_array(block.map(|d| d.1)))).collect();
    for index in indices {
        let x = Simd::splat((index % detector.width) as f64 - detector.cx);
        let y = Simd::splat((index / detector.width) as f64 - detector.cy);
        for (block, &(sin, cos)) in blocks.iter().enumerate() {
            let positions = (x * cos + y * sin + Simd::splat(detector.radius as f64)).simd_clamp(Simd::splat(0.), Simd::splat((bins - 1) as f64));
            for (lane, bin) in positions.round().cast::<usize>().to_array().into_iter().enumerate() {
                votes[(block * 4 + lane) * bins + bin] += 1;
            }
        }
        for (i, &direction) in tail.iter().enumerate() {
            let bin = detector.position(index, direction).round() as usize;
            votes[(blocks.len() * 4 + i) * bins + bin] += 1;
        }
    }
}

type Line = (f64, f64, u32, f64);

#[pyfunction]
fn filter_hough_lines(py: Python<'_>, image: &Image, angles: Option<Vec<f64>>, min_votes: u32, max_results: usize) -> PyResult<Vec<Line>> {
    check_detection(min_votes, max_results)?;
    let detector = Detector::new(image)?;
    py.detach(|| {
        let angles = if let Some(mut angles) = angles {
            if angles.is_empty() || angles.iter().any(|angle| !(0.0..180.0).contains(angle)) {
                return Err(invalid("line angles must be in [0, 180) degrees"));
            }
            angles.sort_unstable_by(f64::total_cmp);
            angles.dedup();
            angles
        } else {
            (0..180).map(f64::from).collect()
        };
        let bins = detector.bins();
        let cells = bins.saturating_mul(angles.len());
        let mask = edge_mask(image)?;
        let edge_count = edge_count(&mask);
        check_work(edge_count, angles.len(), cells)?;
        if edge_count < min_votes as usize {
            return Ok(Vec::new());
        }
        let mut votes = vec![0u32; cells];
        let directions: Vec<_> = angles.iter().map(|angle| angle.to_radians().sin_cos()).collect();
        const ANGLES_PER_GROUP: usize = 12;
        let work = edge_count * angles.len();
        // Limit the shared index list to 8 MiB even for dense masks.
        if edge_count <= (1 << 20) && should_parallel(work, edge_count * ANGLES_PER_GROUP, MIN_PARALLEL_BYTES) {
            let mut indices = blanket_core::buffers::reserved(edge_count)?;
            indices.extend(edges(&mask));
            votes.par_chunks_mut(ANGLES_PER_GROUP * bins).enumerate().for_each(|(i, group)| {
                let start = i * ANGLES_PER_GROUP;
                let directions = &directions[start..start + group.len() / bins];
                line_votes(&detector, group, directions, indices.iter().copied());
            });
        } else {
            line_votes(&detector, &mut votes, &directions, edges(&mask));
        }
        let mut peaks = Vec::new();
        collect_peaks(&votes, 0, min_votes, &mut peaks);
        let mut peaks = BinaryHeap::from(peaks);
        let mut selected = Vec::<usize>::new();
        let mut result = Vec::new();
        while let Some((vote, Reverse(i))) = peaks.pop() {
            let i = i as usize;
            let (angle, bin) = (i / bins, i % bins);
            if selected.iter().any(|&peak| {
                let (other_angle, other_bin) = (peak / bins, peak % bins);
                let delta = (angles[angle] - angles[other_angle]).abs();
                (delta <= 2. && bin.abs_diff(other_bin) <= 2) || (delta >= 178. && bin.abs_diff(bins - 1 - other_bin) <= 2)
            }) {
                continue;
            }
            let direction = directions[angle];
            let (width, height) = (image.width() as usize, image.height() as usize);
            // Walk across the line's dominant axis and count exactly the pixels
            // whose nearest detector bin is the peak.
            let vertical_walk = direction.1.abs() >= direction.0.abs();
            let (major, minor, a, b, cm, cn) = if vertical_walk {
                (height, width, direction.0, direction.1, detector.cy, detector.cx)
            } else {
                (width, height, direction.1, direction.0, detector.cx, detector.cy)
            };
            let rho = bin as f64 - detector.radius as f64;
            check_work(major, max_results.saturating_mul(4), cells)?;
            let mut support = 0usize;
            for m in 0..major {
                let projected = (m as f64 - cm) * a;
                let n = (((rho - projected) / b) + cn).floor() as i64;
                for n in n - 1..=n + 2 {
                    if n >= 0 && n < minor as i64 {
                        let position = projected + (n as f64 - cn) * b + detector.radius as f64;
                        support += usize::from(position.clamp(0., (bins - 1) as f64).round() as usize == bin);
                    }
                }
            }
            selected.push(i);
            result.push((rho, angles[angle], vote, f64::from(vote) / support as f64));
            if result.len() == max_results {
                break;
            }
        }
        Ok(result)
    })
}

fn perimeter(radius: i32) -> impl Iterator<Item = (i32, i32)> {
    let (mut x, mut y, mut error) = (radius, 0, 1 - radius);
    std::iter::from_fn(move || {
        if x < y {
            return None;
        }
        // Axis and diagonal points have four distinct rotations. All other
        // points also have four distinct reflected rotations.
        let count = if y == 0 || y == x { 4 } else { 8 };
        let offsets = [(x, y), (-y, x), (-x, -y), (y, -x), (y, x), (-x, y), (-y, -x), (x, -y)];
        y += 1;
        if error < 0 {
            error += 2 * y + 1;
        } else {
            x -= 1;
            error += 2 * (y - x) + 1;
        }
        Some(offsets.into_iter().take(count))
    })
    .flatten()
}

#[test]
fn circle_perimeter_has_unique_symmetric_offsets() {
    for radius in [1, 2, 3, 4, 7, 17, 100, 8192] {
        let points: std::collections::HashSet<_> = perimeter(radius).collect();
        assert_eq!(points.len(), perimeter(radius).count());
        assert!(points.contains(&(radius, 0)));
        for &(x, y) in &points {
            assert!(points.contains(&(y, x)));
            assert!(points.contains(&(-y, x)));
        }
    }
}

fn circle_votes(votes: &mut [u32], (width, height): (u32, u32), radius: i32, points: impl Iterator<Item = (i32, i32)>) {
    let offsets: Vec<_> = perimeter(radius).collect();
    let (blocks, tail) = offsets.as_chunks::<8>();
    let blocks: Vec<_> = blocks.iter().map(|block| (Simd::from_array(block.map(|d| d.0)), Simd::from_array(block.map(|d| d.1)))).collect();
    for (x, y) in points {
        for &(dx, dy) in &blocks {
            let cx = (Simd::splat(x) - dx).cast::<u32>();
            let cy = (Simd::splat(y) - dy).cast::<u32>();
            let mut valid = (cx.simd_lt(Simd::splat(width)) & cy.simd_lt(Simd::splat(height))).to_bitmask();
            let centers = (cy * Simd::splat(width) + cx).to_array();
            while valid != 0 {
                let lane = valid.trailing_zeros() as usize;
                valid &= valid - 1;
                votes[centers[lane] as usize] += 1;
            }
        }
        for &(dx, dy) in tail {
            let (cx, cy) = (x - dx, y - dy);
            if (cx as u32) < width && (cy as u32) < height {
                votes[cy as usize * width as usize + cx as usize] += 1;
            }
        }
    }
}

type Circle = (u32, u32, u32, u32, f64);

#[pyfunction]
fn filter_hough_circles(py: Python<'_>, image: &Image, mut radii: Vec<i32>, min_votes: u32, max_results: usize) -> PyResult<Vec<Circle>> {
    check_detection(min_votes, max_results)?;
    py.detach(|| {
        if radii.is_empty() || radii.iter().any(|r| !(1..=8192).contains(r)) {
            return Err(invalid("circle radii must be between 1 and 8192"));
        }
        radii.sort_unstable();
        radii.dedup();
        let (width, height) = image.size();
        let area = (width as usize).saturating_mul(height as usize);
        if area == 0 {
            return Err(invalid("projection requires a nonempty image"));
        }
        let cells = area.saturating_mul(radii.len());
        check_work(area, radii.len(), cells)?;
        let mask = edge_mask(image)?;
        let edge_count = edge_count(&mask);
        let steps = radii.iter().map(|&r| r as usize * 8).sum::<usize>();
        check_work(edge_count, steps, cells)?;
        if edge_count < min_votes as usize {
            return Ok(Vec::new());
        }
        let coordinates = |index: usize| ((index % width as usize) as i32, (index / width as usize) as i32);
        let points = if radii.len() > 1 {
            let mut points = blanket_core::buffers::reserved(edge_count)?;
            points.extend(edges(&mask).map(coordinates));
            Some(points)
        } else {
            None
        };
        let vote = |(r, votes): (usize, &mut [u32])| {
            if let Some(points) = &points {
                circle_votes(votes, (width, height), radii[r], points.iter().copied());
            } else {
                circle_votes(votes, (width, height), radii[r], edges(&mask).map(coordinates));
            }
        };
        let mut peaks = Vec::new();
        let work = edge_count * steps;
        if should_parallel(work, work / radii.len(), MIN_PARALLEL_BYTES) {
            // The accumulator limit bounds all radius planes together to 16 MiB.
            let mut votes = vec![0u32; cells];
            votes.par_chunks_mut(area).enumerate().for_each(vote);
            collect_peaks(&votes, 0, min_votes, &mut peaks);
        } else {
            let mut votes = vec![0u32; area];
            for r in 0..radii.len() {
                if r > 0 {
                    votes.fill(0);
                }
                vote((r, &mut votes));
                collect_peaks(&votes, r * area, min_votes, &mut peaks);
            }
        }
        let inside = |x: i32, y: i32| 0 <= x && x < width as i32 && 0 <= y && y < height as i32;
        let mut peaks = BinaryHeap::from(peaks);
        let mut result = Vec::<Circle>::new();
        while let Some((vote, Reverse(index))) = peaks.pop() {
            let (r, position) = (index as usize / area, (index as usize % area) as u32);
            let (x, y) = (position % width, position / width);
            let radius = radii[r] as u32;
            if result.iter().any(|&(cx, cy, cr, _, _)| x.abs_diff(cx) <= 2 && y.abs_diff(cy) <= 2 && radius.abs_diff(cr) <= 1) {
                continue;
            }
            let support = perimeter(radii[r]).filter(|&(dx, dy)| inside(x as i32 + dx, y as i32 + dy)).count();
            result.push((x, y, radius, vote, f64::from(vote) / support as f64));
            if result.len() == max_results {
                break;
            }
        }
        Ok(result)
    })
}
