//! Patch-based hole filling and iterative float deconvolution.

use std::simd::cmp::{SimdPartialEq, SimdPartialOrd};
use std::simd::num::SimdFloat;
use std::simd::{Mask, Select, Simd};

use blanket_core::buffers::{copy, output, reserved};
use blanket_core::parallel::{CHUNK_PIXELS, chunks_mut_above};
use blanket_core::samples::SampleReader;
use blanket_core::{Image, PixelMode};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rustc_hash::FxHashMap;

const MAX_WORK: usize = 500_000_000;
const MAX_HOLES: usize = 4096;
const LANES: usize = 8;
type Float = Simd<f64, LANES>;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(filter_inpaint, module)?)?;
    module.add_function(wrap_pyfunction!(filter_richardson_lucy, module)?)
}

fn invalid(message: &'static str) -> PyErr {
    PyValueError::new_err(message)
}

fn zeros(len: usize) -> PyResult<Vec<f64>> {
    let mut values = reserved(len)?;
    values.resize(len, 0.0);
    Ok(values)
}

#[derive(Clone, Copy)]
struct Tap {
    dx: isize,
    dy: isize,
    weight: f64,
}

#[derive(Clone, Copy)]
struct Grid {
    width: usize,
    height: usize,
}

impl Grid {
    fn offset(self, i: usize, dx: isize, dy: isize) -> Option<usize> {
        let x = (i % self.width).checked_add_signed(dx)?;
        let y = (i / self.width).checked_add_signed(dy)?;
        (x < self.width && y < self.height).then(|| y * self.width + x)
    }

    fn convolve(self, source: &[f64], target: &mut [f64], taps: &[Tap], direction: isize) {
        let rows = (4096 / self.width).max(1);
        let margin = taps.iter().map(|tap| tap.dx.unsigned_abs()).max().unwrap_or(0);
        chunks_mut_above(target, rows * self.width, 64 * 1024, |chunk, values| {
            for (row, destination) in values.chunks_exact_mut(self.width).enumerate() {
                let y = chunk * rows + row;
                let scalar = |x: usize| {
                    let i = y * self.width + x;
                    taps.iter().filter_map(|tap| self.offset(i, tap.dx * direction, tap.dy * direction).map(|j| source[j] * tap.weight)).sum()
                };
                let first = margin.min(self.width);
                let end = first + self.width.saturating_sub(margin * 2) / LANES * LANES;
                for (x, value) in destination[..first].iter_mut().enumerate() {
                    *value = scalar(x);
                }
                if first < end {
                    let interior = &mut destination[first..end];
                    interior.fill(0.0);
                    for tap in taps {
                        let Some(sy) = y.checked_add_signed(tap.dy * direction).filter(|&row| row < self.height) else { continue };
                        let start = sy * self.width + first.wrapping_add_signed(tap.dx * direction);
                        let samples = &source[start..start + interior.len()];
                        let weight = Float::splat(tap.weight);
                        for (dst, &src) in interior.as_chunks_mut::<LANES>().0.iter_mut().zip(samples.as_chunks::<LANES>().0) {
                            *dst = (Float::from_array(*dst) + Float::from_array(src) * weight).to_array();
                        }
                    }
                }
                for (x, value) in destination[end..].iter_mut().enumerate() {
                    *value = scalar(end + x);
                }
            }
        });
    }
}

fn ratios(prediction: &mut [f64], observed: &[f64]) {
    let (predictions, tail) = prediction.as_chunks_mut::<LANES>();
    let (observations, last) = observed.as_chunks::<LANES>();
    for (prediction, &measurement) in predictions.iter_mut().zip(observations) {
        let prediction_vec = Float::from_array(*prediction);
        let measurement = Float::from_array(measurement);
        let valid = measurement.is_finite() & prediction_vec.simd_gt(Float::splat(0.0));
        *prediction = valid.select(measurement / prediction_vec.simd_max(Float::splat(1e-200)), Float::splat(0.0)).to_array();
    }
    for (prediction, &measurement) in tail.iter_mut().zip(last) {
        *prediction = if measurement.is_finite() && *prediction > 0.0 { measurement / prediction.max(1e-200) } else { 0.0 };
    }
}

fn update_estimate(estimate: &mut [f64], back: &[f64], sensitivity: &[f64], cap: f64) {
    let (values, tail) = estimate.as_chunks_mut::<LANES>();
    let (updates, last_updates) = back.as_chunks::<LANES>();
    let (normalizers, last_normalizers) = sensitivity.as_chunks::<LANES>();
    for ((value, &update), &normalizer) in values.iter_mut().zip(updates).zip(normalizers) {
        let current = Float::from_array(*value);
        let normalizer = Float::from_array(normalizer);
        let scaled = (current * (Float::from_array(update) / normalizer)).simd_min(Float::splat(cap));
        *value = normalizer.simd_gt(Float::splat(0.0)).select(scaled, current).to_array();
    }
    for ((value, &update), &normalizer) in tail.iter_mut().zip(last_updates).zip(last_normalizers) {
        if normalizer > 0.0 {
            *value = (*value * (update / normalizer)).min(cap);
        }
    }
}

struct Context {
    dx: isize,
    dy: isize,
    bands: [f64; 4],
}

struct DonorSearch<'a> {
    grid: Grid,
    samples: &'a SampleReader<'a>,
    mask: &'a [u8],
    channels: usize,
    context: &'a [Context],
    missing: &'a [(isize, isize, usize)],
}

impl DonorSearch<'_> {
    fn score(&self, center: usize, limit: f64) -> f64 {
        let donor = |dx, dy| self.grid.offset(center, dx, dy).filter(|&i| self.mask[i] == 0);
        if self.missing.iter().any(|&(dx, dy, _)| donor(dx, dy).is_none()) {
            return f64::INFINITY;
        }
        let mut error = 0.0;
        for Context { dx, dy, bands } in self.context {
            let Some(j) = donor(*dx, *dy) else { return f64::INFINITY };
            for (c, &a) in bands[..self.channels].iter().enumerate() {
                let b = self.samples.get_f64(j * self.channels + c);
                if a.is_finite() && b.is_finite() {
                    error += (a - b).powi(2);
                } else if a != b && !(a.is_nan() && b.is_nan()) {
                    return f64::INFINITY;
                }
            }
            if error > limit {
                return f64::INFINITY;
            }
        }
        error
    }

    fn score_block(&self, center: usize) -> [f64; 16] {
        // The caller checks the entire block plus the patch radius.
        let offset = |dx: isize, dy: isize| center.wrapping_add_signed(dy * self.grid.width as isize + dx);
        let available = |i| Simd::<u8, 16>::from_slice(&self.mask[i..]).simd_eq(Simd::splat(0)).to_bitmask();
        let mut valid = u64::from(u16::MAX);
        for &(dx, dy, _) in self.missing {
            valid &= available(offset(dx, dy));
            if valid == 0 {
                return [f64::INFINITY; 16];
            }
        }
        for Context { dx, dy, .. } in self.context {
            valid &= available(offset(*dx, *dy));
            if valid == 0 {
                return [f64::INFINITY; 16];
            }
        }
        let mut error = Simd::<f64, 16>::splat(0.0);
        let mut eligible = Mask::<i64, 16>::from_bitmask(valid);
        for Context { dx, dy, bands } in self.context {
            let j = offset(*dx, *dy);
            for (channel, &a) in bands[..self.channels].iter().enumerate() {
                let b = self.samples.band_f64(j, channel);
                let reference = Simd::splat(a);
                if a.is_finite() {
                    let delta = reference - b;
                    eligible &= b.is_finite();
                    error += delta * delta;
                } else {
                    eligible &= if a.is_nan() { b.is_nan() } else { reference.simd_eq(b) };
                }
            }
        }
        eligible.select(error, Simd::splat(f64::INFINITY)).to_array()
    }
}

#[pyfunction]
fn filter_richardson_lucy(py: Python<'_>, image: &Image, psf: Vec<Vec<f64>>, iterations: usize) -> PyResult<Image> {
    let width = psf.first().map_or(0, Vec::len);
    if ![width, psf.len()].iter().all(|n| (1..=63).contains(n) && n % 2 == 1)
        || psf.iter().any(|row| row.len() != width || row.iter().any(|w| !w.is_finite() || *w < 0.0))
    {
        return Err(invalid("PSF must be a rectangular array of finite nonnegative weights with odd dimensions up to 63"));
    }
    let maximum = psf.iter().flatten().copied().fold(0.0, f64::max);
    if maximum == 0.0 || !(1..=100).contains(&iterations) {
        return Err(invalid("PSF must have positive mass and iterations must be in [1, 100]"));
    }
    let channels = match image.pixel_mode() {
        PixelMode::F => 1,
        PixelMode::RgbF | PixelMode::RgbaF => 3,
        _ => return Err(invalid("Richardson-Lucy requires F, RGB;F, or RGBA;F samples")),
    };
    let (cx, cy) = ((width / 2) as isize, (psf.len() / 2) as isize);
    let mass: f64 = psf.iter().flatten().map(|v| v / maximum).sum();
    let taps: Vec<_> = psf
        .iter()
        .enumerate()
        .flat_map(|(y, row)| {
            row.iter().enumerate().filter_map(move |(x, &weight)| {
                let weight = (weight / maximum) / mass;
                (weight > 0.0).then_some(Tap { dx: x as isize - cx, dy: y as isize - cy, weight })
            })
        })
        .collect();
    let grid = Grid { width: image.width() as usize, height: image.height() as usize };
    let data = image.raw_data()?;
    let pixels = data.len() / image.raw_bytes_per_pixel();
    if pixels == 0 || pixels.saturating_mul(channels).saturating_mul(taps.len()).saturating_mul(iterations * 2 + 1) > MAX_WORK {
        return Err(invalid("Richardson-Lucy requires a nonempty image within the convolution work limit"));
    }
    py.detach(|| {
        let samples = SampleReader::new(image)?;
        let mut result = copy(data)?;
        let mut observed = zeros(pixels)?;
        let mut estimate = Vec::new();
        let mut ratio = Vec::new();
        let mut back = Vec::new();
        let mut sensitivity = Vec::new();
        let mut full_support = false;
        let stride = image.raw_bytes_per_pixel();
        for channel in 0..channels {
            let start = channel * 4;
            let zero = Simd::<f64, 16>::splat(0.0);
            let mut maxima = zero;
            let (blocks, tail) = observed.as_chunks_mut::<16>();
            for (i, dst) in blocks.iter_mut().enumerate() {
                let values = samples.band_f64(i * 16, channel);
                let finite = values.is_finite().select(values, zero);
                if finite.simd_lt(zero).any() {
                    return Err(invalid("Richardson-Lucy requires nonnegative finite observations"));
                }
                maxima = maxima.simd_max(finite);
                *dst = values.to_array();
            }
            let mut scale = maxima.reduce_max();
            let base = blocks.len() * 16;
            for (i, value) in tail.iter_mut().enumerate() {
                *value = samples.get_f64((base + i) * image.pixel_mode().channels() + channel);
                if value.is_finite() {
                    if *value < 0.0 {
                        return Err(invalid("Richardson-Lucy requires nonnegative finite observations"));
                    }
                    scale = scale.max(*value);
                }
            }
            if scale == 0.0 {
                continue;
            }
            if estimate.is_empty() {
                estimate = zeros(pixels)?;
                ratio = zeros(pixels)?;
                back = zeros(pixels)?;
                sensitivity = zeros(pixels)?;
            }
            let mut sum = 0.0;
            let mut count = 0;
            for (value, valid) in observed.iter_mut().zip(&mut ratio) {
                *valid = f64::from(value.is_finite());
                if *valid > 0.0 {
                    *value /= scale;
                    sum += *value;
                    count += 1;
                }
            }
            estimate.fill(sum / f64::from(count));
            let all_finite = count as usize == pixels;
            if !all_finite || !full_support {
                grid.convolve(&ratio, &mut sensitivity, &taps, 1);
            }
            full_support = all_finite;
            for _ in 0..iterations {
                grid.convolve(&estimate, &mut ratio, &taps, -1);
                chunks_mut_above(&mut ratio, CHUNK_PIXELS, 2 << 20, |i, part| {
                    ratios(part, &observed[i * CHUNK_PIXELS..][..part.len()]);
                });
                grid.convolve(&ratio, &mut back, &taps, 1);
                chunks_mut_above(&mut estimate, CHUNK_PIXELS, 2 << 20, |i, part| {
                    let range = i * CHUNK_PIXELS..i * CHUNK_PIXELS + part.len();
                    update_estimate(part, &back[range.clone()], &sensitivity[range], f64::from(f32::MAX) / scale);
                });
            }
            for (((pixel, &value), measurement), &support) in result.chunks_exact_mut(stride).zip(&estimate).zip(&observed).zip(&sensitivity) {
                if measurement.is_finite() && support > 0.0 {
                    pixel[start..start + 4].copy_from_slice(&((value * scale) as f32).to_le_bytes());
                }
            }
        }
        output(image, image.size(), result)
    })
}

#[pyfunction]
fn filter_inpaint(py: Python<'_>, image: &Image, mask: &Image, patch_radius: isize, search_radius: usize) -> PyResult<Image> {
    if image.size() != mask.size() || !matches!(mask.pixel_mode(), PixelMode::One | PixelMode::L) || mask.palette().is_some() || mask.bit_depth() > 8
    {
        return Err(invalid("inpaint mask must be a same-sized 1 or 8-bit L image"));
    }
    if !(1..=5).contains(&patch_radius) || !(1..=64).contains(&search_radius) {
        return Err(invalid("patch_radius must be in [1, 5] and search_radius in [1, 64]"));
    }
    py.detach(|| {
        let mask = mask.raw_data()?;
        let samples = SampleReader::new(image)?;
        let source = samples.bytes();
        let mut holes = Vec::new();
        for (block, bytes) in mask.chunks(64).enumerate() {
            if bytes == [0; 64] {
                continue;
            }
            let mut active = Simd::<u8, 64>::load_or_default(bytes).simd_ne(Simd::splat(0)).to_bitmask();
            while active != 0 {
                if holes.len() == MAX_HOLES {
                    return Err(invalid("inpaint is limited to masks with at most 4096 missing pixels"));
                }
                holes.push((block * 64 + active.trailing_zeros() as usize, 0usize));
                active &= active - 1;
            }
        }
        let grid = Grid { width: image.width() as usize, height: image.height() as usize };
        if holes.is_empty() && image.shared_pixels().is_none() {
            let mut result = image.clone();
            result.format = None;
            return Ok(result);
        }
        let mut pixels = copy(source)?;
        let offsets: Vec<_> = (-patch_radius..=patch_radius).flat_map(|dy| (-patch_radius..=patch_radius).map(move |dx| (dx, dy))).collect();
        let channels = image.pixel_mode().channels();
        let stride = image.raw_bytes_per_pixel();
        for (i, count) in &mut holes {
            *count = offsets.iter().filter(|&&(dx, dy)| grid.offset(*i, dx, dy).is_some_and(|j| mask[j] == 0)).count();
        }
        let mut donors = FxHashMap::default();
        donors.reserve(holes.len());
        let mut context = Vec::with_capacity(offsets.len());
        let mut missing = Vec::with_capacity(offsets.len());
        let mut work = 0usize;
        while !holes.is_empty() {
            work += holes.len() * offsets.len();
            if work > MAX_WORK {
                return Err(invalid("inpaint exceeds the patch comparison work limit"));
            }
            let known = |i| mask[i] == 0 || donors.contains_key(&i);
            let &(target, _) = holes.iter().rev().max_by_key(|&&(_, count)| count).unwrap();
            context.clear();
            missing.clear();
            for &(dx, dy) in &offsets {
                if let Some(i) = grid.offset(target, dx, dy) {
                    if known(i) {
                        let pixel = donors.get(&i).copied().unwrap_or(i);
                        let mut bands = [0.0; 4];
                        for (c, value) in bands[..channels].iter_mut().enumerate() {
                            *value = samples.get_f64(pixel * channels + c);
                        }
                        context.push(Context { dx, dy, bands });
                    } else {
                        missing.push((dx, dy, i));
                    }
                }
            }
            if context.is_empty() {
                return Err(invalid("inpaint requires known pixels next to the hole"));
            }
            let (x, y) = (target % grid.width, target / grid.width);
            let left = x.saturating_sub(search_radius);
            let right = x.saturating_add(search_radius + 1).min(grid.width);
            let top = y.saturating_sub(search_radius);
            let bottom = y.saturating_add(search_radius + 1).min(grid.height);
            work += (right - left) * (bottom - top) * offsets.len() * channels;
            if work > MAX_WORK {
                return Err(invalid("inpaint exceeds the patch comparison work limit"));
            }
            let search = DonorSearch { grid, samples: &samples, mask, channels, context: &context, missing: &missing };
            let radius = patch_radius as usize;
            let mut best = None;
            for ny in top..bottom {
                let base = ny * grid.width;
                let mut consider = |nx: usize, error: Option<f64>| {
                    let error = error.unwrap_or_else(|| search.score(base + nx, best.map_or(f64::INFINITY, |(score, _, _)| score)));
                    let distance = x.abs_diff(nx).pow(2) + y.abs_diff(ny).pow(2);
                    if error.is_finite() && best.is_none_or(|(score, near, _)| (error, distance) < (score, near)) {
                        best = Some((error, distance, base + nx));
                    }
                };
                let mut nx = left;
                while nx < right {
                    if ny >= radius && ny + radius < grid.height && nx >= radius && nx + 16 <= right && nx + 16 <= grid.width - radius {
                        for (lane, error) in search.score_block(base + nx).into_iter().enumerate() {
                            consider(nx + lane, Some(error));
                        }
                        nx += 16;
                    } else {
                        consider(nx, None);
                        nx += 1;
                    }
                }
            }
            let Some((_, _, center)) = best else {
                return Err(invalid("no matching unmasked exemplar patch in the search window"));
            };
            for &(dx, dy, i) in &missing {
                let donor = grid.offset(center, dx, dy).unwrap();
                pixels[i * stride..][..stride].copy_from_slice(&source[donor * stride..][..stride]);
                donors.insert(i, donor);
            }
            // Retain scan order for ties and charge the original work budget above.
            holes.retain(|(i, _)| !donors.contains_key(i));
            for &(_, _, i) in &missing {
                for &(dx, dy) in &offsets {
                    if let Some(j) = grid.offset(i, dx, dy)
                        && mask[j] != 0
                        && let Ok(slot) = holes.binary_search_by_key(&j, |&(index, _)| index)
                    {
                        holes[slot].1 += 1;
                    }
                }
            }
        }
        output(image, image.size(), pixels)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn convolution_matches_scalar_edges_and_preserves_guards() {
        let taps = [Tap { dx: -3, dy: 1, weight: 0.37 }, Tap { dx: 0, dy: 0, weight: 0.53 }, Tap { dx: 1, dy: -2, weight: 0.1 }];
        for width in [1, 5, 7, 8, 13, 14, 15, 24, 37, 813] {
            let height = 15;
            let grid = Grid { width, height };
            let count = width * height;
            let mut source: Vec<_> = (0..count + 2).map(|i| ((i * 769 + 33) % 2801) as f64 / 127.3).collect();
            source[count / 2] = f64::INFINITY;
            source[count / 3] = f64::NAN;
            let source = &source[1..count + 1];
            for direction in [-1, 1] {
                let mut result = vec![712.0; count + 2];
                grid.convolve(source, &mut result[1..count + 1], &taps, direction);
                for (i, &actual) in result[1..count + 1].iter().enumerate() {
                    let expected: f64 =
                        taps.iter().filter_map(|tap| grid.offset(i, tap.dx * direction, tap.dy * direction).map(|j| source[j] * tap.weight)).sum();
                    assert!(actual.to_bits() == expected.to_bits() || actual.is_nan() && expected.is_nan());
                }
                assert_eq!(result[0], 712.0);
                assert_eq!(result[count + 1], 712.0);
            }
        }
    }

    #[test]
    fn donor_block_preserves_mask_and_nonfinite_matching() {
        let grid = Grid { width: 31, height: 4 };
        let mut values: Vec<_> = (0..grid.width * grid.height).map(|i| (i as f32 / 7.2).to_le_bytes()).collect();
        values[33] = f32::NAN.to_le_bytes();
        values[41] = f32::INFINITY.to_le_bytes();
        let image = Image::from_float_bytes(grid.width as u32, grid.height as u32, values.into_flattened()).unwrap();
        let samples = SampleReader::new(&image).unwrap();
        let mut mask = vec![0; grid.width * grid.height];
        mask[70] = 1;
        let missing = [(0, 1, 0)];
        for bands in [[5.7, 0.0, 0.0, 0.0], [f64::NAN, 0.0, 0.0, 0.0]] {
            let context = [Context { dx: -1, dy: 0, bands }, Context { dx: 2, dy: 0, bands: [3.7, 0.0, 0.0, 0.0] }];
            let search = DonorSearch { grid, samples: &samples, mask: &mask, channels: 1, context: &context, missing: &missing };
            let center = grid.width + 3;
            for (lane, actual) in search.score_block(center).into_iter().enumerate() {
                assert_eq!(actual.to_bits(), search.score(center + lane, f64::INFINITY).to_bits());
            }
        }
    }
}
