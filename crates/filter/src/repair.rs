//! Patch-based hole filling and iterative float deconvolution.

use std::collections::BTreeMap;

use blanket_core::buffers::{copy, output, reserved};
use blanket_core::parallel::chunks_mut_above;
use blanket_core::samples::SampleReader;
use blanket_core::{Image, PixelMode};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

const MAX_WORK: usize = 500_000_000;
const MAX_HOLES: usize = 4096;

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
        const CHUNK: usize = 4096;
        chunks_mut_above(target, CHUNK, 64 * 1024, |chunk, values| {
            for (local, value) in values.iter_mut().enumerate() {
                let i = chunk * CHUNK + local;
                *value = taps.iter().filter_map(|tap| self.offset(i, tap.dx * direction, tap.dy * direction).map(|j| source[j] * tap.weight)).sum();
            }
        });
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
        let mut result = copy(data)?;
        let mut observed = zeros(pixels)?;
        let mut estimate = zeros(pixels)?;
        let mut ratio = zeros(pixels)?;
        let mut back = zeros(pixels)?;
        let mut sensitivity = zeros(pixels)?;
        let stride = image.raw_bytes_per_pixel();
        for channel in 0..channels {
            for (pixel, value) in data.chunks_exact(stride).zip(&mut observed) {
                let start = channel * 4;
                *value = f64::from(f32::from_le_bytes(pixel[start..start + 4].try_into().unwrap()));
            }
            if observed.iter().any(|value| value.is_finite() && *value < 0.0) {
                return Err(invalid("Richardson-Lucy requires nonnegative finite observations"));
            }
            let scale = observed.iter().copied().filter(|v| v.is_finite()).fold(0.0, f64::max);
            if scale == 0.0 {
                continue;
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
            grid.convolve(&ratio, &mut sensitivity, &taps, 1);
            for _ in 0..iterations {
                grid.convolve(&estimate, &mut ratio, &taps, -1);
                for (prediction, &measurement) in ratio.iter_mut().zip(&observed) {
                    *prediction = if measurement.is_finite() && *prediction > 0.0 { measurement / prediction.max(1e-200) } else { 0.0 };
                }
                grid.convolve(&ratio, &mut back, &taps, 1);
                for ((value, &update), &normalizer) in estimate.iter_mut().zip(&back).zip(&sensitivity) {
                    if normalizer > 0.0 {
                        *value = (*value * (update / normalizer)).min(f64::from(f32::MAX) / scale);
                    }
                }
            }
            for (((pixel, &value), measurement), &support) in result.chunks_exact_mut(stride).zip(&estimate).zip(&observed).zip(&sensitivity) {
                if measurement.is_finite() && support > 0.0 {
                    let start = channel * 4;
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
        let mut pixels = copy(source)?;
        let mut holes = Vec::new();
        for (i, &value) in mask.iter().enumerate() {
            if value != 0 {
                if holes.len() == MAX_HOLES {
                    return Err(invalid("inpaint is limited to masks with at most 4096 missing pixels"));
                }
                holes.push(i);
            }
        }
        let grid = Grid { width: image.width() as usize, height: image.height() as usize };
        let offsets: Vec<_> = (-patch_radius..=patch_radius).flat_map(|dy| (-patch_radius..=patch_radius).map(move |dx| (dx, dy))).collect();
        let channels = image.pixel_mode().channels();
        let stride = image.raw_bytes_per_pixel();
        let mut donors = BTreeMap::new();
        let mut work = 0usize;
        while !holes.is_empty() {
            work += holes.len() * offsets.len();
            if work > MAX_WORK {
                return Err(invalid("inpaint exceeds the patch comparison work limit"));
            }
            let known = |i| mask[i] == 0 || donors.contains_key(&i);
            let &target =
                holes.iter().rev().max_by_key(|&&i| offsets.iter().filter(|&&(dx, dy)| grid.offset(i, dx, dy).is_some_and(known)).count()).unwrap();
            let mut context = Vec::with_capacity(offsets.len());
            let mut missing = Vec::new();
            for &(dx, dy) in &offsets {
                if let Some(i) = grid.offset(target, dx, dy) {
                    if known(i) {
                        context.push((dx, dy, donors.get(&i).copied().unwrap_or(i)));
                    } else {
                        missing.push((dx, dy, i));
                    }
                }
            }
            if context.is_empty() {
                return Err(invalid("inpaint requires known pixels next to the hole"));
            }
            let (x, y) = (target % grid.width, target / grid.width);
            let mut best = None;
            for ny in y.saturating_sub(search_radius)..=(y + search_radius).min(grid.height - 1) {
                for nx in x.saturating_sub(search_radius)..=(x + search_radius).min(grid.width - 1) {
                    work += offsets.len() * channels;
                    if work > MAX_WORK {
                        return Err(invalid("inpaint exceeds the patch comparison work limit"));
                    }
                    let center = ny * grid.width + nx;
                    let donor = |dx, dy| grid.offset(center, dx, dy).filter(|&i| mask[i] == 0);
                    if missing.iter().any(|&(dx, dy, _)| donor(dx, dy).is_none()) {
                        continue;
                    }
                    let mut error = 0.0;
                    for &(dx, dy, i) in &context {
                        let Some(j) = donor(dx, dy) else {
                            error = f64::INFINITY;
                            break;
                        };
                        for c in 0..channels {
                            let a = samples.get_f64(i * channels + c);
                            let b = samples.get_f64(j * channels + c);
                            if a.is_finite() && b.is_finite() {
                                error += (a - b).powi(2);
                            } else if a != b && !(a.is_nan() && b.is_nan()) {
                                error = f64::INFINITY;
                            }
                        }
                    }
                    let distance = x.abs_diff(nx).pow(2) + y.abs_diff(ny).pow(2);
                    if error.is_finite() && best.is_none_or(|(score, near, _)| (error, distance) < (score, near)) {
                        best = Some((error, distance, center));
                    }
                }
            }
            let Some((_, _, center)) = best else {
                return Err(invalid("no matching unmasked exemplar patch in the search window"));
            };
            for (dx, dy, i) in missing {
                let donor = grid.offset(center, dx, dy).unwrap();
                pixels[i * stride..][..stride].copy_from_slice(&source[donor * stride..][..stride]);
                donors.insert(i, donor);
            }
            holes.retain(|i| !donors.contains_key(i));
        }
        output(image, image.size(), pixels)
    })
}
