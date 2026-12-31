//! Image quality and focus scores for normalized SDR samples.

use std::simd::Simd;
use std::simd::num::SimdFloat;

use blanket_core::buffers::reserved;
use blanket_core::parallel::{CHUNK_PIXELS, min_parallel_bytes, should_parallel, with_rayon_worker_limit};
use blanket_core::{Image, PixelMode};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use rayon::prelude::*;
use ssimulacra2::{ColorPrimaries, Rgb, TransferCharacteristic, compute_frame_ssimulacra2};

const WINDOW: usize = 11;
const C1: f64 = 0.01 * 0.01;
const C2: f64 = 0.03 * 0.03;
// Wang et al., "Multiscale structural similarity for image quality assessment".
const WEIGHTS: [f64; 5] = [0.0448, 0.2856, 0.3001, 0.2363, 0.1333];

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(image_metric, module)?)?;
    module.add_function(wrap_pyfunction!(image_error, module)?)?;
    module.add_function(wrap_pyfunction!(image_focus_measure, module)?)?;
    Ok(())
}

pub(super) fn validate_mode(image: &Image) -> PyResult<()> {
    if image.palette().is_some()
        || !matches!(
            image.pixel_mode(),
            PixelMode::L
                | PixelMode::La
                | PixelMode::Rgb
                | PixelMode::Rgba
                | PixelMode::F
                | PixelMode::RgbF
                | PixelMode::RgbaF
                | PixelMode::I16
                | PixelMode::I16L
                | PixelMode::I16B
                | PixelMode::I16N
        )
    {
        return Err(PyValueError::new_err("metrics require L, LA, RGB, RGBA, F, RGB;F, RGBA;F, or I;16 pixels; convert explicitly"));
    }
    Ok(())
}

// Keep the original division rounding for every byte value.
static NORMALIZED_BYTES: [f64; 256] = {
    let mut values = [0.0; 256];
    let mut i = 0;
    while i < values.len() {
        values[i] = i as f64 / 255.0;
        i += 1;
    }
    values
};

fn normalized<'a>(image: &Image, data: &'a [u8]) -> impl Iterator<Item = PyResult<[f64; 3]>> + use<'a> {
    let mode = image.pixel_mode();
    let sample_bytes = if mode.is_float() { 4 } else { usize::from(image.bit_depth().div_ceil(8)) };
    let channels = mode.channels();
    let colors = if channels < 3 { 1 } else { 3 };
    let maximum = if mode.is_float() { 1.0 } else { ((1_u32 << image.bit_depth()) - 1) as f64 };
    data.chunks_exact(channels * sample_bytes).map(move |pixel| {
        if sample_bytes == 1 {
            let value = |byte: u8| NORMALIZED_BYTES[usize::from(byte)];
            return Ok(match pixel {
                [r, g, b, ..] => [value(*r), value(*g), value(*b)],
                _ => [value(pixel[0]); 3],
            });
        }
        let mut rgb = [0.0; 3];
        for (c, value) in rgb.iter_mut().enumerate().take(colors) {
            let sample = &pixel[c * sample_bytes..(c + 1) * sample_bytes];
            *value = if mode.is_float() {
                f64::from(f32::from_le_bytes(sample.try_into().unwrap()))
            } else if mode.is_big_endian() {
                f64::from(u16::from_be_bytes(sample.try_into().unwrap())) / maximum
            } else {
                f64::from(u16::from_le_bytes(sample.try_into().unwrap())) / maximum
            };
            if !value.is_finite() || !(0.0..=1.0).contains(value) {
                return Err(PyValueError::new_err("metric color samples must be finite and in [0, 1] after depth normalization"));
            }
        }
        if colors == 1 {
            rgb = [rgb[0]; 3];
        }
        Ok(rgb)
    })
}

#[pyfunction]
fn image_error(py: Python<'_>, reference: &Image, distorted: &Image, algorithm: &str) -> PyResult<(f64, Option<Image>)> {
    py.detach(|| {
        validate_mode(reference)?;
        validate_mode(distorted)?;
        let (w, h) = reference.size();
        if reference.size() != distorted.size() || w == 0 || h == 0 {
            return Err(PyValueError::new_err("metric image dimensions must match and be nonempty"));
        }
        let a = reference.raw_data()?;
        let b = distorted.raw_data()?;
        if std::ptr::eq(reference, distorted) && reference.bit_depth() == 8 && matches!(algorithm, "mae" | "mse") {
            return Ok((0.0, None));
        }
        let errors = |start: usize| {
            let left = normalized(reference, &a[start * reference.raw_bytes_per_pixel()..]);
            let right = normalized(distorted, &b[start * distorted.raw_bytes_per_pixel()..]);
            left.zip(right).map(|(left, right)| {
                let (left, right) = (left?, right?);
                Ok::<[f64; 3], PyErr>(std::array::from_fn(|c| (left[c] - right[c]).abs()))
            })
        };
        let packed = reference.bit_depth() == 8 && distorted.bit_depth() == 8 && reference.pixel_mode() == distorted.pixel_mode();
        let sum = match algorithm {
            "mae" | "mse" if packed && matches!(reference.pixel_mode(), PixelMode::L | PixelMode::Rgb) => {
                let gray = reference.pixel_mode() == PixelMode::L;
                let absolute = algorithm == "mae";
                let mut sum = 0.0;
                for (&x, &y) in a.iter().zip(b) {
                    let diff = NORMALIZED_BYTES[usize::from(x)] - NORMALIZED_BYTES[usize::from(y)];
                    let term = if absolute { diff.abs() } else { diff * diff };
                    sum += term;
                    if gray {
                        // Preserve the three sequential RGB additions.
                        sum += term;
                        sum += term;
                    }
                }
                sum
            }
            "mae" => sum_errors(errors(0), |error| error)?,
            "mse" => sum_errors(errors(0), |error| error * error)?,
            "map" => {
                const CHUNK_BYTES: usize = CHUNK_PIXELS * 12;
                let mut map = blanket_core::buffers::buffer((w, h), 12)?;
                let write = |(i, chunk): (usize, &mut [u8])| {
                    if packed && matches!(reference.pixel_mode(), PixelMode::L | PixelMode::Rgb) {
                        let gray = reference.pixel_mode() == PixelMode::L;
                        let start = i * CHUNK_PIXELS * if gray { 1 } else { 3 };
                        let errors = a[start..].iter().zip(&b[start..]).map(|(&x, &y)| {
                            let diff = NORMALIZED_BYTES[usize::from(x)] - NORMALIZED_BYTES[usize::from(y)];
                            (diff.abs() as f32).to_le_bytes()
                        });
                        if gray {
                            for (pixel, error) in chunk.as_chunks_mut::<12>().0.iter_mut().zip(errors) {
                                pixel.copy_from_slice([error; 3].as_flattened());
                            }
                        } else {
                            for (dst, error) in chunk.as_chunks_mut::<4>().0.iter_mut().zip(errors) {
                                *dst = error;
                            }
                        }
                        return Ok(());
                    }
                    for (dst, pixel) in chunk.as_chunks_mut::<12>().0.iter_mut().zip(errors(i * CHUNK_PIXELS)) {
                        let bytes = pixel?.map(|error| (error as f32).to_le_bytes());
                        dst.copy_from_slice(bytes.as_flattened());
                    }
                    Ok::<_, PyErr>(())
                };
                if should_parallel(map.len(), CHUNK_BYTES, min_parallel_bytes()) {
                    map.par_chunks_mut(CHUNK_BYTES).enumerate().try_for_each(write)?;
                } else {
                    write((0, &mut map))?;
                }
                return Ok((0.0, Some(Image::from_color_float_bytes(w, h, PixelMode::RgbF, map)?)));
            }
            _ => return Err(PyValueError::new_err("unknown error metric")),
        };
        Ok((sum / (3.0 * f64::from(w) * f64::from(h)), None))
    })
}

fn sum_errors(errors: impl Iterator<Item = PyResult<[f64; 3]>>, term: impl Fn(f64) -> f64) -> PyResult<f64> {
    let mut sum = 0.0;
    for pixel in errors {
        for error in pixel? {
            sum += term(error);
        }
    }
    Ok(sum)
}

#[pyfunction]
fn image_focus_measure(py: Python<'_>, image: &Image) -> PyResult<f64> {
    py.detach(|| {
        validate_mode(image)?;
        let (width, height) = (image.width() as usize, image.height() as usize);
        if width < 3 || height < 3 {
            return Err(PyValueError::new_err("focus measure requires an image at least 3x3"));
        }
        laplacian_variance(image, width)
    })
}

fn laplacian_variance(image: &Image, width: usize) -> PyResult<f64> {
    let pixels = image.raw_data()?.chunks_exact(width * image.raw_bytes_per_pixel());
    let grayscale = image.pixel_mode().channels() < 3;
    let mut rows = [reserved(width)?, reserved(width)?, reserved(width)?];
    let mut count = 0_usize;
    let mut mean = 0.0;
    let mut squared_deviations = 0.0;
    for (y, source) in pixels.enumerate() {
        rows.rotate_left(1);
        let [above, row, below] = &mut rows;
        below.clear();
        for rgb in normalized(image, source) {
            let [r, g, b] = rgb?;
            below.push(if grayscale { r } else { 0.299 * r + 0.587 * g + 0.114 * b });
        }
        if y < 2 {
            continue;
        }
        for x in 1..width - 1 {
            let center = row[x];
            let value = (row[x - 1] - center) + (row[x + 1] - center) + (above[x] - center) + (below[x] - center);
            // Welford's update avoids cancellation for nearly constant responses.
            count += 1;
            let delta = value - mean;
            mean += delta / count as f64;
            squared_deviations += delta * (value - mean);
        }
    }
    Ok(squared_deviations / count as f64)
}

fn gaussian() -> [f64; WINDOW] {
    let mut weights = std::array::from_fn(|i| (-((i as f64 - 5.0).powi(2)) / (2.0 * 1.5_f64.powi(2))).exp());
    let sum: f64 = weights.iter().sum();
    for value in &mut weights {
        *value /= sum;
    }
    weights
}

const LANES: usize = 4;
type Vector = Simd<f64, LANES>;

fn normalized_planes(image: &Image, data: &[u8]) -> PyResult<[Vec<f64>; 3]> {
    let count = data.len() / image.raw_bytes_per_pixel();
    if image.pixel_mode().channels() < 3 {
        let mut gray = reserved(count)?;
        if image.bit_depth() == 8 {
            gray.extend(data.iter().step_by(image.raw_bytes_per_pixel()).map(|&v| NORMALIZED_BYTES[usize::from(v)]));
        } else {
            for pixel in normalized(image, data) {
                gray.push(pixel?[0]);
            }
        }
        return Ok([gray, Vec::new(), Vec::new()]);
    }
    let [mut red, mut green, mut blue] = [reserved(count)?, reserved(count)?, reserved(count)?];
    if image.bit_depth() == 8 {
        for pixel in data.chunks_exact(image.raw_bytes_per_pixel()) {
            red.push(NORMALIZED_BYTES[usize::from(pixel[0])]);
            green.push(NORMALIZED_BYTES[usize::from(pixel[1])]);
            blue.push(NORMALIZED_BYTES[usize::from(pixel[2])]);
        }
    } else {
        for pixel in normalized(image, data) {
            let [r, g, b] = pixel?;
            red.push(r);
            green.push(g);
            blue.push(b);
        }
    }
    Ok([red, green, blue])
}

fn statistics<const STRUCTURE: bool>(a: &[f64], b: &[f64], width: usize, weights: &[f64; WINDOW]) -> (f64, f64) {
    let height = a.len() / width;
    let output_width = width - WINDOW + 1;
    let output_height = height - WINDOW + 1;
    let mut rows: [Vec<f64>; 5] = std::array::from_fn(|_| vec![0.0; output_width * WINDOW]);
    let mut ssim = 0.0;
    let mut cs = 0.0;
    let (c1, c2) = (Vector::splat(C1), Vector::splat(C2));
    let (zero, two) = (Vector::splat(0.0), Vector::splat(2.0));
    for y in 0..height {
        let (a_row, b_row) = (&a[y * width..(y + 1) * width], &b[y * width..(y + 1) * width]);
        let base = (y % WINDOW) * output_width;
        let mut x = 0;
        while x + LANES <= output_width {
            let mut moments = [Vector::splat(0.0); 5];
            for (k, &weight) in weights.iter().enumerate() {
                let weight = Vector::splat(weight);
                let av = Vector::from_slice(&a_row[x + k..]);
                let bv = Vector::from_slice(&b_row[x + k..]);
                for (sum, value) in moments.iter_mut().zip([av, bv, av * av, bv * bv, av * bv]) {
                    *sum += weight * value;
                }
            }
            for (row, sum) in rows.iter_mut().zip(moments) {
                row[base + x..base + x + LANES].copy_from_slice(&sum.to_array());
            }
            x += LANES;
        }
        for x in x..output_width {
            let mut moments = [0.0; 5];
            for (k, &weight) in weights.iter().enumerate() {
                let (av, bv) = (a_row[x + k], b_row[x + k]);
                for (sum, value) in moments.iter_mut().zip([av, bv, av * av, bv * bv, av * bv]) {
                    *sum += weight * value;
                }
            }
            for (row, sum) in rows.iter_mut().zip(moments) {
                row[base + x] = sum;
            }
        }
        if y + 1 < WINDOW {
            continue;
        }
        let offsets: [usize; WINDOW] = std::array::from_fn(|k| ((y + 1 + k) % WINDOW) * output_width);
        let mut x = 0;
        while x + LANES <= output_width {
            let mut moments = [zero; 5];
            for (&offset, &weight) in offsets.iter().zip(weights) {
                let weight = Vector::splat(weight);
                for (sum, row) in moments.iter_mut().zip(&rows) {
                    *sum += weight * Vector::from_slice(&row[offset + x..]);
                }
            }
            let [ma, mb, aa, bb, ab] = moments;
            let va = (aa - ma * ma).simd_max(zero);
            let vb = (bb - mb * mb).simd_max(zero);
            let covariance = ab - ma * mb;
            let contrast = (two * covariance + c2) / (va + vb + c2);
            // Sum lanes in pixel order to match the scalar accumulation.
            for value in contrast.to_array() {
                cs += value;
            }
            if STRUCTURE {
                let structure = (two * ma * mb + c1) / (ma * ma + mb * mb + c1) * contrast;
                for value in structure.to_array() {
                    ssim += value;
                }
            }
            x += LANES;
        }
        for x in x..output_width {
            let mut moments = [0.0; 5];
            for (&offset, &weight) in offsets.iter().zip(weights) {
                for (sum, row) in moments.iter_mut().zip(&rows) {
                    *sum += weight * row[offset + x];
                }
            }
            let [ma, mb, aa, bb, ab] = moments;
            let va = (aa - ma * ma).max(0.0);
            let vb = (bb - mb * mb).max(0.0);
            let covariance = ab - ma * mb;
            let contrast = (2.0 * covariance + C2) / (va + vb + C2);
            cs += contrast;
            if STRUCTURE {
                ssim += (2.0 * ma * mb + C1) / (ma * ma + mb * mb + C1) * contrast;
            }
        }
    }
    let count = (output_width * output_height) as f64;
    ((ssim / count).clamp(-1.0, 1.0), (cs / count).clamp(-1.0, 1.0))
}

fn downsample(pixels: &mut Vec<f64>, width: usize) {
    let height = pixels.len() / width;
    let mut written = 0;
    let pairs = width / 2;
    for y in (0..height).step_by(2) {
        let upper = y * width;
        let lower = (y + 1).min(height - 1) * width;
        let mut x = 0;
        // Load both rows before overwriting the consumed prefix.
        while x + 16 <= 2 * pairs {
            let load = |i: usize| Simd::<f64, 8>::from_slice(&pixels[i..]).deinterleave(Simd::<f64, 8>::from_slice(&pixels[i + 8..]));
            let (top_even, top_odd) = load(upper + x);
            let (low_even, low_odd) = load(lower + x);
            let values = (((top_even + top_odd) + low_even) + low_odd) * Simd::splat(0.25);
            values.copy_to_slice(&mut pixels[written..written + 8]);
            written += 8;
            x += 16;
        }
        for x in (x..width).step_by(2) {
            let x1 = (x + 1).min(width - 1);
            pixels[written] = (pixels[upper + x] + pixels[upper + x1] + pixels[lower + x] + pixels[lower + x1]) * 0.25;
            written += 1;
        }
    }
    pixels.truncate(written);
}

fn structural(mut a: [Vec<f64>; 3], mut b: [Vec<f64>; 3], mut width: usize, algorithm: &str) -> f64 {
    let a_last = if a[1].is_empty() { 0 } else { 2 };
    let b_last = if b[1].is_empty() { 0 } else { 2 };
    let last_channel = a_last.max(b_last);
    let weights = gaussian();
    let mut scores = [1.0; 3];
    let levels = if algorithm == "ssim" { 1 } else { WEIGHTS.len() };
    for (level, &weight) in WEIGHTS.iter().enumerate().take(levels) {
        let update = |(channel, score): (usize, &mut f64)| {
            let (left, right) = (&a[channel.min(a_last)], &b[channel.min(b_last)]);
            let value = if level + 1 == levels {
                statistics::<true>(left, right, width, &weights).0
            } else {
                statistics::<false>(left, right, width, &weights).1
            };
            if levels == 1 {
                *score = value;
            } else {
                *score *= value.max(0.0).powf(weight);
            }
        };
        let bands = &mut scores[..=last_channel];
        if bands.len() > 1 && should_parallel(a[0].len(), CHUNK_PIXELS, min_parallel_bytes() / size_of::<f64>()) {
            bands.par_iter_mut().enumerate().for_each(update);
        } else {
            bands.iter_mut().enumerate().for_each(update);
        }
        if level + 1 < levels {
            let (left, right) = (&mut a[..=a_last], &mut b[..=b_last]);
            if should_parallel(left[0].len(), CHUNK_PIXELS, min_parallel_bytes() / size_of::<f64>()) {
                left.par_iter_mut().chain(right).for_each(|plane| downsample(plane, width));
            } else {
                for plane in left.iter_mut().chain(right) {
                    downsample(plane, width);
                }
            }
            width = width.div_ceil(2);
        }
    }
    if last_channel == 0 {
        scores = [scores[0]; 3];
    }
    scores.iter().sum::<f64>() / 3.0
}

#[pyfunction]
fn image_metric(py: Python<'_>, reference: &Image, distorted: &Image, algorithm: &str) -> PyResult<f64> {
    py.detach(|| score(reference, distorted, algorithm))
}

pub(super) fn validate_dimensions(image: &Image, algorithm: &str) -> PyResult<()> {
    let minimum = match algorithm {
        "ssim" => WINDOW,
        "ms_ssim" => (WINDOW - 1) * 16 + 1,
        "ssimulacra2" => 8,
        _ => return Err(PyValueError::new_err("unknown perceptual metric")),
    };
    if (image.width() as usize) < minimum || (image.height() as usize) < minimum {
        return Err(PyValueError::new_err(format!("{algorithm} requires images at least {minimum}x{minimum}")));
    }
    Ok(())
}

/// Score normalized SDR images using the same contract as ImageMetrics.
pub fn score(reference: &Image, distorted: &Image, algorithm: &str) -> PyResult<f64> {
    validate_mode(reference)?;
    validate_mode(distorted)?;
    let a = reference.raw_data()?;
    let b = distorted.raw_data()?;
    if reference.size() != distorted.size() {
        return Err(PyValueError::new_err("metric image dimensions must match"));
    }
    validate_dimensions(reference, algorithm)?;
    let width = reference.width() as usize;
    let height = reference.height() as usize;
    if algorithm != "ssimulacra2" {
        return Ok(structural(normalized_planes(reference, a)?, normalized_planes(distorted, b)?, width, algorithm));
    }
    let rgb = |image: &Image, data: &[u8]| {
        let pixels = normalized(image, data).map(|pixel| pixel.map(|v| v.map(|c| c as f32))).collect::<PyResult<Vec<_>>>()?;
        Rgb::new(pixels, width, height, TransferCharacteristic::SRGB, ColorPrimaries::BT709).map_err(|err| PyValueError::new_err(err.to_string()))
    };
    let (a, b) = (rgb(reference, a)?, rgb(distorted, b)?);
    with_rayon_worker_limit(|| compute_frame_ssimulacra2(a, b))
        .map_err(|err| PyRuntimeError::new_err(err.to_string()))?
        .map_err(|err| PyValueError::new_err(err.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scalar_statistics(a: &[[f64; 3]], b: &[[f64; 3]], width: usize, channel: usize, weights: &[f64; WINDOW]) -> (f64, f64) {
        let height = a.len() / width;
        let output_width = width - WINDOW + 1;
        let mut rows = vec![[0.0; 5]; output_width * height];
        for (y, row) in rows.chunks_exact_mut(output_width).enumerate() {
            for (x, moments) in row.iter_mut().enumerate() {
                for (k, &weight) in weights.iter().enumerate() {
                    let av = a[y * width + x + k][channel];
                    let bv = b[y * width + x + k][channel];
                    for (sum, value) in moments.iter_mut().zip([av, bv, av * av, bv * bv, av * bv]) {
                        *sum += weight * value;
                    }
                }
            }
        }
        let mut ssim = 0.0;
        let mut cs = 0.0;
        for y in 0..height - WINDOW + 1 {
            for x in 0..output_width {
                let mut moments = [0.0; 5];
                for (k, &weight) in weights.iter().enumerate() {
                    for (sum, value) in moments.iter_mut().zip(rows[(y + k) * output_width + x]) {
                        *sum += weight * value;
                    }
                }
                let [ma, mb, aa, bb, ab] = moments;
                let va = (aa - ma * ma).max(0.0);
                let vb = (bb - mb * mb).max(0.0);
                let covariance = ab - ma * mb;
                let contrast = (2.0 * covariance + C2) / (va + vb + C2);
                cs += contrast;
                ssim += (2.0 * ma * mb + C1) / (ma * ma + mb * mb + C1) * contrast;
            }
        }
        let count = (output_width * (height - WINDOW + 1)) as f64;
        ((ssim / count).clamp(-1.0, 1.0), (cs / count).clamp(-1.0, 1.0))
    }

    #[test]
    fn vector_statistics_match_scalar() {
        let weights = gaussian();
        let plane = |pixels: &[[f64; 3]], channel| pixels.iter().map(|pixel| pixel[channel]).collect::<Vec<_>>();
        for (width, height) in [(11, 11), (12, 13), (15, 11), (20, 17), (31, 39)] {
            let make = |seed: u64| -> Vec<[f64; 3]> {
                (0..width * height).map(|i| std::array::from_fn(|c| ((i as u64 * 2654435761 + c as u64 * 97 + seed) % 1000) as f64 / 999.0)).collect()
            };
            let (a, b) = (make(1), make(5));
            for channel in 0..3 {
                assert_eq!(
                    statistics::<true>(&plane(&a, channel), &plane(&b, channel), width, &weights),
                    scalar_statistics(&a, &b, width, channel, &weights)
                );
            }
        }
    }

    #[test]
    fn vector_downsample_matches_scalar() {
        for (width, height) in [(1, 1), (2, 2), (7, 5), (8, 4), (16, 3), (17, 6), (40, 9)] {
            let pixels: Vec<f64> = (0..width * height).map(|i| ((i * 7919) % 1000) as f64 / 999.0).collect();
            let mut expected = Vec::new();
            for y in (0..height).step_by(2) {
                for x in (0..width).step_by(2) {
                    let (x1, y1) = ((x + 1).min(width - 1), (y + 1).min(height - 1));
                    expected.push((pixels[y * width + x] + pixels[y * width + x1] + pixels[y1 * width + x] + pixels[y1 * width + x1]) * 0.25);
                }
            }
            let mut actual = pixels;
            downsample(&mut actual, width);
            assert_eq!(actual, expected, "{width}x{height}");
        }
    }
}
