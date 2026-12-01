//! Save-time size reduction with a decoded-sample error bound.

use blanket_codecs::codecs::{self, ImageFormat, SaveOptions};
use blanket_core::progress::Progress;
use blanket_core::raster::{Image, PixelMode};
use blanket_kernels::ops as ops_simd;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

use crate::compressor::LosslessImageCompressor;
use crate::report::{CompressionCandidate, Measurement, Search};

#[pyclass(name = "_LossyImageCompressor", module = "blanket._blanket", frozen, from_py_object)]
#[derive(Clone, Debug)]
pub struct LossyImageCompressor {
    #[pyo3(get)]
    max_rmse: f64,
    #[pyo3(get)]
    effort: u8,
    #[pyo3(get)]
    pub(crate) metric: Option<String>,
    #[pyo3(get)]
    min_score: Option<f64>,
}

#[pymethods]
impl LossyImageCompressor {
    #[new]
    #[pyo3(signature = (*, max_rmse=2.0, effort=7, metric=None, min_score=None))]
    fn new(max_rmse: f64, effort: u8, metric: Option<String>, min_score: Option<f64>) -> PyResult<Self> {
        if !max_rmse.is_finite() || !(0.0..=255.0).contains(&max_rmse) {
            return Err(PyValueError::new_err("max_rmse must be finite and between 0 and 255"));
        }
        if !(1..=10).contains(&effort) {
            return Err(PyValueError::new_err("effort must be between 1 and 10"));
        }
        match (metric.as_deref(), min_score) {
            (None, None) => {}
            (Some(algorithm), Some(score)) => {
                let valid = match algorithm {
                    "ssim" => score.is_finite() && (-1.0..=1.0).contains(&score),
                    "ms_ssim" => score.is_finite() && (0.0..=1.0).contains(&score),
                    "ssimulacra2" => score.is_finite() && score <= 100.0,
                    _ => return Err(PyValueError::new_err("metric must be ssim, ms_ssim, or ssimulacra2")),
                };
                if !valid {
                    return Err(PyValueError::new_err("min_score must be finite and within the metric's score range"));
                }
            }
            _ => return Err(PyValueError::new_err("metric and min_score must be specified together")),
        }
        Ok(Self { max_rmse, effort, metric, min_score })
    }
}

impl LossyImageCompressor {
    pub fn encode(&self, image: &Image, format: ImageFormat, options: SaveOptions) -> PyResult<Vec<u8>> {
        self.encode_with_search(image, format, options, &mut Search::new(&Progress::default(), None))
    }

    pub(crate) fn encode_with_search(&self, image: &Image, format: ImageFormat, options: SaveOptions, search: &mut Search<'_>) -> PyResult<Vec<u8>> {
        let lossless = LosslessImageCompressor { effort: self.effort };
        let mut output = if format == ImageFormat::Jpeg && self.max_rmse > 0.0 && !options.lossless {
            let baseline = codecs::encode(image, format, options)?;
            search.baseline(format, options, baseline.len());
            search.progress.checkpoint()?;
            baseline
        } else {
            lossless.encode_with_search(image, format, options, search)?
        };
        if self.max_rmse == 0.0 || options.lossless {
            return Ok(output);
        }
        let png = format == ImageFormat::Png && image.bit_depth() == 8;
        if !png && !matches!(format, ImageFormat::Jpeg | ImageFormat::Jxl | ImageFormat::Webp | ImageFormat::Avif | ImageFormat::Heif) {
            return Ok(output);
        }
        if png {
            return self.optimize_png(image, options, output, search);
        }
        let reference = codecs::decode(&output, format).map_err(|error| error.into_pyerr(Some(format.as_str())))?;
        let (_, reference_score) = self.perceptual_error(&reference, &reference)?;
        let reference_measurement = Measurement { rmse: Some(0.0), score: reference_score };
        search.set_measurement(search.selected, reference_measurement);
        let mut lower = 1;
        let mut upper = options.quality.saturating_sub(1);
        let mut winner = (options.quality, reference_measurement);
        let mut smallest = usize::MAX;
        let mut drop = 1_u8;
        let mut bracketed = false;
        for _ in 0..self.effort {
            if lower > upper {
                break;
            }
            let quality = if bracketed { lower + (upper - lower) / 2 } else { options.quality.saturating_sub(drop).max(1) };
            let trial = SaveOptions { quality, ..options };
            let candidate = codecs::encode(image, format, trial)?;
            let decoded = codecs::decode(&candidate, format).map_err(|error| error.into_pyerr(Some(format.as_str())))?;
            let (within_rmse, rmse) = compare_error(&decoded, &reference, self.max_rmse, search.enabled())?;
            let (eligible, score) = if within_rmse { self.perceptual_error(&decoded, &reference)? } else { (false, None) };
            let measurement = Measurement { rmse, score };
            let index = search.trial(|| CompressionCandidate::new("quality", format, trial), candidate.len(), Some(eligible), Some(measurement));
            if eligible {
                upper = quality - 1;
                drop = drop.saturating_mul(2);
                if candidate.len() < smallest {
                    smallest = candidate.len();
                    winner = (quality, measurement);
                }
                if candidate.len() < output.len() {
                    output = candidate;
                    search.selected = index;
                }
            } else {
                lower = quality + 1;
                bracketed = true;
            }
            search.progress.checkpoint()?;
        }
        if matches!(format, ImageFormat::Jpeg | ImageFormat::Webp) {
            let (quality, measurement) = winner;
            let mut child = search.child(measurement, None);
            let optimized = lossless.encode_with_search(image, format, SaveOptions { quality, ..options }, &mut child)?;
            if optimized.len() < output.len() {
                output = optimized;
                search.selected = child.selected;
            }
        }
        Ok(output)
    }

    fn optimize_png(&self, image: &Image, options: SaveOptions, mut output: Vec<u8>, search: &mut Search<'_>) -> PyResult<Vec<u8>> {
        let (_, score) = self.perceptual_error(image, image)?;
        search.set_measurement(search.selected, Measurement { rmse: Some(0.0), score });
        let channels = image.pixel_mode().channels();
        let pixels = image.raw_data()?;
        let histogram = png_rounding_histogram(pixels, channels);
        let limit = self.max_rmse * self.max_rmse * f64::from(image.width()) * f64::from(image.height()) * 3.0;
        let mut tried = vec![std::array::from_fn(|sample| sample as u8)];
        let mut rounded = None;
        let mut winner = None;
        let mut smallest = usize::MAX;
        let mut trials = 0;
        'steps: for step in (2..=256).rev() {
            let uniform =
                std::array::from_fn(|sample| if histogram[sample] == 0 { sample as u8 } else { ((sample + step / 2) / step * step).min(255) as u8 });
            for (method, color_table) in [("uniform", uniform), ("centroid", png_centroid_table(&histogram, step))] {
                if tried.contains(&color_table) {
                    continue;
                }
                let error = png_rounding_error(&histogram, &color_table, channels);
                if error > limit {
                    continue;
                }
                if trials == self.effort {
                    break 'steps;
                }
                trials += 1;
                tried.push(color_table);
                if rounded.is_none() {
                    let mut scratch = Image::from_pixels(
                        image.width(),
                        image.height(),
                        image.pixel_mode(),
                        blanket_core::raster::alloc_pixels(pixels.len())?,
                        image.format.clone(),
                    )?;
                    scratch.copy_palette_from(image);
                    rounded = Some(scratch);
                }
                let rounded = rounded.as_mut().expect("initialized PNG rounding scratch");
                let destination = rounded.pixels_mut()?;
                round_png_pixels(pixels, destination, channels, &color_table);
                let (eligible, score) = self.perceptual_error(rounded, image)?;
                let samples = f64::from(image.width()) * f64::from(image.height()) * 3.0;
                let measurement = Measurement { rmse: search.enabled().then(|| (error / samples.max(1.0)).sqrt()), score };
                let index = search.record(|| CompressionCandidate {
                    png_quantization: Some(method),
                    png_bin_width: Some(step),
                    ..CompressionCandidate::new("png_quantization", ImageFormat::Png, options)
                });
                search.progress.checkpoint()?;
                if !eligible {
                    search.complete(index, None, Some(false), Some(measurement));
                    continue;
                }
                let candidate = codecs::encode(rounded, ImageFormat::Png, options)?;
                search.complete(index, Some(candidate.len()), Some(true), Some(measurement));
                if candidate.len() < smallest {
                    smallest = candidate.len();
                    winner = Some((color_table, measurement, (method, step)));
                    if candidate.len() < output.len() {
                        output = candidate;
                        search.selected = index;
                    }
                }
            }
        }
        if let (Some((color_table, measurement, quantization)), Some(mut winner)) = (winner, rounded) {
            round_png_pixels(pixels, winner.pixels_mut()?, channels, &color_table);
            let mut child = search.child(measurement, Some(quantization));
            let optimized = LosslessImageCompressor { effort: self.effort }.encode_with_search(&winner, ImageFormat::Png, options, &mut child)?;
            if optimized.len() < output.len() {
                output = optimized;
                search.selected = child.selected;
            }
        }
        Ok(output)
    }

    fn perceptual_error(&self, candidate: &Image, reference: &Image) -> PyResult<(bool, Option<f64>)> {
        match (&self.metric, self.min_score) {
            (Some(metric), Some(minimum)) => {
                let score = blanket_ops::metrics::score(reference, candidate, metric)?;
                Ok((score >= minimum, Some(score)))
            }
            _ => Ok((true, None)),
        }
    }
}

fn round_png_pixels(pixels: &[u8], destination: &mut [u8], channels: usize, color_table: &[u8; 256]) {
    match channels {
        1 => ops_simd::lut::<1>(pixels, destination, color_table),
        3 => ops_simd::lut::<3>(pixels, destination, color_table),
        4 => {
            let table: [_; 4 * 256] = std::array::from_fn(|i| if i < 3 * 256 { color_table[i % 256] } else { (i % 256) as u8 });
            ops_simd::lut::<4>(pixels, destination, &table);
        }
        _ => unreachable!("validated mode"),
    }
}

fn png_centroid_table(histogram: &[u64; 256], step: usize) -> [u8; 256] {
    let mut table = std::array::from_fn(|sample| sample as u8);
    for start in (0..256).step_by(step) {
        let end = (start + step).min(256);
        let count: u64 = histogram[start..end].iter().sum();
        if count == 0 {
            continue;
        }
        let total: u64 = (start..end).map(|sample| sample as u64 * histogram[sample]).sum();
        let centroid = ((total + count / 2) / count) as u8;
        for sample in start..end {
            if histogram[sample] != 0 {
                table[sample] = centroid;
            }
        }
    }
    table
}

#[cfg(test)]
fn within_error(candidate: &Image, reference: &Image, max_rmse: f64) -> PyResult<bool> {
    Ok(compare_error(candidate, reference, max_rmse, false)?.0)
}

fn compare_error(candidate: &Image, reference: &Image, max_rmse: f64, measure: bool) -> PyResult<(bool, Option<f64>)> {
    if (candidate.width(), candidate.height()) != (reference.width(), reference.height()) {
        return Ok((false, None));
    }
    let candidate_data = candidate.raw_data()?;
    let reference_data = reference.raw_data()?;
    let count = candidate.width() as usize * candidate.height() as usize;
    let limit = max_rmse * max_rmse * count as f64 * 3.0;
    let cutoff = if measure { f64::INFINITY } else { limit };
    let error = if candidate.bit_depth() == 8 && reference.bit_depth() == 8 && candidate.pixel_mode() == reference.pixel_mode() {
        squared_error_8bit(candidate_data, reference_data, candidate.pixel_mode().channels(), cutoff)
    } else {
        let mut error = 0.0;
        for index in 0..count {
            let actual = rgba_sample(candidate, candidate_data, index);
            let expected = rgba_sample(reference, reference_data, index);
            if actual[3] != expected[3] {
                return Ok((false, None));
            }
            for channel in 0..3 {
                error += (actual[channel] - expected[channel]).powi(2);
            }
            if error > cutoff {
                return Ok((false, None));
            }
        }
        Some(error)
    };
    let rmse = error.filter(|_| measure).map(|error| (error / (count as f64 * 3.0).max(1.0)).sqrt());
    Ok((error.is_some_and(|error| error <= limit), rmse))
}

fn png_rounding_histogram(pixels: &[u8], channels: usize) -> [u64; 256] {
    let chunk = 64 * 1024 * channels;
    if blanket_core::parallel::should_parallel(pixels.len(), chunk, 4 * 1024 * 1024) {
        return pixels.par_chunks(chunk).map(|pixels| png_rounding_histogram_chunk(pixels, channels)).reduce(
            || [0; 256],
            |mut a, b| {
                for (a, b) in a.iter_mut().zip(b) {
                    *a += b;
                }
                a
            },
        );
    }
    png_rounding_histogram_chunk(pixels, channels)
}

fn png_rounding_histogram_chunk(pixels: &[u8], channels: usize) -> [u64; 256] {
    let mut histogram = [0_u64; 256];
    if channels == 4 {
        for pixel in pixels.as_chunks::<4>().0 {
            for &sample in &pixel[..3] {
                histogram[usize::from(sample)] += 1;
            }
        }
    } else {
        for &sample in pixels {
            histogram[usize::from(sample)] += 1;
        }
    }
    histogram
}

fn png_rounding_error(histogram: &[u64; 256], table: &[u8; 256], channels: usize) -> f64 {
    let error: u64 = histogram
        .iter()
        .enumerate()
        .map(|(sample, &count)| {
            let difference = sample.abs_diff(usize::from(table[sample])) as u64;
            count * difference * difference
        })
        .sum();
    (error * if channels == 1 { 3 } else { 1 }) as f64
}

fn squared_error_8bit(actual: &[u8], expected: &[u8], channels: usize, limit: f64) -> Option<f64> {
    let mut error = 0_u64;
    let mut offset = 0;
    use std::simd::cmp::SimdPartialEq;
    use std::simd::num::{SimdInt, SimdUint};
    use std::simd::{Select, Simd};
    let alpha = Simd::<u8, 16>::from_array(std::array::from_fn(|i| u8::from(channels == 4 && i % 4 == 3))).simd_ne(Simd::splat(0));
    while offset + 16 <= actual.len() {
        let a = Simd::<u8, 16>::from_slice(&actual[offset..offset + 16]);
        let b = Simd::<u8, 16>::from_slice(&expected[offset..offset + 16]);
        if (alpha & a.simd_ne(b)).any() {
            return None;
        }
        let a = alpha.select(Simd::splat(0), a).cast::<i32>();
        let b = alpha.select(Simd::splat(0), b).cast::<i32>();
        let diff = a - b;
        error += (diff * diff).reduce_sum() as u64;
        if (error * if channels == 1 { 3 } else { 1 }) as f64 > limit {
            return None;
        }
        offset += 16;
    }
    for (&a, &b) in actual[offset..].iter().zip(&expected[offset..]) {
        if channels == 4 && offset % 4 == 3 {
            if a != b {
                return None;
            }
        } else {
            let diff = i32::from(a) - i32::from(b);
            error += (diff * diff) as u64;
        }
        offset += 1;
    }
    Some((error * if channels == 1 { 3 } else { 1 }) as f64)
}

fn rgba_sample(image: &Image, data: &[u8], index: usize) -> [f64; 4] {
    let channels = image.pixel_mode().channels();
    let sample = |channel| {
        let offset = index * channels + channel;
        if image.bit_depth() == 8 {
            f64::from(data[offset])
        } else {
            let offset = offset * 2;
            f64::from(u16::from_le_bytes([data[offset], data[offset + 1]])) * 255.0 / f64::from((1_u32 << image.bit_depth()) - 1)
        }
    };
    match image.pixel_mode() {
        PixelMode::One | PixelMode::L => [sample(0), sample(0), sample(0), 255.0],
        PixelMode::La | PixelMode::Pa => [sample(0), sample(0), sample(0), sample(1)],
        PixelMode::Rgb => [sample(0), sample(1), sample(2), 255.0],
        PixelMode::Rgba => [sample(0), sample(1), sample(2), sample(3)],
        _ => unreachable!("integer modes must be converted before compression"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parallel_png_histograms_preserve_alpha_exclusion_and_partition_tails() {
        for channels in [1, 3, 4] {
            for count in [0, 1, 17, 65537, 1048593, 4194307] {
                let storage: Vec<u8> = (0..count * channels + 1).map(|i| (i * 71 + i / 17) as u8).collect();
                let source = &storage[1..];
                let mut expected = [0; 256];
                for (i, &sample) in source.iter().enumerate() {
                    if channels != 4 || i % 4 != 3 {
                        expected[usize::from(sample)] += 1;
                    }
                }
                assert_eq!(png_rounding_histogram(source, channels), expected);
            }
        }
    }

    #[test]
    fn png_rounding_replaces_trials_and_restores_color_without_changing_alpha() {
        let first = std::array::from_fn(|i| (i / 16 * 16) as u8);
        let second = std::array::from_fn(|i| 255 - i as u8);
        for channels in [1, 3, 4] {
            for count in [0, 1, 15, 16, 17, 65] {
                let source: Vec<u8> = (0..count * channels).map(|i| (i * 53 % 256) as u8).collect();
                let mut destination = vec![19; source.len() + 2];
                for table in [&first, &second, &first] {
                    round_png_pixels(&source, &mut destination[1..source.len() + 1], channels, table);
                    for (i, (&actual, &sample)) in destination[1..source.len() + 1].iter().zip(&source).enumerate() {
                        assert_eq!(actual, if channels == 4 && i % 4 == 3 { sample } else { table[usize::from(sample)] });
                    }
                    assert_eq!(destination[0], 19);
                    assert_eq!(*destination.last().unwrap(), 19);
                }
            }
        }
    }

    #[test]
    fn error_bound_includes_hidden_color_but_excludes_alpha() {
        let reference = Image::from_pixels(1, 1, PixelMode::Rgba, vec![0, 0, 0, 0], None).unwrap();
        let changed = Image::from_pixels(1, 1, PixelMode::Rgba, vec![3, 3, 3, 0], None).unwrap();
        assert!(within_error(&changed, &reference, 3.0).unwrap());
        assert!(!within_error(&changed, &reference, 2.99).unwrap());
        let alpha = Image::from_pixels(1, 1, PixelMode::Rgba, vec![0, 0, 0, 1], None).unwrap();
        assert!(!within_error(&alpha, &reference, 255.0).unwrap());
    }

    #[test]
    fn compares_modes_and_normalizes_high_depth_samples() {
        let gray = Image::from_pixels(1, 1, PixelMode::L, vec![255], None).unwrap();
        let rgba = Image::from_samples(1, 1, PixelMode::Rgba, vec![1023; 4], 10, None).unwrap();
        assert!(within_error(&rgba, &gray, 0.0).unwrap());
        let dark = Image::from_samples(1, 1, PixelMode::L, vec![1019], 10, None).unwrap();
        assert!(within_error(&dark, &gray, 1.0).unwrap());
        assert!(!within_error(&dark, &gray, 0.99).unwrap());
    }

    #[test]
    fn eight_bit_error_matches_scalar_at_vector_boundaries() {
        for mode in [PixelMode::L, PixelMode::Rgb, PixelMode::Rgba] {
            let channels = mode.channels();
            for count in [1, 5, 6, 15, 16, 17, 31, 32, 33, 65] {
                let reference = (0..count * channels).map(|i| (i * 47 % 256) as u8).collect::<Vec<_>>();
                let mut candidate = reference.clone();
                for (i, value) in candidate.iter_mut().enumerate() {
                    if channels != 4 || i % 4 != 3 {
                        *value = value.wrapping_add((i % 7) as u8);
                    }
                }
                let expected_error: f64 = candidate
                    .chunks_exact(channels)
                    .zip(reference.chunks_exact(channels))
                    .map(|(actual, expected)| {
                        (0..if channels == 1 { 1 } else { 3 })
                            .map(|channel| (f64::from(actual[channel]) - f64::from(expected[channel])).powi(2))
                            .sum::<f64>()
                            * if channels == 1 { 3.0 } else { 1.0 }
                    })
                    .sum();
                let actual = Image::from_pixels(count as u32, 1, mode, candidate.clone(), None).unwrap();
                let expected = Image::from_pixels(count as u32, 1, mode, reference, None).unwrap();
                let boundary = (expected_error / (count * 3) as f64).sqrt();
                assert!(within_error(&actual, &expected, boundary + 1e-9).unwrap());
                if boundary > 0.0 {
                    assert!(!within_error(&actual, &expected, boundary * 0.99).unwrap());
                }
                if channels == 4 {
                    let alpha_index = 15.min(candidate.len() - 1) / 4 * 4 + 3;
                    candidate[alpha_index] ^= 1;
                    let changed = Image::from_pixels(count as u32, 1, mode, candidate, None).unwrap();
                    assert!(!within_error(&changed, &expected, 255.0).unwrap());
                }
            }
        }
    }

    #[test]
    fn png_centroids_minimize_bin_error() {
        let mut histogram = [0; 256];
        histogram[120] = 3;
        histogram[127] = 1;
        let table = png_centroid_table(&histogram, 256);
        assert_eq!(table[120], 122);
        assert_eq!(table[127], 122);
        assert_eq!(table[0], 0);
        assert_eq!(png_rounding_error(&histogram, &table, 3), 37.0);
        for step in 2..=256 {
            let table = png_centroid_table(&histogram, step);
            assert!(png_rounding_error(&histogram, &table, 3) <= 37.0);
        }
    }

    #[test]
    fn png_histogram_matches_rounded_pixel_error() {
        for channels in [1, 3, 4] {
            for count in [1, 15, 16, 17, 65] {
                let pixels = (0..count * channels).map(|i| (i * 53 % 256) as u8).collect::<Vec<_>>();
                let histogram = png_rounding_histogram(&pixels, channels);
                for step in [2_u16, 3, 6, 12, 64] {
                    let table = std::array::from_fn(|sample| ((sample as u16 + step / 2) / step * step).min(255) as u8);
                    let mut error = 0_u64;
                    for (index, &sample) in pixels.iter().enumerate() {
                        if channels != 4 || index % 4 != 3 {
                            let difference = i32::from(sample) - i32::from(table[usize::from(sample)]);
                            error += (difference * difference) as u64;
                        }
                    }
                    let error = error * if channels == 1 { 3 } else { 1 };
                    assert_eq!(png_rounding_error(&histogram, &table, channels), error as f64);
                }
            }
        }
    }
}
