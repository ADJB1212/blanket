//! Normalized luminance gradients and Canny edge masks.

use std::simd::cmp::SimdPartialOrd;
use std::simd::num::{SimdFloat, SimdUint};
use std::simd::{Select, Simd};

use blanket_core::buffers::reserved;
use blanket_core::parallel::{CHUNK_PIXELS, chunks_mut_above, min_parallel_bytes, should_parallel};
use blanket_core::pixels::load;
use blanket_core::samples::SampleReader;
use blanket_core::{Image, PixelMode};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(filter_gradients, module)?)?;
    module.add_function(wrap_pyfunction!(filter_canny, module)?)?;
    Ok(())
}

fn zeros<T: Default + Clone>(len: usize) -> PyResult<Vec<T>> {
    let mut values = reserved(len)?;
    values.resize(len, T::default());
    Ok(values)
}

/// Converts whole 16-pixel blocks of 8-bit samples; returns the pixel count processed.
fn luminance_u8<const C: usize>(source: &[u8], output: &mut Vec<f32>) -> usize {
    let scale = Simd::<f32, 16>::splat(255.0);
    let mut blocks = 0;
    for block in source.chunks_exact(16 * C) {
        blocks += 1;
        let samples = load::<C>(block).map(|channel| channel.cast::<f32>() / scale);
        let values =
            if C < 3 { samples[0] } else { samples[0] * Simd::splat(0.299) + samples[1] * Simd::splat(0.587) + samples[2] * Simd::splat(0.114) };
        output.extend_from_slice(&values.to_array());
    }
    blocks * 16
}

pub(super) fn luminance(image: &Image) -> PyResult<Vec<f32>> {
    let mode = image.pixel_mode();
    if image.width() == 0 || image.height() == 0 {
        return Err(PyValueError::new_err("edge detection requires a nonempty image"));
    }
    if image.palette().is_some()
        || !matches!(
            mode,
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
        return Err(PyValueError::new_err("edge detection requires L, LA, RGB, RGBA, F, RGB;F, RGBA;F, or I;16 pixels; convert explicitly"));
    }
    let bytes = if mode.is_float() { 4 } else { usize::from(image.bit_depth().div_ceil(8)) };
    let channels = mode.channels();
    let colors = if channels < 3 { 1 } else { 3 };
    let maximum = if mode.is_float() { 1.0 } else { ((1_u32 << image.bit_depth()) - 1) as f32 };
    let source = image.raw_data()?;
    let mut output = reserved(source.len() / (bytes * channels))?;
    let done = if bytes != 1 {
        let samples = SampleReader::new(image)?;
        let end = samples.sample_count() / channels / 16 * 16;
        let scale = Simd::splat(maximum);
        for i in (0..end).step_by(16) {
            let mut rgb = [Simd::splat(0.0); 3];
            for (c, value) in rgb[..colors].iter_mut().enumerate() {
                *value = samples.band(i, c) / scale;
                if !(value.simd_ge(Simd::splat(0.0)) & value.simd_le(Simd::splat(1.0))).all() {
                    return Err(PyValueError::new_err("edge color samples must be finite and in [0, 1] after depth normalization"));
                }
            }
            let values = if colors == 1 { rgb[0] } else { rgb[0] * Simd::splat(0.299) + rgb[1] * Simd::splat(0.587) + rgb[2] * Simd::splat(0.114) };
            output.extend_from_slice(&values.to_array());
        }
        end
    } else {
        match channels {
            1 => luminance_u8::<1>(source, &mut output),
            2 => luminance_u8::<2>(source, &mut output),
            3 => luminance_u8::<3>(source, &mut output),
            _ => luminance_u8::<4>(source, &mut output),
        }
    };
    for pixel in source[done * channels * bytes..].chunks_exact(bytes * channels) {
        let mut rgb = [0.0; 3];
        for (c, value) in rgb.iter_mut().enumerate().take(colors) {
            let sample = &pixel[c * bytes..][..bytes];
            *value = if mode.is_float() {
                f32::from_le_bytes(sample.try_into().unwrap())
            } else if bytes == 1 {
                f32::from(sample[0]) / maximum
            } else if mode.is_big_endian() {
                f32::from(u16::from_be_bytes(sample.try_into().unwrap())) / maximum
            } else {
                f32::from(u16::from_le_bytes(sample.try_into().unwrap())) / maximum
            };
            if !value.is_finite() || !(0.0..=1.0).contains(value) {
                return Err(PyValueError::new_err("edge color samples must be finite and in [0, 1] after depth normalization"));
            }
        }
        output.push(if colors == 1 { rgb[0] } else { rgb[0] * 0.299 + rgb[1] * 0.587 + rgb[2] * 0.114 });
    }
    Ok(output)
}

pub(super) fn gradients<const VECTOR: bool>(source: &[f32], width: usize, height: usize, weights: (f32, f32)) -> PyResult<(Vec<f32>, Vec<f32>)> {
    let (outer, middle) = weights;
    let scale = 2.0 * (2.0 * outer + middle);
    let mut gx = zeros(source.len())?;
    let mut gy = zeros(source.len())?;
    let process = |(y, (gx, gy)): (usize, (&mut [f32], &mut [f32]))| {
        let above = &source[y.saturating_sub(1) * width..][..width];
        let row = &source[y * width..][..width];
        let below = &source[(y + 1).min(height - 1) * width..][..width];
        let mut x = 1;
        if VECTOR {
            while x + 8 < width {
                let load = |row: &[f32], offset| Simd::<f32, 8>::from_slice(&row[offset..]);
                let tl = load(above, x - 1);
                let tr = load(above, x + 1);
                let bl = load(below, x - 1);
                let br = load(below, x + 1);
                let dx =
                    ((tr - tl) * Simd::splat(outer) + (load(row, x + 1) - load(row, x - 1)) * Simd::splat(middle) + (br - bl) * Simd::splat(outer))
                        / Simd::splat(scale);
                let dy = ((bl - tl) * Simd::splat(outer) + (load(below, x) - load(above, x)) * Simd::splat(middle) + (br - tr) * Simd::splat(outer))
                    / Simd::splat(scale);
                dx.copy_to_slice(&mut gx[x..]);
                dy.copy_to_slice(&mut gy[x..]);
                x += 8;
            }
        }
        for x in std::iter::once(0).chain(x..width) {
            let left = x.saturating_sub(1);
            let right = (x + 1).min(width - 1);
            gx[x] = ((above[right] - above[left]) * outer + (row[right] - row[left]) * middle + (below[right] - below[left]) * outer) / scale;
            gy[x] = ((below[left] - above[left]) * outer + (below[x] - above[x]) * middle + (below[right] - above[right]) * outer) / scale;
        }
    };
    if should_parallel(source.len(), width, 4 * CHUNK_PIXELS) {
        gx.par_chunks_exact_mut(width).zip(gy.par_chunks_exact_mut(width)).enumerate().with_min_len(CHUNK_PIXELS.div_ceil(width)).for_each(process);
    } else {
        gx.chunks_exact_mut(width).zip(gy.chunks_exact_mut(width)).enumerate().for_each(process);
    }
    Ok((gx, gy))
}

fn float_image(image: &Image, values: Vec<f32>) -> PyResult<Image> {
    let mut pixels = reserved(values.len())?;
    pixels.extend(values.into_iter().map(f32::to_le_bytes));
    Image::from_float_bytes(image.width(), image.height(), pixels.into_flattened())
}

#[pyfunction]
fn filter_gradients(py: Python<'_>, image: &Image, operator: &str) -> PyResult<(Image, Image)> {
    let weights = match operator {
        "sobel" => (1.0, 2.0),
        "scharr" => (3.0, 10.0),
        _ => return Err(PyValueError::new_err("unknown gradient operator")),
    };
    py.detach(|| {
        let source = luminance(image)?;
        let (gx, gy) = gradients::<true>(&source, image.width() as usize, image.height() as usize, weights)?;
        drop(source);
        Ok((float_image(image, gx)?, float_image(image, gy)?))
    })
}

fn smooth(source: Vec<f32>, width: usize, height: usize, sigma: f32) -> PyResult<Vec<f32>> {
    if sigma == 0.0 {
        return Ok(source);
    }
    let radius = (sigma * 3.0).ceil() as isize;
    let mut kernel: Vec<f32> = (-radius..=radius).map(|i| (-0.5 * (i as f32 / sigma).powi(2)).exp()).collect();
    let sum: f32 = kernel.iter().sum();
    for value in &mut kernel {
        *value /= sum;
    }
    let mut temporary = zeros::<f32>(source.len())?;
    // Taps are applied in kernel order for every pixel, so sums match a per-pixel loop.
    let band = width * 16;
    chunks_mut_above(&mut temporary, band, min_parallel_bytes(), |index, rows| {
        for (row, dst) in rows.chunks_exact_mut(width).enumerate() {
            let src = &source[(index * 16 + row) * width..][..width];
            for (k, &weight) in kernel.iter().enumerate() {
                let offset = k as isize - radius;
                let begin = (-offset).clamp(0, width as isize) as usize;
                let end = (width as isize - offset).clamp(begin as isize, width as isize) as usize;
                let left = src[0] * weight;
                for value in &mut dst[..begin] {
                    *value += left;
                }
                if begin < end {
                    let shifted = (begin as isize + offset) as usize;
                    for (value, &sample) in dst[begin..end].iter_mut().zip(&src[shifted..shifted + end - begin]) {
                        *value += sample * weight;
                    }
                }
                let right = src[width - 1] * weight;
                for value in &mut dst[end..] {
                    *value += right;
                }
            }
        }
    });
    let mut output = source;
    chunks_mut_above(&mut output, band, min_parallel_bytes(), |index, rows| {
        rows.fill(0.0);
        for (row, dst) in rows.chunks_exact_mut(width).enumerate() {
            let y = (index * 16 + row) as isize;
            for (k, &weight) in kernel.iter().enumerate() {
                let ny = (y + k as isize - radius).clamp(0, height as isize - 1) as usize;
                for (value, &sample) in dst.iter_mut().zip(&temporary[ny * width..][..width]) {
                    *value += sample * weight;
                }
            }
        }
    });
    Ok(output)
}

fn classify(value: f32, low: f64, high: f64) -> u8 {
    if value <= 0.0 || f64::from(value) < low {
        0
    } else if f64::from(value) >= high {
        2
    } else {
        1
    }
}

fn hysteresis(output: &mut [u8], width: usize, height: usize) -> PyResult<()> {
    if !output.contains(&2) {
        output.fill(0);
        return Ok(());
    }
    if !output.contains(&1) {
        for value in output {
            *value = if *value == 2 { 255 } else { 0 };
        }
        return Ok(());
    }
    let mut stack = Vec::new();
    for i in 0..output.len() {
        if output[i] != 2 {
            continue;
        }
        output[i] = 255;
        let mut next = Some(i);
        while let Some(i) = next {
            let (x, y) = (i % width, i / width);
            for ny in y.saturating_sub(1)..=(y + 1).min(height - 1) {
                for nx in x.saturating_sub(1)..=(x + 1).min(width - 1) {
                    let neighbor = ny * width + nx;
                    // Strong neighbors are already seeds in the outer scan.
                    if output[neighbor] == 1 {
                        output[neighbor] = 255;
                        stack.try_reserve(1).map_err(|_| pyo3::exceptions::PyMemoryError::new_err("cannot allocate edge stack"))?;
                        stack.push(neighbor);
                    }
                }
            }
            next = stack.pop();
        }
    }
    for value in output {
        if *value == 1 {
            *value = 0;
        }
    }
    Ok(())
}

pub(super) struct CannyResponse {
    pub mask: Vec<u8>,
    pub magnitude: Vec<f32>,
    pub gx: Vec<f32>,
    pub gy: Vec<f32>,
}

pub(super) fn suppression_direction(gx: f32, gy: f32) -> (isize, isize) {
    let angle = gy.atan2(gx).to_degrees().rem_euclid(180.0);
    if !(22.5..157.5).contains(&angle) {
        (1, 0)
    } else if angle < 67.5 {
        (1, 1)
    } else if angle < 112.5 {
        (0, 1)
    } else {
        (-1, 1)
    }
}

fn suppress_at(gx: &[f32], gy: &[f32], magnitude: &[f32], width: usize, i: usize) -> f32 {
    let (dx, dy) = suppression_direction(gx[i], gy[i]);
    let offset = (dy * width as isize + dx) as usize;
    if magnitude[i] > magnitude[i - offset] && magnitude[i] >= magnitude[i + offset] { magnitude[i] } else { 0.0 }
}

const SUPPRESSION_LANES: usize = 8;
type Directions = Simd<f32, SUPPRESSION_LANES>;

fn suppress_block(gx: &[f32], gy: &[f32], magnitude: &[f32], width: usize, i: usize) -> [f32; SUPPRESSION_LANES] {
    const TAN_PI_OVER_8: f32 = 0.414_213_57;
    const BOUNDARY_TOLERANCE: f32 = 1.0e-5;
    let x = Directions::from_slice(&gx[i..]);
    let y = Directions::from_slice(&gy[i..]);
    let (ax, ay) = (x.abs(), y.abs());
    let zero = Directions::splat(0.0);
    let center = Directions::from_slice(&magnitude[i..]);
    let horizontal_limit = ax * Directions::splat(TAN_PI_OVER_8);
    let vertical_limit = ay * Directions::splat(TAN_PI_OVER_8);
    let horizontal = ay.simd_lt(horizontal_limit);
    let vertical = ax.simd_lt(vertical_limit);
    let diagonal = !(horizontal | vertical);
    let opposite_signs = x.simd_lt(zero) ^ y.simd_lt(zero);
    let keep = |offset| {
        let before = Directions::from_slice(&magnitude[i - offset..]);
        let after = Directions::from_slice(&magnitude[i + offset..]);
        center.simd_gt(before) & center.simd_ge(after)
    };
    let retained = (horizontal & keep(1))
        | (vertical & keep(width))
        | (diagonal & opposite_signs & keep(width - 1))
        | (diagonal & !opposite_signs & keep(width + 1));
    let mut output = retained.select(center, zero).to_array();

    // Preserve angle rounding at bin boundaries and with subnormal gradients.
    let scale = ax + ay;
    let tolerance = scale * Directions::splat(BOUNDARY_TOLERANCE);
    let ambiguous = (ay - horizontal_limit).abs().simd_le(tolerance)
        | (ax - vertical_limit).abs().simd_le(tolerance)
        | scale.simd_lt(Directions::splat(f32::MIN_POSITIVE / BOUNDARY_TOLERANCE));
    let mut fallback = (ambiguous & center.simd_gt(zero)).to_bitmask();
    while fallback != 0 {
        let lane = fallback.trailing_zeros() as usize;
        output[lane] = suppress_at(gx, gy, magnitude, width, i + lane);
        fallback &= fallback - 1;
    }
    output
}

fn suppress<const VECTOR: bool>(gx: &[f32], gy: &[f32], magnitude: &[f32], width: usize, height: usize, low: f64, high: f64) -> PyResult<Vec<u8>> {
    let mut thinned = zeros(magnitude.len())?;
    if width < 3 || height < 3 {
        return Ok(thinned);
    }
    let rows = (16384 / width).max(1);
    chunks_mut_above(&mut thinned[width..(height - 1) * width], rows * width, min_parallel_bytes(), |band, part| {
        for (row, dst) in part.chunks_exact_mut(width).enumerate() {
            let y = 1 + band * rows + row;
            let mut x = 1;
            while VECTOR && x + SUPPRESSION_LANES < width {
                let i = y * width + x;
                dst[x..x + SUPPRESSION_LANES].copy_from_slice(&suppress_block(gx, gy, magnitude, width, i).map(|v| classify(v, low, high)));
                x += SUPPRESSION_LANES;
            }
            let start = y * width + x;
            let end = y * width + width - 1;
            for (i, output) in (start..end).zip(&mut dst[x..width - 1]) {
                *output = classify(suppress_at(gx, gy, magnitude, width, i), low, high);
            }
        }
    });
    Ok(thinned)
}

pub(super) fn canny(source: Vec<f32>, width: usize, height: usize, low: f64, high: f64, sigma: f32) -> PyResult<CannyResponse> {
    let source = smooth(source, width, height, sigma)?;
    let (gx, gy) = gradients::<true>(&source, width, height, (1.0, 2.0))?;
    let mut magnitude = source;
    const BLOCK: usize = 16384;
    chunks_mut_above(&mut magnitude, BLOCK, 1 << 20, |i, values| {
        for ((value, &x), &y) in values.iter_mut().zip(&gx[i * BLOCK..]).zip(&gy[i * BLOCK..]) {
            *value = x.hypot(y);
        }
    });
    let mut mask = suppress::<true>(&gx, &gy, &magnitude, width, height, low, high)?;
    hysteresis(&mut mask, width, height)?;
    Ok(CannyResponse { mask, magnitude, gx, gy })
}

pub(super) fn validate_canny(low: f64, high: f64, sigma: f64) -> PyResult<()> {
    if !low.is_finite() || !high.is_finite() || !(0.0..=high).contains(&low) || high > 1.0 {
        return Err(PyValueError::new_err("thresholds must satisfy 0 <= low <= high <= 1 and be finite"));
    }
    if !sigma.is_finite() || !(0.0..=32.0).contains(&sigma) {
        return Err(PyValueError::new_err("sigma must be finite and in [0, 32]"));
    }
    Ok(())
}

#[pyfunction]
fn filter_canny(py: Python<'_>, image: &Image, low: f64, high: f64, sigma: f64) -> PyResult<Image> {
    validate_canny(low, high, sigma)?;
    py.detach(|| {
        let source = luminance(image)?;
        if image.width() < 3 || image.height() < 3 || source.iter().all(|&value| value == source[0]) {
            return Image::from_pixels(image.width(), image.height(), PixelMode::L, zeros(source.len())?, None);
        }
        let response = canny(source, image.width() as usize, image.height() as usize, low, high, sigma as f32)?;
        Image::from_pixels(image.width(), image.height(), PixelMode::L, response.mask, None)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vector_suppression_matches_scalar_at_angle_boundaries_and_tails() {
        for width in [1, 2, 3, 8, 9, 10, 17, 18, 33, 81] {
            let height = 17;
            let count = width * height;
            for boundary in [false, true] {
                let mut gx = vec![42.0];
                let mut gy = vec![42.0];
                let mut magnitude = vec![42.0];
                for i in 0..count {
                    let signed = |sample: f32, bit| if i & bit == 0 { sample } else { -sample };
                    let pair = if boundary {
                        let ratio = f32::from_bits(0.414_213_57_f32.to_bits() + (i % 17) as u32 - 8);
                        match i % 5 {
                            0 => (ratio, 1.0),
                            1 => (1.0, ratio),
                            2 => (f32::from_bits(1), f32::from_bits(3)),
                            3 => (1.0, 0.0),
                            _ => (0.0, 1.0),
                        }
                    } else {
                        ((i * 719 % 1009) as f32 / 1009.0, (i * 313 % 1013) as f32 / 1013.0)
                    };
                    gx.push(signed(pair.0, 1));
                    gy.push(signed(pair.1, 2));
                    magnitude.push((i * 37 % 13) as f32 / 13.0);
                }
                gx.push(42.0);
                gy.push(42.0);
                magnitude.push(42.0);
                let input = (&gx[1..=count], &gy[1..=count], &magnitude[1..=count]);
                assert_eq!(
                    suppress::<true>(input.0, input.1, input.2, width, height, 0.2, 0.5).unwrap(),
                    suppress::<false>(input.0, input.1, input.2, width, height, 0.2, 0.5).unwrap(),
                    "{width}, boundary={boundary}"
                );
                for buffer in [&gx, &gy, &magnitude] {
                    assert_eq!((buffer[0], buffer[count + 1]), (42.0, 42.0));
                }
            }
        }
    }

    #[test]
    fn vector_gradients_match_scalar_with_unaligned_rows_and_tails() {
        for width in [1, 2, 7, 8, 9, 10, 15, 16, 17, 31, 32, 33] {
            for height in [1, 2, 13] {
                let storage: Vec<f32> = (0..width * height + 3).map(|i| (i * 719 % 4093) as f32 / 4093.0).collect();
                let source = &storage[1..1 + width * height];
                for weights in [(1.0, 2.0), (3.0, 10.0)] {
                    assert_eq!(
                        gradients::<true>(source, width, height, weights).unwrap(),
                        gradients::<false>(source, width, height, weights).unwrap()
                    );
                }
                assert_eq!(storage[0], 0.0);
            }
        }
    }

    #[test]
    fn vector_luminance_matches_scalar_formula() {
        for (mode, channels) in [(PixelMode::L, 1), (PixelMode::La, 2), (PixelMode::Rgb, 3), (PixelMode::Rgba, 4)] {
            for pixels in [1, 15, 16, 17, 33] {
                let data: Vec<u8> = (0..pixels * channels).map(|i| (i * 37 + 11) as u8).collect();
                let image = Image::from_raw_bytes(pixels as u32, 1, mode, data.clone(), 8).unwrap();
                let actual = luminance(&image).unwrap();
                let expected: Vec<f32> = data
                    .chunks_exact(channels)
                    .map(|p| {
                        let v = |c: usize| f32::from(p[c]) / 255.0;
                        if channels < 3 { v(0) } else { v(0) * 0.299 + v(1) * 0.587 + v(2) * 0.114 }
                    })
                    .collect();
                assert_eq!(actual, expected, "{mode:?} {pixels}");
            }
        }
    }

    #[test]
    fn wide_and_float_luminance_match_scalar_at_block_boundaries() {
        for count in [15, 16, 17, 33] {
            let values: Vec<_> = (0..count).map(|i| (i * 1537) as u16).collect();
            let wide = values.iter().flat_map(|v| v.to_be_bytes()).collect();
            let image = Image::from_integer_bytes(count, 1, PixelMode::I16B, wide).unwrap();
            let expected: Vec<_> = values.iter().map(|&v| f32::from(v) / 65535.0).collect();
            assert_eq!(luminance(&image).unwrap(), expected);
            let bytes = expected.iter().flat_map(|&v| [v, 0.5, 0.25, f32::NAN].map(f32::to_le_bytes)).flatten().collect();
            let rgba = Image::from_color_float_bytes(count, 1, PixelMode::RgbaF, bytes).unwrap();
            let expected: Vec<_> = expected.iter().map(|&v| v * 0.299 + 0.5 * 0.587 + 0.25 * 0.114).collect();
            assert_eq!(luminance(&rgba).unwrap(), expected);
        }
    }

    #[test]
    fn hysteresis_keeps_only_eight_connected_weak_edges() {
        let mut values = vec![0.0; 49];
        values[8] = 0.8;
        values[16] = 0.3;
        values[24] = 0.3;
        values[40] = 0.3;
        let mut result: Vec<_> = values.into_iter().map(|v| classify(v, 0.2, 0.5)).collect();
        hysteresis(&mut result, 7, 7).unwrap();
        assert_eq!(result.iter().filter(|&&v| v == 255).count(), 3);
        assert_eq!(result[40], 0);
        assert_eq!(classify(0.0, 0.0, 0.0), 0);
    }
}
