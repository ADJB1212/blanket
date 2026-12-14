//! Explicit HDR transfer decoding and SDR rendering.

use std::simd::num::SimdFloat;
use std::simd::{Select, Simd, StdFloat};

use blanket_core::parallel::{CHUNK_PIXELS, chunks_mut};
use blanket_core::raster::{Image, PixelMode};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

fn linear_rgb(values: [f64; 4], bt2020: bool, exposure: f64) -> Simd<f64, 4> {
    let mut v = Simd::from_array(values);
    if bt2020 {
        v = Simd::splat(values[0]) * Simd::from_array([1.660491, -0.124550, -0.018151, 0.0])
            + Simd::splat(values[1]) * Simd::from_array([-0.587641, 1.132900, -0.100579, 0.0])
            + Simd::splat(values[2]) * Simd::from_array([-0.072850, -0.008350, 1.118730, 0.0]);
    }
    (v * Simd::splat(exposure)).simd_max(Simd::splat(0.0))
}

fn color_map(values: [f64; 4], bt2020: bool, exposure: f64, operator: &str) -> [f64; 4] {
    let zero = Simd::splat(0.0);
    let one = Simd::splat(1.0);
    let mut v = linear_rgb(values, bt2020, exposure);
    let finite = v.is_finite();
    v = v.simd_min(Simd::splat(1e20));
    let result = match operator {
        "reinhard" => v / (one + v),
        "aces" => ((v * (Simd::splat(2.51) * v + Simd::splat(0.03))) / (v * (Simd::splat(2.43) * v + Simd::splat(0.59)) + Simd::splat(0.14)))
            .simd_clamp(zero, one),
        _ => {
            let film = (v * (Simd::splat(0.15) * v + Simd::splat(0.05)) + Simd::splat(0.004))
                / (v * (Simd::splat(0.15) * v + Simd::splat(0.5)) + Simd::splat(0.06))
                - Simd::splat(1.0 / 15.0);
            (film / Simd::splat(filmic(11.2))).simd_clamp(zero, one)
        }
    };
    finite.select(result, one).to_array()
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(hdr_linear, module)?)?;
    module.add_function(wrap_pyfunction!(crate::gain_map::hdr_encode_gain, module)?)?;
    module.add_function(wrap_pyfunction!(crate::gain_map::hdr_apply_gain, module)?)?;
    module.add_function(wrap_pyfunction!(hdr_tone_map, module)?)?;
    Ok(())
}

pub(crate) fn linearize(value: f64, transfer: &str, reference_white: f64) -> f64 {
    let value = if value.is_nan() { 0.0 } else { value.clamp(0.0, 1e30) };
    match transfer {
        "pq" => {
            let p = value.min(1.0).powf(32.0 / 2523.0);
            let light = ((p - 3424.0 / 4096.0).max(0.0) / (2413.0 / 128.0 - 2392.0 / 128.0 * p)).powf(16384.0 / 2610.0);
            light * 10000.0 / reference_white
        }
        "hlg" => {
            let v = value.min(1.0);
            if v <= 0.5 { v * v / 3.0 } else { (((v - 0.55991073) / 0.17883277).exp() + 0.28466892) / 12.0 }
        }
        "srgb" if value <= 0.04045 => value / 12.92,
        "srgb" => ((value + 0.055) / 1.055).powf(2.4),
        _ => value,
    }
}

fn filmic(value: f64) -> f64 {
    (value * (0.15 * value + 0.05) + 0.004) / (value * (0.15 * value + 0.5) + 0.06) - 1.0 / 15.0
}

fn map(value: f64, operator: &str) -> f64 {
    let value = value.max(0.0);
    if !value.is_finite() {
        return 1.0;
    }
    // Bound intermediate products even for extreme finite float samples.
    let value = value.min(1e20);
    match operator {
        "reinhard" => value / (1.0 + value),
        "aces" => ((value * (2.51 * value + 0.03)) / (value * (2.43 * value + 0.59) + 0.14)).clamp(0.0, 1.0),
        _ => (filmic(value) / filmic(11.2)).clamp(0.0, 1.0),
    }
}

fn srgb(value: f64) -> f64 {
    if value <= 0.0031308 { value * 12.92 } else { 1.055 * value.powf(1.0 / 2.4) - 0.055 }
}

#[pyfunction]
fn hdr_linear(py: Python<'_>, image: &Image, transfer: &str, primaries: &str, reference_white: f64, peak: f64) -> PyResult<Image> {
    render(py, image, "", transfer, primaries, 0.0, reference_white, peak, 32)
}

#[pyfunction]
fn hdr_tone_map(
    py: Python<'_>, image: &Image, operator: &str, transfer: &str, primaries: &str, exposure: f64, reference_white: f64, peak: f64, bit_depth: u8,
) -> PyResult<Image> {
    if !matches!(operator, "reinhard" | "aces" | "filmic") || !matches!(bit_depth, 8 | 16) {
        return Err(PyValueError::new_err("unsupported HDR operator or output depth"));
    }
    render(py, image, operator, transfer, primaries, exposure, reference_white, peak, bit_depth)
}

fn render(
    py: Python<'_>, image: &Image, operator: &str, transfer: &str, primaries: &str, exposure: f64, reference_white: f64, peak: f64, bit_depth: u8,
) -> PyResult<Image> {
    if !matches!(transfer, "linear" | "srgb" | "pq" | "hlg") || !matches!(primaries, "srgb" | "bt2020") {
        return Err(PyValueError::new_err("unsupported HDR operator, transfer, or primaries"));
    }
    if !exposure.is_finite()
        || !exposure.exp2().is_finite()
        || !reference_white.is_finite()
        || reference_white <= 0.0
        || !peak.is_finite()
        || peak <= 0.0
    {
        return Err(PyValueError::new_err("invalid HDR exposure, luminance, or output depth"));
    }
    let mode = match image.pixel_mode() {
        PixelMode::L | PixelMode::La | PixelMode::Rgb | PixelMode::Rgba => image.pixel_mode(),
        PixelMode::RgbF => PixelMode::Rgb,
        PixelMode::RgbaF => PixelMode::Rgba,
        PixelMode::F | PixelMode::I16 | PixelMode::I16L | PixelMode::I16B | PixelMode::I16N => PixelMode::L,
        _ => return Err(PyValueError::new_err("tone mapping requires L, LA, RGB, RGBA, F, or I;16 pixels")),
    };
    if mode == PixelMode::La && bit_depth == 16 {
        return Err(PyValueError::new_err("16-bit LA output is not supported"));
    }
    let source = image.raw_data()?;
    let channels = mode.channels();
    let input_bytes = image.raw_bytes_per_pixel();
    let output_bytes = if bit_depth == 32 { 12 } else { channels * usize::from(bit_depth / 8) };
    let mut output = blanket_core::buffers::buffer(image.size(), output_bytes)?;
    let maximum = if image.pixel_mode().is_float() { 1.0 } else { ((1_u64 << image.bit_depth()) - 1) as f64 };
    let exposure_scale = exposure.exp2();
    let colors = if matches!(mode, PixelMode::La | PixelMode::Rgba) { channels - 1 } else { channels };
    let gamma = 1.2 + 0.42 * (peak / 1000.0).log10();
    py.detach(|| {
        let table_size = 1_usize << image.bit_depth().min(16);
        let table = if !image.pixel_mode().is_float() && transfer != "linear" && source.len() / input_bytes * colors >= table_size * 2 {
            (0..table_size).map(|value| linearize(value as f64 / maximum, transfer, reference_white).min(1e30)).collect::<Vec<_>>()
        } else {
            Vec::new()
        };
        chunks_mut(&mut output, CHUNK_PIXELS * output_bytes, |chunk, dst| {
            for (i, pixel) in dst.chunks_exact_mut(output_bytes).enumerate() {
                let start = (chunk * CHUNK_PIXELS + i) * input_bytes;
                let data = &source[start..start + input_bytes];
                let mut values = [0.0; 4];
                for (c, value) in values.iter_mut().enumerate().take(channels) {
                    if c < colors && !table.is_empty() {
                        let sample = if image.pixel_mode().is_big_endian() {
                            u16::from_be_bytes(data.try_into().unwrap()) as usize
                        } else if image.bit_depth() > 8 {
                            u16::from_le_bytes([data[c * 2], data[c * 2 + 1]]) as usize
                        } else {
                            usize::from(data[c])
                        };
                        *value = table[sample];
                        continue;
                    }
                    *value = match image.pixel_mode() {
                        mode if mode.is_float() => f64::from(f32::from_le_bytes(data[c * 4..c * 4 + 4].try_into().unwrap())),
                        mode if mode.is_big_endian() => f64::from(u16::from_be_bytes(data.try_into().unwrap())) / maximum,
                        _ if image.bit_depth() > 8 => f64::from(u16::from_le_bytes([data[c * 2], data[c * 2 + 1]])) / maximum,
                        _ => f64::from(data[c]) / maximum,
                    };
                }
                if table.is_empty() {
                    for value in &mut values[..colors] {
                        *value = linearize(*value, transfer, reference_white).min(1e30);
                    }
                }
                if transfer == "hlg" {
                    // BT.2100 display OOTF, with peak-dependent system gamma.
                    let luminance = if colors == 3 && primaries == "bt2020" {
                        0.2627 * values[0] + 0.6780 * values[1] + 0.0593 * values[2]
                    } else if colors == 3 {
                        0.2126 * values[0] + 0.7152 * values[1] + 0.0722 * values[2]
                    } else {
                        values[0]
                    };
                    let factor = if luminance == 0.0 { 0.0 } else { luminance.powf(gamma - 1.0) };
                    for value in &mut values[..colors] {
                        *value = (*value * factor * peak / reference_white).min(1e30);
                    }
                }
                if bit_depth == 32 {
                    let rgb = if colors == 3 { linear_rgb(values, primaries == "bt2020", 1.0).to_array() } else { [values[0]; 4] };
                    for (dst, value) in pixel.as_chunks_mut::<4>().0.iter_mut().zip(rgb) {
                        dst.copy_from_slice(&(value as f32).to_le_bytes());
                    }
                    continue;
                }
                let mapped = if colors == 3 {
                    color_map(values, primaries == "bt2020", exposure_scale, operator)
                } else {
                    [map(values[0] * exposure_scale, operator), 0.0, 0.0, 0.0]
                };
                for c in 0..colors {
                    values[c] = srgb(mapped[c]);
                }
                let samples = (Simd::from_array(values).simd_clamp(Simd::splat(0.0), Simd::splat(1.0))
                    * Simd::splat(if bit_depth == 8 { 255.0 } else { 65535.0 }))
                .round()
                .cast::<u16>()
                .to_array();
                for (c, &sample) in samples.iter().enumerate().take(channels) {
                    if bit_depth == 8 {
                        pixel[c] = sample as u8;
                    } else {
                        pixel[c * 2..c * 2 + 2].copy_from_slice(&sample.to_le_bytes());
                    }
                }
            }
        });
    });
    if bit_depth == 32 {
        Image::from_color_float_bytes(image.width(), image.height(), PixelMode::RgbF, output)
    } else if bit_depth == 8 {
        Image::from_pixels(image.width(), image.height(), mode, output, None)
    } else {
        Image::from_sample_bytes(image.width(), image.height(), mode, output, bit_depth, None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hlg_black_stays_black_below_unit_gamma() {
        Python::initialize();
        Python::attach(|py| {
            let black = Image::from_pixels(1, 1, PixelMode::Rgb, vec![0; 3], None).unwrap();
            for peak in [100.0, 300.0, 1000.0] {
                let mapped = hdr_tone_map(py, &black, "reinhard", "hlg", "srgb", 0.0, 100.0, peak, 8).unwrap();
                assert_eq!(mapped.raw_data().unwrap(), [0; 3]);
                let linear = hdr_linear(py, &black, "hlg", "srgb", 100.0, peak).unwrap();
                assert_eq!(linear.raw_data().unwrap(), [0; 12]);
            }
        });
    }

    #[test]
    fn reduced_depth_tables_match_direct_transfer() {
        Python::initialize();
        Python::attach(|py| {
            for depth in [10, 12] {
                let count = 1_usize << depth;
                let samples: Vec<u16> = (0..count).map(|v| v as u16).collect();
                let direct = Image::from_samples(count as u32, 1, PixelMode::L, samples.clone(), depth, None).unwrap();
                let repeated = Image::from_samples(count as u32, 2, PixelMode::L, samples.repeat(2), depth, None).unwrap();
                for transfer in ["pq", "hlg", "srgb"] {
                    for output_depth in [8, 16] {
                        let expected = hdr_tone_map(py, &direct, "aces", transfer, "srgb", 0.0, 100.0, 1000.0, output_depth).unwrap();
                        let actual = hdr_tone_map(py, &repeated, "aces", transfer, "srgb", 0.0, 100.0, 1000.0, output_depth).unwrap();
                        assert_eq!(actual.raw_data().unwrap(), expected.raw_data().unwrap().repeat(2));
                    }
                }
            }
        });
    }

    #[test]
    fn color_vectors_match_scalar() {
        let samples = [-0.0, 0.0, -1.0, 0.001, 0.25, 1.0, 11.2, 1e30, f64::NAN, f64::INFINITY, f64::NEG_INFINITY];
        for operator in ["reinhard", "aces", "filmic"] {
            for bt2020 in [false, true] {
                for exposure in [0.0, 0.125, 1.0, 4.0, 1e300] {
                    for i in 0..samples.len() * samples.len() {
                        let values = [samples[i % samples.len()], samples[i / samples.len()], samples[(i + 3) % samples.len()], 0.5];
                        let [r, g, b, _] = values;
                        let expected = if bt2020 {
                            [
                                1.660491 * r - 0.587641 * g - 0.072850 * b,
                                -0.124550 * r + 1.132900 * g - 0.008350 * b,
                                -0.018151 * r - 0.100579 * g + 1.118730 * b,
                            ]
                        } else {
                            [r, g, b]
                        }
                        .map(|v| map(v * exposure, operator));
                        let actual = color_map(values, bt2020, exposure, operator);
                        for c in 0..3 {
                            assert_eq!(actual[c], expected[c]);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn transfer_reference_values() {
        assert!((linearize(1.0, "pq", 100.0) - 100.0).abs() < 1e-9);
        assert!(linearize(0.0, "pq", 100.0).abs() < 1e-9);
        assert!((linearize(0.5, "hlg", 100.0) - 1.0 / 12.0).abs() < 1e-9);
        assert!((linearize(0.04045, "srgb", 100.0) - 0.00313080495).abs() < 1e-10);
    }

    #[test]
    fn curves_are_bounded_and_monotonic() {
        for operator in ["reinhard", "aces", "filmic"] {
            assert!(map(0.0, operator).abs() < 1e-15);
            let mut last = 0.0;
            for value in [0.01, 0.1, 0.5, 1.0, 10.0, 1e100, f64::INFINITY] {
                let next = map(value, operator);
                assert!((last..=1.0).contains(&next));
                last = next;
            }
        }
        assert_eq!(map(1.0, "reinhard"), 0.5);
        assert!((map(11.2, "filmic") - 1.0).abs() < 1e-15);
    }
}
