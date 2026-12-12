//! Bradford adaptation from a source illuminant to sRGB D65.

use std::simd::cmp::SimdPartialEq;
use std::simd::num::{SimdFloat, SimdUint};
use std::simd::{Select, Simd, StdFloat};

use blanket_convert_kernels::float::transfer as srgb_transfer;
use blanket_core::Image;
use blanket_core::pixels::{Samples, load, load_sample_bytes, store, store_sample_bytes};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::color_grade::{GradeEncoding, grade_chunks};

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(ops_white_balance, module)?)
}

type Triple = [f64; 3];

// Bradford XYZ-to-cone matrix composed with linear sRGB-to-XYZ, and its inverse.
const RGB_TO_CONE: [Triple; 3] = [
    [0.4226580414464342, 0.4913566407473867, 0.02736449713748612],
    [0.055690799998372516, 0.9615562080812275, 0.023189374899123656],
    [0.02137924113882078, 0.0876439215829885, 0.9807434330228718],
];
const CONE_TO_RGB: [Triple; 3] = [
    [2.5384479741710897, -1.2934825680200766, -0.040243246907005314],
    [-0.1460003650923974, 1.1166224074523543, -0.022328519689431475],
    [-0.04228837574887116, -0.07159006996314216, 1.0225073096004835],
];

fn dot([a, b, c]: Triple, [x, y, z]: Triple) -> f64 {
    a * x + b * y + c * z
}

// Kim et al. cubic approximation of the Planckian locus in CIE xy.
fn planckian(kelvin: f64) -> (f64, f64) {
    let t = 1000.0 / kelvin;
    let x = if kelvin <= 4000.0 {
        ((-0.2661239 * t - 0.2343580) * t + 0.8776956) * t + 0.179910
    } else {
        ((-3.0258469 * t + 2.1070379) * t + 0.2226347) * t + 0.240390
    };
    let y = if kelvin <= 2222.0 {
        ((-1.1063814 * x - 1.34811020) * x + 2.18555832) * x - 0.20219683
    } else if kelvin <= 4000.0 {
        ((-0.9549476 * x - 1.37418593) * x + 2.09137015) * x - 0.16748867
    } else {
        ((3.0817580 * x - 5.87338670) * x + 3.75112997) * x - 0.37001483
    };
    (x, y)
}

fn illuminant(kelvin: f64, tint: f64) -> PyResult<Triple> {
    if !(2000.0..=25000.0).contains(&kelvin) {
        return Err(PyValueError::new_err("temperature must be in [2000, 25000] kelvin"));
    }
    if !(-1.0..=1.0).contains(&tint) {
        return Err(PyValueError::new_err("tint must be in [-1, 1]"));
    }
    // Anchor the curve at D65 and normalize XYZ to unit luminance.
    let (x0, y0) = planckian(6500.0);
    let (x, y) = planckian(kelvin);
    let x = 0.3127 + (x - x0);
    let y = 0.3290 + (y - y0) + 0.02 * tint;
    let xyz = [x / y, 1.0, (1.0 - x - y) / y];
    Ok([[0.8951, 0.2664, -0.1614], [-0.7502, 1.7135, 0.0367], [0.0389, -0.0685, 1.0296]].map(|row| dot(row, xyz)))
}

#[pyfunction]
#[pyo3(signature = (image, temperature, tint, neutral, transfer))]
fn ops_white_balance(
    py: Python<'_>, image: &Image, temperature: Option<f64>, tint: f64, neutral: Option<[i64; 3]>, transfer: &str,
) -> PyResult<Image> {
    let encoding = GradeEncoding::new(image, transfer)?;
    let source = if let Some(sample) = neutral {
        if temperature.is_some() || tint != 0.0 {
            return Err(PyValueError::new_err("neutral cannot be combined with temperature or tint"));
        }
        let maximum = encoding.maximum as i64;
        if sample == [0; 3] || sample.iter().any(|v| !(0..=maximum).contains(v)) {
            return Err(PyValueError::new_err("neutral must be a nonblack RGB sample within the image depth"));
        }
        let rgb = sample.map(|v| encoding.linearize(v as f64));
        let luminance = dot([0.2126390058715104, 0.715168678767756, 0.0721923153607337], rgb);
        RGB_TO_CONE.map(|row| dot(row, rgb) / luminance)
    } else {
        illuminant(temperature.unwrap_or(6500.0), tint)?
    };

    // Compose the adaptation once so each pixel needs only three dot products.
    let d65 = RGB_TO_CONE.map(|row| dot(row, [1.0; 3]));
    let matrix = CONE_TO_RGB.map(|row| {
        let scaled: Triple = std::array::from_fn(|i| row[i] * d65[i] / source[i]);
        std::array::from_fn(|i| dot(scaled, RGB_TO_CONE.map(|r| r[i])))
    });
    let apply = if image.pixel_mode().channels() == 3 { apply_matrix::<3> } else { apply_matrix::<4> };
    let maximum = encoding.maximum as usize;
    let (width, height) = image.size();
    let table = if encoding.srgb && u64::from(width) * u64::from(height) > maximum as u64 {
        Some(py.detach(|| (0..=maximum).map(|v| encoding.linearize(v as f64)).collect::<Vec<_>>()))
    } else {
        None
    };
    grade_chunks(py, image, |chunk| apply(chunk, &encoding, table.as_deref(), &matrix))
}

type Lanes = Simd<f64, 16>;

fn apply_matrix<const C: usize>(pixels: &mut [u8], encoding: &GradeEncoding, table: Option<&[f64]>, matrix: &[Triple; 3]) {
    let stride = C * encoding.sample_bytes;
    let maximum = Lanes::splat(encoding.maximum);
    let decode = |v: Samples| {
        if let Some(table) = table {
            Lanes::gather_or_default(table, v.cast())
        } else if encoding.srgb {
            Lanes::from_array(v.to_array().map(|s| encoding.linearize(f64::from(s))))
        } else {
            v.cast::<f64>() / maximum
        }
    };
    let mut blocks = pixels.chunks_exact_mut(16 * stride);
    for block in &mut blocks {
        let mut values = if encoding.sample_bytes == 1 { load::<C>(block).map(|v| v.cast::<u16>()) } else { load_sample_bytes::<C>(block) };
        if C == 4 && values[3].simd_eq(Samples::splat(0)).all() {
            continue;
        }
        let [r, g, b] = [values[0], values[1], values[2]].map(decode);
        for (i, &[x, y, z]) in matrix.iter().enumerate() {
            let linear = Lanes::splat(x) * r + Lanes::splat(y) * g + Lanes::splat(z) * b;
            let clipped = linear.simd_clamp(Lanes::splat(0.0), Lanes::splat(1.0));
            // Use the same powf as the tail at quantization boundaries.
            let encoded =
                if encoding.srgb { Lanes::from_array(clipped.to_array().map(|v| f64::from(srgb_transfer(v as f32, false)))) } else { clipped };
            let result = (encoded * maximum).round().cast::<u16>();
            values[i] = if C == 4 { values[3].simd_eq(Samples::splat(0)).select(values[i], result) } else { result };
        }
        if encoding.sample_bytes == 1 {
            store::<C>(block, values.map(|v| v.cast()));
        } else {
            store_sample_bytes::<C>(block, values);
        }
    }
    encoding.adjust_pixels(blocks.into_remainder(), stride, |rgb| matrix.map(|row| dot(row, rgb)));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simd_matches_scalar_for_unaligned_rgb_and_rgba() {
        for depth in [8, 10, 12, 16] {
            let maximum = (1_u32 << depth) - 1;
            for srgb in [false, true] {
                let encoding = GradeEncoding { srgb, sample_bytes: if depth == 8 { 1 } else { 2 }, maximum: f64::from(maximum) };
                let table: Vec<_> = (0..=maximum).map(|v| encoding.linearize(f64::from(v))).collect();
                for channels in [3, 4] {
                    for count in [15, 16, 17, 31, 32, 33, 65] {
                        let stride = channels * encoding.sample_bytes;
                        let end = 1 + count * stride;
                        let mut input = vec![0xab; end + 5];
                        for (i, sample) in input[1..end].chunks_exact_mut(encoding.sample_bytes).enumerate() {
                            let value = if i % channels == 3 {
                                if i / channels < 16 || i / channels % 3 == 0 { 0 } else { 1 }
                            } else {
                                (i as u32 * 7919 + 31) & maximum
                            };
                            encoding.write_sample(sample, f64::from(value));
                        }
                        let matrix = [[1.21, -0.14, 0.05], [-0.03, 0.98, 0.01], [0.02, -0.11, 0.75]];
                        let mut expected = input.clone();
                        encoding.adjust_pixels(&mut expected[1..end], stride, |rgb| matrix.map(|row| dot(row, rgb)));
                        for lut in [None, srgb.then_some(table.as_slice())] {
                            let mut actual = input.clone();
                            let apply = if channels == 3 { apply_matrix::<3> } else { apply_matrix::<4> };
                            apply(&mut actual[1..end], &encoding, lut, &matrix);
                            assert_eq!(actual, expected, "{depth}-bit, srgb={srgb}, channels={channels}, count={count}");
                        }
                    }
                }
            }
        }
    }
}
