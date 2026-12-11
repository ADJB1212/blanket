//! Perceptual editing in Oklab with D65 sRGB primaries.

use blanket_core::Image;
use blanket_core::buffers::{copy, output};
use blanket_core::parallel::{CHUNK_PIXELS, chunks_mut};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::color_grade::{GradeEncoding, grade};

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(ops_adjust_oklch, module)?)?;
    module.add_function(wrap_pyfunction!(ops_blend_oklab, module)?)
}

fn to_lab([r, g, b]: [f64; 3]) -> [f64; 3] {
    if r == g && g == b {
        return [r.cbrt(), 0.0, 0.0];
    }
    let l = (0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b).cbrt();
    let m = (0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b).cbrt();
    let s = (0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b).cbrt();
    [
        0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
        1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
        0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s,
    ]
}

fn to_rgb([light, a, b]: [f64; 3]) -> [f64; 3] {
    let l = (light + 0.3963377774 * a + 0.2158037573 * b).powi(3);
    let m = (light - 0.1055613458 * a - 0.0638541728 * b).powi(3);
    let s = (light - 0.0894841775 * a - 1.2914855480 * b).powi(3);
    [
        4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
        -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
        -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s,
    ]
}

fn gamut_map([light, a, b]: [f64; 3]) -> [f64; 3] {
    let in_gamut = |rgb: [f64; 3]| rgb.into_iter().all(|v| (0.0..=1.0).contains(&v));
    let rgb = to_rgb([light, a, b]);
    // The rounded forward/inverse matrices can put boundary colors just outside sRGB.
    if rgb.into_iter().all(|v| (-2e-7..=1.0000002).contains(&v)) {
        return rgb;
    }
    let (mut low, mut high) = (0.0, 1.0);
    let mut best = [light.powi(3); 3];
    for _ in 0..28 {
        let scale = (low + high) * 0.5;
        let candidate = to_rgb([light, a * scale, b * scale]);
        if in_gamut(candidate) {
            low = scale;
            best = candidate;
        } else {
            high = scale;
        }
    }
    best
}

#[pyfunction]
fn ops_adjust_oklch(py: Python<'_>, image: &Image, saturation: f64, hue: f64, transfer: &str) -> PyResult<Image> {
    if !saturation.is_finite() || saturation < 0.0 {
        return Err(PyValueError::new_err("saturation must be finite and nonnegative"));
    }
    if !hue.is_finite() {
        return Err(PyValueError::new_err("hue must be finite"));
    }
    let angle = hue.rem_euclid(360.0);
    let (sin, cos) = angle.to_radians().sin_cos();
    grade(py, image, transfer, |rgb| {
        if saturation == 1.0 && angle == 0.0 {
            return rgb;
        }
        let [light, a, b] = to_lab(rgb);
        let chroma = a.hypot(b);
        if chroma == 0.0 {
            return rgb;
        }
        // Unit chroma already exceeds the entire sRGB gamut.
        let scale = saturation.min(1.0 / chroma);
        gamut_map([light, (a * cos - b * sin) * scale, (a * sin + b * cos) * scale])
    })
}

#[pyfunction]
fn ops_blend_oklab(py: Python<'_>, image: &Image, other: &Image, fraction: f64, transfer: &str) -> PyResult<Image> {
    if !(0.0..=1.0).contains(&fraction) {
        return Err(PyValueError::new_err("fraction must be in [0, 1]"));
    }
    let encoding = GradeEncoding::new(image, transfer)?;
    if image.size() != other.size() || image.pixel_mode() != other.pixel_mode() || image.bit_depth() != other.bit_depth() {
        return Err(PyValueError::new_err("blend images must have matching size, mode and bit depth"));
    }
    let stride = image.raw_bytes_per_pixel();
    let color_bytes = 3 * encoding.sample_bytes;
    py.detach(|| {
        let first = image.raw_data()?;
        let second = other.raw_data()?;
        if fraction == 0.0 || fraction == 1.0 {
            return output(image, image.size(), copy(if fraction == 0.0 { first } else { second })?);
        }
        let mut pixels = copy(first)?;
        let chunk_size = CHUNK_PIXELS * stride;
        chunks_mut(&mut pixels, chunk_size, |i, chunk| {
            let right = &second[i * chunk_size..][..chunk.len()];
            for (left, right) in chunk.chunks_exact_mut(stride).zip(right.chunks_exact(stride)) {
                let weight = if stride == color_bytes {
                    fraction
                } else {
                    let w1 = (1.0 - fraction) * encoding.read_sample(&left[color_bytes..]);
                    let w2 = fraction * encoding.read_sample(&right[color_bytes..]);
                    let alpha = w1 + w2;
                    encoding.write_sample(&mut left[color_bytes..], alpha);
                    if alpha == 0.0 {
                        continue;
                    }
                    w2 / alpha
                };
                if weight == 0.0 {
                    continue;
                }
                if weight == 1.0 {
                    left[..color_bytes].copy_from_slice(&right[..color_bytes]);
                    continue;
                }
                let a = to_lab(encoding.read_rgb(left));
                let b = to_lab(encoding.read_rgb(right));
                let lab = std::array::from_fn(|c| a[c] + (b[c] - a[c]) * weight);
                encoding.write_rgb(left, gamut_map(lab));
            }
        });
        output(image, image.size(), pixels)
    })
}
