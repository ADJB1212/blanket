use blanket_kernels::color::*;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyInt, PyTuple};

fn rgb_luminance(rgb: &[i64]) -> i128 {
    (i128::from(rgb[0]) * i128::from(LUMA_RED)
        + i128::from(rgb[1]) * i128::from(LUMA_GREEN)
        + i128::from(rgb[2]) * i128::from(LUMA_BLUE)
        + i128::from(LUMA_ROUND))
        >> LUMA_BITS
}

fn clipped(value: &Bound<'_, PyAny>, maximum: u32) -> PyResult<u32> {
    if let Ok(value) = value.extract::<i128>() {
        Ok(value.clamp(0, i128::from(maximum)) as u32)
    } else if value.lt(0)? {
        Ok(0)
    } else {
        Ok(maximum)
    }
}

fn premultiply(value: i128, alpha: i64) -> i128 {
    let product = value * i128::from(alpha) + 128;
    (product + (product >> 8)) >> 8
}

#[pyfunction]
#[pyo3(signature = (color, mode, bit_depth=8, rgb=None))]
pub(crate) fn color_pixel(py: Python<'_>, color: &Bound<'_, PyAny>, mode: &str, bit_depth: u8, rgb: Option<Vec<i64>>) -> PyResult<Vec<u32>> {
    if !(1..=16).contains(&bit_depth) {
        return Err(PyValueError::new_err("invalid color bit depth"));
    }
    let channels = if mode == "YCbCr" { 3 } else { mode.len() };
    let maximum = (1u32 << bit_depth) - 1;
    if let Some(rgb) = rgb {
        if !matches!(rgb.len(), 3 | 4) {
            return Err(PyValueError::new_err("color must contain 3 or 4 components"));
        }
        let alpha = rgb.get(3).copied().unwrap_or(255);
        if matches!(mode, "La" | "RGBa") {
            if !rgb.iter().all(|v| (0..=255).contains(v)) {
                return color_getcolor(py, rgb, mode)?.extract(py);
            }
            let multiply = |value| premultiply(value, alpha) as u32;
            if mode == "La" {
                return Ok(vec![multiply(rgb_luminance(&rgb)), alpha as u32]);
            }
            let [r, g, b] = std::array::from_fn(|i| multiply(i128::from(rgb[i])));
            return Ok(vec![r, g, b, alpha as u32]);
        }
        let scale = |value: i64| {
            let value = value.clamp(0, 255) as u32;
            if bit_depth == 8 { value } else { (value * maximum + 127) / 255 }
        };
        return Ok(match mode {
            "1" | "L" | "LA" => {
                let gray = scale(rgb_luminance(&rgb).clamp(0, 255) as i64);
                if mode == "LA" { vec![gray, scale(alpha)] } else { vec![gray] }
            }
            "HSV" => {
                let [r, g, b] = std::array::from_fn(|i| rgb[i].clamp(0, 255) as u8);
                blanket_image_ops::convert::rgb_to_hsv(r, g, b).map(|v| scale(i64::from(v))).to_vec()
            }
            _ => {
                let [r, g, b] = [rgb[0], rgb[1], rgb[2]].map(scale);
                match mode {
                    "RGBA" => vec![r, g, b, scale(alpha)],
                    "RGBX" | "CMYK" => vec![r, g, b, maximum],
                    _ => vec![r, g, b],
                }
            }
        });
    }
    if color.is_none() {
        return Ok(vec![0; channels]);
    }
    if color.is_instance_of::<PyInt>() {
        if matches!(mode, "1" | "L") {
            return Ok(vec![clipped(color, maximum)?]);
        }
        if let Ok(value) = color.extract::<i128>() {
            return Ok((0..channels)
                .map(|i| {
                    let shift = u32::try_from(usize::from(bit_depth) * i).unwrap_or(u32::MAX);
                    let shifted = value.checked_shr(shift).unwrap_or(if value < 0 { -1 } else { 0 });
                    (shifted & i128::from(maximum)) as u32
                })
                .collect());
        }
        return (0..channels)
            .map(|i| color.call_method1("__rshift__", (usize::from(bit_depth) * i,))?.call_method1("__and__", (maximum,))?.extract())
            .collect();
    }
    let tuple = color.cast::<PyTuple>().map_err(|_| PyTypeError::new_err("color must be int or tuple"))?;
    let length = tuple.len();
    let pad = (length == 1 && matches!(mode, "LA" | "La")) || (length == 3 && matches!(mode, "RGBA" | "RGBa" | "RGBX" | "CMYK"));
    let truncate = length == 4 && matches!(mode, "RGB" | "YCbCr");
    if matches!(mode, "1" | "L") && length != 1 {
        return Err(PyTypeError::new_err("color must be int or single-element tuple"));
    }
    if !pad && !truncate && length != channels {
        return Err(PyTypeError::new_err("color must be int, or tuple of the appropriate channel count"));
    }
    let used = length.min(channels);
    if tuple.iter().take(used).any(|v| !v.is_instance_of::<PyInt>()) {
        return Err(PyTypeError::new_err("color components must be integers"));
    }
    let maximum = if mode == "1" { 255 } else { maximum };
    let mut values = Vec::with_capacity(channels);
    for value in tuple.iter().take(used) {
        values.push(clipped(&value, maximum)?);
    }
    if pad {
        values.push(maximum);
    }
    Ok(values)
}

#[pyfunction]
pub(crate) fn color_getcolor(py: Python<'_>, rgb: Vec<i64>, mode: &str) -> PyResult<Py<PyAny>> {
    if !matches!(rgb.len(), 3 | 4) {
        return Err(PyValueError::new_err("color must contain 3 or 4 components"));
    }
    let alpha = rgb.get(3).copied().unwrap_or(255);
    if matches!(mode, "La" | "RGBa") {
        let premultiply = |value| premultiply(value, alpha);
        let components = if mode == "La" {
            let gray = rgb_luminance(&rgb);
            (premultiply(gray), alpha).into_pyobject(py)?
        } else {
            (premultiply(i128::from(rgb[0])), premultiply(i128::from(rgb[1])), premultiply(i128::from(rgb[2])), alpha).into_pyobject(py)?
        };
        return Ok(components.into_any().unbind());
    }
    let components = match mode {
        "1" | "L" | "I" | "F" | "LA" | "I;16" | "I;16L" | "I;16B" | "I;16N" => {
            let luminance = rgb_luminance(&rgb);
            if mode == "LA" {
                return Ok((luminance, alpha).into_pyobject(py)?.into_any().unbind());
            }
            return Ok(luminance.into_pyobject(py)?.into_any().unbind());
        }
        "RGB" | "RGBX" | "P" | "CMYK" | "YCbCr" | "LAB" => (rgb[0], rgb[1], rgb[2]).into_pyobject(py)?,
        "RGBA" | "PA" => (rgb[0], rgb[1], rgb[2], alpha).into_pyobject(py)?,
        "HSV" => {
            let [r, g, b] = [rgb[0] as f64 / 255.0, rgb[1] as f64 / 255.0, rgb[2] as f64 / 255.0];
            let maximum = r.max(g).max(b);
            let minimum = r.min(g).min(b);
            let difference = maximum - minimum;
            let (hue, saturation) = if difference == 0.0 {
                (0.0, 0.0)
            } else {
                let rc = (maximum - r) / difference;
                let gc = (maximum - g) / difference;
                let bc = (maximum - b) / difference;
                let hue = if r == maximum {
                    bc - gc
                } else if g == maximum {
                    2.0 + rc - bc
                } else {
                    4.0 + gc - rc
                };
                ((hue / 6.0).rem_euclid(1.0), difference / maximum)
            };
            ((hue * 255.0) as i64, (saturation * 255.0) as i64, (maximum * 255.0) as i64).into_pyobject(py)?
        }
        _ => {
            return Err(PyValueError::new_err(format!("unsupported image mode: {}", mode.into_pyobject(py)?.repr()?)));
        }
    };
    Ok(components.into_any().unbind())
}

#[test]
fn extreme_rgb_components_saturate_without_overflow() {
    Python::initialize();
    Python::attach(|py| {
        let color = py.None();
        let convert = |mode, depth, rgb| color_pixel(py, color.bind(py), mode, depth, Some(rgb)).unwrap();
        assert_eq!(convert("L", 8, vec![i64::MAX, 0, 0]), [255]);
        assert_eq!(convert("L", 8, vec![i64::MIN, 0, 0]), [0]);
        assert_eq!(convert("RGB", 16, vec![i64::MAX, i64::MIN, 1]), [65535, 0, 257]);
    });
}
