//! Linear-light grading for unsigned RGB and RGBA images.

use blanket_convert_kernels::float::transfer as srgb_transfer;
use blanket_core::buffers::{copy, output};
use blanket_core::parallel::{CHUNK_PIXELS, chunks_mut};
use blanket_core::{Image, PixelMode, samples};
use pyo3::exceptions::PyValueError;
use pyo3::marker::Ungil;
use pyo3::prelude::*;

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(ops_color_wheels, module)?)?;
    module.add_function(wrap_pyfunction!(ops_split_tone, module)?)
}

#[pyfunction]
fn ops_color_wheels(py: Python<'_>, image: &Image, lift: [f64; 3], gamma: [f64; 3], gain: [f64; 3], transfer: &str) -> PyResult<Image> {
    validate_offsets("lift", lift)?;
    if gamma.iter().any(|&value| !value.is_finite() || value <= 0.0) {
        return Err(PyValueError::new_err("gamma components must be finite and positive"));
    }
    if gain.iter().any(|&value| !value.is_finite() || value < 0.0) {
        return Err(PyValueError::new_err("gain components must be finite and nonnegative"));
    }
    let power = gamma.map(f64::recip);
    grade(py, image, transfer, |rgb| {
        std::array::from_fn(|c| {
            let lifted = (rgb[c] + (1.0 - rgb[c]) * lift[c]).clamp(0.0, 1.0);
            lifted.powf(power[c]) * gain[c]
        })
    })
}

#[pyfunction]
fn ops_split_tone(py: Python<'_>, image: &Image, shadows: [f64; 3], highlights: [f64; 3], pivot: f64, transfer: &str) -> PyResult<Image> {
    validate_offsets("shadows", shadows)?;
    validate_offsets("highlights", highlights)?;
    if !(0.0 < pivot && pivot < 1.0) {
        return Err(PyValueError::new_err("pivot must be strictly between 0 and 1"));
    }
    grade(py, image, transfer, |rgb| {
        let [r, g, b] = rgb;
        // Rec.709 luminance, with exact luminance for neutral RGB triples.
        let luma = g + (r - g) * 0.2126 + (b - g) * 0.0722;
        let (t, tint) = if luma < pivot { ((pivot - luma) / pivot, shadows) } else { ((luma - pivot) / (1.0 - pivot), highlights) };
        let weight = t * t * (3.0 - 2.0 * t);
        std::array::from_fn(|c| rgb[c] + tint[c] * weight)
    })
}

fn validate_offsets(name: &str, offsets: [f64; 3]) -> PyResult<()> {
    if offsets.iter().any(|value| !(-1.0..=1.0).contains(value)) {
        return Err(PyValueError::new_err(format!("{name} components must be in [-1, 1]")));
    }
    Ok(())
}

fn grade(py: Python<'_>, image: &Image, transfer: &str, adjust: impl Fn([f64; 3]) -> [f64; 3] + Sync + Ungil) -> PyResult<Image> {
    let srgb = match transfer {
        "srgb" => true,
        "linear" => false,
        _ => return Err(PyValueError::new_err("transfer must be 'srgb' or 'linear'")),
    };
    if !matches!(image.pixel_mode(), PixelMode::Rgb | PixelMode::Rgba) {
        return Err(PyValueError::new_err("color grading requires unsigned RGB or RGBA images"));
    }
    let pixel_bytes = image.raw_bytes_per_pixel();
    let sample_bytes = pixel_bytes / image.pixel_mode().channels();
    let color_bytes = 3 * sample_bytes;
    let maximum = f64::from(samples::maximum(image));
    py.detach(|| {
        let mut pixels = copy(image.raw_data()?)?;
        chunks_mut(&mut pixels, CHUNK_PIXELS * pixel_bytes, |_, chunk| {
            for pixel in chunk.chunks_exact_mut(pixel_bytes) {
                let (color, alpha) = pixel.split_at_mut(color_bytes);
                if !alpha.is_empty() && alpha.iter().all(|&byte| byte == 0) {
                    continue;
                }
                let mut rgb = [0.0; 3];
                for (value, sample) in rgb.iter_mut().zip(color.chunks_exact(sample_bytes)) {
                    let sample = if sample_bytes == 1 { u16::from(sample[0]) } else { u16::from_le_bytes([sample[0], sample[1]]) };
                    let normalized = f64::from(sample) / maximum;
                    *value = if srgb { f64::from(srgb_transfer(normalized as f32, true)) } else { normalized };
                }
                for (sample, value) in color.chunks_exact_mut(sample_bytes).zip(adjust(rgb)) {
                    let clipped = value.clamp(0.0, 1.0);
                    let encoded = if srgb { f64::from(srgb_transfer(clipped as f32, false)) } else { clipped };
                    let mapped = (encoded * maximum).round() as u16;
                    sample.copy_from_slice(&mapped.to_le_bytes()[..sample_bytes]);
                }
            }
        });
        output(image, image.size(), pixels)
    })
}
