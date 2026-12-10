use blanket_core::raster::{Image, PixelMode, alloc_pixels};
use blanket_core::samples::scalar_values;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

mod palettes;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(ops_scientific_color, module)?)
}

#[pyfunction]
fn ops_scientific_color(py: Python<'_>, image: &Image, colormap: &str, vmin: f64, vmax: f64, nan_color: [u8; 3]) -> PyResult<Image> {
    let palette: &[[u8; 3]] = match colormap.to_ascii_lowercase().as_str() {
        "viridis" => &palettes::VIRIDIS,
        "magma" => &palettes::MAGMA,
        "turbo" => &palettes::TURBO,
        "rdbu" => &palettes::RDBU,
        _ => return Err(PyValueError::new_err("unknown scientific colormap")),
    };
    if !vmin.is_finite() || !vmax.is_finite() || vmin >= vmax {
        return Err(PyValueError::new_err("vmin and vmax must be finite and increasing"));
    }
    if image.pixel_mode() == PixelMode::One {
        return Err(PyValueError::new_err("scientific colormaps require F, I, I;16, or L"));
    }
    py.detach(|| {
        let samples = scalar_values(image)?;
        let size = samples.len().checked_mul(3).ok_or_else(|| PyValueError::new_err("image is too large"))?;
        let mut output = alloc_pixels(size)?;
        let last = palette.len() - 1;
        let span = vmax - vmin;
        for (value, pixel) in samples.zip(output.as_chunks_mut::<3>().0) {
            if value.is_nan() {
                pixel.copy_from_slice(&nan_color);
                continue;
            }
            let value = value.clamp(vmin, vmax);
            let normalized = if span.is_finite() { (value - vmin) / span } else { (value * 0.5 - vmin * 0.5) / (vmax * 0.5 - vmin * 0.5) };
            let position = normalized * last as f64;
            let index = position as usize;
            let fraction = position.fract();
            for (channel, out) in pixel.iter_mut().enumerate() {
                let left = f64::from(palette[index][channel]);
                let right = f64::from(palette[(index + 1).min(last)][channel]);
                *out = (left + (right - left) * fraction).round() as u8;
            }
        }
        Image::from_pixels(image.width(), image.height(), PixelMode::Rgb, output, None)
    })
}
