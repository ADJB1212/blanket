use std::simd::cmp::SimdOrd;
use std::simd::num::{SimdFloat, SimdUint};
use std::simd::{Select, Simd, StdFloat};

use blanket_core::pixels::store;
use blanket_core::raster::{Image, PixelMode, alloc_pixels};
use blanket_core::samples::SampleReader;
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
        let samples = SampleReader::scalar(image)?;
        let size = samples.sample_count().checked_mul(3).ok_or_else(|| PyValueError::new_err("image is too large"))?;
        let mut output = alloc_pixels(size)?;
        let last = palette.len() - 1;
        let span = vmax - vmin;
        let packed: [u32; 256] = std::array::from_fn(|i| {
            let [r, g, b] = palette[i.min(last)];
            u32::from_le_bytes([r, g, b, 0])
        });
        let (blocks, tail) = output.as_chunks_mut::<48>();
        for (i, block) in blocks.iter_mut().enumerate() {
            let values = samples.band_f64(i * 16, 0);
            let nan = values.is_nan();
            let value = values.simd_clamp(Simd::splat(vmin), Simd::splat(vmax));
            let normalized = if span.is_finite() {
                (value - Simd::splat(vmin)) / Simd::splat(span)
            } else {
                (value * Simd::splat(0.5) - Simd::splat(vmin * 0.5)) / Simd::splat(vmax * 0.5 - vmin * 0.5)
            };
            let position = normalized * Simd::splat(last as f64);
            let index = position.cast::<usize>();
            let fraction = position - index.cast::<f64>();
            let left = Simd::<u32, 16>::gather_or_default(&packed, index);
            let right = Simd::gather_or_default(&packed, (index + Simd::splat(1)).simd_min(Simd::splat(last)));
            let rgb = std::array::from_fn(|channel| {
                let unpack = |rgb: Simd<u32, 16>| ((rgb >> (channel as u32 * 8)) & Simd::splat(255)).cast::<f64>();
                let left = unpack(left);
                let right = unpack(right);
                nan.select(Simd::splat(f64::from(nan_color[channel])), left + (right - left) * fraction).round().cast()
            });
            store::<3>(block, rgb);
        }
        for (i, pixel) in tail.as_chunks_mut::<3>().0.iter_mut().enumerate() {
            let value = samples.get_f64(blocks.len() * 16 + i);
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
