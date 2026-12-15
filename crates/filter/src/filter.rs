//! Pillow-compatible filter registration, color LUTs, and band merging.

use blanket_core::parallel::{CHUNK_PIXELS, chunks_mut};
use blanket_core::raster::{Image, PixelMode, alloc_pixels};
use blanket_filter_blur::filter_blur_python;
pub use blanket_filter_blur::{filter_blur, filter_unsharp};
pub use blanket_filter_neighborhood::filter_rank;
use blanket_filter_neighborhood::{filter_kernel, filter_mode};
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::{PyMemoryError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyMemoryView;

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    crate::distance::register(module)?;
    crate::edges::register(module)?;
    crate::features::register(module)?;
    crate::restoration::register(module)?;
    crate::guided::register(module)?;
    crate::non_local::register(module)?;
    crate::fusion::register(module)?;
    crate::repair::register(module)?;
    crate::projections::register(module)?;
    module.add_function(wrap_pyfunction!(filter_kernel, module)?)?;
    module.add_function(wrap_pyfunction!(filter_rank, module)?)?;
    module.add_function(wrap_pyfunction!(filter_mode, module)?)?;
    module.add_function(wrap_pyfunction!(filter_blur_python, module)?)?;
    module.add_function(wrap_pyfunction!(filter_unsharp, module)?)?;
    module.add_function(wrap_pyfunction!(filter_lut, module)?)?;
    module.add_function(wrap_pyfunction!(filter_merge, module)?)?;
    Ok(())
}

// Pillow stores LUT samples as signed 16-bit values with six fractional bits.
const LUT_SAMPLE_BITS: u32 = 6;
const LUT_SAMPLE_SCALE: f32 = (255 << LUT_SAMPLE_BITS) as f32;
// Positions retain 18 fractional bits; interpolation uses the upper 15.
const LUT_POSITION_BITS: u32 = 18;
const LUT_BLEND_BITS: u32 = 15;
const LUT_BLEND_SCALE: i32 = 1 << LUT_BLEND_BITS;

fn lut_values(py: Python<'_>, table: &Bound<'_, PyAny>) -> PyResult<Vec<f32>> {
    if table.is_exact_instance_of::<PyMemoryView>() {
        if let Ok(buffer) = PyBuffer::<f32>::get(table)
            && buffer.dimensions() == 1
        {
            let mut values = vec![0.0; buffer.len_bytes() / 4];
            buffer.copy_to_slice(py, &mut values)?;
            return Ok(values);
        }
        if let Ok(buffer) = PyBuffer::<f64>::get(table)
            && buffer.dimensions() == 1
        {
            let mut values = vec![0.0; buffer.len_bytes() / 8];
            buffer.copy_to_slice(py, &mut values)?;
            return Ok(values.into_iter().map(|v| v as f32).collect());
        }
    }
    table.extract()
}

#[pyfunction]
fn filter_lut(py: Python<'_>, image: &Image, mode: &str, channels: usize, size: (usize, usize, usize), table: &Bound<'_, PyAny>) -> PyResult<Image> {
    let table = lut_values(py, table)?;
    if blanket_core::samples::supported(image) {
        return py.detach(|| crate::lut_samples::lut(image, mode, channels, size, &table));
    }
    let source = image.pixel_data()?;
    let target = PixelMode::parse(mode)?;
    let input_channels = image.pixel_mode().channels();
    let output_channels = target.channels();
    if !(3..=4).contains(&channels)
        || input_channels < 3
        || output_channels < channels
        || (output_channels > channels && output_channels > input_channels)
    {
        return Err(PyValueError::new_err("image has wrong mode"));
    }
    let dimensions = <[_; 3]>::from(size);
    if dimensions.iter().any(|s| !(2..=65).contains(s)) {
        return Err(PyValueError::new_err("Table size in any dimension should be from 2 to 65"));
    }
    if table.len() != channels * size.0 * size.1 * size.2 {
        return Err(PyValueError::new_err("table has wrong number of elements"));
    }
    use std::simd::Simd;
    use std::simd::cmp::SimdOrd;
    use std::simd::num::SimdInt;

    let scales = dimensions.map(|s| ((s - 1) as f64 / 255.0 * f64::from(1 << LUT_POSITION_BITS)) as usize);
    let strides = [1, size.0, size.0 * size.1];
    let positions: [[(usize, i32); 256]; 3] = std::array::from_fn(|c| {
        std::array::from_fn(|value| {
            let position = value * scales[c];
            (
                (position >> LUT_POSITION_BITS) * strides[c],
                ((position & ((1 << LUT_POSITION_BITS) - 1)) >> (LUT_POSITION_BITS - LUT_BLEND_BITS)) as i32,
            )
        })
    });
    let len = (image.width() as usize)
        .checked_mul(image.height() as usize)
        .and_then(|n| n.checked_mul(output_channels))
        .ok_or_else(|| PyMemoryError::new_err("cannot allocate image"))?;
    let mut pixels = alloc_pixels(len)?;
    py.detach(|| {
        let prepared: Vec<_> = table
            .chunks_exact(channels)
            .map(|entry| {
                let mut color = [0_i16; 4];
                for (dst, &sample) in color.iter_mut().zip(entry) {
                    *dst = (sample * LUT_SAMPLE_SCALE).round() as i16;
                }
                Simd::from_array(color)
            })
            .collect();
        let blend = |a: Simd<i32, 4>, b: Simd<i32, 4>, shift: i32| {
            (a * Simd::splat(LUT_BLEND_SCALE - shift) + b * Simd::splat(shift)) >> LUT_BLEND_BITS as i32
        };
        chunks_mut(&mut pixels, CHUNK_PIXELS * output_channels, |chunk, dst| {
            for (i, pixel) in dst.chunks_exact_mut(output_channels).enumerate() {
                let input = &source[(chunk * CHUNK_PIXELS + i) * input_channels..];
                let coordinates = std::array::from_fn::<_, 3, _>(|c| positions[c][usize::from(input[c])]);
                let shifts = coordinates.map(|(_, shift)| shift);
                let index = coordinates.iter().map(|&(offset, _)| offset).sum::<usize>();
                let plane = |base: usize| {
                    let pair = |i: usize| blend(prepared[i].cast(), prepared[i + 1].cast(), shifts[0]);
                    blend(pair(base), pair(base + strides[1]), shifts[1])
                };
                let value = blend(plane(index), plane(index + strides[2]), shifts[2]);
                let rounded = (value + Simd::splat(1 << (LUT_SAMPLE_BITS - 1))) >> LUT_SAMPLE_BITS as i32;
                let color = rounded.simd_clamp(Simd::splat(0), Simd::splat(255)).cast::<u8>().to_array();
                pixel.copy_from_slice(&color[..output_channels]);
                if output_channels > channels {
                    pixel[3] = input[3];
                }
            }
        });
    });
    Image::from_pixels(image.width(), image.height(), target, pixels, None)
}

#[pyfunction]
fn filter_merge(py: Python<'_>, mode: &str, bands: Vec<PyRef<'_, Image>>) -> PyResult<Image> {
    let mode = PixelMode::parse(mode)?;
    if mode.is_wide_scalar() {
        return Err(PyValueError::new_err("cannot merge L bands into a wide pixel mode"));
    }
    if bands.len() != mode.channels() {
        return Err(PyValueError::new_err("wrong number of bands"));
    }
    let (width, height) = (bands[0].width(), bands[0].height());
    if bands.iter().any(|b| b.pixel_mode() != PixelMode::L || b.width() != width || b.height() != height || b.bit_depth() != bands[0].bit_depth()) {
        return Err(PyValueError::new_err("images do not match"));
    }
    if blanket_core::samples::supported(&bands[0]) {
        if mode == PixelMode::L {
            return bands[0].getchannel(py, 0);
        }
        let sources = bands.iter().map(|b| b.raw_data()).collect::<PyResult<Vec<_>>>()?;
        let depth = bands[0].bit_depth();
        return py.detach(|| {
            let pixels = match mode {
                PixelMode::Rgb => merge_samples::<3>(&sources),
                PixelMode::Rgba => merge_samples::<4>(&sources),
                _ => return Err(PyValueError::new_err("this mode requires 8-bit pixels")),
            };
            Image::from_sample_bytes(width, height, mode, pixels, depth, None)
        });
    }
    if matches!(mode, PixelMode::One | PixelMode::L) {
        let mut band = bands[0].getchannel(py, 0)?;
        band.reinterpret_mode(mode)?;
        return Ok(band);
    }
    let sources = bands.iter().map(|b| b.pixel_data()).collect::<PyResult<Vec<_>>>()?;
    let mut pixels = alloc_pixels(sources[0].len().checked_mul(bands.len()).ok_or_else(|| PyMemoryError::new_err("cannot allocate image"))?)?;
    py.detach(|| match mode {
        PixelMode::La | PixelMode::PremulLa | PixelMode::Pa => merge::<2>(&sources, &mut pixels),
        PixelMode::Rgb | PixelMode::Hsv | PixelMode::YCbCr | PixelMode::Lab => merge::<3>(&sources, &mut pixels),
        PixelMode::Rgba | PixelMode::PremulRgba | PixelMode::Rgbx | PixelMode::Cmyk => merge::<4>(&sources, &mut pixels),
        _ => unreachable!(),
    });
    Image::from_pixels(width, height, mode, pixels, None)
}

fn merge_samples<const C: usize>(sources: &[&[u8]]) -> Vec<u8> {
    let mut values = vec![0; sources[0].len() * C];
    const CHUNK: usize = 128 * 1024;
    blanket_core::parallel::chunks_mut_above(&mut values, CHUNK * C * 2, 4 * 1024 * 1024, |chunk, dst| {
        let start = chunk * CHUNK;
        let count = dst.len() / (C * 2);
        let end = count / 16 * 16;
        for i in (0..end).step_by(16) {
            let samples = std::array::from_fn(|c| blanket_core::pixels::load_u16::<false>(&sources[c][(start + i) * 2..]));
            blanket_core::pixels::store_sample_bytes::<C>(&mut dst[i * C * 2..], samples);
        }
        for (i, pixel) in dst[end * C * 2..].chunks_exact_mut(C * 2).enumerate() {
            for (c, sample) in pixel.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                let offset = (start + end + i) * 2;
                sample.copy_from_slice(&sources[c][offset..offset + 2]);
            }
        }
    });
    values
}

fn merge<const C: usize>(sources: &[&[u8]], pixels: &mut [u8]) {
    const CHUNK: usize = 256 * 1024;
    blanket_core::parallel::chunks_mut_above(pixels, CHUNK * C, 4 * 1024 * 1024, |chunk, dst| {
        let start = chunk * CHUNK;
        let dst = dst.as_chunks_mut::<C>().0;
        let bands: [&[u8]; C] = std::array::from_fn(|c| &sources[c][start..start + dst.len()]);
        let offset = blanket_core::pixels::merge(bands, dst);
        for (i, pixel) in dst.iter_mut().enumerate().skip(offset) {
            *pixel = std::array::from_fn(|c| bands[c][i]);
        }
    });
}

#[cfg(test)]
mod tests {
    #[test]
    fn sample_merge_preserves_parallel_boundaries_and_scalar_tails() {
        fn check<const C: usize>() {
            for count in [0, 1, 15, 16, 17, 131073, 1048593] {
                let storage: [Vec<u8>; C] =
                    std::array::from_fn(|c| std::iter::once(0).chain((0..count).flat_map(|i| ((i * 719 + c * 313) as u16).to_le_bytes())).collect());
                let actual = super::merge_samples::<C>(&storage.each_ref().map(|band| &band[1..]));
                assert_eq!(actual.len(), count * C * 2);
                let actual: Vec<u16> = actual.as_chunks::<2>().0.iter().map(|&bytes| u16::from_le_bytes(bytes)).collect();
                for (i, pixel) in actual.as_chunks::<C>().0.iter().enumerate() {
                    assert_eq!(*pixel, std::array::from_fn(|c| (i * 719 + c * 313) as u16));
                }
            }
        }
        check::<3>();
        check::<4>();
    }
}
