//! Pixel primitives used by the Python ImageOps API.

use std::simd::ToBytes;

use blanket_core::buffers::{buffer, copy_rows, output, reserved_buffer};
use blanket_core::parallel::{CHUNK_PIXELS, chunks_mut, deterministic_seed, min_parallel_bytes, should_parallel};
use blanket_core::raster::{Image, PixelMode, alloc_pixels};
use blanket_histogram::validate_mask;
pub use blanket_histogram::{ops_histogram, wide_histogram};
pub use blanket_image_ops::geometry::{ops_transpose, transpose};
use pyo3::exceptions::{PyIndexError, PyOSError, PyOverflowError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyFloat, PyInt, PyTuple};
use rayon::prelude::*;

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    crate::alignment::register(module)?;
    module.add_function(wrap_pyfunction!(crate::assembly::ops_assemble, module)?)?;
    crate::frequency::register(module)?;
    crate::bit_planes::register(module)?;
    crate::procedural::register(module)?;
    crate::color_grade::register(module)?;
    crate::white_balance::register(module)?;
    crate::color_transfer::register(module)?;
    crate::document::register(module)?;
    crate::segmentation::register(module)?;
    crate::geometry::register(module)?;
    crate::oklab::register(module)?;
    crate::projective::register(module)?;
    crate::scientific_color::register(module)?;
    module.add_function(wrap_pyfunction!(ops_tone_lut, module)?)?;
    module.add_function(wrap_pyfunction!(ops_autocontrast_lut, module)?)?;
    module.add_function(wrap_pyfunction!(ops_color_composite, module)?)?;
    module.add_function(wrap_pyfunction!(ops_lut, module)?)?;
    module.add_function(wrap_pyfunction!(apply_tone_table, module)?)?;
    module.add_function(wrap_pyfunction!(ops_point, module)?)?;
    module.add_function(wrap_pyfunction!(_point_table, module)?)?;
    module.add_function(wrap_pyfunction!(ops_linear_gradient, module)?)?;
    module.add_function(wrap_pyfunction!(wide_histogram, module)?)?;
    module.add_function(wrap_pyfunction!(ops_colorize, module)?)?;
    module.add_function(wrap_pyfunction!(ops_histogram, module)?)?;
    module.add_function(wrap_pyfunction!(ops_equalize, module)?)?;
    module.add_function(wrap_pyfunction!(ops_autocontrast, module)?)?;
    module.add_function(wrap_pyfunction!(ops_colorize_stops, module)?)?;
    module.add_function(wrap_pyfunction!(ops_split, module)?)?;
    module.add_function(wrap_pyfunction!(ops_entropy, module)?)?;
    module.add_function(wrap_pyfunction!(ops_spread, module)?)?;
    module.add_function(wrap_pyfunction!(ops_remap_indices, module)?)?;
    module.add_function(wrap_pyfunction!(ops_xbm_bits, module)?)?;
    module.add_function(wrap_pyfunction!(ops_xbm, module)?)?;
    module.add_function(wrap_pyfunction!(ops_canvas, module)?)?;
    Ok(())
}

#[pyfunction(signature = (operation, value=0.0))]
fn ops_tone_lut<'py>(py: Python<'py>, operation: &str, value: f64) -> PyResult<Bound<'py, PyBytes>> {
    let table: [u8; 256] = match operation {
        "invert" => std::array::from_fn(|v| 255 - v as u8),
        "posterize" => {
            if !(1.0..=8.0).contains(&value) {
                return Err(PyValueError::new_err("bits must be between or equal to 1 and 8"));
            }
            let mask = u8::MAX << (8 - value as u32);
            std::array::from_fn(|v| v as u8 & mask)
        }
        "solarize" => std::array::from_fn(|v| if (v as f64) < value { v as u8 } else { 255 - v as u8 }),
        _ => return Err(PyValueError::new_err("unknown tone operation")),
    };
    Ok(PyBytes::new(py, &table))
}

#[pyfunction]
fn ops_autocontrast_lut<'py>(py: Python<'py>, histogram: Vec<u64>, cutoff: Vec<f64>, ignore: Vec<i64>) -> PyResult<Bound<'py, PyBytes>> {
    let histogram = histogram.as_slice().try_into().map_err(|_| PyValueError::new_err("expected 256 histogram bins"))?;
    Ok(PyBytes::new(py, &autocontrast_lut(histogram, &cutoff, &ignore)?))
}

fn autocontrast_lut(histogram: &[u64; 256], cutoff: &[f64], ignore: &[i64]) -> PyResult<[u8; 256]> {
    let mut counts = histogram.map(i128::from);
    for &value in ignore {
        if !(-256..256).contains(&value) {
            return Err(PyIndexError::new_err("list assignment index out of range"));
        }
        counts[value.rem_euclid(256) as usize] = 0;
    }
    let total: i128 = counts.iter().sum();
    for (tail, &percent) in cutoff.iter().take(2).enumerate() {
        let product = total as f64 * percent;
        // Python's remainder has the divisor's sign.
        let quotient = (product - product.rem_euclid(100.0)) / 100.0;
        let floor = quotient.floor();
        let remaining = floor + f64::from(quotient - floor > 0.5);
        if remaining.is_nan() {
            return Err(PyValueError::new_err("cannot convert float NaN to integer"));
        }
        if !remaining.is_finite() {
            return Err(pyo3::exceptions::PyOverflowError::new_err("cannot convert float infinity to integer"));
        }
        let mut remaining = remaining as i128;
        for offset in 0..256 {
            let index = if tail == 0 { offset } else { 255 - offset };
            let removed = remaining.min(counts[index]);
            counts[index] = counts[index].saturating_sub(removed);
            remaining -= removed;
            if remaining <= 0 {
                break;
            }
        }
    }
    let low = counts.iter().position(|&count| count != 0);
    let high = counts.iter().rposition(|&count| count != 0);
    let table: [u8; 256] = match (low, high) {
        (Some(low), Some(high)) if low < high => {
            let gain = 255.0 / (high - low) as f64;
            let offset = -(low as f64) * gain;
            std::array::from_fn(|value| ((value as f64 * gain + offset) as i64).clamp(0, 255) as u8)
        }
        _ => std::array::from_fn(|value| value as u8),
    };
    Ok(table)
}

#[pyfunction]
#[pyo3(signature = (background, foreground, srgb, blend_mode="normal"))]
fn ops_color_composite(py: Python<'_>, background: &Image, foreground: &Image, srgb: bool, blend_mode: &str) -> PyResult<Image> {
    use blanket_image_ops::float::{self, Transfer};
    let transfer = if srgb { Transfer::Srgb } else { Transfer::Linear };
    let blend_mode = blend_mode.parse()?;
    py.detach(|| float::composite_rgba(background, foreground, transfer, blend_mode))
}

/// Copy complete rows into a reserved, empty image without first zeroing it.

#[pyfunction]
fn ops_split(py: Python<'_>, image: &Image) -> PyResult<Vec<Image>> {
    if image.pixel_mode().is_wide_scalar() && image.pixel_mode().channels() == 1 {
        return image.copy(py).map(|copy| vec![copy]);
    }
    if image.pixel_mode().channels() == 1 {
        return image.getchannel(py, 0).map(|band| vec![band]);
    }
    py.detach(|| {
        let source = image.raw_data()?;
        let channels = image.pixel_mode().channels();
        let sample_bytes = usize::from(image.bit_depth().div_ceil(8));
        let mut bands = (0..channels).map(|_| buffer(image.size(), sample_bytes)).collect::<PyResult<Vec<_>>>()?;
        split_into(source, &mut bands, sample_bytes);
        let finish = |pixels| match sample_bytes {
            4 => Image::from_float_bytes(image.width(), image.height(), pixels),
            2 => Image::from_sample_bytes(image.width(), image.height(), PixelMode::L, pixels, image.bit_depth(), None),
            _ => Image::from_pixels(image.width(), image.height(), PixelMode::L, pixels, None),
        };
        // Only 10- and 12-bit constructors scan each band for out-of-range samples.
        if matches!(image.bit_depth(), 10 | 12) && should_parallel(source.len(), CHUNK_PIXELS * channels * 2, 2 << 20) {
            bands.into_par_iter().map(finish).collect()
        } else {
            bands.into_iter().map(finish).collect()
        }
    })
}

fn split_into(source: &[u8], bands: &mut [Vec<u8>], sample_bytes: usize) {
    let channels = bands.len();
    let chunk = CHUNK_PIXELS * sample_bytes;
    if let [luma, alpha] = bands {
        let split = |offset: usize, luma: &mut [u8], alpha: &mut [u8]| {
            split_bands(&source[offset * 2..(offset + luma.len()) * 2], [luma, alpha]);
        };
        if should_parallel(source.len(), CHUNK_PIXELS * 2, 2 * 1024 * 1024) {
            luma.par_chunks_mut(CHUNK_PIXELS)
                .zip(alpha.par_chunks_mut(CHUNK_PIXELS))
                .enumerate()
                .for_each(|(i, (l, a))| split(i * CHUNK_PIXELS, l, a));
        } else {
            split(0, luma, alpha);
        }
        return;
    }
    let split = |offset: usize, red: &mut [u8], green: &mut [u8], blue: &mut [u8], alpha: Option<&mut [u8]>| {
        let src = &source[offset * channels..(offset + red.len()) * channels];
        if sample_bytes == 4 {
            if let Some(alpha) = alpha {
                split_word_bands(src, [red, green, blue, alpha]);
            } else {
                split_word_bands(src, [red, green, blue]);
            }
        } else if sample_bytes == 2 {
            if let Some(alpha) = alpha {
                split_sample_bands(src, [red, green, blue, alpha]);
            } else {
                split_sample_bands(src, [red, green, blue]);
            }
        } else if let Some(alpha) = alpha {
            split_bands(src, [red, green, blue, alpha]);
        } else {
            split_bands(src, [red, green, blue]);
        }
    };
    // Deinterleave all bands in one source pass and one Rayon dispatch.
    let [red, green, blue, rest @ ..] = bands else { unreachable!() };
    if !should_parallel(source.len(), chunk * channels, 2 * 1024 * 1024) {
        split(0, red, green, blue, rest.first_mut().map(Vec::as_mut_slice));
    } else if let Some(alpha) = rest.first_mut() {
        red.par_chunks_mut(chunk)
            .zip(green.par_chunks_mut(chunk))
            .zip(blue.par_chunks_mut(chunk))
            .zip(alpha.par_chunks_mut(chunk))
            .enumerate()
            .for_each(|(i, (((r, g), b), a))| split(i * chunk, r, g, b, Some(a)));
    } else {
        red.par_chunks_mut(chunk)
            .zip(green.par_chunks_mut(chunk))
            .zip(blue.par_chunks_mut(chunk))
            .enumerate()
            .for_each(|(i, ((r, g), b))| split(i * chunk, r, g, b, None));
    }
}

fn split_bands<const C: usize>(source: &[u8], mut bands: [&mut [u8]; C]) {
    let end = bands[0].len() / 16 * 16;
    for i in (0..end).step_by(16) {
        let values = blanket_core::pixels::load::<C>(&source[i * C..]);
        for (band, value) in bands.iter_mut().zip(values) {
            value.copy_to_slice(&mut band[i..i + 16]);
        }
    }
    for (i, pixel) in source[end * C..].as_chunks::<C>().0.iter().enumerate() {
        for (band, &value) in bands.iter_mut().zip(pixel) {
            band[end + i] = value;
        }
    }
}

fn split_sample_bands<const C: usize>(source: &[u8], mut bands: [&mut [u8]; C]) {
    let end = bands[0].len() / 32 * 32;
    for offset in (0..end).step_by(32) {
        let values = blanket_core::pixels::load_sample_bytes::<C>(&source[offset * C..]);
        for (band, value) in bands.iter_mut().zip(values) {
            blanket_core::pixels::store_sample_bytes::<1>(&mut band[offset..offset + 32], [value]);
        }
    }
    for (i, pixel) in source[end * C..].chunks_exact(C * 2).enumerate() {
        for (channel, band) in bands.iter_mut().enumerate() {
            band[end + i * 2..end + i * 2 + 2].copy_from_slice(&pixel[channel * 2..channel * 2 + 2]);
        }
    }
}

fn split_word_bands<const C: usize>(source: &[u8], mut bands: [&mut [u8]; C]) {
    let end = bands[0].len() / 64 * 64;
    for offset in (0..end).step_by(64) {
        let values = blanket_kernels::pixels::load_word_bytes::<C>(&source[offset * C..]);
        for (band, value) in bands.iter_mut().zip(values) {
            value.to_ne_bytes().copy_to_slice(&mut band[offset..offset + 64]);
        }
    }
    for (i, pixel) in source[end * C..].chunks_exact(C * 4).enumerate() {
        for (band, sample) in bands.iter_mut().zip(pixel.as_chunks::<4>().0) {
            band[end + i * 4..][..4].copy_from_slice(sample);
        }
    }
}

#[pyfunction(signature = (image, mask=None, extrema=None))]
fn ops_entropy(py: Python<'_>, image: &Image, mask: Option<&Image>, extrema: Option<(f64, f64)>) -> PyResult<f64> {
    let bins = if image.bit_depth() == 8 && !image.pixel_mode().is_wide_scalar() {
        ops_histogram(py, image, mask)?
    } else {
        wide_histogram(py, image, mask, extrema)?
    };
    let total = bins.iter().sum::<u64>() as f64;
    if total == 0.0 {
        return Ok(f64::NAN);
    }
    Ok(-bins
        .into_iter()
        .filter(|&n| n != 0)
        .map(|n| {
            let probability = n as f64 / total;
            probability * probability.log2()
        })
        .sum::<f64>())
}

#[pyfunction]
fn ops_spread(py: Python<'_>, image: &Image, distance: i64) -> PyResult<Image> {
    let distance = distance.unsigned_abs().min(u64::from(image.width().max(image.height()))) as i64;
    if distance == 0 || image.width() == 0 || image.height() == 0 || image.size() == (1, 1) {
        return image.copy(py);
    }
    let source = image.raw_data()?;
    let channels = image.raw_bytes_per_pixel();
    let mut state = deterministic_seed()
        .unwrap_or_else(|| std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default().as_nanos() as u64 | 1);
    let mut pixels = reserved_buffer((image.width(), image.height()), channels)?;
    py.detach(|| {
        let spare = &mut pixels.spare_capacity_mut()[..source.len()];
        match channels {
            1 => spread_pixels::<1>(source, spare, image.width() as usize, distance, &mut state),
            2 => spread_pixels::<2>(source, spare, image.width() as usize, distance, &mut state),
            3 => spread_pixels::<3>(source, spare, image.width() as usize, distance, &mut state),
            4 => spread_pixels::<4>(source, spare, image.width() as usize, distance, &mut state),
            6 => spread_pixels::<6>(source, spare, image.width() as usize, distance, &mut state),
            8 => spread_pixels::<8>(source, spare, image.width() as usize, distance, &mut state),
            12 => spread_pixels::<12>(source, spare, image.width() as usize, distance, &mut state),
            16 => spread_pixels::<16>(source, spare, image.width() as usize, distance, &mut state),
            _ => unreachable!("validated pixel layout"),
        }
    });
    // SAFETY: the spread kernel initializes every reserved pixel above.
    unsafe { pixels.set_len(source.len()) };
    output(image, (image.width(), image.height()), pixels)
}

fn spread_pixels<const C: usize>(source: &[u8], output: &mut [std::mem::MaybeUninit<u8>], width: usize, distance: i64, state: &mut u64) {
    let source = source.as_chunks::<C>().0;
    let height = source.len() / width;
    let mut random = || {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state
    };
    for (y, row) in output.chunks_exact_mut(width * C).enumerate() {
        for (x, pixel) in row.as_chunks_mut::<C>().0.iter_mut().enumerate() {
            let dx = (random() % (2 * distance as u64 + 1)) as i64 - distance;
            let dy = (random() % (2 * distance as u64 + 1)) as i64 - distance;
            let sx = (x as i64 + dx).clamp(0, width as i64 - 1) as usize;
            let sy = (y as i64 + dy).clamp(0, height as i64 - 1) as usize;
            *pixel = source[sy * width + sx].map(std::mem::MaybeUninit::new);
        }
    }
}

#[pyfunction]
fn ops_remap_indices(py: Python<'_>, image: &Image, mapping: Vec<u8>) -> PyResult<Image> {
    py.detach(|| remap_indices(image, &mapping))
}

fn remap_indices(image: &Image, mapping: &[u8]) -> PyResult<Image> {
    if image.pixel_mode() != PixelMode::L || mapping.len() != 256 {
        return Err(PyValueError::new_err("invalid palette remapping"));
    }
    let source = image.pixel_data()?;
    let mut pixels = buffer((image.width(), image.height()), 1)?;
    apply_lut::<1>(source, &mut pixels, mapping);
    Image::from_pixels(image.width(), image.height(), PixelMode::L, pixels, None)
}

#[pyfunction]
fn ops_xbm_bits(image: &Image) -> PyResult<Vec<u8>> {
    if image.pixel_mode() != PixelMode::One {
        return Err(PyValueError::new_err("not a bitmap"));
    }
    let source = image.pixel_data()?;
    let width = image.width() as usize;
    let mut result = blanket_core::raster::pack_bilevel(source, width, image.height() as usize);
    for value in &mut result {
        *value = value.reverse_bits();
    }
    Ok(result)
}

#[pyfunction]
fn ops_xbm<'py>(py: Python<'py>, image: &Image, name: &str) -> PyResult<Bound<'py, PyBytes>> {
    if image.pixel_mode() != PixelMode::One {
        return Err(PyValueError::new_err("not a bitmap"));
    }
    let pixels = image.pixel_data()?;
    let width = image.width() as usize;
    let row_bytes = width.div_ceil(8);
    let header = format!("#define {name}_width {}\n#define {name}_height {}\nstatic char {name}_bits[] = {{\n", image.width(), image.height());
    let body_len = (row_bytes * image.height() as usize).checked_mul(5).map(|len| len.max(1));
    let len = body_len.and_then(|body| body.checked_add(header.len() + 2)).ok_or_else(|| PyOverflowError::new_err("XBM output is too large"))?;
    PyBytes::new_with(py, len, |output| {
        let (prefix, rest) = output.split_at_mut(header.len());
        prefix.copy_from_slice(header.as_bytes());
        let (body, suffix) = rest.split_at_mut(rest.len() - 2);
        suffix.copy_from_slice(b"};");
        if !pixels.is_empty() {
            py.detach(|| write_xbm_rows(pixels, width, body.as_chunks_mut::<5>().0));
        }
        body[body.len() - 1] = b'\n';
        Ok(())
    })
}

fn write_xbm_rows(pixels: &[u8], width: usize, blocks: &mut [[u8; 5]]) {
    // The packing kernel emits the most significant bit first. XBM reverses it.
    const TOKENS: [[u8; 5]; 256] = {
        let hex = b"0123456789abcdef";
        let mut tokens = [[0; 5]; 256];
        let mut i = 0;
        while i < tokens.len() {
            let v = (i as u8).reverse_bits() as usize;
            tokens[i] = [b'0', b'x', hex[v >> 4], hex[v & 15], b','];
            i += 1;
        }
        tokens
    };
    let row_bytes = width.div_ceil(8);
    let rows_per_chunk = (CHUNK_PIXELS / row_bytes).max(1);
    blanket_core::parallel::chunks_mut_above(blocks, rows_per_chunk * row_bytes, min_parallel_bytes(), |chunk, rows| {
        let mut packed = [0; 256];
        for (i, row) in rows.chunks_exact_mut(row_bytes).enumerate() {
            let start = (chunk * rows_per_chunk + i) * width;
            for (src, dst) in pixels[start..start + width].chunks(256 * 8).zip(row.chunks_mut(256)) {
                blanket_core::pixels::pack_bilevel::<false>(src, &mut packed[..dst.len()]);
                for (block, &byte) in dst.iter_mut().zip(&packed) {
                    *block = TOKENS[usize::from(byte)];
                }
            }
        }
    });
}

#[pyfunction(signature = (image, values, key=None))]
fn ops_point(py: Python<'_>, image: &Image, values: &Bound<'_, PyAny>, key: Option<Vec<u8>>) -> PyResult<(Image, Option<Vec<u8>>)> {
    apply_tone_table(py, image, _point_table(values)?, key)
}

#[pyfunction]
fn _point_table(values: &Bound<'_, PyAny>) -> PyResult<Vec<u8>> {
    if let Ok(tuple) = values.cast_exact::<PyTuple>() {
        return tuple.iter_borrowed().map(|value| point_sample(&value)).collect();
    }
    values.extract::<Vec<Bound<'_, PyAny>>>()?.iter().map(point_sample).collect()
}

fn point_sample(value: &Bound<'_, PyAny>) -> PyResult<u8> {
    if value.is_exact_instance_of::<PyFloat>() {
        let value = value.extract::<f64>()?;
        if value.is_nan() {
            return Err(PyValueError::new_err("cannot convert float NaN to integer"));
        }
        if !value.is_finite() {
            return Err(PyOverflowError::new_err("cannot convert float infinity to integer"));
        }
        return Ok(value.round_ties_even().clamp(0.0, 255.0) as u8);
    }
    let rounded;
    let value = if value.is_exact_instance_of::<PyInt>() {
        if let Ok(number) = value.extract::<i64>() {
            return Ok(number.clamp(0, 255) as u8);
        }
        // Arbitrarily large Python integers still saturate.
        value
    } else {
        rounded = value.call_method0("__round__")?;
        &rounded
    };
    if value.lt(0)? {
        Ok(0)
    } else if value.gt(255)? {
        Ok(255)
    } else {
        value.extract()
    }
}

#[pyfunction]
fn ops_lut(py: Python<'_>, image: &Image, lut: Vec<u8>) -> PyResult<Image> {
    let source = image.pixel_data()?;
    let channels = image.pixel_mode().channels();
    if lut.len() != 256 && lut.len() != 256 * channels {
        return Err(PyValueError::new_err("wrong number of lut entries"));
    }
    const IDENTITY: [u8; 256] = {
        let mut table = [0; 256];
        let mut i = 0;
        while i < table.len() {
            table[i] = i as u8;
            i += 1;
        }
        table
    };
    if lut.as_chunks::<256>().0.iter().all(|table| *table == IDENTITY) {
        return image.copy(py);
    }
    if lut.len() == 256 {
        let xor = lut[0];
        let mask = lut[255] ^ xor;
        if lut.iter().enumerate().all(|(value, &mapped)| mapped == (value as u8 & mask) ^ xor) {
            let mut pixels = reserved_buffer((image.width(), image.height()), channels)?;
            let len = source.len();
            const CHUNK: usize = 256 * 1024;
            py.detach(|| {
                blanket_core::parallel::chunks_mut_above(&mut pixels.spare_capacity_mut()[..len], CHUNK, 16 << 20, |chunk, dst| {
                    for (dst, &value) in dst.iter_mut().zip(&source[chunk * CHUNK..]) {
                        dst.write((value & mask) ^ xor);
                    }
                });
            });
            // SAFETY: Each disjoint partition initialized every reserved byte in its span.
            unsafe { pixels.set_len(len) };
            return output(image, (image.width(), image.height()), pixels);
        }
    }
    let mut pixels = buffer((image.width(), image.height()), channels)?;
    py.detach(|| match image.pixel_mode() {
        PixelMode::One | PixelMode::L => apply_lut::<1>(source, &mut pixels, &lut),
        PixelMode::La | PixelMode::PremulLa | PixelMode::Pa => apply_lut::<2>(source, &mut pixels, &lut),
        PixelMode::Rgb | PixelMode::Hsv | PixelMode::YCbCr | PixelMode::Lab => apply_lut::<3>(source, &mut pixels, &lut),
        PixelMode::Rgba | PixelMode::PremulRgba | PixelMode::Rgbx | PixelMode::Cmyk => apply_lut::<4>(source, &mut pixels, &lut),
        _ => unreachable!(),
    });
    output(image, (image.width(), image.height()), pixels)
}

fn apply_lut<const C: usize>(source: &[u8], output: &mut [u8], lut: &[u8]) {
    chunks_mut(output, CHUNK_PIXELS * C, |i, dst| {
        let start = i * CHUNK_PIXELS * C;
        crate::ops_simd::lut::<C>(&source[start..start + dst.len()], dst, lut);
    });
}

fn check_tone_mode(image: &Image) -> PyResult<()> {
    if !matches!(image.pixel_mode(), PixelMode::L | PixelMode::Rgb) {
        return Err(PyOSError::new_err(format!("not supported for mode {}", image.pixel_mode().as_str())));
    }
    Ok(())
}

#[pyfunction(name = "ops_apply_tone_table", signature = (image, table, key=None))]
fn apply_tone_table(py: Python<'_>, image: &Image, table: Vec<u8>, key: Option<Vec<u8>>) -> PyResult<(Image, Option<Vec<u8>>)> {
    let mapped = if let Some(key) = key {
        let channels = image.pixel_mode().channels();
        if key.len() != channels {
            return Err(PyValueError::new_err("transparency key does not match the image mode"));
        }
        if table.len() != 256 && table.len() != 256 * channels {
            return Err(PyValueError::new_err("wrong number of lut entries"));
        }
        let stride = if table.len() == 256 { 0 } else { 256 };
        Some(key.into_iter().enumerate().map(|(channel, sample)| table[channel * stride + usize::from(sample)]).collect())
    } else {
        None
    };
    Ok((ops_lut(py, image, table)?, mapped))
}

#[pyfunction(signature = (image, mask, key=None))]
fn ops_equalize(py: Python<'_>, image: &Image, mask: Option<&Image>, key: Option<Vec<u8>>) -> PyResult<(Image, Option<Vec<u8>>)> {
    let bins = ops_histogram(py, image, mask)?;
    check_tone_mode(image)?;
    let mut table = Vec::with_capacity(bins.len());
    for counts in bins.as_chunks::<256>().0 {
        let total = counts.iter().sum::<u64>();
        let last = counts.iter().rfind(|&&count| count != 0).copied().unwrap_or(0);
        let step = (total - last) / 255;
        if step == 0 {
            table.extend(0..=255);
        } else {
            let mut cumulative = step / 2;
            for &count in counts {
                table.push((cumulative / step).min(255) as u8);
                cumulative += count;
            }
        }
    }
    apply_tone_table(py, image, table, key)
}

#[pyfunction(signature = (image, histogram_image, mask, cutoff, ignore, preserve_tone=false, key=None))]
fn ops_autocontrast(
    py: Python<'_>, image: &Image, histogram_image: &Image, mask: Option<&Image>, cutoff: [f64; 2], ignore: Vec<i64>, preserve_tone: bool,
    key: Option<Vec<u8>>,
) -> PyResult<(Image, Option<Vec<u8>>)> {
    let bins = if preserve_tone && histogram_image.pixel_mode() == PixelMode::Rgb {
        let source = histogram_image.pixel_data()?;
        let mask = validate_mask(mask, histogram_image)?;
        py.detach(|| luminance_histogram(source, mask))
    } else {
        ops_histogram(py, histogram_image, mask)?
    };
    check_tone_mode(image)?;
    if cutoff.iter().any(|&value| !(0.0..=100.0).contains(&value)) {
        return Err(PyValueError::new_err("cutoff must be between 0 and 100"));
    }
    let mut table = Vec::with_capacity(bins.len());
    for counts in bins.as_chunks::<256>().0 {
        table.extend(autocontrast_lut(counts, &cutoff, &ignore)?);
    }
    apply_tone_table(py, image, table, key)
}

fn luminance_histogram(source: &[u8], mask: Option<&[u8]>) -> Vec<u64> {
    use std::simd::num::SimdUint;
    let count = |start: usize, source: &[u8]| {
        let mut bins = [0_u64; 256];
        let end = source.len() / 48 * 48;
        for i in (0..end).step_by(48) {
            let [r, g, b] = blanket_core::pixels::load::<3>(&source[i..]);
            let values = blanket_core::color::luminance_simd(r.cast(), g.cast(), b.cast()).to_array();
            for (lane, value) in values.into_iter().enumerate() {
                if mask.is_none_or(|mask| mask[start + i / 3 + lane] != 0) {
                    bins[value as usize] += 1;
                }
            }
        }
        for (i, pixel) in source[end..].as_chunks::<3>().0.iter().enumerate() {
            if mask.is_none_or(|mask| mask[start + end / 3 + i] != 0) {
                bins[usize::from(blanket_convert_kernels::simd::pillow_luma(pixel[0], pixel[1], pixel[2]))] += 1;
            }
        }
        bins
    };
    let bins = if should_parallel(source.len(), CHUNK_PIXELS * 3, min_parallel_bytes()) {
        source.par_chunks(CHUNK_PIXELS * 3).enumerate().map(|(i, source)| count(i * CHUNK_PIXELS, source)).reduce(
            || [0; 256],
            |mut total, bins| {
                for (total, value) in total.iter_mut().zip(bins) {
                    *total += value;
                }
                total
            },
        )
    } else {
        count(0, source)
    };
    bins.into()
}

#[pyfunction]
#[pyo3(signature = (image, stops, transparency=None))]
fn ops_colorize_stops(py: Python<'_>, image: &Image, stops: Vec<(usize, [u8; 3])>, transparency: Option<u8>) -> PyResult<(Image, Option<[u8; 3]>)> {
    if !(2..=3).contains(&stops.len()) || stops.iter().any(|stop| stop.0 > 255) || stops.windows(2).any(|pair| pair[0].0 > pair[1].0) {
        return Err(PyValueError::new_err("invalid colorize stops"));
    }
    let mut table = vec![0; 768];
    for value in 0..256 {
        let right = stops.partition_point(|stop| stop.0 <= value);
        for band in 0..3 {
            table[band * 256 + value] = if right == 0 {
                stops[0].1[band]
            } else if right == stops.len() {
                stops[right - 1].1[band]
            } else {
                let (start, first) = stops[right - 1];
                let (end, last) = stops[right];
                let delta = i32::from(last[band]) - i32::from(first[band]);
                (i32::from(first[band]) + ((value - start) as i32 * delta).div_euclid((end - start) as i32)) as u8
            };
        }
    }
    let key = transparency.map(|sample| std::array::from_fn(|band| table[band * 256 + usize::from(sample)]));
    Ok((ops_colorize(py, image, table)?, key))
}

#[pyfunction]
fn ops_colorize(py: Python<'_>, image: &Image, tables: Vec<u8>) -> PyResult<Image> {
    if image.pixel_mode() != PixelMode::L || tables.len() != 768 {
        return Err(PyValueError::new_err("colorize requires L pixels and three 256-entry tables"));
    }
    let source = image.pixel_data()?;
    let mut output = buffer((image.width(), image.height()), 3)?;
    py.detach(|| {
        chunks_mut(&mut output, CHUNK_PIXELS * 3, |i, dst| {
            let start = i * CHUNK_PIXELS;
            crate::ops_simd::colorize(&source[start..start + dst.len() / 3], dst, &tables);
        })
    });
    Image::from_pixels(image.width(), image.height(), PixelMode::Rgb, output, None)
}

#[pyfunction]
fn ops_linear_gradient(mode: &str) -> PyResult<Image> {
    let mode = PixelMode::parse(mode)?;
    match mode {
        PixelMode::L => {
            let mut pixels = alloc_pixels(256 * 256)?;
            for (y, row) in pixels.as_chunks_mut::<256>().0.iter_mut().enumerate() {
                row.fill(y as u8);
            }
            Image::from_pixels(256, 256, mode, pixels, None)
        }
        PixelMode::F => {
            let mut pixels = alloc_pixels(256 * 256 * 4)?;
            for (y, row) in pixels.as_chunks_mut::<1024>().0.iter_mut().enumerate() {
                row.as_chunks_mut::<4>().0.fill((y as f32).to_le_bytes());
            }
            Image::from_float_bytes(256, 256, pixels)
        }
        _ => Err(PyValueError::new_err("image has wrong mode")),
    }
}

pub(crate) fn canvas_fill(image: &Image, fill: Vec<i64>) -> PyResult<Vec<u8>> {
    if fill.len() != image.pixel_mode().channels() * if image.pixel_mode().is_float() { 4 } else { 1 } {
        return Err(PyValueError::new_err("invalid fill color"));
    }
    let fill = if image.pixel_mode().is_integer() {
        match image.pixel_mode() {
            PixelMode::I => (fill[0] as i32).to_le_bytes().to_vec(),
            mode if mode.is_big_endian() => (fill[0] as u16).to_be_bytes().to_vec(),
            _ => (fill[0] as u16).to_le_bytes().to_vec(),
        }
    } else if !image.pixel_mode().is_float() && image.bit_depth() > 8 {
        let maximum = (1_i64 << image.bit_depth()) - 1;
        if fill.iter().any(|value| !(0..=maximum).contains(value)) {
            return Err(PyValueError::new_err("invalid fill color"));
        }
        fill.into_iter().flat_map(|value| (value as u16).to_le_bytes()).collect()
    } else {
        fill.into_iter().map(u8::try_from).collect::<Result<Vec<_>, _>>().map_err(|_| PyValueError::new_err("invalid fill color"))?
    };
    Ok(fill)
}

/// Place the source on a filled canvas. Negative offsets clip the source.
#[pyfunction]
pub(crate) fn ops_canvas(py: Python<'_>, image: &Image, size: (u32, u32), offset: (i64, i64), fill: Vec<i64>) -> PyResult<Image> {
    let source = image.raw_data()?;
    let fill = canvas_fill(image, fill)?;
    if offset == (0, 0) && size == image.size() {
        return image.copy(py);
    }
    let channels = image.raw_bytes_per_pixel();
    if offset.0 <= 0
        && offset.1 <= 0
        && offset.0.saturating_add(i64::from(image.width())) >= i64::from(size.0)
        && offset.1.saturating_add(i64::from(image.height())) >= i64::from(size.1)
    {
        // An interior crop writes every byte directly into reserved storage.
        let mut pixels = reserved_buffer(size, channels)?;
        py.detach(|| {
            let row_bytes = size.0 as usize * channels;
            copy_rows(&mut pixels, row_bytes, size.1 as usize, |y| {
                let start = (((y as i64 - offset.1) as usize * image.width() as usize) + (-offset.0) as usize) * channels;
                &source[start..start + row_bytes]
            });
        });
        return output(image, size, pixels);
    }
    let mut pixels = reserved_buffer(size, channels)?;
    py.detach(|| {
        let left = offset.0.max(0).min(i64::from(size.0));
        let right = (offset.0.saturating_add(i64::from(image.width()))).clamp(0, i64::from(size.0));
        let top = offset.1.max(0).min(i64::from(size.1));
        let bottom = (offset.1.saturating_add(i64::from(image.height()))).clamp(0, i64::from(size.1));
        let row_bytes = size.0 as usize * channels;
        let len = row_bytes * size.1 as usize;
        if len == 0 {
            return;
        }
        let border = fill.repeat(size.0 as usize);
        let lo = left as usize * channels;
        let hi = right as usize * channels;
        let spare = &mut pixels.spare_capacity_mut()[..len];
        blanket_core::parallel::chunks_mut_above(spare, row_bytes.saturating_mul(32), 4 << 20, |band, rows| {
            for (i, row) in rows.chunks_exact_mut(row_bytes).enumerate() {
                let y = (band * 32 + i) as i64;
                if y >= top && y < bottom && right > left {
                    let src = ((y - offset.1) as usize * image.width() as usize + (left - offset.0) as usize) * channels;
                    row[..lo].write_copy_of_slice(&border[..lo]);
                    row[lo..hi].write_copy_of_slice(&source[src..src + hi - lo]);
                    row[hi..].write_copy_of_slice(&border[hi..]);
                } else {
                    row.write_copy_of_slice(&border);
                }
            }
        });
        // SAFETY: Each complete row was filled with border and source bytes.
        unsafe { pixels.set_len(len) };
    });
    output(image, size, pixels)
}

/// EXIF orientation numbers also describe all eight rectangular symmetries.
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sample_split_preserves_unaligned_tails_and_guards() {
        fn check<const C: usize>() {
            for width in 0..=65 {
                let source: Vec<u8> = (0..width * C * 2 + 2).map(|i| (i * 53 + i / 7) as u8).collect();
                let mut bands = std::array::from_fn::<_, C, _>(|_| vec![0xa5; width * 2 + 2]);
                let output = bands.each_mut().map(|band| &mut band[1..width * 2 + 1]);
                split_sample_bands(&source[1..width * C * 2 + 1], output);
                for (channel, band) in bands.iter().enumerate() {
                    assert_eq!(band[0], 0xa5);
                    assert_eq!(band[width * 2 + 1], 0xa5);
                    for i in 0..width {
                        assert_eq!(&band[i * 2 + 1..i * 2 + 3], &source[1 + (i * C + channel) * 2..3 + (i * C + channel) * 2]);
                    }
                }
            }
        }
        check::<3>();
        check::<4>();
    }

    #[test]
    fn split_preserves_unaligned_tails_and_guards() {
        fn check<const C: usize>() {
            for width in 0..=65 {
                let source: Vec<u8> = (0..width * C + 2).map(|i| (i * 53 + i / 7) as u8).collect();
                let mut bands = std::array::from_fn::<_, C, _>(|_| vec![0xa5; width + 2]);
                let output = bands.each_mut().map(|band| &mut band[1..width + 1]);
                split_bands(&source[1..width * C + 1], output);
                for (channel, band) in bands.iter().enumerate() {
                    assert_eq!(band[0], 0xa5);
                    assert_eq!(band[width + 1], 0xa5);
                    for i in 0..width {
                        assert_eq!(band[i + 1], source[1 + i * C + channel]);
                    }
                }
            }
        }
        check::<2>();
        check::<3>();
        check::<4>();
    }

    #[test]
    fn transpose_non_square_and_clip_canvas() {
        Python::initialize();
        Python::attach(|py| {
            let image = Image::from_pixels(3, 2, PixelMode::L, vec![1, 2, 3, 4, 5, 6], None).unwrap();
            let rotated = ops_transpose(py, &image, 6).unwrap();
            assert_eq!((rotated.width(), rotated.height()), (2, 3));
            assert_eq!(rotated.pixel_data().unwrap(), [4, 1, 5, 2, 6, 3]);
            let clipped = ops_canvas(py, &image, (3, 3), (-1, 1), vec![9]).unwrap();
            assert_eq!(clipped.pixel_data().unwrap(), [9, 9, 9, 2, 3, 9, 5, 6, 9]);
        });
    }

    #[test]
    fn padded_canvas_handles_partial_final_band() {
        Python::initialize();
        Python::attach(|py| {
            let image = Image::from_pixels(1024, 1024, PixelMode::Rgba, vec![7; 4 << 20], None).unwrap();
            let padded = ops_canvas(py, &image, (1026, 1027), (1, 2), vec![1, 2, 3, 4]).unwrap();
            for (y, row) in padded.pixel_data().unwrap().as_chunks::<{ 1026 * 4 }>().0.iter().enumerate() {
                for (x, pixel) in row.as_chunks::<4>().0.iter().enumerate() {
                    let inside = (2..1026).contains(&y) && (1..1025).contains(&x);
                    assert_eq!(*pixel, if inside { [7; 4] } else { [1, 2, 3, 4] });
                }
            }
        });
    }

    #[test]
    fn integer_canvas_preserves_signed_samples_and_byte_order() {
        Python::initialize();
        Python::attach(|py| {
            for mode in [PixelMode::I, PixelMode::I16, PixelMode::I16L, PixelMode::I16B, PixelMode::I16N] {
                let source = if mode == PixelMode::I {
                    512_i32.to_le_bytes().to_vec()
                } else if mode.is_big_endian() {
                    512_u16.to_be_bytes().to_vec()
                } else {
                    512_u16.to_le_bytes().to_vec()
                };
                let image = Image::from_integer_bytes(1, 1, mode, source.clone()).unwrap();
                for value in [0, 1000, -10, i64::from(i32::MIN), i64::from(i32::MAX)] {
                    let expected = if mode == PixelMode::I {
                        (value as i32).to_le_bytes().to_vec()
                    } else if mode.is_big_endian() {
                        (value as u16).to_be_bytes().to_vec()
                    } else {
                        (value as u16).to_le_bytes().to_vec()
                    };
                    let result = ops_canvas(py, &image, (3, 1), (1, 0), vec![value]).unwrap();
                    assert_eq!(result.pixel_mode(), mode);
                    assert_eq!(result.raw_data().unwrap(), [expected.as_slice(), &source, &expected].concat());
                }
                assert_eq!(image.raw_data().unwrap(), source);
            }
        });
    }

    #[test]
    fn grayscale_reversal_preserves_unaligned_tails_and_guards() {
        for width in [0, 1, 15, 16, 17, 63, 64, 65, 127, 128, 129] {
            for height in [1, 35] {
                for offset in 0..16 {
                    let source: Vec<u8> = (0..offset + width * height).map(|i| (i * 37 + 113) as u8).collect();
                    let mut spare = vec![std::mem::MaybeUninit::new(93); offset + width + 16];
                    crate::ops_simd::reverse_gray(&source[offset..offset + width], &mut spare[offset..offset + width]);
                    // SAFETY: the whole buffer was initialized before the call.
                    let actual: Vec<_> = spare.into_iter().map(|v| unsafe { v.assume_init() }).collect();
                    assert_eq!(&actual[offset..offset + width], source[offset..offset + width].iter().rev().copied().collect::<Vec<_>>());
                    assert!(actual[..offset].iter().all(|&v| v == 93));
                    assert!(actual[offset + width..].iter().all(|&v| v == 93));
                    for orientation in [2, 3] {
                        let mut output = vec![93; offset + width * height + 16];
                        transpose::<1>(&source[offset..], &mut output[offset..offset + width * height], width, height, orientation);
                        for y in 0..height {
                            let sy = if orientation == 3 { height - 1 - y } else { y };
                            for x in 0..width {
                                assert_eq!(output[offset + y * width + x], source[offset + sy * width + width - 1 - x]);
                            }
                        }
                        assert!(output[..offset].iter().all(|&v| v == 93));
                        assert!(output[offset + width * height..].iter().all(|&v| v == 93));
                    }
                }
            }
        }
    }

    #[test]
    fn rgb_transpose_preserves_parallel_bands_and_partial_tiles() {
        for threads in [1, 4] {
            rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap().install(|| {
                let (width, height) = (517, 263);
                let count = width * height * 3;
                let source: Vec<_> = (0..count + 1).map(|i| (i * 137 + i / 7) as u8).collect();
                for orientation in 5..=8 {
                    let mut output = vec![173; count + 2];
                    transpose::<3>(&source[1..], &mut output[1..count + 1], width, height, orientation);
                    for y in 0..width {
                        for x in 0..height {
                            let sx = if orientation == 7 || orientation == 8 { width - 1 - y } else { y };
                            let sy = if orientation == 6 || orientation == 7 { height - 1 - x } else { x };
                            let start = 1 + (sy * width + sx) * 3;
                            let dest = 1 + (y * height + x) * 3;
                            assert_eq!(&output[dest..dest + 3], &source[start..start + 3]);
                        }
                    }
                    assert_eq!((output[0], output[count + 1]), (173, 173));
                }
            });
        }
    }

    #[test]
    fn tiled_transpose_preserves_unaligned_pixels_edges_and_guards() {
        fn check<const C: usize>() {
            for (w, h) in [(1, 1), (1, 33), (33, 1), (17, 31), (32, 32), (33, 65), (67, 35)] {
                for orientation in 5..=8 {
                    for offset in 0..16 {
                        let source: Vec<u8> = (0..offset + w * h * C).map(|i| (i * 37 + 113) as u8).collect();
                        let mut output = vec![0xa5; offset + w * h * C + 16];
                        transpose::<C>(&source[offset..], &mut output[offset..offset + w * h * C], w, h, orientation);
                        assert!(output[..offset].iter().all(|&v| v == 0xa5));
                        assert!(output[offset + w * h * C..].iter().all(|&v| v == 0xa5));
                        for y in 0..w {
                            for x in 0..h {
                                let sy = if orientation == 6 || orientation == 7 { h - 1 - x } else { x };
                                let sx = if orientation == 7 || orientation == 8 { w - 1 - y } else { y };
                                let src = offset + (sy * w + sx) * C;
                                let dst = offset + (y * h + x) * C;
                                assert_eq!(output[dst..dst + C], source[src..src + C]);
                            }
                        }
                    }
                }
            }
        }
        check::<1>();
        check::<2>();
        check::<3>();
        check::<4>();
        check::<6>();
        check::<8>();
    }

    #[test]
    fn spread_keeps_pixel_values_and_zero_distance_copies() {
        Python::initialize();
        Python::attach(|py| {
            let image = Image::from_pixels(3, 2, PixelMode::Rgb, (0..18).collect(), None).unwrap();
            assert_eq!(ops_spread(py, &image, 0).unwrap().pixel_data().unwrap(), image.pixel_data().unwrap());
            let spread = ops_spread(py, &image, 2).unwrap();
            assert_eq!((spread.width(), spread.height(), spread.pixel_mode()), (3, 2, PixelMode::Rgb));
            for pixel in spread.pixel_data().unwrap().as_chunks::<3>().0 {
                assert!(image.pixel_data().unwrap().as_chunks::<3>().0.contains(pixel));
            }
        });
    }

    #[test]
    fn spread_initializes_complete_pixels_without_touching_guards() {
        fn check<const C: usize>() {
            for width in [1, 3, 17] {
                for height in [1, 5] {
                    let input: Vec<u8> = (0..width * height * C + 3).map(|i| (i * 73 + i / 7) as u8).collect();
                    let source = &input[3..];
                    for distance in [1, 2, 30] {
                        let mut state = 0x1234_5678_u64;
                        let mut reference_state = state;
                        let mut random = || {
                            reference_state ^= reference_state << 13;
                            reference_state ^= reference_state >> 7;
                            reference_state ^= reference_state << 17;
                            reference_state
                        };
                        let mut expected = Vec::new();
                        for y in 0..height {
                            for x in 0..width {
                                let dx = (random() % (distance as u64 * 2 + 1)) as i64 - distance;
                                let dy = (random() % (distance as u64 * 2 + 1)) as i64 - distance;
                                let sx = (x as i64 + dx).clamp(0, width as i64 - 1) as usize;
                                let sy = (y as i64 + dy).clamp(0, height as i64 - 1) as usize;
                                let offset = (sy * width + sx) * C;
                                expected.extend_from_slice(&source[offset..offset + C]);
                            }
                        }
                        let mut actual = vec![std::mem::MaybeUninit::new(93); source.len() + 8];
                        spread_pixels::<C>(source, &mut actual[3..3 + source.len()], width, distance, &mut state);
                        // SAFETY: the whole buffer was initialized before the call.
                        let actual: Vec<_> = actual.into_iter().map(|value| unsafe { value.assume_init() }).collect();
                        assert_eq!(&actual[..3], &[93; 3]);
                        assert_eq!(&actual[3..3 + source.len()], expected);
                        assert_eq!(&actual[3 + source.len()..], &[93; 5]);
                        assert_eq!(state, reference_state);
                    }
                }
            }
        }
        check::<1>();
        check::<2>();
        check::<3>();
        check::<4>();
        check::<6>();
        check::<8>();
    }

    #[test]
    fn entropy_accepts_wide_samples_and_mask() {
        Python::initialize();
        Python::attach(|py| {
            let image = Image::from_integer_bytes(4, 1, PixelMode::I16, vec![0, 0, 0, 1, 0, 2, 0, 3]).unwrap();
            assert_eq!(ops_entropy(py, &image, None, None).unwrap(), 2.0);
            let mask = Image::from_pixels(4, 1, PixelMode::L, vec![1, 0, 1, 0], None).unwrap();
            assert_eq!(ops_entropy(py, &image, Some(&mask), Some((0.0, 512.0))).unwrap(), 1.0);
        });
    }

    #[test]
    fn remap_indices_and_pack_xbm_rows() {
        let indexed = Image::from_pixels(3, 1, PixelMode::L, vec![0, 1, 2], None).unwrap();
        let mut mapping: Vec<u8> = (0..=255).collect();
        mapping[..3].copy_from_slice(&[1, 2, 0]);
        assert_eq!(remap_indices(&indexed, &mapping).unwrap().pixel_data().unwrap(), [1, 2, 0]);
        for length in [0, 15, 16, 17, CHUNK_PIXELS * 3 + 7] {
            let source: Vec<_> = (0..length).map(|i| (i * 73) as u8).collect();
            let expected: Vec<_> = source.iter().map(|&value| mapping[value as usize]).collect();
            let indexed = Image::from_pixels(length as u32, 1, PixelMode::L, source, None).unwrap();
            assert_eq!(remap_indices(&indexed, &mapping).unwrap().pixel_data().unwrap(), expected);
        }
        let bitmap = Image::from_pixels(9, 2, PixelMode::One, vec![255, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255], None).unwrap();
        assert_eq!(ops_xbm_bits(&bitmap).unwrap(), [0x81, 0, 0, 1]);
    }
}
