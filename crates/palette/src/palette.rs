//! Small palette kernels. Python owns mutable palette storage and file parsing.

use blanket_core::{Image, PixelMode};
use pyo3::exceptions::{PyIndexError, PyOSError, PyOverflowError, PyValueError, PyZeroDivisionError};
use pyo3::prelude::*;
use pyo3::types::{PyByteArray, PyBytes, PyDict, PyList, PySlice, PyTuple};
use rustc_hash::FxHashSet;

use crate::palette_simd as kernels;

// GIMP gradient segments closer than this use the degenerate-segment path.
const GRADIENT_EPSILON: f64 = 1e-10;

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(palette_colors, module)?)?;
    module.add_function(wrap_pyfunction!(palette_to_pa, module)?)?;
    module.add_function(wrap_pyfunction!(palette_decode, module)?)?;
    module.add_function(wrap_pyfunction!(palette_lut, module)?)?;
    module.add_function(wrap_pyfunction!(palette_ramp, module)?)?;
    module.add_function(wrap_pyfunction!(palette_linear, module)?)?;
    module.add_function(wrap_pyfunction!(palette_gamma, module)?)?;
    module.add_function(wrap_pyfunction!(palette_sepia, module)?)?;
    module.add_function(wrap_pyfunction!(palette_gradient, module)?)?;
    module.add_function(wrap_pyfunction!(palette_save, module)?)?;
    module.add_function(wrap_pyfunction!(palette_format, module)?)?;
    module.add_function(wrap_pyfunction!(palette_channels, module)?)?;
    module.add_function(wrap_pyfunction!(palette_remap, module)?)?;
    module.add_function(wrap_pyfunction!(palette_web, module)?)?;
    Ok(())
}

#[pyfunction]
fn palette_channels<'py>(py: Python<'py>, data: &[u8], source: &str, destination: &str) -> PyResult<Bound<'py, PyList>> {
    match (source, destination) {
        _ if source == destination => PyList::new(py, data.iter().copied()),
        ("RGBA", "RGB") => {
            let length = data.len() - data.len() / 4;
            PyList::new(py, (0..length).map(|i| data[i + i / 3]))
        }
        ("RGB", "RGBA") => {
            if data.len() % 3 != 0 {
                return Err(PyValueError::new_err("invalid RGB palette length"));
            }
            PyList::new(py, data.as_chunks::<3>().0.iter().flat_map(|&[r, g, b]| [r, g, b, 255]))
        }
        _ => Err(PyValueError::new_err("unrecognized raw mode")),
    }
}

#[pyfunction]
fn palette_remap<'py>(py: Python<'py>, entries: &[u8], channels: usize, positions: Vec<u8>) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyBytes>)> {
    if positions.len() > 256 {
        return Err(PyValueError::new_err("palette cannot contain more than 256 entries"));
    }
    if !matches!(channels, 3 | 4)
        || !entries.len().is_multiple_of(channels)
        || positions.iter().any(|&value| usize::from(value) * channels + channels > entries.len())
    {
        return Err(PyValueError::new_err("source palette has too few entries"));
    }
    let mut mapping = [0; 256];
    let palette = PyBytes::new_with(py, positions.len() * channels, |out| {
        for (index, (pixel, &value)) in out.chunks_exact_mut(channels).zip(&positions).enumerate() {
            mapping[usize::from(value)] = index as u8;
            let start = usize::from(value) * channels;
            pixel.copy_from_slice(&entries[start..start + channels]);
        }
        Ok(())
    })?;
    Ok((PyBytes::new(py, &mapping), palette))
}

#[pyfunction]
fn palette_web(py: Python<'_>) -> Bound<'_, PyBytes> {
    // Ten reserved colors precede the 6x6x6 cube, red varying fastest.
    const ENTRIES: [[u8; 3]; 226] = {
        let mut entries = [[0; 3]; 226];
        let mut i = 0;
        while i < 216 {
            entries[10 + i] = [(i % 6) as u8 * 51, (i / 6 % 6) as u8 * 51, (i / 36) as u8 * 51];
            i += 1;
        }
        entries
    };
    PyBytes::new(py, ENTRIES.as_flattened())
}

#[pyfunction]
#[pyo3(signature = (image, alpha=None, table=None))]
fn palette_to_pa(py: Python<'_>, image: &Image, alpha: Option<&Image>, table: Option<Vec<u8>>) -> PyResult<Image> {
    if image.pixel_mode() != PixelMode::L || image.bit_depth() != 8 {
        return Err(PyValueError::new_err("indexed image required"));
    }
    let indices = image.pixel_data()?;
    let alpha = alpha
        .map(|alpha| {
            if !matches!(alpha.pixel_mode(), PixelMode::La | PixelMode::Rgba) || alpha.bit_depth() != 8 || alpha.size() != image.size() {
                return Err(PyValueError::new_err("alpha image has wrong mode or size"));
            }
            Ok((alpha.pixel_data()?, alpha.pixel_mode().channels()))
        })
        .transpose()?;
    let table: [u8; 256] = if let Some(table) = table {
        table.try_into().map_err(|_| PyValueError::new_err("translation table must be 256 characters long"))?
    } else {
        std::array::from_fn(|index| match &image.palette() {
            Some((PixelMode::Rgba, entries)) => entries.get(index * 4 + 3).copied().unwrap_or(255),
            _ => 255,
        })
    };
    py.detach(|| {
        let pixels = pa_pixels(indices, alpha, &table, image.size())?;
        let mut result = Image::from_pixels(image.width(), image.height(), PixelMode::Pa, pixels, None)?;
        result.copy_palette_from(image);
        Ok(result)
    })
}

fn pa_pixels(indices: &[u8], alpha: Option<(&[u8], usize)>, table: &[u8; 256], size: (u32, u32)) -> PyResult<Vec<u8>> {
    let mut output = blanket_core::buffers::reserved_buffer(size, 2)?;
    let length = indices.len() * 2;
    blanket_core::parallel::chunks_mut_above(
        &mut output.spare_capacity_mut()[..length],
        blanket_core::parallel::CHUNK_PIXELS * 2,
        blanket_core::parallel::min_parallel_bytes(),
        |chunk, dst| {
            let start = chunk * blanket_core::parallel::CHUNK_PIXELS;
            for (i, pixel) in dst.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                let index = indices[start + i];
                let alpha = alpha.map_or_else(|| table[usize::from(index)], |(values, channels)| values[(start + i + 1) * channels - 1]);
                pixel.write_copy_of_slice(&[index, alpha]);
            }
        },
    );
    // Each index/alpha pair in the reserved output was initialized above.
    unsafe { output.set_len(length) };
    Ok(output)
}

#[pyfunction]
fn palette_colors<'py>(py: Python<'py>, palette: &Bound<'py, PyAny>, channels: usize) -> PyResult<Bound<'py, PyDict>> {
    if channels == 0 {
        return Err(PyValueError::new_err("range() arg 3 must not be zero"));
    }
    let colors = PyDict::new(py);
    if let Ok(bytes) = palette.cast::<PyBytes>() {
        index_bytes(py, &colors, bytes.as_bytes(), channels)?;
        return Ok(colors);
    }
    if let Ok(bytes) = palette.cast::<PyByteArray>() {
        index_bytes(py, &colors, &bytes.to_vec(), channels)?;
        return Ok(colors);
    }
    for offset in (0..palette.len()?).step_by(channels) {
        let entry = palette.get_item(PySlice::new(py, offset as isize, (offset + channels) as isize, 1))?;
        let values = entry.try_iter()?.collect::<PyResult<Vec<_>>>()?;
        let key = PyTuple::new(py, values)?;
        if !colors.contains(&key)? {
            colors.set_item(key, offset / channels)?;
        }
    }
    Ok(colors)
}

#[pyfunction]
fn palette_lut<'py>(py: Python<'py>, data: &[u8], channels: usize, lut: Vec<u8>) -> PyResult<Bound<'py, PyBytes>> {
    if !matches!(channels, 3 | 4) || !matches!(lut.len(), 256 | 768) {
        return Err(PyValueError::new_err("invalid palette lookup table"));
    }
    PyBytes::new_with(py, data.len() / channels * channels, |output| {
        for (src, dst) in data.chunks_exact(channels).zip(output.chunks_exact_mut(channels)) {
            for c in 0..3 {
                dst[c] = lut[if lut.len() == 256 { usize::from(src[c]) } else { c * 256 + usize::from(src[c]) }];
            }
            if channels == 4 {
                dst[3] = src[3];
            }
        }
        Ok(())
    })
}

#[pyfunction]
fn palette_decode<'py>(py: Python<'py>, mode: &str, rawmode: &str, data: &[u8]) -> PyResult<Bound<'py, PyBytes>> {
    if mode != "RGB" || !matches!(rawmode, "RGB" | "BGR" | "RGB;L") {
        return Err(PyValueError::new_err("unrecognized raw mode"));
    }
    let count = (data.len() / 3).min(256);
    if rawmode == "RGB" {
        return Ok(PyBytes::new(py, &data[..count * 3]));
    }
    let planar = rawmode.ends_with(";L");
    let reverse = rawmode.starts_with("BGR");
    PyBytes::new_with(py, count * 3, |pixels| {
        for (i, pixel) in pixels.as_chunks_mut::<3>().0.iter_mut().enumerate() {
            for (c, value) in pixel.iter_mut().enumerate() {
                let c = if reverse { 2 - c } else { c };
                *value = data[if planar { c * count + i } else { i * 3 + c }];
            }
        }
        Ok(())
    })
}

fn index_bytes(py: Python<'_>, colors: &Bound<'_, PyDict>, data: &[u8], channels: usize) -> PyResult<()> {
    let mut seen = FxHashSet::default();
    seen.reserve(data.len().div_ceil(channels).min(256));
    for (index, entry) in data.chunks(channels).enumerate() {
        if seen.insert(entry) {
            match *entry {
                [r, g, b] => colors.set_item((r, g, b), index)?,
                [r, g, b, a] => colors.set_item((r, g, b, a), index)?,
                _ => colors.set_item(PyTuple::new(py, entry.iter().copied())?, index)?,
            }
        }
    }
    Ok(())
}

#[pyfunction]
fn palette_ramp(channels: usize, reverse: bool) -> Vec<u16> {
    (0..256).flat_map(|value| std::iter::repeat_n(if reverse { 255 - value } else { value }, channels)).collect()
}

#[pyfunction]
fn palette_linear(white: i64) -> Vec<i128> {
    if let Ok(white) = u8::try_from(white) {
        return kernels::linear_lut(white).into_iter().map(i128::from).collect();
    }
    (0..256).map(|value| (i128::from(white) * value).div_euclid(255)).collect()
}

#[pyfunction]
fn palette_gamma(exp: f64) -> Vec<u16> {
    (0..256).map(|value| ((f64::from(value) / 255.0).powf(exp) * 255.0 + 0.5) as u16).collect()
}

#[pyfunction]
fn palette_sepia(white: [i64; 3]) -> Vec<i128> {
    if white.iter().all(|&channel| (0..=255).contains(&channel)) {
        let luts = white.map(|channel| kernels::linear_lut(channel as u8));
        return (0..256).flat_map(|i| luts.each_ref().map(|lut| i128::from(lut[i]))).collect();
    }
    (0..256).flat_map(|value| white.map(|channel| (i128::from(channel) * value).div_euclid(255))).collect()
}

fn linear(middle: f64, position: f64) -> f64 {
    if position <= middle {
        if middle < GRADIENT_EPSILON { 0.0 } else { 0.5 * position / middle }
    } else if 1.0 - middle < GRADIENT_EPSILON {
        1.0
    } else {
        0.5 + 0.5 * (position - middle) / (1.0 - middle)
    }
}

fn blend(kind: usize, middle: f64, position: f64) -> PyResult<f64> {
    let value = linear(middle, position);
    let result = match kind {
        1 => {
            let denominator = middle.max(GRADIENT_EPSILON).ln();
            if denominator == 0.0 {
                return Err(PyZeroDivisionError::new_err("float division by zero"));
            }
            let exponent = 0.5_f64.ln() / denominator;
            if position == 0.0 && exponent < 0.0 {
                return Err(PyZeroDivisionError::new_err("0.0 cannot be raised to a negative power"));
            }
            position.powf(exponent)
        }
        2 => f64::midpoint((-std::f64::consts::PI / 2.0 + std::f64::consts::PI * value).sin(), 1.0),
        3 => (1.0 - (value - 1.0).powi(2)).sqrt(),
        4 => 1.0 - (1.0 - value.powi(2)).sqrt(),
        _ => value,
    };
    if result.is_nan() && matches!(kind, 3 | 4) {
        return Err(PyValueError::new_err("math domain error"));
    }
    Ok(result)
}

fn render_gradient(segments: &[(Vec<f64>, usize)]) -> PyResult<Vec<u8>> {
    let mut result = Vec::with_capacity(1024);
    let mut segment = 0;
    for index in 0..256 {
        let position = f64::from(index) / 255.0;
        let (values, kind) = loop {
            let item = segments.get(segment).ok_or_else(|| PyIndexError::new_err("list index out of range"))?;
            if item.0.len() < 11 {
                return Err(PyIndexError::new_err("list index out of range"));
            }
            if item.0[2] >= position || item.0[2].is_nan() {
                break item;
            }
            segment += 1;
        };
        let width = values[2] - values[0];
        let scale = if width < GRADIENT_EPSILON {
            blend(*kind, 0.5, 0.5)?
        } else {
            blend(*kind, (values[1] - values[0]) / width, (position - values[0]) / width)?
        };
        for channel in 3..7 {
            let value = (255.0 * ((values[channel + 4] - values[channel]) * scale + values[channel]) + 0.5).trunc();
            if value.is_infinite() {
                return Err(PyOverflowError::new_err("cannot convert float infinity to integer"));
            }
            if value.is_nan() {
                return Err(PyValueError::new_err("cannot convert float NaN to integer"));
            }
            result.push(if (0.0..256.0).contains(&value) { value as u8 } else { value.rem_euclid(256.0) as u8 });
        }
    }
    Ok(result)
}

#[pyfunction]
fn palette_gradient(py: Python<'_>, segments: Vec<(Vec<f64>, usize)>) -> PyResult<Bound<'_, PyBytes>> {
    Ok(PyBytes::new(py, &render_gradient(&segments)?))
}

/// Write a 256-entry text palette to a file path.
///
/// The output format matches Pillow's `ImagePalette.save`: a two-line header
/// followed by 256 lines of `index channel0 channel1 …` values. Entries
/// beyond the supplied data are zero-padded; entries beyond 256 are truncated.
#[pyfunction]
fn palette_save(mode: &str, data: &[u8], path: &str) -> PyResult<()> {
    let text = format_palette(mode, data)?;
    std::fs::write(path, text.as_bytes()).map_err(|error| match error.raw_os_error() {
        Some(code) => PyOSError::new_err((code, error.to_string(), path.to_owned())),
        None => PyOSError::new_err(format!("{path}: {error}")),
    })
}

/// Format a 256-entry text palette as a string without writing to disk.
#[pyfunction]
fn palette_format(mode: &str, data: &[u8]) -> PyResult<String> {
    format_palette(mode, data)
}

fn format_palette(mode: &str, data: &[u8]) -> PyResult<String> {
    let channels = mode.len();
    if channels == 0 {
        return Err(PyValueError::new_err("empty palette mode"));
    }
    // Header + 256 entries: each entry is at most "255 255 255 255 255\n" (20 bytes for CMYK).
    let mut buf = String::with_capacity(64 + 256 * (4 + channels * 4));
    use std::fmt::Write;
    writeln!(buf, "# Palette").unwrap();
    writeln!(buf, "# Mode: {mode}").unwrap();
    static DECIMAL: std::sync::LazyLock<[String; 256]> = std::sync::LazyLock::new(|| std::array::from_fn(|i| i.to_string()));
    let decimal = &*DECIMAL;
    for (slot, label) in decimal.iter().enumerate() {
        buf.push_str(label);
        for channel in 0..channels {
            let value = data.get(slot * channels + channel).copied().unwrap_or(0);
            buf.push(' ');
            buf.push_str(&decimal[usize::from(value)]);
        }
        buf.push('\n');
    }
    Ok(buf)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pa_pixels_preserve_indices_alpha_and_partition_tails() {
        let table = std::array::from_fn(|i| 255 - i as u8);
        for count in [0, 1, 15, 16, 17, 16385, 131073] {
            let indices: Vec<_> = (0..count + 3).map(|i| (i * 71) as u8).collect();
            let source = &indices[3..];
            for channels in [0, 2, 4] {
                let alpha: Vec<_> = (0..count * channels + 1).map(|i| (i * 37) as u8).collect();
                let values = if channels == 0 { None } else { Some((&alpha[1..], channels)) };
                let output = pa_pixels(source, values, &table, (count as u32, 1)).unwrap();
                assert_eq!(output.len(), count * 2);
                for (i, pair) in output.as_chunks::<2>().0.iter().enumerate() {
                    let expected = if channels == 0 { table[usize::from(source[i])] } else { alpha[(i + 1) * channels] };
                    assert_eq!(*pair, [source[i], expected]);
                }
            }
        }
    }

    #[test]
    fn ramps_and_luts() {
        assert_eq!(&palette_ramp(4, true)[..8], &[255, 255, 255, 255, 254, 254, 254, 254]);
        assert_eq!(palette_linear(255), (0..256).collect::<Vec<_>>());
        assert_eq!(palette_linear(-1)[1], -1);
        assert_eq!(palette_gamma(1.0), (0..256).collect::<Vec<_>>());
        assert_eq!(&palette_sepia([255, 240, 192])[765..], &[255, 240, 192]);
    }

    #[test]
    fn gradient_endpoints_and_alpha() {
        let values = vec![0.0, 0.5, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
        for kind in 0..5 {
            let result = render_gradient(&[(values.clone(), kind)]).unwrap();
            assert_eq!(result.len(), 1024);
            assert_eq!(&result[..4], &[0; 4]);
            assert_eq!(&result[1020..], &[255; 4]);
        }
    }

    #[test]
    fn format_palette_rgb_header_and_entry_count() {
        let data: Vec<u8> = (0..6).collect(); // 2 RGB entries
        let text = format_palette("RGB", &data).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines[0], "# Palette");
        assert_eq!(lines[1], "# Mode: RGB");
        assert_eq!(lines.len(), 258); // 2 header + 256 entries
        assert_eq!(lines[2], "0 0 1 2");
        assert_eq!(lines[3], "1 3 4 5");
        // Remaining entries are zero-padded.
        assert_eq!(lines[4], "2 0 0 0");
        assert_eq!(lines[257], "255 0 0 0");
    }

    #[test]
    fn format_palette_rgba_pads_and_truncates() {
        // 769 bytes = 192 full RGBA entries + 1 leftover byte; entry 192+ should be 0-padded.
        let data: Vec<u8> = (0..769).map(|i| (i % 256) as u8).collect();
        let text = format_palette("RGBA", &data).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 258);
        assert_eq!(lines[2], "0 0 1 2 3");
        // Entry 192: offset 768, only 1 byte available then 0-padded.
        assert_eq!(lines[2 + 192], "192 0 0 0 0");
    }

    #[test]
    fn format_palette_cmyk() {
        let data = vec![10, 20, 30, 40, 50, 60, 70, 80];
        let text = format_palette("CMYK", &data).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines[1], "# Mode: CMYK");
        assert_eq!(lines[2], "0 10 20 30 40");
        assert_eq!(lines[3], "1 50 60 70 80");
        assert_eq!(lines[4], "2 0 0 0 0");
    }

    #[test]
    fn format_palette_empty_mode_rejected() {
        assert!(format_palette("", &[]).is_err());
    }
}
