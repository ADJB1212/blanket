use blanket_core::{Image, PixelMode, samples};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

type Counts = Vec<Vec<u64>>;
type Range = (f64, f64);
type Ranges = (Range, Range);

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(stat_histogram2d, module)?)?;
    module.add_function(wrap_pyfunction!(stat_rgb_parade, module)?)?;
    module.add_function(wrap_pyfunction!(stat_vectorscope, module)?)
}

fn counts(columns: usize, rows: usize, panels: usize) -> PyResult<Counts> {
    if columns == 0 || rows == 0 || columns.saturating_mul(rows).saturating_mul(panels) > 1_048_576 {
        return Err(PyValueError::new_err("scope dimensions must be positive and total at most 1048576 bins"));
    }
    Ok(vec![vec![0; columns]; rows])
}

fn sample_range(image: &Image, range: Option<Range>) -> PyResult<Range> {
    let (low, high) = match range {
        Some(range) => range,
        None if matches!(image.pixel_mode(), PixelMode::I | PixelMode::F) => {
            return Err(PyValueError::new_err("I and F bands require explicit histogram ranges"));
        }
        None if image.pixel_mode() == PixelMode::One => (0., 255.),
        None => (0., f64::from(samples::maximum(image))),
    };
    if !low.is_finite() || !high.is_finite() || low >= high {
        return Err(PyValueError::new_err("histogram ranges must be finite and increasing"));
    }
    Ok((low, high))
}

fn bin(value: f64, (low, high): Range, bins: usize) -> Option<usize> {
    if !(low..=high).contains(&value) {
        return None;
    }
    let span = high - low;
    let position = if span.is_finite() { (value - low) / span } else { (value * 0.5 - low * 0.5) / (high * 0.5 - low * 0.5) };
    Some(unit_bin(position, bins))
}

fn unit_bin(value: f64, bins: usize) -> usize {
    ((value * bins as f64) as usize).min(bins - 1)
}

#[pyfunction]
fn stat_histogram2d(py: Python<'_>, x: &Image, y: &Image, bins: (usize, usize), ranges: Option<Ranges>) -> PyResult<Counts> {
    if x.size() != y.size() {
        return Err(PyValueError::new_err("histogram bands must have equal sizes"));
    }
    py.detach(|| {
        let xs = samples::scalar_values(x)?;
        let ys = samples::scalar_values(y)?;
        let x_range = sample_range(x, ranges.map(|r| r.0))?;
        let y_range = sample_range(y, ranges.map(|r| r.1))?;
        let mut output = counts(bins.0, bins.1, 1)?;
        for (x, y) in xs.zip(ys) {
            if let (Some(col), Some(row)) = (bin(x, x_range, bins.0), bin(y, y_range, bins.1)) {
                output[row][col] += 1;
            }
        }
        Ok(output)
    })
}

fn rgb_values(image: &Image) -> PyResult<impl Iterator<Item = [f64; 3]> + '_> {
    if !matches!(image.pixel_mode(), PixelMode::Rgb | PixelMode::Rgba) {
        return Err(PyValueError::new_err("scope requires RGB or RGBA"));
    }
    let max = f64::from(samples::maximum(image));
    let wide = image.bit_depth() > 8;
    Ok(image.raw_data()?.chunks_exact(image.raw_bytes_per_pixel()).map(move |p| {
        std::array::from_fn(|i| {
            let value = if wide { u16::from_le_bytes([p[2 * i], p[2 * i + 1]]) } else { u16::from(p[i]) };
            f64::from(value) / max
        })
    }))
}

#[pyfunction]
fn stat_rgb_parade(py: Python<'_>, image: &Image, columns: usize, bins: usize) -> PyResult<[Counts; 3]> {
    py.detach(|| {
        let pixels = rgb_values(image)?;
        let panel = counts(columns, bins, 3)?;
        let mut output = [panel.clone(), panel.clone(), panel];
        let width = image.width() as usize;
        for (i, rgb) in pixels.enumerate() {
            let col = ((i % width) as u64 * columns as u64 / width as u64) as usize;
            for (panel, value) in output.iter_mut().zip(rgb) {
                panel[unit_bin(value, bins)][col] += 1;
            }
        }
        Ok(output)
    })
}

#[pyfunction]
fn stat_vectorscope(py: Python<'_>, image: &Image, bins: usize) -> PyResult<Counts> {
    py.detach(|| {
        let pixels = rgb_values(image)?;
        let mut output = counts(bins, bins, 1)?;
        for [r, g, b] in pixels {
            let luma = 0.299 * r + 0.587 * g + 0.114 * b;
            let cb = 0.5 + (b - luma) / 1.772;
            let cr = 0.5 + (r - luma) / 1.402;
            output[unit_bin(cr, bins)][unit_bin(cb, bins)] += 1;
        }
        Ok(output)
    })
}
