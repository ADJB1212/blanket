use std::simd::Simd;
use std::simd::cmp::{SimdOrd, SimdPartialOrd};
use std::simd::num::{SimdFloat, SimdUint};

use blanket_core::pixels::{load, load_sample_bytes};
use blanket_core::samples::SampleReader;
use blanket_core::{Image, PixelMode, samples};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyList;
use rayon::prelude::*;

type Range = (f64, f64);
type Ranges = (Range, Range);

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(stat_histogram2d, module)?)?;
    module.add_function(wrap_pyfunction!(stat_rgb_parade, module)?)?;
    module.add_function(wrap_pyfunction!(stat_vectorscope, module)?)
}

fn cell_count(columns: usize, rows: usize, panels: usize) -> PyResult<usize> {
    if columns == 0 || rows == 0 || columns.saturating_mul(rows).saturating_mul(panels) > 1_048_576 {
        return Err(PyValueError::new_err("scope dimensions must be positive and total at most 1048576 bins"));
    }
    Ok(columns * rows * panels)
}

fn accumulate(cells: usize, count: usize, alignment: usize, fill: impl Fn(std::ops::Range<usize>, &mut [u64]) + Sync) -> Vec<u64> {
    use blanket_core::parallel::{min_parallel_bytes, should_parallel};

    // Limit extra histograms to 8 MiB and amortize merging them over enough pixels.
    let minimum = cells.max(64 * 1024);
    let parts = (count / minimum).clamp(1, 8).min(1 + (1 << 20) / cells);
    let chunk = count.div_ceil(parts).next_multiple_of(alignment);
    let run = |range| {
        let mut output = vec![0; cells];
        fill(range, &mut output);
        output
    };
    if !should_parallel(count, chunk, min_parallel_bytes()) {
        return run(0..count);
    }
    (0..count)
        .into_par_iter()
        .step_by(chunk)
        .map(|start| run(start..count.min(start + chunk)))
        .reduce_with(|mut left, right| {
            for (value, other) in left.iter_mut().zip(right) {
                *value += other;
            }
            left
        })
        .expect("nonempty scope partitions")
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

type Values = Simd<f64, 16>;

#[inline]
fn unit_bins(values: Values, bins: usize) -> Simd<u32, 16> {
    (values * Values::splat(bins as f64)).cast::<u32>().simd_min(Simd::splat(bins as u32 - 1))
}

#[inline]
fn range_bins(values: Values, (low, high): Range, bins: usize, direct: bool) -> (u64, [u32; 16]) {
    if direct {
        return (u64::from(u16::MAX), values.cast::<u32>().to_array());
    }
    let valid = values.simd_ge(Values::splat(low)) & values.simd_le(Values::splat(high));
    let span = high - low;
    let normalized = if span.is_finite() {
        (values - Values::splat(low)) / Values::splat(span)
    } else {
        (values * Values::splat(0.5) - Values::splat(low * 0.5)) / Values::splat(high * 0.5 - low * 0.5)
    };
    (valid.to_bitmask(), unit_bins(normalized, bins).to_array())
}

#[pyfunction]
fn stat_histogram2d<'py>(py: Python<'py>, x: &Image, y: &Image, bins: (usize, usize), ranges: Option<Ranges>) -> PyResult<Bound<'py, PyList>> {
    if x.size() != y.size() {
        return Err(PyValueError::new_err("histogram bands must have equal sizes"));
    }
    let output = py.detach(|| -> PyResult<_> {
        let xs = SampleReader::scalar(x)?;
        let ys = SampleReader::scalar(y)?;
        let x_range = sample_range(x, ranges.map(|r| r.0))?;
        let y_range = sample_range(y, ranges.map(|r| r.1))?;
        let cells = cell_count(bins.0, bins.1, 1)?;
        // Unsigned samples already index the bins when every value has its own bin.
        let x_direct = ranges.is_none() && x_range.1 + 1. == bins.0 as f64;
        let y_direct = ranges.is_none() && y_range.1 + 1. == bins.1 as f64;
        let count = xs.sample_count();
        if x_direct && y_direct && bins == (256, 256) && x.pixel_mode() == PixelMode::L && y.pixel_mode() == PixelMode::L {
            return Ok(accumulate(cells, count, 16, |range, output| {
                for (&col, &row) in xs.bytes()[range.clone()].iter().zip(&ys.bytes()[range]) {
                    output[usize::from(u16::from_le_bytes([col, row]))] += 1;
                }
            }));
        }
        if count >= 4096 && x.pixel_mode() == PixelMode::L && y.pixel_mode() == PixelMode::L && x.bit_depth() == 8 && y.bit_depth() == 8 {
            let cols = std::array::from_fn::<_, 256, _>(|i| bin(i as f64, x_range, bins.0));
            let rows = std::array::from_fn::<_, 256, _>(|i| bin(i as f64, y_range, bins.1).map(|row| row * bins.0));
            return Ok(accumulate(cells, count, 16, |range, output| {
                for (&a, &b) in xs.bytes()[range.clone()].iter().zip(&ys.bytes()[range]) {
                    if let (Some(col), Some(row)) = (cols[usize::from(a)], rows[usize::from(b)]) {
                        output[row + col] += 1;
                    }
                }
            }));
        }
        Ok(accumulate(cells, count, 16, |range, output| {
            let end = range.end / 16 * 16;
            for start in (range.start..end).step_by(16) {
                let (x_mask, cols) = range_bins(xs.band_f64(start, 0), x_range, bins.0, x_direct);
                let (y_mask, rows) = range_bins(ys.band_f64(start, 0), y_range, bins.1, y_direct);
                let mut valid = x_mask & y_mask;
                while valid != 0 {
                    let lane = valid.trailing_zeros() as usize;
                    valid &= valid - 1;
                    output[rows[lane] as usize * bins.0 + cols[lane] as usize] += 1;
                }
            }
            for i in end..range.end {
                if let (Some(col), Some(row)) = (bin(xs.get_f64(i), x_range, bins.0), bin(ys.get_f64(i), y_range, bins.1)) {
                    output[row * bins.0 + col] += 1;
                }
            }
        }))
    })?;
    PyList::new(py, output.chunks_exact(bins.0))
}

fn rgb_reader(image: &Image) -> PyResult<SampleReader<'_>> {
    if !matches!(image.pixel_mode(), PixelMode::Rgb | PixelMode::Rgba) {
        return Err(PyValueError::new_err("scope requires RGB or RGBA"));
    }
    SampleReader::new(image)
}

#[inline]
fn rgb_block(source: &[u8], stride: usize) -> [Values; 3] {
    match stride {
        3 => load::<3>(source).map(|v| v.cast()),
        4 => {
            let [r, g, b, _] = load::<4>(source);
            [r, g, b].map(|v| v.cast())
        }
        6 => load_sample_bytes::<3>(source).map(|v| v.cast()),
        8 => {
            let [r, g, b, _] = load_sample_bytes::<4>(source);
            [r, g, b].map(|v| v.cast())
        }
        _ => unreachable!("validated RGB raster"),
    }
}

fn parade_bytes<const C: usize>(source: &[u8], cols: &[usize], rows: &[usize; 256], output: &mut [u64]) {
    let panel = output.len() / 3;
    let (red, rest) = output.split_at_mut(panel);
    let (green, blue) = rest.split_at_mut(panel);
    for line in source.as_chunks::<C>().0.chunks_exact(cols.len()) {
        for (pixel, &col) in line.iter().zip(cols) {
            red[rows[usize::from(pixel[0])] + col] += 1;
            green[rows[usize::from(pixel[1])] + col] += 1;
            blue[rows[usize::from(pixel[2])] + col] += 1;
        }
    }
}

#[pyfunction]
fn stat_rgb_parade<'py>(py: Python<'py>, image: &Image, columns: usize, bins: usize) -> PyResult<[Bound<'py, PyList>; 3]> {
    let output = py.detach(|| -> PyResult<_> {
        let pixels = rgb_reader(image)?;
        let cells = cell_count(columns, bins, 3)?;
        let width = image.width() as usize;
        let channels = image.pixel_mode().channels();
        let stride = image.raw_bytes_per_pixel();
        let max = f64::from(samples::maximum(image));
        let count = pixels.sample_count() / channels;
        let column_bin = |x: usize| (x as u64 * columns as u64 / width as u64) as usize;
        let column_bins: Vec<_> = if width <= 16_384 { (0..width).map(column_bin).collect() } else { Vec::new() };
        let column_bin = |x| column_bins.get(x).copied().unwrap_or_else(|| column_bin(x));
        let direct = max + 1. == bins as f64;
        if count >= 1024 && !column_bins.is_empty() && image.bit_depth() == 8 {
            let rows = std::array::from_fn(|i| unit_bin(i as f64 / max, bins) * columns);
            return Ok(accumulate(cells, count, width, |range, output| {
                let source = &pixels.bytes()[range.start * channels..range.end * channels];
                if channels == 3 {
                    parade_bytes::<3>(source, &column_bins, &rows, output);
                } else {
                    parade_bytes::<4>(source, &column_bins, &rows, output);
                }
            }));
        }
        Ok(accumulate(cells, count, 16, |range, output| {
            let end = range.end / 16 * 16;
            for start in (range.start..end).step_by(16) {
                let mut x = start % width;
                let cols = std::array::from_fn::<_, 16, _>(|_| {
                    let col = column_bin(x);
                    x += 1;
                    if x == width {
                        x = 0;
                    }
                    col
                });
                for (panel, values) in output.chunks_exact_mut(columns * bins).zip(rgb_block(&pixels.bytes()[start * stride..], stride)) {
                    let rows = if direct { values.cast::<u32>() } else { unit_bins(values / Values::splat(max), bins) };
                    for (row, col) in rows.to_array().into_iter().zip(cols) {
                        panel[row as usize * columns + col] += 1;
                    }
                }
            }
            for i in end..range.end {
                let col = column_bin(i % width);
                for (channel, panel) in output.chunks_exact_mut(columns * bins).enumerate() {
                    let value = pixels.get_f64(i * channels + channel) / max;
                    panel[unit_bin(value, bins) * columns + col] += 1;
                }
            }
        }))
    })?;
    let panel = |i: usize| PyList::new(py, output[i * columns * bins..][..columns * bins].chunks_exact(columns));
    Ok([panel(0)?, panel(1)?, panel(2)?])
}

#[pyfunction]
fn stat_vectorscope<'py>(py: Python<'py>, image: &Image, bins: usize) -> PyResult<Bound<'py, PyList>> {
    let output = py.detach(|| -> PyResult<_> {
        let pixels = rgb_reader(image)?;
        let cells = cell_count(bins, bins, 1)?;
        let channels = image.pixel_mode().channels();
        let stride = image.raw_bytes_per_pixel();
        let max = f64::from(samples::maximum(image));
        let count = pixels.sample_count() / channels;
        Ok(accumulate(cells, count, 16, |range, output| {
            let end = range.end / 16 * 16;
            for start in (range.start..end).step_by(16) {
                let [r, g, b] = rgb_block(&pixels.bytes()[start * stride..], stride).map(|v| v / Values::splat(max));
                let luma = r * Values::splat(0.299) + g * Values::splat(0.587) + b * Values::splat(0.114);
                let cb = Values::splat(0.5) + (b - luma) / Values::splat(1.772);
                let cr = Values::splat(0.5) + (r - luma) / Values::splat(1.402);
                let rows = unit_bins(cr, bins).to_array();
                let cols = unit_bins(cb, bins).to_array();
                for (row, col) in rows.into_iter().zip(cols) {
                    output[row as usize * bins + col as usize] += 1;
                }
            }
            for i in end..range.end {
                let [r, g, b] = [0, 1, 2].map(|channel| pixels.get_f64(i * channels + channel) / max);
                let luma = 0.299 * r + 0.587 * g + 0.114 * b;
                let cb = 0.5 + (b - luma) / 1.772;
                let cr = 0.5 + (r - luma) / 1.402;
                output[unit_bin(cr, bins) * bins + unit_bin(cb, bins)] += 1;
            }
        }))
    })?;
    PyList::new(py, output.chunks_exact(bins))
}
