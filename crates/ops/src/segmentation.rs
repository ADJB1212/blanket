//! Local mean thresholding and nonzero component labels for scalar images.

use std::simd::num::SimdFloat;

use blanket_core::buffers::{buffer, reserved};
use blanket_core::parallel::{CHUNK_PIXELS, min_parallel_bytes, should_parallel};
use blanket_core::samples::SampleReader;
use blanket_core::{Image, PixelMode};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(ops_adaptive_threshold, module)?)?;
    module.add_function(wrap_pyfunction!(ops_connected_components, module)?)
}

fn scalar(image: &Image) -> PyResult<SampleReader<'_>> {
    let samples = SampleReader::scalar(image)?;
    if image.palette().is_some() || (image.pixel_mode().is_float() && !finite(&samples)) {
        return Err(PyValueError::new_err("expected finite scalar samples without a palette"));
    }
    Ok(samples)
}

fn finite(samples: &SampleReader<'_>) -> bool {
    let count = samples.sample_count();
    let end = count / 16 * 16;
    (0..end).step_by(16).all(|i| samples.band(i, 0).is_finite().all()) && (end..count).all(|i| samples.get(i).is_finite())
}

#[pyfunction]
fn ops_adaptive_threshold(py: Python<'_>, image: &Image, size: u32, offset: f64) -> PyResult<Image> {
    if size.is_multiple_of(2) || !offset.is_finite() {
        return Err(PyValueError::new_err("expected a positive odd size and finite offset"));
    }
    py.detach(|| {
        let samples = scalar(image)?;
        let (w, h) = (image.width() as usize, image.height() as usize);
        let radius = size as usize / 2;
        let mut mask = buffer(image.size(), 1)?;
        if radius == 0 {
            // Small positive offsets can round away, especially on float images.
            if offset >= 1.0 && image.pixel_mode() != PixelMode::F {
                mask.fill(255);
            } else if offset > 0.0 {
                for (index, dst) in mask.iter_mut().enumerate() {
                    let sample = samples.get_f64(index);
                    *dst = if sample > sample - offset { 255 } else { 0 };
                }
            }
        } else if !mask.is_empty() {
            // Only split unsigned inputs. Their column sums are exact in f64,
            // so restarting a rolling sum cannot change the threshold.
            let rows = CHUNK_PIXELS.div_ceil(w).max(4).max(radius.saturating_mul(4)).min(h);
            let chunk = rows * w;
            let process = |(i, output): (usize, &mut [u8])| {
                let start = i * rows;
                let bytes = samples.bytes();
                match image.pixel_mode() {
                    PixelMode::One => threshold_rows(output, (w, h), start, radius, offset, |index| if bytes[index] == 0 { 0.0 } else { 255.0 }),
                    PixelMode::L if image.bit_depth() == 8 => threshold_rows(output, (w, h), start, radius, offset, |index| f64::from(bytes[index])),
                    PixelMode::F => {
                        let values = bytes.as_chunks::<4>().0;
                        threshold_floats(output, (w, h), radius, offset, |index| f64::from(f32::from_le_bytes(values[index])))
                    }
                    PixelMode::I => {
                        let values = bytes.as_chunks::<4>().0;
                        threshold_rows(output, (w, h), start, radius, offset, |index| f64::from(i32::from_le_bytes(values[index])))
                    }
                    mode => {
                        let values = bytes.as_chunks::<2>().0;
                        let big = mode.is_big_endian();
                        threshold_rows(output, (w, h), start, radius, offset, |index| {
                            f64::from(if big { u16::from_be_bytes(values[index]) } else { u16::from_le_bytes(values[index]) })
                        })
                    }
                }
            };
            if !matches!(image.pixel_mode(), PixelMode::I | PixelMode::F) && should_parallel(mask.len(), chunk, min_parallel_bytes()) {
                mask.par_chunks_mut(chunk).enumerate().try_for_each(process)?;
            } else {
                process((0, &mut mask))?;
            }
        }
        Image::from_pixels(image.width(), image.height(), PixelMode::L, mask, None)
    })
}

fn threshold_rows(
    output: &mut [u8], (w, h): (usize, usize), start: usize, radius: usize, offset: f64, sample: impl Fn(usize) -> f64,
) -> PyResult<()> {
    let mut columns = reserved(w)?;
    columns.resize(w, 0.0);
    let mut bottom = start.saturating_sub(radius);
    for (i, row) in output.chunks_exact_mut(w).enumerate() {
        let y = start + i;
        let top = y.saturating_sub(radius);
        if i > 0 && y > radius {
            for (x, sum) in columns.iter_mut().enumerate() {
                *sum -= sample((top - 1) * w + x);
            }
        }
        while bottom < h.min(y + radius + 1) {
            for (x, sum) in columns.iter_mut().enumerate() {
                *sum += sample(bottom * w + x);
            }
            bottom += 1;
        }
        let mut total = 0.0;
        let mut right = 0;
        for (x, dst) in row.iter_mut().enumerate() {
            let left = x.saturating_sub(radius);
            if x > radius {
                total -= columns[left - 1];
            }
            while right < w.min(x + radius + 1) {
                total += columns[right];
                right += 1;
            }
            let mean = total / ((right - left) * (bottom - top)) as f64;
            *dst = if sample(y * w + x) > mean - offset { 255 } else { 0 };
        }
    }
    Ok(())
}

/// Threshold without subtracting samples, which would leave rounding errors behind large ones.
///
/// Rows and columns are split into window-sized blocks. Each window is the tail of
/// one block plus the head of the next, or touches an end of a single block.
fn threshold_floats(output: &mut [u8], (w, h): (usize, usize), radius: usize, offset: f64, sample: impl Fn(usize) -> f64) -> PyResult<()> {
    let window = radius * 2 + 1;
    let block_rows = window.min(h);
    let mut tails = reserved(block_rows * w)?;
    tails.resize(block_rows * w, 0.0);
    let mut row_tails = reserved(w)?;
    row_tails.resize(w, 0.0);
    let mut heads = row_tails.clone();
    let mut columns = row_tails.clone();
    let mut loaded = None;
    let mut next = 0;
    for (y, row) in output.chunks_exact_mut(w).enumerate() {
        let (top, bottom) = (y.saturating_sub(radius), h.min(y + radius + 1));
        while next < bottom {
            for (x, head) in heads.iter_mut().enumerate() {
                *head = sample(next * w + x) + if next % window == 0 { 0.0 } else { *head };
            }
            next += 1;
        }
        let split = (bottom - 1) / window != top / window;
        if top % window == 0 {
            columns.copy_from_slice(&heads);
        } else {
            let first = top / window * window;
            if loaded != Some(first) {
                let last = h.min(first + window) - 1;
                for line in (first..=last).rev() {
                    let start = (line - first) * w;
                    for x in 0..w {
                        tails[start + x] = sample(line * w + x) + if line == last { 0.0 } else { tails[start + w + x] };
                    }
                }
                loaded = Some(first);
            }
            for ((sum, &tail), &head) in columns.iter_mut().zip(&tails[(top - first) * w..]).zip(&heads) {
                *sum = if split { tail + head } else { tail };
            }
        }
        for x in (0..w).rev() {
            row_tails[x] = columns[x] + if x + 1 == w || (x + 1) % window == 0 { 0.0 } else { row_tails[x + 1] };
        }
        // Turn the column sums into block heads in place.
        for x in 1..w {
            if x % window != 0 {
                columns[x] += columns[x - 1];
            }
        }
        for (x, dst) in row.iter_mut().enumerate() {
            let (left, right) = (x.saturating_sub(radius), w.min(x + radius + 1));
            let total = if left % window == 0 {
                columns[right - 1]
            } else if (right - 1) / window == left / window {
                row_tails[left]
            } else {
                row_tails[left] + columns[right - 1]
            };
            let mean = total / ((right - left) * (bottom - top)) as f64;
            *dst = if sample(y * w + x) > mean - offset { 255 } else { 0 };
        }
    }
    Ok(())
}

// Negative labels cannot collide with the positive component numbers.
const UNLABELED: [u8; 4] = (-1_i32).to_le_bytes();

// Mark the whole run before queuing it so other neighbors cannot enqueue it again.
fn mark_span(row: &mut [[u8; 4]], x: usize, label: [u8; 4]) -> std::ops::Range<usize> {
    let mut left = x;
    while left > 0 && row[left - 1] == UNLABELED {
        left -= 1;
    }
    let mut right = x + 1;
    while right < row.len() && row[right] == UNLABELED {
        right += 1;
    }
    row[left..right].fill(label);
    left..right
}

#[pyfunction]
fn ops_connected_components(py: Python<'_>, image: &Image, connectivity: i32) -> PyResult<(Image, i32)> {
    if !matches!(connectivity, 4 | 8) {
        return Err(PyValueError::new_err("connectivity must be 4 or 8"));
    }
    py.detach(|| {
        let samples = scalar(image)?;
        let (w, h) = (image.width() as usize, image.height() as usize);
        let mut labels = buffer(image.size(), 4)?;
        let pixels = labels.as_chunks_mut::<4>().0;
        if image.bit_depth() == 8 {
            for (pixel, &sample) in pixels.iter_mut().zip(samples.bytes()) {
                *pixel = if sample == 0 { [0; 4] } else { UNLABELED };
            }
        } else if image.raw_bytes_per_pixel() == 2 {
            for (pixel, &sample) in pixels.iter_mut().zip(samples.bytes().as_chunks::<2>().0) {
                *pixel = if sample == [0; 2] { [0; 4] } else { UNLABELED };
            }
        } else {
            // Ignore the sign bit of floating point zero, but retain every integer bit.
            let mask = if image.pixel_mode() == PixelMode::F { 0x7fff_ffff } else { u32::MAX };
            for (pixel, &sample) in pixels.iter_mut().zip(samples.bytes().as_chunks::<4>().0) {
                *pixel = if u32::from_le_bytes(sample) & mask == 0 { [0; 4] } else { UNLABELED };
            }
        }
        let mut count = 0_i32;
        let mut pending = Vec::new();
        let margin = usize::from(connectivity == 8);
        for seed in 0..pixels.len() {
            if pixels[seed] != UNLABELED {
                continue;
            }
            count = count.checked_add(1).ok_or_else(|| PyValueError::new_err("too many components"))?;
            let label = count.to_le_bytes();
            let y = seed / w;
            let span = mark_span(&mut pixels[y * w..][..w], seed % w, label);
            pending.push((y, span));
            while let Some((y, span)) = pending.pop() {
                let start = span.start.saturating_sub(margin);
                let end = w.min(span.end + margin);
                for ny in [y.wrapping_sub(1), y + 1] {
                    if ny >= h {
                        continue;
                    }
                    let row = &mut pixels[ny * w..][..w];
                    let mut x = start;
                    while x < end {
                        if row[x] == UNLABELED {
                            let run = mark_span(row, x, label);
                            x = run.end;
                            pending.push((ny, run));
                        } else {
                            x += 1;
                        }
                    }
                }
            }
        }
        Ok((Image::from_integer_bytes(image.width(), image.height(), PixelMode::I, labels)?, count))
    })
}
