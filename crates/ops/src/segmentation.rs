//! Local mean thresholding and nonzero component labels for scalar images.

use blanket_core::buffers::{buffer, reserved};
use blanket_core::samples::SampleReader;
use blanket_core::{Image, PixelMode};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(ops_adaptive_threshold, module)?)?;
    module.add_function(wrap_pyfunction!(ops_connected_components, module)?)
}

fn scalar(image: &Image) -> PyResult<SampleReader<'_>> {
    let samples = SampleReader::scalar(image)?;
    if image.palette().is_some() || (image.pixel_mode().is_float() && (0..samples.sample_count()).any(|i| !samples.get(i).is_finite())) {
        return Err(PyValueError::new_err("expected finite scalar samples without a palette"));
    }
    Ok(samples)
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
        if !mask.is_empty() {
            let mut columns = reserved(w)?;
            columns.resize(w, 0.0);
            let mut bottom = 0;
            for y in 0..h {
                let top = y.saturating_sub(radius);
                if y > radius {
                    for (x, sum) in columns.iter_mut().enumerate() {
                        *sum -= samples.get_f64((top - 1) * w + x);
                    }
                }
                while bottom < h.min(y + radius + 1) {
                    for (x, sum) in columns.iter_mut().enumerate() {
                        *sum += samples.get_f64(bottom * w + x);
                    }
                    bottom += 1;
                }
                let mut total = 0.0;
                let mut right = 0;
                for x in 0..w {
                    let left = x.saturating_sub(radius);
                    if x > radius {
                        total -= columns[left - 1];
                    }
                    while right < w.min(x + radius + 1) {
                        total += columns[right];
                        right += 1;
                    }
                    let mean = total / ((right - left) * (bottom - top)) as f64;
                    let i = y * w + x;
                    mask[i] = if samples.get_f64(i) > mean - offset { 255 } else { 0 };
                }
            }
        }
        Image::from_pixels(image.width(), image.height(), PixelMode::L, mask, None)
    })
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
        } else {
            for (i, pixel) in pixels.iter_mut().enumerate() {
                if samples.get_f64(i) != 0.0 {
                    *pixel = UNLABELED;
                }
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
