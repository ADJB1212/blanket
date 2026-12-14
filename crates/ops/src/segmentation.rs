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

#[pyfunction]
fn ops_connected_components(py: Python<'_>, image: &Image, connectivity: i32) -> PyResult<(Image, i32)> {
    if !matches!(connectivity, 4 | 8) {
        return Err(PyValueError::new_err("connectivity must be 4 or 8"));
    }
    py.detach(|| {
        let samples = scalar(image)?;
        let (w, h) = (image.width() as usize, image.height() as usize);
        let mut labels = buffer(image.size(), 4)?;
        let mut count = 0_i32;
        let mut pending = Vec::new();
        for seed in 0..samples.sample_count() {
            if samples.get_f64(seed) == 0.0 || labels[seed * 4..][..4] != [0; 4] {
                continue;
            }
            count = count.checked_add(1).ok_or_else(|| PyValueError::new_err("too many components"))?;
            let label = count.to_le_bytes();
            labels[seed * 4..][..4].copy_from_slice(&label);
            pending.push(seed);
            while let Some(i) = pending.pop() {
                let (x, y) = (i % w, i / w);
                for ny in y.saturating_sub(1)..=usize::min(y + 1, h - 1) {
                    for nx in x.saturating_sub(1)..=usize::min(x + 1, w - 1) {
                        if connectivity == 4 && nx != x && ny != y {
                            continue;
                        }
                        let j = ny * w + nx;
                        let dst = &mut labels[j * 4..][..4];
                        if dst == [0; 4] && samples.get_f64(j) != 0.0 {
                            dst.copy_from_slice(&label);
                            pending.push(j);
                        }
                    }
                }
            }
        }
        Ok((Image::from_integer_bytes(image.width(), image.height(), PixelMode::I, labels)?, count))
    })
}
