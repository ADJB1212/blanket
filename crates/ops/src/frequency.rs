use blanket_core::buffers::{reserved, reserved_buffer};
use blanket_core::samples::SampleReader;
use blanket_core::{Image, PixelMode};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rustfft::num_complex::Complex;
use rustfft::{FftDirection, FftPlannerScalar};

use crate::alignment::fft2;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(filter_fft2, module)?)?;
    module.add_function(wrap_pyfunction!(filter_ifft2, module)?)?;
    module.add_function(wrap_pyfunction!(filter_power_spectrum, module)?)?;
    module.add_function(wrap_pyfunction!(filter_frequency_mask, module)?)?;
    module.add_function(wrap_pyfunction!(filter_frequency, module)?)
}

fn plane(image: &Image, size: (u32, u32)) -> PyResult<SampleReader<'_>> {
    if image.pixel_mode() != PixelMode::F || image.size() != size || size.0 == 0 || size.1 == 0 {
        return Err(PyValueError::new_err("frequency operations require nonempty, equal-sized F planes"));
    }
    SampleReader::new(image)
}

fn complex_plane(real: &Image, imaginary: Option<&Image>) -> PyResult<Vec<Complex<f64>>> {
    let size = real.size();
    let real = plane(real, size)?;
    let imaginary = imaginary.map(|image| plane(image, size)).transpose()?;
    let mut values = reserved(real.sample_count())?;
    for i in 0..real.sample_count() {
        let value = Complex::new(real.get_f64(i), imaginary.as_ref().map_or(0.0, |image| image.get_f64(i)));
        if !value.re.is_finite() || !value.im.is_finite() {
            return Err(PyValueError::new_err("frequency operations require finite input samples"));
        }
        values.push(value);
    }
    Ok(values)
}

fn float_plane(size: (u32, u32), values: impl Iterator<Item = f64>) -> PyResult<Image> {
    let mut bytes = reserved_buffer(size, 4)?;
    for value in values {
        let sample = value as f32;
        if !sample.is_finite() {
            return Err(PyValueError::new_err("frequency result exceeds the finite F sample range"));
        }
        bytes.extend_from_slice(&sample.to_le_bytes());
    }
    Image::from_float_bytes(size.0, size.1, bytes)
}

fn transform(real: &Image, imaginary: Option<&Image>, direction: FftDirection) -> PyResult<(Image, Image)> {
    let size = real.size();
    let mut values = complex_plane(real, imaginary)?;
    fft2(&mut values, size.0 as usize, direction, &mut FftPlannerScalar::new())?;
    let scale = if direction == FftDirection::Inverse { 1.0 / values.len() as f64 } else { 1.0 };
    Ok((float_plane(size, values.iter().map(|v| v.re * scale))?, float_plane(size, values.iter().map(|v| v.im * scale))?))
}

#[pyfunction]
fn filter_fft2(py: Python<'_>, image: &Image) -> PyResult<(Image, Image)> {
    py.detach(|| transform(image, None, FftDirection::Forward))
}

#[pyfunction]
fn filter_ifft2(py: Python<'_>, real: &Image, imaginary: &Image) -> PyResult<(Image, Image)> {
    py.detach(|| transform(real, Some(imaginary), FftDirection::Inverse))
}

#[pyfunction]
fn filter_power_spectrum(py: Python<'_>, real: &Image, imaginary: &Image, centered: bool) -> PyResult<Image> {
    py.detach(|| {
        let size = real.size();
        let values = complex_plane(real, Some(imaginary))?;
        let (width, height) = (size.0 as usize, size.1 as usize);
        float_plane(
            size,
            (0..values.len()).map(|i| {
                let index = if centered { ((i / width + height.div_ceil(2)) % height) * width + (i % width + width.div_ceil(2)) % width } else { i };
                values[index].norm_sqr() / values.len() as f64
            }),
        )
    })
}

fn opposite(index: usize, length: usize) -> usize {
    (length - index) % length
}

fn bin(index: usize, length: usize) -> f64 {
    let signed = if index <= length / 2 { index as f64 } else { index as f64 - length as f64 };
    signed / length as f64
}

#[pyfunction]
fn filter_frequency_mask(py: Python<'_>, size: (u32, u32), bandpass: Option<(f64, f64)>, notches: Vec<(f64, f64, f64)>) -> PyResult<Image> {
    let (width, height) = (size.0 as usize, size.1 as usize);
    if width == 0 || height == 0 {
        return Err(PyValueError::new_err("frequency mask dimensions must be positive"));
    }
    let (low, high) = bandpass.unwrap_or((0.0, std::f64::consts::FRAC_1_SQRT_2));
    if !low.is_finite() || !high.is_finite() || !(0.0..=high).contains(&low) || high > std::f64::consts::FRAC_1_SQRT_2 {
        return Err(PyValueError::new_err("bandpass must satisfy 0 <= low <= high <= sqrt(0.5)"));
    }
    if notches.iter().any(|&(x, y, radius)| !(-0.5..=0.5).contains(&x) || !(-0.5..=0.5).contains(&y) || !radius.is_finite() || radius <= 0.0) {
        return Err(PyValueError::new_err("notches need centers in [-0.5, 0.5] and finite positive radii"));
    }
    py.detach(|| {
        let len = width.checked_mul(height).ok_or_else(|| PyValueError::new_err("image dimensions are too large"))?;
        let distance = |a: f64, b: f64| {
            let delta = (a - b).abs();
            delta.min(1.0 - delta)
        };
        float_plane(
            size,
            (0..len).map(|i| {
                let (x, y) = (i % width, i / width);
                let mirror = opposite(y, height) * width + opposite(x, width);
                let index = i.min(mirror);
                let (fx, fy) = (bin(index % width, width), bin(index / width, height));
                let rejected = !(low..=high).contains(&fx.hypot(fy))
                    || notches.iter().any(|&(nx, ny, radius)| {
                        distance(fx, nx).hypot(distance(fy, ny)) <= radius || distance(fx, -nx).hypot(distance(fy, -ny)) <= radius
                    });
                f64::from(!rejected)
            }),
        )
    })
}

#[pyfunction]
fn filter_frequency(py: Python<'_>, image: &Image, mask: &Image) -> PyResult<Image> {
    py.detach(|| {
        let size = image.size();
        let mask = plane(mask, size)?;
        let mut values = complex_plane(image, None)?;
        let (width, height) = (size.0 as usize, size.1 as usize);
        for i in 0..values.len() {
            let mirror = opposite(i / width, height) * width + opposite(i % width, width);
            let gain = mask.get(i);
            if !(0.0..=1.0).contains(&gain) || gain != mask.get(mirror) {
                return Err(PyValueError::new_err("frequency mask gains must be in [0, 1] and symmetric across conjugate bins"));
            }
        }
        let mut planner = FftPlannerScalar::new();
        fft2(&mut values, width, FftDirection::Forward, &mut planner)?;
        for (i, value) in values.iter_mut().enumerate() {
            *value *= mask.get_f64(i);
        }
        fft2(&mut values, width, FftDirection::Inverse, &mut planner)?;
        let scale = 1.0 / values.len() as f64;
        float_plane(size, values.iter().map(|v| v.re * scale))
    })
}
