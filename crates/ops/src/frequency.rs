use std::simd::cmp::{SimdPartialEq, SimdPartialOrd};
use std::simd::num::SimdFloat;
use std::simd::{Mask, Select, Simd, StdFloat, ToBytes, simd_swizzle};

use blanket_core::buffers::{reserved, reserved_buffer};
use blanket_core::samples::SampleReader;
use blanket_core::{Image, PixelMode};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rustfft::FftDirection;
use rustfft::num_complex::Complex;

mod transform;

use self::transform::{Float, LANES, Transform, complex, parts};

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
    let length = real.sample_count();
    let end = length / LANES * LANES;
    let invalid = || PyValueError::new_err("frequency operations require finite input samples");
    for i in (0..end).step_by(LANES) {
        let re = read_block(&real, i);
        let im = imaginary.as_ref().map_or(Float::splat(0.0), |image| read_block(image, i));
        if !(re.is_finite() & im.is_finite()).all() {
            return Err(invalid());
        }
        values.extend_from_slice(&complex(re, im));
    }
    for i in end..length {
        let value = Complex::new(real.get_f64(i), imaginary.as_ref().map_or(0.0, |image| image.get_f64(i)));
        if !value.re.is_finite() || !value.im.is_finite() {
            return Err(invalid());
        }
        values.push(value);
    }
    Ok(values)
}

fn read_block(plane: &SampleReader<'_>, start: usize) -> Float {
    Simd::<f32, LANES>::from_le_bytes(Simd::from_slice(&plane.bytes()[start * 4..])).cast()
}

fn invalid_result() -> PyErr {
    PyValueError::new_err("frequency result exceeds the finite F sample range")
}

fn write_block(bytes: &mut Vec<u8>, value: Float) -> PyResult<()> {
    let sample = value.cast::<f32>();
    if !sample.is_finite().all() {
        return Err(invalid_result());
    }
    bytes.extend_from_slice(&sample.to_le_bytes().to_array());
    Ok(())
}

fn write_sample(bytes: &mut Vec<u8>, value: f64) -> PyResult<()> {
    let sample = value as f32;
    if !sample.is_finite() {
        return Err(invalid_result());
    }
    bytes.extend_from_slice(&sample.to_le_bytes());
    Ok(())
}

fn spatial_planes(size: (u32, u32), values: &[Complex<f64>], scale: f64, imaginary: bool) -> PyResult<(Image, Option<Image>)> {
    let mut real = reserved_buffer(size, 4)?;
    let mut imag = imaginary.then(|| reserved_buffer(size, 4)).transpose()?;
    let (blocks, tail) = values.as_chunks::<LANES>();
    for block in blocks {
        let (re, im) = parts(block);
        write_block(&mut real, re * Float::splat(scale))?;
        if let Some(imag) = &mut imag {
            write_block(imag, im * Float::splat(scale))?;
        }
    }
    for value in tail {
        write_sample(&mut real, value.re * scale)?;
        if let Some(imag) = &mut imag {
            write_sample(imag, value.im * scale)?;
        }
    }
    let real = Image::from_float_bytes(size.0, size.1, real)?;
    let imag = imag.map(|bytes| Image::from_float_bytes(size.0, size.1, bytes)).transpose()?;
    Ok((real, imag))
}

fn transform(real: &Image, imaginary: Option<&Image>, direction: FftDirection) -> PyResult<(Image, Image)> {
    let size = real.size();
    let mut values = complex_plane(real, imaginary)?;
    let width = size.0 as usize;
    Transform::new(values.len(), width)?.apply(&mut values, width, direction)?;
    let scale = if direction == FftDirection::Inverse { 1.0 / values.len() as f64 } else { 1.0 };
    let (real, imaginary) = spatial_planes(size, &values, scale, true)?;
    Ok((real, imaginary.expect("imaginary plane requested")))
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
        let real = plane(real, size)?;
        let imaginary = plane(imaginary, size)?;
        let (width, height) = (size.0 as usize, size.1 as usize);
        let divisor = real.sample_count() as f64;
        let (shift_x, shift_y) = if centered { (width.div_ceil(2), height.div_ceil(2)) } else { (0, 0) };
        let mut bytes = reserved_buffer(size, 4)?;
        let invalid = || PyValueError::new_err("frequency operations require finite input samples");
        for y in 0..height {
            let start = (y + shift_y) % height * width;
            for (from, to) in [(shift_x, width), (0, shift_x)] {
                let end = from + (to - from) / LANES * LANES;
                for x in (from..end).step_by(LANES) {
                    let (r, i) = (read_block(&real, start + x), read_block(&imaginary, start + x));
                    if !(r.is_finite() & i.is_finite()).all() {
                        return Err(invalid());
                    }
                    write_block(&mut bytes, (r * r + i * i) / Float::splat(divisor))?;
                }
                for x in end..to {
                    let (r, i) = (real.get_f64(start + x), imaginary.get_f64(start + x));
                    if !r.is_finite() || !i.is_finite() {
                        return Err(invalid());
                    }
                    write_sample(&mut bytes, (r * r + i * i) / divisor)?;
                }
            }
        }
        Image::from_float_bytes(size.0, size.1, bytes)
    })
}

fn opposite(index: usize, length: usize) -> usize {
    (length - index) % length
}

fn bin(index: usize, length: usize) -> f64 {
    let signed = if index <= length / 2 { index as f64 } else { index as f64 - length as f64 };
    signed / length as f64
}

fn within_radius(x: Float, y: Float, radius: f64) -> Mask<i64, LANES> {
    let limit = Float::splat(radius);
    let distance = (x * x + y * y).sqrt();
    let mut within = distance.simd_le(limit);
    // hypot rounds differently from sqrt near an inclusive mask boundary.
    let close = (distance - limit).abs().simd_le(Float::splat(4.0 * f64::EPSILON));
    if close.any() {
        for lane in 0..LANES {
            if close.test(lane) {
                within.set(lane, x[lane].hypot(y[lane]) <= radius);
            }
        }
    }
    within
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
        let mut bytes = reserved_buffer(size, 4)?;
        let mut bins = reserved(width)?;
        let mut reflected = reserved(width)?;
        let mut canonical = reserved(width)?;
        for x in 0..width {
            let other = opposite(x, width);
            bins.push(bin(x, width));
            reflected.push(bin(other, width));
            canonical.push(bin(x.min(other), width));
        }
        let distance = |a: f64, b: f64| {
            let delta = (a - b).abs();
            delta.min(1.0 - delta)
        };
        let wrapped = |a: Float, b: f64| {
            let delta = (a - Float::splat(b)).abs();
            delta.simd_min(Float::splat(1.0) - delta)
        };
        let full_pass = bandpass.is_none();
        for y in 0..height {
            let mirror = opposite(y, height);
            let row = match y.cmp(&mirror) {
                std::cmp::Ordering::Less => &bins,
                std::cmp::Ordering::Equal => &canonical,
                std::cmp::Ordering::Greater => &reflected,
            };
            let fy = bin(y.min(mirror), height);
            let (blocks, tail) = row.as_chunks::<LANES>();
            for &block in blocks {
                let fx = Float::from_array(block);
                let fy = Float::splat(fy);
                let mut pass = Mask::splat(true);
                if !full_pass {
                    pass = within_radius(fx, fy, high);
                    if low > 0.0 {
                        let magnitude = (fx * fx + fy * fy).sqrt();
                        let mut lower = magnitude.simd_ge(Float::splat(low));
                        let close = (magnitude - Float::splat(low)).abs().simd_le(Float::splat(4.0 * f64::EPSILON));
                        if close.any() {
                            for lane in 0..LANES {
                                if close.test(lane) {
                                    lower.set(lane, fx[lane].hypot(fy[lane]) >= low);
                                }
                            }
                        }
                        pass &= lower;
                    }
                }
                for &(nx, ny, radius) in &notches {
                    pass &= !(within_radius(wrapped(fx, nx), wrapped(fy, ny), radius) | within_radius(wrapped(fx, -nx), wrapped(fy, -ny), radius));
                }
                let gain = pass.select(Float::splat(1.0), Float::splat(0.0)).cast::<f32>();
                bytes.extend_from_slice(&gain.to_le_bytes().to_array());
            }
            for &fx in tail {
                let rejected = !(low..=high).contains(&fx.hypot(fy))
                    || notches.iter().any(|&(nx, ny, radius)| {
                        distance(fx, nx).hypot(distance(fy, ny)) <= radius || distance(fx, -nx).hypot(distance(fy, -ny)) <= radius
                    });
                bytes.extend_from_slice(&f32::from(!rejected).to_le_bytes());
            }
        }
        Image::from_float_bytes(size.0, size.1, bytes)
    })
}

#[pyfunction]
fn filter_frequency(py: Python<'_>, image: &Image, mask: &Image) -> PyResult<Image> {
    py.detach(|| {
        let size = image.size();
        let mask = plane(mask, size)?;
        let mut values = complex_plane(image, None)?;
        let (width, height) = (size.0 as usize, size.1 as usize);
        let invalid = || PyValueError::new_err("frequency mask gains must be in [0, 1] and symmetric across conjugate bins");
        // Equality with a valid gain also checks the opposite row's range.
        for y in 0..=height / 2 {
            let (start, other) = (y * width, opposite(y, height) * width);
            let mut x = 1;
            let gain = mask.get(start);
            if !(0.0..=1.0).contains(&gain) || gain != mask.get(other) {
                return Err(invalid());
            }
            while x + LANES <= width {
                let gain = read_block(&mask, start + x);
                let mate = read_block(&mask, other + width - x - (LANES - 1));
                let mate = simd_swizzle!(mate, [3, 2, 1, 0]);
                if !(gain.simd_ge(Float::splat(0.0)) & gain.simd_le(Float::splat(1.0)) & gain.simd_eq(mate)).all() {
                    return Err(invalid());
                }
                x += LANES;
            }
            for x in x..width {
                let gain = mask.get(start + x);
                if !(0.0..=1.0).contains(&gain) || gain != mask.get(other + width - x) {
                    return Err(invalid());
                }
            }
        }
        let mut transform = Transform::new(values.len(), width)?;
        transform.apply(&mut values, width, FftDirection::Forward)?;
        let (blocks, tail) = values.as_chunks_mut::<LANES>();
        for (i, block) in blocks.iter_mut().enumerate() {
            let gain = read_block(&mask, i * LANES);
            let (r, m) = parts(block);
            *block = complex(r * gain, m * gain);
        }
        for (i, value) in tail.iter_mut().enumerate() {
            *value *= mask.get_f64(blocks.len() * LANES + i);
        }
        transform.apply(&mut values, width, FftDirection::Inverse)?;
        let scale = 1.0 / values.len() as f64;
        Ok(spatial_planes(size, &values, scale, false)?.0)
    })
}
