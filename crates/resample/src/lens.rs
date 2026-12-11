use std::simd::cmp::SimdPartialOrd;
use std::simd::num::SimdFloat;
use std::simd::{Simd, simd_swizzle};

use blanket_core::buffers::reserved;
use blanket_core::samples::SampleReader;
use blanket_core::{Image, PixelMode};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

type Point = (f64, f64);
pub(super) type Calibration = (Point, Point, Point, Point);
type Float = Simd<f64, 4>;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(filter_estimate_chromatic_aberration, module)?)?;
    module.add_function(wrap_pyfunction!(filter_estimate_vignetting, module)?)
}

fn radial_squared((x, y): Point, (cx, cy): Point, (fx, fy): Point) -> f64 {
    ((x - cx) / fx).powi(2) + ((y - cy) / fy).powi(2)
}

fn squared_axis(len: usize, center: f64, focal: f64) -> PyResult<Vec<f64>> {
    let mut result = reserved(len)?;
    let end = len / 4 * 4;
    let lanes = Float::from_array([0.5, 1.5, 2.5, 3.5]);
    for i in (0..end).step_by(4) {
        let distance = (Float::splat(i as f64) + lanes - Float::splat(center)) / Float::splat(focal);
        result.extend_from_slice(&(distance * distance).to_array());
    }
    result.extend((end..len).map(|i| ((i as f64 + 0.5 - center) / focal).powi(2)));
    Ok(result)
}

fn max_radius_squared(size: (u32, u32), center: Point, focal: Point) -> PyResult<f64> {
    if size.0 == 0 || size.1 == 0 || ![center.0, center.1, focal.0, focal.1].into_iter().all(f64::is_finite) || focal.0 <= 0.0 || focal.1 <= 0.0 {
        return Err(PyValueError::new_err("lens calibration requires positive dimensions and focal lengths, and finite geometry"));
    }
    let x = f64::from(size.0) - 0.5;
    let y = f64::from(size.1) - 0.5;
    let radius = [(0.5, 0.5), (0.5, y), (x, 0.5), (x, y)].into_iter().map(|point| radial_squared(point, center, focal)).fold(0.0, f64::max);
    if !radius.is_finite() {
        return Err(PyValueError::new_err("lens radius exceeds the finite range"));
    }
    Ok(radius)
}

#[derive(Clone, Copy)]
pub(super) struct Vignetting {
    center: Point,
    focal: Point,
    coefficients: Point,
}

impl Vignetting {
    pub(super) fn new(size: (u32, u32), center: Point, focal: Point, coefficients: Point) -> PyResult<Self> {
        let maximum = max_radius_squared(size, center, focal)?;
        let model = Self { center, focal, coefficients };
        let (linear, quadratic) = coefficients;
        let vertex = (-0.5 * linear / quadratic).clamp(0.0, maximum);
        let valid = |value: f64| value.is_finite() && value >= f64::MIN_POSITIVE;
        if ![linear, quadratic].into_iter().all(f64::is_finite)
            || !valid(model.response(maximum))
            || quadratic != 0.0 && !valid(model.response(vertex))
        {
            return Err(PyValueError::new_err("vignetting response must be finite and positive across the source"));
        }
        Ok(model)
    }

    fn response(self, radius_squared: f64) -> f64 {
        let (a, b) = self.coefficients;
        1.0 + radius_squared * (a + radius_squared * b)
    }

    pub(super) fn responses(self, size: (u32, u32)) -> PyResult<RadialResponse> {
        Ok(RadialResponse {
            x: squared_axis(size.0 as usize, self.center.0, self.focal.0)?,
            y: squared_axis(size.1 as usize, self.center.1, self.focal.1)?,
            coefficients: self.coefficients,
        })
    }
}

pub(super) struct RadialResponse {
    x: Vec<f64>,
    y: Vec<f64>,
    coefficients: Point,
}

impl RadialResponse {
    pub(super) fn at(&self, x: usize, y: usize) -> f64 {
        let radius = self.x[x] + self.y[y];
        let (a, b) = self.coefficients;
        1.0 + radius * (a + radius * b)
    }
}

#[pyfunction]
fn filter_estimate_chromatic_aberration(
    py: Python<'_>, size: (u32, u32), center: Point, red: Vec<Point>, green: Vec<Point>, blue: Vec<Point>,
) -> PyResult<Point> {
    let valid = |&(x, y): &Point| (0.0..=f64::from(size.0)).contains(&x) && (0.0..=f64::from(size.1)).contains(&y);
    let invalid = || PyValueError::new_err("chromatic aberration requires matching finite RGB edge points inside a nonempty image");
    if size.0 == 0
        || size.1 == 0
        || !center.0.is_finite()
        || !center.1.is_finite()
        || green.is_empty()
        || red.len() != green.len()
        || blue.len() != green.len()
    {
        return Err(invalid());
    }
    py.detach(|| {
        let (mut reference, mut red_product, mut blue_product) = (0.0, 0.0, 0.0);
        let (green, green_tail) = green.as_chunks::<4>();
        let (red, red_tail) = red.as_chunks::<4>();
        let (blue, blue_tail) = blue.as_chunks::<4>();
        let coordinates = |block: &[Point; 4]| {
            let x = Float::from_array(block.map(|(x, _)| x));
            let y = Float::from_array(block.map(|(_, y)| y));
            let lo = Float::splat(0.0);
            let valid = x.simd_ge(lo) & x.simd_le(Float::splat(f64::from(size.0))) & y.simd_ge(lo) & y.simd_le(Float::splat(f64::from(size.1)));
            if !valid.all() {
                return Err(invalid());
            }
            Ok((x - Float::splat(center.0), y - Float::splat(center.1)))
        };
        for ((green, red), blue) in green.iter().zip(red).zip(blue) {
            let (gx, gy) = coordinates(green)?;
            let (rx, ry) = coordinates(red)?;
            let (bx, by) = coordinates(blue)?;
            let samples = (gx * gx + gy * gy).to_array();
            let red = (gx * rx + gy * ry).to_array();
            let blue = (gx * bx + gy * by).to_array();
            for ((g, r), b) in samples.into_iter().zip(red).zip(blue) {
                reference += g;
                red_product += r;
                blue_product += b;
            }
        }
        for ((g, r), b) in green_tail.iter().zip(red_tail).zip(blue_tail) {
            if !valid(g) || !valid(r) || !valid(b) {
                return Err(invalid());
            }
            let (&(gx, gy), &(rx, ry), &(bx, by)) = (g, r, b);
            let (x, y) = (gx - center.0, gy - center.1);
            reference += x * x + y * y;
            red_product += x * (rx - center.0) + y * (ry - center.1);
            blue_product += x * (bx - center.0) + y * (by - center.1);
        }
        let scales = (red_product / reference, blue_product / reference);
        if !<[f64; 2]>::from(scales).into_iter().all(|v| v.is_finite() && v > 0.0) {
            return Err(PyValueError::new_err("edge points do not determine positive chromatic scales"));
        }
        Ok(scales)
    })
}

struct FlatFit {
    mean: Float,
    covariance: Float,
    cross_term: f64,
}

impl FlatFit {
    fn add(&mut self, radius: f64, sample: f64, count: usize) {
        let values = Float::from_array([radius, radius * radius, sample, 0.0]);
        let delta = values - self.mean;
        self.mean += delta / Float::splat(count as f64);
        let residual = values - self.mean;
        self.covariance += simd_swizzle!(delta, [0, 0, 1, 0]) * simd_swizzle!(residual, [0, 1, 1, 2]);
        self.cross_term += delta[1] * residual[2];
    }
}

#[pyfunction]
fn filter_estimate_vignetting(py: Python<'_>, image: &Image, center: Point, focal: Point) -> PyResult<Point> {
    let size = image.size();
    let maximum = max_radius_squared(size, center, focal)?;
    let mode = image.pixel_mode();
    if image.palette().is_some()
        || !matches!(
            mode,
            PixelMode::L
                | PixelMode::La
                | PixelMode::Rgb
                | PixelMode::Rgba
                | PixelMode::F
                | PixelMode::RgbF
                | PixelMode::RgbaF
                | PixelMode::I16
                | PixelMode::I16L
                | PixelMode::I16B
                | PixelMode::I16N
        )
    {
        return Err(PyValueError::new_err("vignetting estimation requires a grayscale or RGB flat field"));
    }
    let channels = mode.channels();
    let width = size.0 as usize;
    let samples = SampleReader::new(image)?;
    py.detach(|| {
        let mut fit = FlatFit { mean: Float::splat(0.0), covariance: Float::splat(0.0), cross_term: 0.0 };
        let columns = squared_axis(width, center.0, focal.0)?;
        let rows = squared_axis(size.1 as usize, center.1, focal.1)?;
        let (blocks, tail) = columns.as_chunks::<16>();
        let invalid = || PyValueError::new_err("flat-field samples must be finite and nonnegative");
        let valid = |v: Simd<f64, 16>| (v.is_finite() & v.simd_ge(Simd::splat(0.0))).all();
        for (y, &radius_y) in rows.iter().enumerate() {
            let start = y * width;
            for (x, &x_squared) in blocks.iter().enumerate() {
                let i = start + x * 16;
                let r = samples.band_f64(i, 0);
                if !valid(r) {
                    return Err(invalid());
                }
                let luma = if channels < 3 {
                    r
                } else {
                    let (g, b) = (samples.band_f64(i, 1), samples.band_f64(i, 2));
                    if !valid(g) || !valid(b) {
                        return Err(invalid());
                    }
                    r * Simd::splat(0.299) + g * Simd::splat(0.587) + b * Simd::splat(0.114)
                };
                let radii = (Simd::from_array(x_squared) + Simd::splat(radius_y)) / Simd::splat(maximum);
                for (j, (radius, value)) in radii.to_array().into_iter().zip(luma.to_array()).enumerate() {
                    fit.add(radius, value, i + j + 1);
                }
            }
            for (x, &x_squared) in tail.iter().enumerate() {
                let i = start + blocks.len() * 16 + x;
                let read = |channel| samples.get_f64(i * channels + channel);
                let value = if channels < 3 {
                    read(0)
                } else {
                    let rgb = [read(0), read(1), read(2)];
                    if rgb.iter().any(|v| !v.is_finite() || *v < 0.0) {
                        return Err(invalid());
                    }
                    0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
                };
                if !value.is_finite() || value < 0.0 {
                    return Err(invalid());
                }
                fit.add((x_squared + radius_y) / maximum, value, i + 1);
            }
        }
        let [rr, rs, ss, ry] = fit.covariance.to_array();
        let sy = fit.cross_term;
        let determinant = rr * ss - rs * rs;
        if !determinant.is_finite() || determinant <= rr * ss * 1e-12 {
            return Err(PyValueError::new_err("flat field must sample at least three distinct, well-separated radii"));
        }
        let a = (ss * ry - rs * sy) / determinant;
        let b = (rr * sy - rs * ry) / determinant;
        let means = fit.mean;
        let intercept = means[2] - a * means[0] - b * means[1];
        if !intercept.is_finite() || intercept <= 0.0 {
            return Err(PyValueError::new_err("the fitted flat-field center must have positive intensity"));
        }
        let coefficients = ((a / intercept) / maximum, ((b / intercept) / maximum) / maximum);
        Vignetting::new(size, center, focal, coefficients)?;
        Ok(coefficients)
    })
}
