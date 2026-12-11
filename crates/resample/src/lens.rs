use blanket_core::samples::SampleReader;
use blanket_core::{Image, PixelMode};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

type Point = (f64, f64);
pub(super) type Calibration = (Point, Point, Point, Point);

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(filter_estimate_chromatic_aberration, module)?)?;
    module.add_function(wrap_pyfunction!(filter_estimate_vignetting, module)?)
}

fn radial_squared((x, y): Point, (cx, cy): Point, (fx, fy): Point) -> f64 {
    ((x - cx) / fx).powi(2) + ((y - cy) / fy).powi(2)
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

    pub(super) fn response_at(self, x: usize, y: usize) -> f64 {
        self.response(radial_squared((x as f64 + 0.5, y as f64 + 0.5), self.center, self.focal))
    }
}

#[pyfunction]
fn filter_estimate_chromatic_aberration(
    py: Python<'_>, size: (u32, u32), center: Point, red: Vec<Point>, green: Vec<Point>, blue: Vec<Point>,
) -> PyResult<Point> {
    let valid = |&(x, y): &Point| (0.0..=f64::from(size.0)).contains(&x) && (0.0..=f64::from(size.1)).contains(&y);
    if size.0 == 0
        || size.1 == 0
        || !center.0.is_finite()
        || !center.1.is_finite()
        || green.is_empty()
        || red.len() != green.len()
        || blue.len() != green.len()
        || !red.iter().chain(&green).chain(&blue).all(valid)
    {
        return Err(PyValueError::new_err("chromatic aberration requires matching finite RGB edge points inside a nonempty image"));
    }
    py.detach(|| {
        let (mut reference, mut red_product, mut blue_product) = (0.0, 0.0, 0.0);
        for ((&(gx, gy), (rx, ry)), (bx, by)) in green.iter().zip(red).zip(blue) {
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
        let mut means = [0.0; 3];
        let mut covariance = [0.0; 5];
        for i in 0..samples.sample_count() / channels {
            let read = |channel| samples.get_f64(i * channels + channel);
            let value = if channels < 3 {
                read(0)
            } else {
                let rgb = [read(0), read(1), read(2)];
                if rgb.iter().any(|v| !v.is_finite() || *v < 0.0) {
                    return Err(PyValueError::new_err("flat-field samples must be finite and nonnegative"));
                }
                0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
            };
            if !value.is_finite() || value < 0.0 {
                return Err(PyValueError::new_err("flat-field samples must be finite and nonnegative"));
            }
            let radius = radial_squared(((i % width) as f64 + 0.5, (i / width) as f64 + 0.5), center, focal) / maximum;
            let values = [radius, radius * radius, value];
            let delta: [f64; 3] = std::array::from_fn(|c| values[c] - means[c]);
            for (mean, delta) in means.iter_mut().zip(delta) {
                *mean += delta / (i + 1) as f64;
            }
            for (sum, (a, b)) in covariance.iter_mut().zip([(0, 0), (0, 1), (1, 1), (0, 2), (1, 2)]) {
                *sum += delta[a] * (values[b] - means[b]);
            }
        }
        let [rr, rs, ss, ry, sy] = covariance;
        let determinant = rr * ss - rs * rs;
        if !determinant.is_finite() || determinant <= rr * ss * 1e-12 {
            return Err(PyValueError::new_err("flat field must sample at least three distinct, well-separated radii"));
        }
        let a = (ss * ry - rs * sy) / determinant;
        let b = (rr * sy - rs * ry) / determinant;
        let intercept = means[2] - a * means[0] - b * means[1];
        if !intercept.is_finite() || intercept <= 0.0 {
            return Err(PyValueError::new_err("the fitted flat-field center must have positive intensity"));
        }
        let coefficients = ((a / intercept) / maximum, ((b / intercept) / maximum) / maximum);
        Vignetting::new(size, center, focal, coefficients)?;
        Ok(coefficients)
    })
}
