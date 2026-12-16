use blanket_core::buffers::{buffer, reserved};
use blanket_core::raster::{Image, PixelMode};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(filter_distance_field, module)?)
}

#[pyfunction]
fn filter_distance_field(py: Python<'_>, image: &Image, threshold: f64, max_distance: Option<f32>) -> PyResult<Image> {
    if !(0.0..=1.0).contains(&threshold) {
        return Err(PyValueError::new_err("threshold must be in [0, 1]"));
    }
    if max_distance.is_some_and(|limit| !limit.is_finite() || limit <= 0.0) {
        return Err(PyValueError::new_err("max_distance must be finite and positive"));
    }
    let (width, height) = (image.width() as usize, image.height() as usize);
    if width == 0 || height == 0 {
        return Err(PyValueError::new_err("distance field requires a nonempty mask"));
    }
    py.detach(|| {
        let inside = classify(image, threshold)?;
        let limit = max_distance.unwrap_or_else(|| (f64::from(image.width()).hypot(f64::from(image.height()))) as f32);
        let mut output = buffer(image.size(), 4)?;
        if inside.iter().all(|&value| value == inside[0]) {
            let value = if inside[0] { limit } else { -limit };
            output.as_chunks_mut::<4>().0.fill(value.to_le_bytes());
            return Image::from_float_bytes(image.width(), image.height(), output);
        }
        let mut grid = reserved(inside.len())?;
        grid.resize(inside.len(), 0.0);
        let mut envelope = Envelope::new(width.max(height))?;
        for seed in [false, true] {
            for (&inside, distance) in inside.iter().zip(&mut grid) {
                *distance = if inside == seed { 0.0 } else { f64::INFINITY };
            }
            for row in grid.chunks_exact_mut(width) {
                envelope.transform(row, 1);
            }
            for x in 0..width {
                envelope.transform(&mut grid[x..], width);
            }
            for ((&inside, &distance), dst) in inside.iter().zip(&grid).zip(output.as_chunks_mut::<4>().0) {
                if inside != seed {
                    let magnitude = ((distance.sqrt() - 0.5) as f32).min(limit);
                    *dst = if inside { magnitude } else { -magnitude }.to_le_bytes();
                }
            }
        }
        Image::from_float_bytes(image.width(), image.height(), output)
    })
}

fn classify(image: &Image, threshold: f64) -> PyResult<Vec<bool>> {
    let mode = image.pixel_mode();
    let channels = mode.channels();
    let alpha = channels - 1;
    let pixels = image.raw_data()?;
    let mut inside = reserved(pixels.len() / image.raw_bytes_per_pixel())?;
    match (mode, image.bit_depth()) {
        (PixelMode::One, 8) => inside.extend(pixels.iter().map(|&sample| sample != 0)),
        (PixelMode::L | PixelMode::La | PixelMode::Rgba, 8) => {
            inside.extend(pixels.chunks_exact(channels).map(|pixel| f64::from(pixel[alpha]) >= threshold * 255.0));
        }
        (PixelMode::L | PixelMode::Rgba, 10 | 12 | 16) => {
            let cutoff = threshold * f64::from(blanket_core::samples::maximum(image));
            let samples = blanket_core::samples::view(image)?;
            inside.extend(samples.chunks_exact(channels).map(|pixel| f64::from(pixel[alpha]) >= cutoff));
        }
        (PixelMode::RgbaF, 32) => {
            for pixel in pixels.as_chunks::<16>().0 {
                let alpha = f64::from(f32::from_le_bytes(pixel[12..].try_into().unwrap()));
                if !(0.0..=1.0).contains(&alpha) {
                    return Err(PyValueError::new_err("mask alpha must be in [0, 1]"));
                }
                inside.push(alpha >= threshold);
            }
        }
        _ => return Err(PyValueError::new_err("distance field requires a 1, L, LA, RGBA, or RGBA;F mask")),
    }
    Ok(inside)
}

#[derive(Clone, Copy)]
struct Site {
    position: f64,
    distance: f64,
    start: f64,
}

struct Envelope {
    sites: Vec<Site>,
}

impl Envelope {
    fn new(length: usize) -> PyResult<Self> {
        Ok(Self { sites: reserved(length)? })
    }

    fn transform(&mut self, line: &mut [f64], stride: usize) {
        self.sites.clear();
        // Lower envelope of the squared-distance parabolas along this line.
        for (index, &distance) in line.iter().step_by(stride).enumerate() {
            if distance == f64::INFINITY {
                continue;
            }
            let position = index as f64;
            let mut start = f64::NEG_INFINITY;
            while let Some(last) = self.sites.last() {
                let separation = position - last.position;
                start = (position + last.position) * 0.5 + (distance - last.distance) / (2.0 * separation);
                if start > last.start {
                    break;
                }
                self.sites.pop();
                start = f64::NEG_INFINITY;
            }
            self.sites.push(Site { position, distance, start });
        }
        let Some(first) = self.sites.first() else { return };
        let mut active = first;
        let mut later = self.sites[1..].iter().peekable();
        for (index, distance) in line.iter_mut().step_by(stride).enumerate() {
            let x = index as f64;
            while later.peek().is_some_and(|site| site.start < x) {
                active = later.next().unwrap();
            }
            *distance = (x - active.position).powi(2) + active.distance;
        }
    }
}
