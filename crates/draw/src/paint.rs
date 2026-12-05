use blanket_core::parallel::{CHUNK_PIXELS, chunks_mut};
use blanket_core::raster::{Image, PixelMode};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(draw_gradient, module)?)?;
    module.add_function(wrap_pyfunction!(draw_pattern, module)?)
}

#[derive(Debug)]
enum Gradient {
    Linear { start: (f64, f64), direction: (f64, f64), length: f64 },
    Radial { center: (f64, f64), radius: f64 },
}

impl Gradient {
    fn position(&self, x: usize, y: usize) -> f64 {
        let (x, y) = (x as f64, y as f64);
        match *self {
            Self::Linear { start, direction, length } => ((x - start.0) * direction.0 + (y - start.1) * direction.1) / length,
            Self::Radial { center, radius } => (x - center.0).hypot(y - center.1) / radius,
        }
    }
}

#[pyfunction]
fn draw_gradient(
    py: Python<'_>, image: &mut Image, mask: &Image, center: (f64, f64), end: Option<(f64, f64)>, radius: f64, stops: Vec<(f64, Vec<u8>)>,
    blend: bool,
) -> PyResult<()> {
    let mode = paint_mode(image, blend)?;
    let gradient = if let Some(end) = end {
        let (dx, dy) = (end.0 - center.0, end.1 - center.1);
        let length = dx.hypot(dy);
        if !length.is_finite() || length <= 0.0 {
            return Err(PyValueError::new_err("gradient endpoints must be finite and distinct"));
        }
        Gradient::Linear { start: center, direction: (dx / length, dy / length), length }
    } else {
        if !center.0.is_finite() || !center.1.is_finite() || !radius.is_finite() || radius <= 0.0 {
            return Err(PyValueError::new_err("radial gradient requires a finite center and positive finite radius"));
        }
        Gradient::Radial { center, radius }
    };
    if stops.len() < 2
        || stops.iter().any(|(offset, ink)| !(0.0..=1.0).contains(offset) || ink.len() != mode.channels())
        || stops.windows(2).any(|pair| pair[0].0 >= pair[1].0)
    {
        return Err(PyValueError::new_err("gradient requires two or more strictly increasing stops in [0, 1]"));
    }
    py.detach(|| {
        paint(image, mask, blend, |x, y| {
            let t = gradient.position(x, y);
            let upper = stops.partition_point(|(offset, _)| *offset < t);
            let (start, a) = &stops[upper.saturating_sub(1)];
            let (end, b) = &stops[upper.min(stops.len() - 1)];
            let mut color = [0; 4];
            let weight = if start == end { 0.0 } else { (t - start) / (end - start) };
            for ((dst, &a), &b) in color.iter_mut().zip(a).zip(b) {
                *dst = (f64::from(a) + weight * (f64::from(b) - f64::from(a))).round() as u8;
            }
            color
        })
    })
}

#[pyfunction]
fn draw_pattern(py: Python<'_>, image: &mut Image, mask: &Image, tile: &Image, origin: (i64, i64), blend: bool) -> PyResult<()> {
    let mode = paint_mode(image, blend)?;
    let (width, height) = (i64::from(tile.width()), i64::from(tile.height()));
    if width == 0 || height == 0 || tile.bit_depth() != 8 || tile.pixel_mode() != mode || tile.palette().is_some() {
        return Err(PyValueError::new_err("pattern tile must be nonempty and match the drawing mode"));
    }
    let origin = (origin.0.rem_euclid(width), origin.1.rem_euclid(height));
    let channels = mode.channels();
    let pixels = tile.pixel_data()?;
    py.detach(|| {
        paint(image, mask, blend, |x, y| {
            let u = (x as i64 - origin.0).rem_euclid(width);
            let v = (y as i64 - origin.1).rem_euclid(height);
            let start = (v * width + u) as usize * channels;
            let mut color = [0; 4];
            color[..channels].copy_from_slice(&pixels[start..start + channels]);
            color
        })
    })
}

fn paint_mode(image: &Image, blend: bool) -> PyResult<PixelMode> {
    let mode = image.pixel_mode();
    if image.bit_depth() != 8 || !matches!(mode, PixelMode::L | PixelMode::La | PixelMode::Rgb | PixelMode::Rgba) || (blend && mode != PixelMode::Rgb)
    {
        return Err(PyValueError::new_err("paint fills require an 8-bit L, LA, RGB, or RGBA image"));
    }
    Ok(if blend { PixelMode::Rgba } else { mode })
}

fn paint(image: &mut Image, mask: &Image, blend: bool, sample: impl Fn(usize, usize) -> [u8; 4] + Sync) -> PyResult<()> {
    if mask.size() != image.size() || mask.pixel_mode() != PixelMode::L || mask.bit_depth() != 8 || mask.palette().is_some() {
        return Err(PyValueError::new_err("paint requires an L coverage mask matching the image"));
    }
    let width = image.width() as usize;
    let channels = image.pixel_mode().channels();
    let coverage = mask.pixel_data()?;
    if coverage.is_empty() {
        return Ok(());
    }
    image.ensure_owned()?;
    chunks_mut(image.pixels_mut()?, CHUNK_PIXELS * channels, |chunk, output| {
        let start = chunk * CHUNK_PIXELS;
        for (index, (pixel, &coverage)) in output.chunks_exact_mut(channels).zip(&coverage[start..]).enumerate() {
            if coverage == 0 {
                continue;
            }
            let offset = start + index;
            let ink = sample(offset % width, offset / width);
            let mut alpha = u32::from(coverage);
            if blend {
                alpha = (alpha * u32::from(ink[3]) + 127) / 255;
            }
            for (dst, src) in pixel.iter_mut().zip(ink) {
                *dst = ((u32::from(*dst) * (255 - alpha) + u32::from(src) * alpha + 127) / 255) as u8;
            }
        }
    });
    Ok(())
}
