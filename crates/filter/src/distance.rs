use blanket_core::buffers::{buffer, reserved};
use blanket_core::parallel::{CHUNK_PIXELS, min_parallel_bytes, should_parallel};
use blanket_core::raster::{Image, PixelMode};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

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
        if limit <= 0.5 {
            // Distinct pixel centers are at least one pixel apart.
            for (dst, &positive) in output.as_chunks_mut::<4>().0.iter_mut().zip(&inside) {
                *dst = if positive { limit } else { -limit }.to_le_bytes();
            }
            return Image::from_float_bytes(image.width(), image.height(), output);
        }
        let rows = output.as_chunks_mut::<4>().0;
        if inside[width..] == inside[..inside.len() - width] {
            let (first, remaining) = rows.split_at_mut(width);
            line_distances(&inside[..width], first, limit);
            for row in remaining.chunks_exact_mut(width) {
                row.copy_from_slice(first);
            }
            return Image::from_float_bytes(image.width(), image.height(), output);
        }
        if width == 1 {
            line_distances(&inside, rows, limit);
            return Image::from_float_bytes(image.width(), image.height(), output);
        }
        vertical_distances(&inside, width, rows);
        // Keep at least 16 rows per envelope to bound scratch space on wide masks.
        let chunk = CHUNK_PIXELS.div_ceil(width).max(16).min(height) * width;
        let process = |(i, band): (usize, &mut [[u8; 4]])| {
            let mut envelope = Envelope::new(width)?;
            let masks = inside[i * chunk..].chunks_exact(width);
            for (mask, row) in masks.zip(band.chunks_exact_mut(width)) {
                envelope.transform(mask, row, !mask[0], limit);
                if mask[1..] != mask[..width - 1] {
                    envelope.transform(mask, row, mask[0], limit);
                }
            }
            Ok::<_, PyErr>(())
        };
        if should_parallel(rows.len(), chunk, min_parallel_bytes() / 4) {
            rows.par_chunks_mut(chunk).enumerate().try_for_each(process)?;
        } else {
            process((0, rows))?;
        }
        Image::from_float_bytes(image.width(), image.height(), output)
    })
}

fn line_distances(inside: &[bool], output: &mut [[u8; 4]], limit: f32) {
    let mut start = 0;
    for run in inside.chunk_by(|a, b| a == b) {
        if run.len() == inside.len() {
            output.fill(if run[0] { limit } else { -limit }.to_le_bytes());
            return;
        }
        let end = start + run.len();
        for (i, dst) in output[start..end].iter_mut().enumerate() {
            let left = if start == 0 { usize::MAX } else { i + 1 };
            let right = if end == inside.len() { usize::MAX } else { run.len() - i };
            let magnitude = ((left.min(right) as f64 - 0.5) as f32).min(limit);
            *dst = if run[0] { magnitude } else { -magnitude }.to_le_bytes();
        }
        start = end;
    }
}

fn classify(image: &Image, threshold: f64) -> PyResult<Vec<bool>> {
    let mode = image.pixel_mode();
    let channels = mode.channels();
    let pixels = image.raw_data()?;
    let mut inside = reserved(pixels.len() / image.raw_bytes_per_pixel())?;
    match (mode, image.bit_depth()) {
        (PixelMode::One, 8) => inside.extend(pixels.iter().map(|&sample| sample != 0)),
        (PixelMode::L | PixelMode::La | PixelMode::Rgba, 8) => {
            let cutoff = (threshold * 255.0).ceil() as u8;
            match channels {
                1 => inside.extend(pixels.iter().map(|&v| v >= cutoff)),
                2 => inside.extend(pixels.as_chunks::<2>().0.iter().map(|p| p[1] >= cutoff)),
                4 => inside.extend(pixels.as_chunks::<4>().0.iter().map(|p| p[3] >= cutoff)),
                _ => unreachable!(),
            }
        }
        (PixelMode::L | PixelMode::Rgba, 10 | 12 | 16) => {
            let cutoff = (threshold * f64::from(blanket_core::samples::maximum(image))).ceil() as u16;
            let samples = pixels.as_chunks::<2>().0;
            if channels == 1 {
                inside.extend(samples.iter().map(|&v| u16::from_le_bytes(v) >= cutoff));
            } else {
                inside.extend(samples.as_chunks::<4>().0.iter().map(|p| u16::from_le_bytes(p[3]) >= cutoff));
            }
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

// Store the nearest opposite-class vertical distance in the output until
// the horizontal pass replaces it with a signed float. MAX means no seed.
fn vertical_distances(inside: &[bool], width: usize, distances: &mut [[u8; 4]]) {
    distances[..width].fill(u32::MAX.to_ne_bytes());
    for start in (width..inside.len()).step_by(width) {
        let (before, after) = distances.split_at_mut(start);
        let above = &before[start - width..];
        let row = &mut after[..width];
        let previous = &inside[start - width..start];
        let mask = &inside[start..start + width];
        for x in 0..width {
            let distance = u32::from_ne_bytes(above[x]);
            row[x] = if mask[x] == previous[x] { distance.saturating_add(1) } else { 1 }.to_ne_bytes();
        }
    }
    for start in (width..inside.len()).step_by(width).rev() {
        let (before, after) = distances.split_at_mut(start);
        let row = &mut before[start - width..];
        let below = &after[..width];
        let mask = &inside[start - width..start];
        let next = &inside[start..start + width];
        for x in 0..width {
            let up = u32::from_ne_bytes(row[x]);
            let down = u32::from_ne_bytes(below[x]);
            row[x] = if mask[x] == next[x] { up.min(down.saturating_add(1)) } else { 1 }.to_ne_bytes();
        }
    }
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

    fn transform(&mut self, mask: &[bool], row: &mut [[u8; 4]], seed: bool, limit: f32) {
        self.sites.clear();
        // Lower envelope of the squared-distance parabolas along this line.
        for (index, (&inside, &bytes)) in mask.iter().zip(row.iter()).enumerate() {
            // Only the opposite class needs its stored distance. Seed bytes
            // may already contain the other pass's final result.
            let dy = if inside == seed { 0 } else { u32::from_ne_bytes(bytes) };
            if dy == u32::MAX {
                continue;
            }
            let distance = f64::from(dy).powi(2);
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
        for (index, (&inside, dst)) in mask.iter().zip(row).enumerate() {
            if inside == seed {
                continue;
            }
            let x = index as f64;
            while later.peek().is_some_and(|site| site.start < x) {
                active = later.next().unwrap();
            }
            let squared = (x - active.position).powi(2) + active.distance;
            let magnitude = ((squared.sqrt() - 0.5) as f32).min(limit);
            *dst = if inside { magnitude } else { -magnitude }.to_le_bytes();
        }
    }
}
