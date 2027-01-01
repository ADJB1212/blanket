//! Native primitives used by the Python `ImageDraw` API.

use std::collections::VecDeque;

use blanket_core::raster::{Image, PixelMode};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyList, PyTuple};

// Include points on a stroke boundary despite floating-point roundoff.
const STROKE_EPSILON: f64 = 1e-12;
// Bound temporary coverage masks before allocating rasterization storage.
const MAX_MASK_PIXELS: usize = 100_000_000;

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    crate::bezier_path::register(module)?;
    crate::geometry::register(module)?;
    crate::paint::register(module)?;
    crate::rounded::register(module)?;
    crate::pillow::register(module)?;
    crate::path::register(module)?;
    crate::text_path::register(module)?;
    module.add_function(wrap_pyfunction!(draw_points, module)?)?;
    module.add_function(wrap_pyfunction!(draw_rectangle, module)?)?;
    module.add_function(wrap_pyfunction!(draw_path, module)?)?;
    module.add_function(wrap_pyfunction!(draw_bezier, module)?)?;
    module.add_function(wrap_pyfunction!(draw_ellipse, module)?)?;
    module.add_function(wrap_pyfunction!(draw_mask, module)?)?;
    module.add_function(wrap_pyfunction!(draw_image_mask, module)?)?;
    module.add_function(wrap_pyfunction!(raster_font_mask, module)?)?;
    module.add_function(wrap_pyfunction!(draw_floodfill, module)?)?;
    Ok(())
}

pub(crate) fn ink(image: &Image, value: &Bound<'_, PyAny>, blend: bool) -> PyResult<Vec<u8>> {
    if blend && image.pixel_mode() != PixelMode::Rgb {
        return Err(PyValueError::new_err("mode mismatch"));
    }
    image.raw_data()?;
    if !image.pixel_mode().is_wide_scalar() {
        image.pixel_data()?;
    }
    let mode = if blend { PixelMode::Rgba } else { image.pixel_mode() };
    let mut pixel = Image::from_raw_bytes(1, 1, mode, vec![0; mode.channels() * mode.sample_bytes()], image.bit_depth())?;
    pixel.putpixel((0, 0), value)?;
    pixel.into_pixels()
}

pub(crate) fn paint(image: &mut Image, x: i64, y: i64, ink: &[u8], blend: bool) -> PyResult<()> {
    paint_points(image, std::iter::once((x, y)), ink, blend)
}

fn paint_points(image: &mut Image, points: impl Iterator<Item = (i64, i64)>, ink: &[u8], blend: bool) -> PyResult<()> {
    let width = i64::from(image.width());
    let height = i64::from(image.height());
    let stride = image.pixel_mode().channels() * image.pixel_mode().sample_bytes();
    let mut offsets =
        points.filter(|&(x, y)| x >= 0 && y >= 0 && x < width && y < height).map(|(x, y)| (y as usize * width as usize + x as usize) * stride);
    let Some(first) = offsets.next() else {
        return Ok(());
    };
    let pixels = image.pixels_mut()?;
    let offsets = std::iter::once(first).chain(offsets);
    if blend {
        let alpha = u32::from(ink[3]);
        for offset in offsets {
            for (dst, src) in pixels[offset..offset + stride].iter_mut().zip(ink) {
                *dst = ((u32::from(*dst) * (255 - alpha) + u32::from(*src) * alpha + 127) / 255) as u8;
            }
        }
    } else {
        for offset in offsets {
            pixels[offset..offset + stride].copy_from_slice(ink);
        }
    }
    Ok(())
}

/// Truncate a coordinate toward zero, as Python's int() does for numbers.
fn coordinate(value: &Bound<'_, PyAny>) -> PyResult<i64> {
    match value.extract::<i64>() {
        Ok(value) => Ok(value),
        Err(_) => crate::geometry::integer(value.extract::<f64>()?),
    }
}

/// Normalize a flat coordinate sequence or a sequence of `(x, y)` pairs.
fn coords(xy: &Bound<'_, PyAny>) -> PyResult<Vec<(i64, i64)>> {
    if let Ok(points) = xy.extract::<Vec<(i64, i64)>>() {
        return Ok(points);
    }
    let values = xy.try_iter()?.collect::<PyResult<Vec<_>>>()?;
    let Some(first) = values.first() else {
        return Ok(Vec::new());
    };
    if first.is_instance_of::<PyTuple>() || first.is_instance_of::<PyList>() {
        return values
            .iter()
            .map(|pair| {
                if let Ok(tuple) = pair.cast_exact::<PyTuple>()
                    && tuple.len() == 2
                {
                    return Ok((coordinate(&tuple.get_item(0)?)?, coordinate(&tuple.get_item(1)?)?));
                }
                let items = pair.try_iter()?.collect::<PyResult<Vec<_>>>()?;
                match items.as_slice() {
                    [x, y] => Ok((coordinate(x)?, coordinate(y)?)),
                    [_] | [] => Err(PyValueError::new_err(format!("not enough values to unpack (expected 2, got {})", items.len()))),
                    _ => Err(PyValueError::new_err("too many values to unpack (expected 2)")),
                }
            })
            .collect();
    }
    if values.len() % 2 != 0 {
        return Err(PyValueError::new_err(format!("wrong number of coordinates: {}", values.len())));
    }
    values.as_chunks::<2>().0.iter().map(|[x, y]| Ok((coordinate(x)?, coordinate(y)?))).collect()
}

#[pyfunction]
fn draw_points(image: &mut Image, xy: &Bound<'_, PyAny>, value: &Bound<'_, PyAny>, blend: bool) -> PyResult<()> {
    let points = coords(xy)?;
    let ink = ink(image, value, blend)?;
    image.ensure_owned()?;
    value.py().detach(|| paint_points(image, points.into_iter(), &ink, blend))
}

#[pyfunction]
pub(crate) fn draw_rectangle(image: &mut Image, bounds: (i64, i64, i64, i64), value: &Bound<'_, PyAny>, width: i64, blend: bool) -> PyResult<()> {
    let ink = ink(image, value, blend)?;
    image.ensure_owned()?;
    let (left, top, right, bottom) = bounds;
    value.py().detach(|| {
        let size = (image.width(), image.height());
        let mut spans = SpanWriter::new(image, &ink, blend);
        if width == 0 {
            for y in top.max(0)..=bottom.min(i64::from(size.1) - 1) {
                spans.write(left, right, y)?;
            }
        } else if !blend && width > 0 && width <= right.saturating_sub(left) / 2 && width <= bottom.saturating_sub(top) / 2 {
            for y in top.max(0)..=bottom.min(i64::from(size.1) - 1) {
                if y.saturating_sub(top) < width || bottom.saturating_sub(y) < width {
                    spans.write(left, right, y)?;
                } else {
                    spans.write(left, left + width - 1, y)?;
                    spans.write(right - width + 1, right, y)?;
                }
            }
        } else {
            let ranges = outline_ranges(bounds, width, size);
            for i in ranges.into_iter().flatten() {
                spans.write(left, right, top.saturating_add(i))?;
                spans.write(left, right, bottom.saturating_sub(i))?;
                let start = top.saturating_add(width);
                let end = bottom.saturating_sub(width).saturating_add(1);
                let (first, last) = if start < end { (start, end - 1) } else { (end.saturating_add(1), start) };
                let (r, l) = (right.saturating_sub(i), left.saturating_add(i));
                for y in first.max(0)..=last.min(i64::from(size.1) - 1) {
                    spans.write(r, r, y)?;
                    spans.write(l, l, y)?;
                }
            }
        }
        Ok(())
    })
}

fn outline_ranges(bounds: (i64, i64, i64, i64), width: i64, size: (u32, u32)) -> [std::ops::Range<i64>; 4] {
    let width = width.max(0);
    let (left, top, right, bottom) = bounds;
    let interval = |origin: i64, limit: u32, increasing: bool| {
        let origin = i128::from(origin);
        let limit = i128::from(limit);
        let (start, end) = if increasing { (-origin, limit - origin) } else { (origin - limit + 1, origin + 1) };
        start.clamp(0, i128::from(width)) as i64..end.clamp(0, i128::from(width)) as i64
    };
    let mut ranges = [interval(top, size.1, true), interval(bottom, size.1, false), interval(left, size.0, true), interval(right, size.0, false)];
    ranges.sort_unstable_by_key(|range| range.start);
    let mut end = 0;
    for range in &mut ranges {
        range.start = range.start.max(end);
        end = end.max(range.end);
    }
    ranges
}

pub(crate) struct SpanWriter<'image, 'ink> {
    image: Option<&'image mut Image>,
    pixels: &'image mut [u8],
    width: i64,
    height: i64,
    stride: usize,
    ink: &'ink [u8],
    alpha: u8,
    rgb_tile: [u8; 48],
}

impl<'image, 'ink> SpanWriter<'image, 'ink> {
    pub(crate) fn new(image: &'image mut Image, ink: &'ink [u8], blend: bool) -> Self {
        let stride = image.pixel_mode().channels() * image.pixel_mode().sample_bytes();
        let alpha = if blend { ink[3] } else { 255 };
        Self {
            width: i64::from(image.width()),
            height: i64::from(image.height()),
            stride,
            ink,
            alpha,
            rgb_tile: if stride == 3 && alpha == 255 { std::array::from_fn(|i| ink[i % 3]) } else { [0; 48] },
            image: Some(image),
            pixels: &mut [],
        }
    }

    pub(crate) fn write(&mut self, left: i64, right: i64, y: i64) -> PyResult<()> {
        let left = left.max(0);
        let right = right.min(self.width - 1);
        if y < 0 || y >= self.height || left > right || self.alpha == 0 {
            return Ok(());
        }
        // Defer copy-on-write until a visible span needs painting.
        if let Some(image) = self.image.take() {
            self.pixels = image.pixels_mut()?;
        }
        let start = (y as usize * self.width as usize + left as usize) * self.stride;
        let pixels = &mut self.pixels[start..start + (right - left + 1) as usize * self.stride];
        if self.alpha != 255 {
            blanket_core::pixels::blend_solid_rgb(pixels, [self.ink[0], self.ink[1], self.ink[2]], self.alpha);
            return Ok(());
        }
        match self.stride {
            1 => pixels.fill(self.ink[0]),
            2 => fill_span::<2>(pixels, self.ink),
            3 => {
                let (tiles, tail) = pixels.as_chunks_mut::<48>();
                tiles.fill(self.rgb_tile);
                tail.copy_from_slice(&self.rgb_tile[..tail.len()]);
            }
            4 => fill_span::<4>(pixels, self.ink),
            12 => fill_span::<12>(pixels, self.ink),
            16 => fill_span::<16>(pixels, self.ink),
            _ => unreachable!(),
        }
        Ok(())
    }
}

fn fill_span<const C: usize>(pixels: &mut [u8], ink: &[u8]) {
    pixels.as_chunks_mut::<C>().0.fill(ink.try_into().unwrap());
}

pub(crate) fn coverage_paint(image: &mut Image, x: i64, y: i64, ink: &[u8], blend: bool, coverage: u8) -> PyResult<()> {
    if coverage == 255 {
        return paint(image, x, y, ink, blend);
    }
    if coverage != 0 && x >= 0 && y >= 0 && x < i64::from(image.width()) && y < i64::from(image.height()) {
        let stride = image.pixel_mode().channels();
        let offset = (y as usize * image.width() as usize + x as usize) * stride;
        let pixel = &mut image.pixels_mut()?[offset..offset + stride];
        let alpha = if blend { (u32::from(coverage) * u32::from(ink[3]) + 127) / 255 } else { u32::from(coverage) };
        for (dst, src) in pixel.iter_mut().zip(ink) {
            *dst = ((u32::from(*dst) * (255 - alpha) + u32::from(*src) * alpha + 127) / 255) as u8;
        }
    }
    Ok(())
}

fn paint_subpixel(image: &mut Image, x: i64, y: i64, ink: &[u8], blend: bool, covered: i32, samples: i32) -> PyResult<()> {
    let total = samples * samples;
    coverage_paint(image, x, y, ink, blend, ((covered * 255 + total / 2) / total) as u8)
}

fn supports_coverage(image: &Image) -> bool {
    !image.pixel_mode().is_wide_scalar() && image.palette().is_none() && !matches!(image.pixel_mode(), PixelMode::Pa | PixelMode::One)
}

pub(crate) fn check_coverage(image: &Image) -> PyResult<()> {
    if !supports_coverage(image) {
        return Err(PyValueError::new_err("anti-aliasing requires an 8-bit non-indexed image"));
    }
    Ok(())
}

fn distance_squared(point: (f64, f64), a: (f64, f64), b: (f64, f64)) -> f64 {
    let dx = b.0 - a.0;
    let dy = b.1 - a.1;
    let length = dx * dx + dy * dy;
    let t = if length == 0.0 { 0.0 } else { (((point.0 - a.0) * dx + (point.1 - a.1) * dy) / length).clamp(0.0, 1.0) };
    (point.0 - a.0 - t * dx).powi(2) + (point.1 - a.1 - t * dy).powi(2)
}

struct PathEdge {
    a: (f64, f64),
    b: (f64, f64),
    left: f64,
    right: f64,
    top: f64,
    bottom: f64,
}

impl PathEdge {
    fn new(a: (f64, f64), b: (f64, f64)) -> Self {
        Self { a, b, left: a.0.min(b.0), right: a.0.max(b.0), top: a.1.min(b.1), bottom: a.1.max(b.1) }
    }

    fn near(&self, point: (f64, f64), radius: f64) -> bool {
        point.0 >= self.left - radius && point.0 <= self.right + radius && point.1 >= self.top - radius && point.1 <= self.bottom + radius
    }

    fn crossing(&self, y: f64) -> Option<f64> {
        if (self.b.1 > y) != (self.a.1 > y) {
            let x = (self.a.0 - self.b.0) * (y - self.b.1) / (self.a.1 - self.b.1) + self.b.0;
            if !x.is_nan() {
                return Some(x);
            }
        }
        None
    }
}

fn path_contains(edges: &[&PathEdge], crossings: &[f64], point: (f64, f64)) -> bool {
    (crossings.len() - crossings.partition_point(|&x| x <= point.0)) % 2 != 0
        || edges.iter().any(|edge| edge.near(point, STROKE_EPSILON.sqrt()) && distance_squared(point, edge.a, edge.b) < STROKE_EPSILON)
}

fn advance_edges<'a>(edges: &[&'a PathEdge], next: &mut usize, active: &mut Vec<&'a PathEdge>, x: f64, margin: f64) {
    active.retain(|edge| edge.right + margin >= x - 0.5);
    while *next < edges.len() && edges[*next].left - margin <= x + 0.5 {
        let edge = edges[*next];
        if edge.right + margin >= x - 0.5 {
            active.push(edge);
        }
        *next += 1;
    }
}

pub(crate) fn thin_line(image: &mut Image, a: (f64, f64), b: (f64, f64), ink: &[u8], blend: bool) -> PyResult<()> {
    let dx = b.0 - a.0;
    let dy = b.1 - a.1;
    let horizontal = dx.abs() > dy.abs();
    let (start, delta, minor, limit) = if horizontal { (a.0, dx, dy, image.width()) } else { (a.1, dy, dx, image.height()) };
    if delta == 0.0 {
        return Ok(());
    }
    let length = delta.abs();
    let sign = delta.signum();
    let end = start + delta;
    let first = start.min(end).ceil().clamp(0.0, f64::from(limit)) as u32;
    let last = (start.max(end).floor() + 1.0).clamp(0.0, f64::from(limit)) as u32;
    let points = (first..last).filter_map(|coordinate| {
        let step = (f64::from(coordinate) - start) * sign;
        if step < 0.0 || step >= length {
            return None;
        }
        let offset = (step * minor.abs() / length + 0.5).floor() * minor.signum();
        Some(if horizontal { (i64::from(coordinate), (a.1 + offset) as i64) } else { ((a.0 + offset) as i64, i64::from(coordinate)) })
    });
    paint_points(image, points, ink, blend)
}

#[pyfunction]
pub(crate) fn draw_ellipse(
    image: &mut Image, bounds: (i64, i64, i64, i64), value: &Bound<'_, PyAny>, width: i64, blend: bool, antialias: bool,
) -> PyResult<()> {
    let ink = ink(image, value, blend)?;
    image.ensure_owned()?;
    if antialias {
        check_coverage(image)?;
    }
    if bounds.2 < 0 || bounds.3 < 0 || bounds.0 >= i64::from(image.width()) || bounds.1 >= i64::from(image.height()) {
        return Ok(());
    }
    let extent_x = i128::from(bounds.2) - i128::from(bounds.0);
    let extent_y = i128::from(bounds.3) - i128::from(bounds.1);
    if !antialias && (0..=1_000_000).contains(&extent_x) && (0..=1_000_000).contains(&extent_y) {
        let width = width.min(extent_x.max(extent_y) as i64 + 1);
        return value.py().detach(|| crate::pillow::ellipse(image, bounds, width, &ink, blend));
    }
    let (left, top, right, bottom) = bounds;
    let rx = (right as f64 - left as f64 + 1.0) / 2.0;
    let ry = (bottom as f64 - top as f64 + 1.0) / 2.0;
    let cx = (right as f64 + left as f64) / 2.0;
    let cy = (bottom as f64 + top as f64) / 2.0;
    let inner_x = rx - width as f64;
    let inner_y = ry - width as f64;
    let samples = if antialias { 4 } else { 1 };
    value.py().detach(|| {
        for y in top.max(0)..=bottom.min(i64::from(image.height()) - 1) {
            for x in left.max(0)..=right.min(i64::from(image.width()) - 1) {
                let mut covered = 0;
                for sy in 0..samples {
                    for sx in 0..samples {
                        let dx = x as f64 + (f64::from(sx) + 0.5) / f64::from(samples) - 0.5 - cx;
                        let dy = y as f64 + (f64::from(sy) + 0.5) / f64::from(samples) - 0.5 - cy;
                        let outer = (dx / rx).powi(2) + (dy / ry).powi(2) <= 1.0;
                        let inner = width != 0 && inner_x > 0.0 && inner_y > 0.0 && (dx / inner_x).powi(2) + (dy / inner_y).powi(2) <= 1.0;
                        covered += i32::from(outer && !inner);
                    }
                }
                paint_subpixel(image, x, y, &ink, blend, covered, samples)?;
            }
        }
        Ok(())
    })
}

#[pyfunction]
fn draw_bezier(image: &mut Image, xy: &Bound<'_, PyAny>, value: &Bound<'_, PyAny>, width: f64, blend: bool, antialias: bool) -> PyResult<()> {
    let points = crate::path::parse_points(xy)?;
    let vertices = value.py().detach(|| crate::geometry::flatten_bezier(&points))?;
    draw_path(image, vertices, value, width, "stroke", blend, antialias)
}

#[pyfunction]
fn draw_path(
    image: &mut Image, points: Vec<(f64, f64)>, value: &Bound<'_, PyAny>, width: f64, style: &str, blend: bool, antialias: bool,
) -> PyResult<()> {
    let (closed, filled) = match style {
        "fill" => (true, true),
        "outline" => (true, false),
        "line" | "stroke" => (false, false),
        _ => return Err(PyValueError::new_err("invalid path style")),
    };
    let ink = ink(image, value, blend)?;
    image.ensure_owned()?;
    if antialias {
        check_coverage(image)?;
    }
    if !width.is_finite() || points.iter().any(|&(x, y)| !x.is_finite() || !y.is_finite()) {
        return Err(PyValueError::new_err("coordinates and width must be finite"));
    }
    if points.is_empty() || (!filled && width <= 0.0) {
        return Ok(());
    }
    value.py().detach(|| {
        if style == "line" && !antialias && width == 1.0 && points.iter().all(|&(x, y)| x.fract() == 0.0 && y.fract() == 0.0) {
            for pair in points.windows(2) {
                thin_line(image, pair[0], pair[1], &ink, blend)?;
            }
            let last = points[points.len() - 1];
            return paint(image, last.0 as i64, last.1 as i64, &ink, blend);
        }
        let radius = width.max(1.0) / 2.0;
        let left = points.iter().map(|p| p.0).fold(f64::INFINITY, f64::min) - radius;
        let right = points.iter().map(|p| p.0).fold(f64::NEG_INFINITY, f64::max) + radius;
        let top = points.iter().map(|p| p.1).fold(f64::INFINITY, f64::min) - radius;
        let bottom = points.iter().map(|p| p.1).fold(f64::NEG_INFINITY, f64::max) + radius;
        let samples = if antialias { 4 } else { 1 };
        let mut edges: Vec<_> = points.windows(2).map(|p| PathEdge::new(p[0], p[1])).collect();
        if closed {
            edges.push(PathEdge::new(points[points.len() - 1], points[0]));
        }
        let limit = if filled { STROKE_EPSILON } else { radius * radius + STROKE_EPSILON };
        let margin = limit.sqrt();
        let first_row = (top.floor() as i64).max(0);
        let last_row = (bottom.ceil() as i64).min(i64::from(image.height()) - 1);
        let minimum_edges = if filled { 64 } else { 1024 };
        let sorted = edges.len() >= minimum_edges && last_row.saturating_sub(first_row) >= 32;
        if sorted {
            edges.sort_unstable_by(|a, b| a.top.total_cmp(&b.top));
        }
        let mut next_edge = 0;
        let mut active: Vec<&PathEdge> = Vec::new();
        let mut nearby = Vec::new();
        let mut crossings: [Vec<f64>; 4] = std::array::from_fn(|_| Vec::new());
        for y in first_row..=last_row {
            if sorted {
                active.retain(|edge| y as f64 - 0.5 <= edge.bottom + margin);
                while next_edge < edges.len() && y as f64 + 0.5 >= edges[next_edge].top - margin {
                    let edge = &edges[next_edge];
                    if y as f64 - 0.5 <= edge.bottom + margin {
                        active.push(edge);
                    }
                    next_edge += 1;
                }
            } else {
                active.clear();
                active.extend(edges.iter().filter(|edge| y as f64 + 0.5 >= edge.top - margin && y as f64 - 0.5 <= edge.bottom + margin));
            }
            if active.is_empty() {
                continue;
            }
            let sweep_columns = active.len() >= 32 && right - left >= 32.0;
            if sweep_columns {
                active.sort_unstable_by(|a, b| a.left.total_cmp(&b.left));
            }
            nearby.clear();
            let mut next_column_edge = 0;
            if filled {
                for sy in 0..samples {
                    let scan_y = y as f64 + (f64::from(sy) + 0.5) / f64::from(samples) - 0.5;
                    let row = &mut crossings[sy as usize];
                    row.clear();
                    row.extend(active.iter().filter_map(|edge| edge.crossing(scan_y)));
                    row.sort_unstable_by(f64::total_cmp);
                }
            }
            for x in (left.floor() as i64).max(0)..=(right.ceil() as i64).min(i64::from(image.width()) - 1) {
                if sweep_columns {
                    advance_edges(&active, &mut next_column_edge, &mut nearby, x as f64, margin);
                }
                let candidates = if sweep_columns { &nearby } else { &active };
                let mut covered = 0;
                for sy in 0..samples {
                    for sx in 0..samples {
                        let point = (
                            x as f64 + (f64::from(sx) + 0.5) / f64::from(samples) - 0.5,
                            y as f64 + (f64::from(sy) + 0.5) / f64::from(samples) - 0.5,
                        );
                        let hit = if filled {
                            path_contains(candidates, &crossings[sy as usize], point)
                        } else {
                            candidates.iter().any(|edge| edge.near(point, margin) && distance_squared(point, edge.a, edge.b) < limit)
                        };
                        covered += i32::from(hit);
                    }
                }
                paint_subpixel(image, x, y, &ink, blend, covered, samples)?;
            }
        }
        Ok(())
    })
}

#[pyfunction]
fn draw_image_mask(image: &mut Image, position: (i64, i64), mask: &Image, value: &Bound<'_, PyAny>, blend: bool) -> PyResult<()> {
    if !matches!(mask.pixel_mode(), PixelMode::One | PixelMode::L) || mask.bit_depth() != 8 || mask.palette().is_some() {
        return Err(PyValueError::new_err("bad transparency mask"));
    }
    draw_mask_impl(
        image,
        position,
        (mask.width() as usize, mask.height() as usize),
        mask.pixel_data()?,
        value,
        blend,
        0,
        mask.pixel_mode() == PixelMode::One,
    )
}

#[pyfunction]
fn draw_mask(
    image: &mut Image, position: (i64, i64), size: (usize, usize), mask: &[u8], value: &Bound<'_, PyAny>, blend: bool, stroke: usize,
) -> PyResult<()> {
    draw_mask_impl(image, position, size, mask, value, blend, stroke, false)
}

fn draw_mask_impl(
    image: &mut Image, position: (i64, i64), size: (usize, usize), mask: &[u8], value: &Bound<'_, PyAny>, blend: bool, stroke: usize, bilevel: bool,
) -> PyResult<()> {
    let ink = ink(image, value, blend)?;
    image.ensure_owned()?;
    if size.0.checked_mul(size.1) != Some(mask.len()) {
        return Err(PyValueError::new_err("invalid mask size"));
    }
    if !bilevel && !supports_coverage(image) && value.py().detach(|| mask.iter().any(|&sample| sample != 0 && sample != 255)) {
        check_coverage(image)?;
    }
    let stroke = i64::try_from(stroke).map_err(|_| PyValueError::new_err("stroke is too large"))?;
    value.py().detach(|| {
        let left = (-stroke).max(position.0.saturating_neg());
        let right = (size.0 as i64).saturating_add(stroke).min(i64::from(image.width()).saturating_sub(position.0));
        let top = (-stroke).max(position.1.saturating_neg());
        let bottom = (size.1 as i64).saturating_add(stroke).min(i64::from(image.height()).saturating_sub(position.1));
        if left >= right || top >= bottom || mask.is_empty() {
            return Ok(());
        }
        let mode = image.pixel_mode();
        let width = image.width() as usize;
        let channels = mode.channels();
        let packed = image.bit_depth() == 8 && matches!(mode, PixelMode::L | PixelMode::La | PixelMode::Rgb | PixelMode::Rgba);
        let mut row = vec![0; if stroke == 0 { 0 } else { (right - left) as usize }];
        let mut queue = VecDeque::new();
        for y in top..bottom {
            let coverage = if stroke == 0 {
                &mask[y as usize * size.0 + left as usize..y as usize * size.0 + right as usize]
            } else {
                mask_row(mask, size, (left, y), stroke, &mut row, &mut queue);
                &row
            };
            if packed {
                let start = ((position.1 + y) as usize * width + (position.0 + left) as usize) * channels;
                let dst = &mut image.pixels_mut()?[start..start + coverage.len() * channels];
                match channels {
                    1 => paint_bitmap_mask::<1>(dst, coverage, &ink, blend, bilevel),
                    2 => paint_bitmap_mask::<2>(dst, coverage, &ink, blend, bilevel),
                    3 => paint_bitmap_mask::<3>(dst, coverage, &ink, blend, bilevel),
                    4 => paint_bitmap_mask::<4>(dst, coverage, &ink, blend, bilevel),
                    _ => unreachable!(),
                }
                continue;
            }
            for (x, &coverage) in (left..right).zip(coverage) {
                let coverage = if bilevel { u8::from(coverage != 0) * 255 } else { coverage };
                if mode == PixelMode::Rgba && coverage != 0 {
                    let offset = ((position.1 + y) as usize * width + (position.0 + x) as usize) * 4;
                    let dst = &image.raw_data().unwrap()[offset..offset + 4];
                    let mut pixel = [0; 4];
                    for channel in 0..4 {
                        let weight = if channel < 3 && dst[3] == 0 { 255 } else { u32::from(coverage) };
                        pixel[channel] = ((u32::from(ink[channel]) * weight + u32::from(dst[channel]) * (255 - weight) + 127) / 255) as u8;
                    }
                    paint(image, position.0.saturating_add(x), position.1.saturating_add(y), &pixel, false)?;
                } else {
                    coverage_paint(image, position.0.saturating_add(x), position.1.saturating_add(y), &ink, blend, coverage)?;
                }
            }
        }
        Ok(())
    })
}

fn paint_bitmap_mask<const C: usize>(dst: &mut [u8], mask: &[u8], ink: &[u8], blend: bool, bilevel: bool) {
    if !bilevel {
        blanket_core::pixels::paint_mask::<C>(dst, mask, ink, blend);
        return;
    }
    let mut normalized = [0; 1024];
    for (dst, mask) in dst.chunks_mut(1024 * C).zip(mask.chunks(1024)) {
        for (dst, &sample) in normalized.iter_mut().zip(mask) {
            *dst = u8::from(sample != 0) * 255;
        }
        blanket_core::pixels::paint_mask::<C>(dst, &normalized[..mask.len()], ink, blend);
    }
}

fn mask_row(mask: &[u8], size: (usize, usize), origin: (i64, i64), stroke: i64, output: &mut [u8], queue: &mut VecDeque<(i64, u8)>) {
    output.fill(0);
    let (left, y) = origin;
    if stroke == 0 {
        if y >= 0 && y < size.1 as i64 {
            let first = left.max(0);
            let last = (left + output.len() as i64).min(size.0 as i64);
            if first < last {
                output[(first - left) as usize..(last - left) as usize]
                    .copy_from_slice(&mask[y as usize * size.0 + first as usize..y as usize * size.0 + last as usize]);
            }
        }
        return;
    }
    let squared = (stroke as f64).powi(2);
    for my in y.saturating_sub(stroke).max(0)..=y.saturating_add(stroke).min(size.1 as i64 - 1) {
        let dy = (my as f64 - y as f64).powi(2);
        let mut span = (squared - dy).sqrt() as i64;
        // Correct square-root rounding at the disk boundary.
        while span > 0 && (span as f64).powi(2) + dy > squared {
            span -= 1;
        }
        while span < stroke && ((span + 1) as f64).powi(2) + dy <= squared {
            span += 1;
        }
        queue.clear();
        let source = &mask[my as usize * size.0..][..size.0];
        let mut next = left.saturating_sub(span).max(0);
        for (i, dst) in output.iter_mut().enumerate() {
            let x = left + i as i64;
            let first = x.saturating_sub(span);
            while queue.front().is_some_and(|&(index, _)| index < first) {
                queue.pop_front();
            }
            let last = x.saturating_add(span).min(size.0 as i64 - 1);
            while next <= last {
                let value = source[next as usize];
                while queue.back().is_some_and(|&(_, previous)| previous <= value) {
                    queue.pop_back();
                }
                queue.push_back((next, value));
                next += 1;
            }
            if let Some(&(_, value)) = queue.front() {
                *dst = (*dst).max(value);
            }
        }
    }
}

#[pyfunction]
fn raster_font_mask(py: Python<'_>, glyphs: Vec<Vec<u8>>, scale: usize) -> PyResult<(usize, usize, Vec<u8>)> {
    py.detach(|| font_mask(&glyphs, scale))
}

fn font_mask(glyphs: &[Vec<u8>], scale: usize) -> PyResult<(usize, usize, Vec<u8>)> {
    let rows = glyphs.first().map_or(7, Vec::len);
    if scale == 0 || !matches!(rows, 7 | 8) || glyphs.iter().any(|glyph| glyph.len() != rows) {
        return Err(PyValueError::new_err("invalid bitmap glyph or scale"));
    }
    let (columns, advance) = if rows == 8 { (8, 8) } else { (5, 6) };
    let width = glyphs
        .len()
        .checked_mul(advance)
        .and_then(|value| value.checked_mul(scale))
        .ok_or_else(|| PyValueError::new_err("font mask is too large"))?;
    let height = if glyphs.is_empty() { 0 } else { rows.checked_mul(scale).ok_or_else(|| PyValueError::new_err("font mask is too large"))? };
    let length =
        width.checked_mul(height).filter(|&length| length <= MAX_MASK_PIXELS).ok_or_else(|| PyValueError::new_err("font mask is too large"))?;
    let mut mask = vec![0; length];
    for (i, rows) in glyphs.iter().enumerate() {
        for (y, &row) in rows.iter().enumerate() {
            for x in 0..columns {
                if row & (1 << (columns - 1 - x)) != 0 {
                    for dy in 0..scale {
                        let offset = (y * scale + dy) * width + (i * advance + x) * scale;
                        mask[offset..offset + scale].fill(255);
                    }
                }
            }
        }
    }
    Ok((width, height, mask))
}

fn sample_distance(mode: PixelMode, a: &[u8], b: &[u8]) -> f64 {
    match mode {
        PixelMode::I => (f64::from(i32::from_le_bytes(a.try_into().unwrap())) - f64::from(i32::from_le_bytes(b.try_into().unwrap()))).abs(),
        PixelMode::F | PixelMode::RgbF | PixelMode::RgbaF => a
            .as_chunks::<4>()
            .0
            .iter()
            .zip(b.as_chunks::<4>().0)
            .map(|(&a, &b)| (f64::from(f32::from_le_bytes(a)) - f64::from(f32::from_le_bytes(b))).abs())
            .sum(),
        PixelMode::I16N => (f64::from(u16::from_ne_bytes(a.try_into().unwrap())) - f64::from(u16::from_ne_bytes(b.try_into().unwrap()))).abs(),
        PixelMode::I16 | PixelMode::I16L => {
            (f64::from(u16::from_le_bytes(a.try_into().unwrap())) - f64::from(u16::from_le_bytes(b.try_into().unwrap()))).abs()
        }
        PixelMode::I16B => (f64::from(u16::from_be_bytes(a.try_into().unwrap())) - f64::from(u16::from_be_bytes(b.try_into().unwrap()))).abs(),
        _ => f64::from(a.iter().zip(b).map(|(&x, &y)| u32::from(x.abs_diff(y))).sum::<u32>()),
    }
}

#[pyfunction]
fn draw_floodfill(
    py: Python<'_>, image: &mut Image, position: (i64, i64), value: &Bound<'_, PyAny>, border: Option<&Bound<'_, PyAny>>, threshold: f64,
) -> PyResult<()> {
    let fill = ink(image, value, false)?;
    let border = border.map(|value| ink(image, value, false)).transpose()?;
    image.ensure_owned()?;
    let (x, y) = position;
    if x < 0 || y < 0 || x >= i64::from(image.width()) || y >= i64::from(image.height()) {
        return Ok(());
    }
    py.detach(|| floodfill(image, (x, y), &fill, border.as_deref(), threshold))
}

fn floodfill(image: &mut Image, position: (i64, i64), fill: &[u8], border: Option<&[u8]>, threshold: f64) -> PyResult<()> {
    let (x, y) = position;
    let mode = image.pixel_mode();
    let stride = mode.channels() * mode.sample_bytes();
    let width = image.width() as usize;
    let seed_index = y as usize * width + x as usize;
    let pixels = image.pixels_mut()?;
    match stride {
        1 => flood_pixels::<1>(pixels, seed_index, width, fill, border, mode, threshold),
        2 => flood_pixels::<2>(pixels, seed_index, width, fill, border, mode, threshold),
        3 => flood_pixels::<3>(pixels, seed_index, width, fill, border, mode, threshold),
        4 => flood_pixels::<4>(pixels, seed_index, width, fill, border, mode, threshold),
        12 => flood_pixels::<12>(pixels, seed_index, width, fill, border, mode, threshold),
        16 => flood_pixels::<16>(pixels, seed_index, width, fill, border, mode, threshold),
        _ => unreachable!(),
    }
    Ok(())
}

fn flood_pixels<const C: usize>(
    pixels: &mut [u8], seed_index: usize, width: usize, fill: &[u8], border: Option<&[u8]>, mode: PixelMode, threshold: f64,
) {
    let pixels = pixels.as_chunks_mut::<C>().0;
    let fill: [u8; C] = fill.try_into().unwrap();
    let seed = pixels[seed_index];
    if sample_distance(mode, &seed, &fill) <= threshold {
        return;
    }
    if let Some(border) = border {
        let border: [u8; C] = border.try_into().unwrap();
        let matches = |pixel: &[u8; C], ink: &[u8; C]| {
            pixel == ink
                || (mode.is_float()
                    && pixel
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .zip(ink.as_chunks::<4>().0)
                        .all(|(&a, &b)| a == b || f32::from_le_bytes(a) == f32::from_le_bytes(b)))
        };
        flood_spans(pixels, seed_index, width, fill, |pixel| !matches(pixel, &border) && !matches(pixel, &fill));
    } else if mode.sample_bytes() == 1 && (0.0..1.0).contains(&threshold) {
        flood_spans(pixels, seed_index, width, fill, |pixel| *pixel == seed);
    } else {
        flood_spans(pixels, seed_index, width, fill, |pixel| *pixel != fill && sample_distance(mode, pixel, &seed) <= threshold);
    }
}

fn flood_spans<const C: usize>(pixels: &mut [[u8; C]], seed_index: usize, width: usize, fill: [u8; C], eligible: impl Fn(&[u8; C]) -> bool) {
    // Like Pillow, paint the seed even when it lies on the border.
    let count = pixels.len();
    let mut pending = vec![flood_run(pixels, seed_index, width, fill, &eligible)];
    while let Some((left, right)) = pending.pop() {
        let mut scan = |mut index: usize, end: usize| {
            while index <= end {
                if eligible(&pixels[index]) {
                    let span = flood_run(pixels, index, width, fill, &eligible);
                    index = span.1 + 1;
                    pending.push(span);
                } else {
                    index += 1;
                }
            }
        };
        if left >= width {
            scan(left - width, right - width);
        }
        if right + width < count {
            scan(left + width, right + width);
        }
    }
}

fn flood_run<const C: usize>(
    pixels: &mut [[u8; C]], index: usize, width: usize, fill: [u8; C], eligible: &impl Fn(&[u8; C]) -> bool,
) -> (usize, usize) {
    let row = index / width * width;
    let mut left = index;
    let mut right = index;
    while left > row && eligible(&pixels[left - 1]) {
        left -= 1;
    }
    while right + 1 < row + width && eligible(&pixels[right + 1]) {
        right += 1;
    }
    // Painted runs cannot be eligible again, so no image-sized visited map is needed.
    pixels[left..=right].fill(fill);
    (left, right)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scalar_distances_follow_storage_byte_order() {
        assert_eq!(sample_distance(PixelMode::I, &[0, 0, 1, 0], &[0, 1, 1, 0]), 256.0);
        assert_eq!(sample_distance(PixelMode::F, &[0, 0, 128, 63], &[0, 0, 160, 63]), 0.25);
        assert_eq!(sample_distance(PixelMode::I16N, &256_u16.to_ne_bytes(), &257_u16.to_ne_bytes()), 1.0);
    }

    #[test]
    fn float_color_spans_match_individual_pixels() {
        for mode in [PixelMode::RgbF, PixelMode::RgbaF] {
            let ink: Vec<u8> = [-0.25_f32, 1.5, 3.25, 0.5][..mode.channels()].iter().flat_map(|value| value.to_le_bytes()).collect();
            for width in [1, 15, 16, 17, 33] {
                let source = Image::from_raw_bytes(width, 3, mode, vec![0; width as usize * 3 * ink.len()], 32).unwrap();
                for (left, right) in [(-3, 5), (2, 999), (4, 2), (-9, -1), (0, i64::from(width) - 1)] {
                    for y in [-1, 0, 1, 2, 3] {
                        let mut actual = source.clone();
                        let mut expected = source.clone();
                        SpanWriter::new(&mut actual, &ink, false).write(left, right, y).unwrap();
                        for x in left..=right {
                            paint(&mut expected, x, y, &ink, false).unwrap();
                        }
                        assert_eq!(actual.raw_data().unwrap(), expected.raw_data().unwrap(), "{mode:?}, width {width}, ({left}, {y}, {right})");
                    }
                }
            }
        }
    }

    #[test]
    fn floodfill_float_color_preserves_disconnected_pixels() {
        for mode in [PixelMode::RgbF, PixelMode::RgbaF] {
            let pixel = |value: f32| value.to_le_bytes().repeat(mode.channels());
            let seed = pixel(0.0);
            let fill = pixel(1.0);
            let barrier = pixel(2.0);
            let source = [&seed, &barrier, &seed, &seed, &barrier, &seed, &seed, &barrier, &seed].map(Vec::as_slice).concat();
            let expected = [&fill, &barrier, &seed, &fill, &barrier, &seed, &fill, &barrier, &seed].map(Vec::as_slice).concat();
            for border in [None, Some(barrier.as_slice())] {
                let mut image = Image::from_raw_bytes(3, 3, mode, source.clone(), 32).unwrap();
                floodfill(&mut image, (0, 1), &fill, border, 0.0).unwrap();
                assert_eq!(image.raw_data().unwrap(), expected, "{mode:?}, border {border:?}");
            }
        }
    }

    #[test]
    fn horizontal_edge_sweep_preserves_fill_and_stroke_samples() {
        let mut edges: Vec<_> = (0..257)
            .map(|i| {
                let x = (i * 719 % 271) as f64 / 4.0 - 15.0;
                let y = (i * 31 % 97) as f64 / 8.0 - 6.0;
                PathEdge::new((x, y), (x + (i % 7) as f64 - 3.0, y + (i % 5) as f64 - 2.0))
            })
            .collect();
        edges.push(PathEdge::new((-100.0, 0.0), (100.0, 0.0)));
        edges.push(PathEdge::new((0.0, -100.0), (0.0, 100.0)));
        let mut sorted: Vec<_> = edges.iter().collect();
        sorted.sort_unstable_by(|a, b| a.left.total_cmp(&b.left));
        for margin in [STROKE_EPSILON.sqrt(), 0.5, 3.0, 20.0] {
            let mut next = 0;
            let mut nearby = Vec::new();
            for x in -20..80 {
                advance_edges(&sorted, &mut next, &mut nearby, f64::from(x), margin);
                for y in [-5.0, -0.375, 0.0, 0.375, 5.0] {
                    let mut crossings: Vec<_> = edges.iter().filter_map(|edge| edge.crossing(y)).collect();
                    crossings.sort_unstable_by(f64::total_cmp);
                    for offset in [-0.375, -0.125, 0.0, 0.125, 0.375] {
                        let point = (f64::from(x) + offset, y);
                        assert_eq!(path_contains(&nearby, &crossings, point), path_contains(&sorted, &crossings, point));
                        let hit = |edge: &&PathEdge| edge.near(point, margin) && distance_squared(point, edge.a, edge.b) < margin * margin;
                        assert_eq!(nearby.iter().any(hit), sorted.iter().any(hit));
                    }
                }
            }
        }
    }

    #[test]
    fn clipped_mask_rows_match_disk_reference() {
        for width in [1, 7, 33] {
            let height = 9;
            let mask: Vec<u8> = (0..width * height).map(|i| (i * 73 + i / 7) as u8).collect();
            for stroke in [0i64, 1, 2, 5, 17, 100] {
                for left in [-20, -3, 0, 5, 40] {
                    for y in [-20, -2, 0, 4, 8, 10, 30] {
                        let mut actual = [91; 23];
                        mask_row(&mask, (width, height), (left, y), stroke, &mut actual[1..22], &mut VecDeque::new());
                        for (i, &value) in actual[1..22].iter().enumerate() {
                            let x = left + i as i64;
                            let expected = mask
                                .iter()
                                .enumerate()
                                .filter_map(|(index, &sample)| {
                                    let dx = index as i64 % width as i64 - x;
                                    let dy = index as i64 / width as i64 - y;
                                    (dx * dx + dy * dy <= stroke * stroke).then_some(sample)
                                })
                                .max()
                                .unwrap_or(0);
                            assert_eq!(value, expected, "width {width}, stroke {stroke}, ({x}, {y})");
                        }
                        assert_eq!(actual[0], 91);
                        assert_eq!(actual[22], 91);
                    }
                }
            }
        }
    }

    #[test]
    fn outline_ranges_preserve_visible_iteration_order() {
        for bounds in [(-20, -10, 40, 30), (2, 3, 5, 6), (20, 20, 30, 30), (0, 0, 0, 0)] {
            for width in [1, 5, 30, 100] {
                let (left, top, right, bottom) = bounds;
                let expected: Vec<_> = (0..width)
                    .filter(|&i| {
                        (0..7).contains(&(top + i)) || (0..7).contains(&(bottom - i)) || (0..9).contains(&(left + i)) || (0..9).contains(&(right - i))
                    })
                    .collect();
                assert_eq!(outline_ranges(bounds, width, (9, 7)).into_iter().flatten().collect::<Vec<_>>(), expected);
            }
        }
        assert_eq!(outline_ranges((i64::MIN, i64::MIN, i64::MAX, i64::MAX), i64::MAX, (9, 7)).into_iter().flatten().count(), 8);
    }

    #[test]
    fn polygon_includes_edges_and_uses_even_odd_fill() {
        let contains = |points: &[(f64, f64)], point: (f64, f64)| {
            let edges: Vec<_> = points.iter().zip(points.iter().cycle().skip(1)).map(|(&a, &b)| PathEdge::new(a, b)).collect();
            let active: Vec<_> = edges.iter().collect();
            let mut crossings: Vec<_> = edges.iter().filter_map(|edge| edge.crossing(point.1)).collect();
            crossings.sort_unstable_by(f64::total_cmp);
            path_contains(&active, &crossings, point)
        };
        let square = [(0.0, 0.0), (4.0, 0.0), (4.0, 4.0), (0.0, 4.0)];
        assert!(contains(&square, (0.0, 2.0)));
        assert!(contains(&square, (4.0, 4.0)));
        assert!(contains(&square, (2.0, 2.0)));
        assert!(!contains(&square, (5.0, 2.0)));
        let twice: Vec<_> = square.iter().chain(&square).copied().collect();
        assert!(!contains(&twice, (2.0, 2.0)));
    }

    #[test]
    fn bitmap_masks_scale_without_touching_spacing() {
        let (width, height, mask) = font_mask(&[vec![16; 7], vec![1; 7]], 2).unwrap();
        assert_eq!((width, height), (24, 14));
        for row in mask.chunks_exact(width) {
            assert_eq!(&row[..2], &[255, 255]);
            assert!(row[2..20].iter().all(|&value| value == 0));
            assert_eq!(&row[20..22], &[255, 255]);
            assert_eq!(&row[22..], &[0, 0]);
        }
        assert_eq!(font_mask(&[], 1).unwrap(), (0, 0, vec![]));
    }

    #[test]
    fn flood_distance_retains_scalar_values() {
        assert_eq!(sample_distance(PixelMode::I, &i32::MIN.to_ne_bytes(), &i32::MAX.to_ne_bytes()), 4_294_967_295.0);
        assert_eq!(sample_distance(PixelMode::I16B, &1000u16.to_be_bytes(), &1001u16.to_be_bytes()), 1.0);
        assert_eq!(sample_distance(PixelMode::F, &1.25f32.to_ne_bytes(), &1.5f32.to_ne_bytes()), 0.25);
        assert!(sample_distance(PixelMode::F, &f32::NAN.to_ne_bytes(), &1.0f32.to_ne_bytes()).is_nan());
    }
}
