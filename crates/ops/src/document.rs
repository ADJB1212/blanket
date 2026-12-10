//! Native trim bounds, text skew estimation, and page boundary detection.

use std::collections::VecDeque;

use blanket_core::Image;
use blanket_core::samples::SampleReader;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::alignment::luminance;
use crate::projective::Point;

type Bounds = (u32, u32, u32, u32);

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(ops_trim_bounds, module)?)?;
    module.add_function(wrap_pyfunction!(ops_skew_angle, module)?)?;
    module.add_function(wrap_pyfunction!(ops_page_quad, module)?)
}

fn invalid(message: &'static str) -> PyErr {
    PyValueError::new_err(message)
}

#[pyfunction]
fn ops_trim_bounds(py: Python<'_>, image: &Image, color: Option<Vec<f64>>, tolerance: f64, alpha: bool) -> PyResult<Option<Bounds>> {
    let channels = image.pixel_mode().channels();
    if !tolerance.is_finite() || tolerance < 0.0 || color.as_ref().is_some_and(|v| v.len() != channels) {
        return Err(invalid("tolerance must be finite and nonnegative and the border color must match the band count"));
    }
    let (width, height) = image.size();
    let samples = SampleReader::new(image)?;
    if width == 0 || height == 0 {
        return Ok(None);
    }
    py.detach(|| {
        let read = |i| samples.get_f64(i);
        let border = color.unwrap_or_else(|| (0..channels).map(read).collect());
        let (mut left, mut top, mut right, mut bottom) = (width, height, 0, 0);
        for y in 0..height {
            for x in 0..width {
                let i = (y as usize * width as usize + x as usize) * channels;
                let content = if alpha {
                    let value = read(i + channels - 1);
                    value.is_finite() && value > tolerance
                } else {
                    border.iter().enumerate().any(|(channel, &background)| {
                        let value = read(i + channel);
                        !(value == background || (value.is_nan() && background.is_nan()) || (value - background).abs() <= tolerance)
                    })
                };
                if content {
                    left = left.min(x);
                    top = top.min(y);
                    right = right.max(x + 1);
                    bottom = y + 1;
                }
            }
        }
        Ok((left < right).then_some((left, top, right, bottom)))
    })
}

fn document_samples(image: &Image) -> PyResult<(Vec<f64>, usize, usize)> {
    let (width, height) = (image.width() as usize, image.height() as usize);
    if width == 0 || height == 0 || width.max(height) > 1024 {
        return Err(invalid("document analysis requires nonempty dimensions up to 1024 pixels"));
    }
    Ok((luminance(image)?, width, height))
}

fn border_level(samples: &[f64], width: usize, height: usize) -> f64 {
    let mut boundary = Vec::with_capacity((width + height) * 2);
    boundary.extend_from_slice(&samples[..width]);
    boundary.extend_from_slice(&samples[(height - 1) * width..]);
    for y in 1..height.saturating_sub(1) {
        boundary.extend([samples[y * width], samples[y * width + width - 1]]);
    }
    let middle = boundary.len() / 2;
    *boundary.select_nth_unstable_by(middle, f64::total_cmp).1
}

#[pyfunction]
fn ops_skew_angle(py: Python<'_>, image: &Image, max_angle: f64, step: f64) -> PyResult<f64> {
    if !max_angle.is_finite() || !(0.0..=30.0).contains(&max_angle) || !step.is_finite() || step <= 0.0 || max_angle / step > 120.0 {
        return Err(invalid("deskew requires max_angle in [0, 30] and a positive step giving at most 120 steps per direction"));
    }
    py.detach(|| {
        let (samples, width, height) = document_samples(image)?;
        let level = border_level(&samples, width, height);
        let contrast = samples.iter().map(|v| (v - level).abs()).fold(0.0, f64::max);
        if contrast == 0.0 || max_angle == 0.0 || width.min(height) < 2 {
            return Ok(0.0);
        }
        let mut ink = Vec::new();
        for (i, &value) in samples.iter().enumerate() {
            let weight = ((value - level).abs() / contrast - 0.2).max(0.0);
            if weight > 0.0 {
                ink.push(((i % width) as f64, (i / width) as f64, weight));
            }
        }
        if ink.len() < 8 {
            return Ok(0.0);
        }
        let mut rows = vec![0.0; width * 2 + height + 2];
        let mut score = |angle: f64| {
            rows.fill(0.0);
            let (sin, cos) = angle.to_radians().sin_cos();
            for &(x, y, weight) in &ink {
                let row = y * cos - x * sin + width as f64;
                let first = row as usize;
                let fraction = row - first as f64;
                rows[first] += (1.0 - fraction) * weight;
                rows[first + 1] += fraction * weight;
            }
            rows.iter().map(|v| v * v).sum::<f64>()
        };
        let mut angle = 0.0;
        let mut best = score(angle);
        let steps = (max_angle / step).ceil() as usize;
        for i in 1..=steps {
            let offset = (i as f64 * step).min(max_angle);
            for candidate in [-offset, offset] {
                let energy = score(candidate);
                if energy > best {
                    angle = candidate;
                    best = energy;
                }
            }
        }
        Ok(angle)
    })
}

fn cross(a: Point, b: Point, c: Point) -> f64 {
    (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0)
}

fn hull_chain(points: impl Iterator<Item = Point>) -> Vec<Point> {
    let mut chain = Vec::new();
    for p in points {
        while chain.len() >= 2 && cross(chain[chain.len() - 2], chain[chain.len() - 1], p) <= 0.0 {
            chain.pop();
        }
        chain.push(p);
    }
    chain.pop();
    chain
}

fn area(polygon: &[Point]) -> f64 {
    polygon.iter().zip(polygon.iter().cycle().skip(1)).map(|(&(x, y), &(u, v))| x * v - y * u).sum::<f64>().abs() / 2.0
}

#[pyfunction]
fn ops_page_quad(py: Python<'_>, image: &Image) -> PyResult<Option<[Point; 4]>> {
    py.detach(|| {
        let (samples, width, height) = document_samples(image)?;
        let level = border_level(&samples, width, height);
        let contrast = samples.iter().map(|v| (v - level).abs()).fold(0.0, f64::max);
        if contrast == 0.0 || width.min(height) < 3 {
            return Ok(None);
        }
        let mut foreground: Vec<_> = samples.iter().map(|v| (v - level).abs() / contrast >= 0.35).collect();
        let mut queue = VecDeque::new();
        let mut largest = Vec::new();
        let mut component = Vec::new();
        for seed in 0..foreground.len() {
            if !foreground[seed] {
                continue;
            }
            queue.push_back(seed);
            foreground[seed] = false;
            while let Some(i) = queue.pop_front() {
                component.push(i);
                let (x, y) = (i % width, i / width);
                let neighbors =
                    [(x > 0).then(|| i - 1), (x + 1 < width).then(|| i + 1), (y > 0).then(|| i - width), (y + 1 < height).then(|| i + width)];
                for next in neighbors.into_iter().flatten() {
                    if foreground[next] {
                        foreground[next] = false;
                        queue.push_back(next);
                    }
                }
            }
            if component.len() > largest.len() {
                std::mem::swap(&mut component, &mut largest);
            }
            component.clear();
        }
        if largest.len() < (width * height / 20).max(9) {
            return Ok(None);
        }
        let mut rows = vec![(width, 0); height];
        for &i in &largest {
            let (x, y) = (i % width, i / width);
            rows[y].0 = rows[y].0.min(x);
            rows[y].1 = rows[y].1.max(x);
        }
        let mut extremes = Vec::new();
        for (y, (min, max)) in rows.into_iter().enumerate() {
            if min <= max {
                extremes.extend([(min as f64 + 0.5, y as f64 + 0.5), (max as f64 + 0.5, y as f64 + 0.5)]);
            }
        }
        extremes.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
        extremes.dedup();
        let mut hull = hull_chain(extremes.iter().copied());
        hull.extend(hull_chain(extremes.iter().rev().copied()));
        let hull_area = area(&hull);
        if hull.len() < 4 || (largest.len() as f64) < hull_area * 0.45 {
            return Ok(None);
        }
        while hull.len() > 4 {
            let loss = |i: usize| cross(hull[(i + hull.len() - 1) % hull.len()], hull[i], hull[(i + 1) % hull.len()]);
            let remove = (0..hull.len()).min_by(|&a, &b| loss(a).total_cmp(&loss(b))).unwrap();
            hull.remove(remove);
        }
        if area(&hull) < hull_area * 0.82 {
            return Ok(None);
        }
        let start = (0..4).min_by(|&a, &b| (hull[a].0 + hull[a].1).total_cmp(&(hull[b].0 + hull[b].1))).unwrap();
        hull.rotate_left(start);
        Ok(Some(hull.try_into().expect("four corners")))
    })
}
