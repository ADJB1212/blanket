//! Native trim bounds, text skew estimation, and page boundary detection.

use std::simd::cmp::{SimdPartialEq, SimdPartialOrd};
use std::simd::num::SimdFloat;
use std::simd::{Mask, Simd, StdFloat};

use blanket_core::Image;
use blanket_core::samples::SampleReader;
use blanket_kernels::parallel::chunks_mut_above;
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
        let mut background = [0.0; 4];
        let border = if let Some(values) = color.as_deref() {
            values
        } else {
            if !alpha {
                for (i, value) in background[..channels].iter_mut().enumerate() {
                    *value = read(i);
                }
            }
            &background[..channels]
        };
        let bytes = image.bit_depth() == 8;
        let exact_bytes = bytes && tolerance == 0.0 && border.iter().all(|&v| v == f64::from(v as f32));
        let limit = Simd::splat(tolerance);
        let end = width / 16 * 16;
        let row_bounds = |y: u32, known_left: u32, known_right: u32| {
            let (mut left, mut right) = (width, 0);
            let first_end = known_left.div_ceil(16).min(width / 16);
            let last_start = first_end.max(known_right / 16);
            for block in (0..first_end).chain(last_start..width / 16) {
                let x = block * 16;
                let pixel = y as usize * width as usize + x as usize;
                let content = if alpha && bytes {
                    samples.band(pixel, channels - 1).simd_gt(Simd::splat(tolerance.floor() as f32)).to_bitmask()
                } else if alpha {
                    let values = samples.band_f64(pixel, channels - 1);
                    (values.is_finite() & values.simd_gt(limit)).to_bitmask()
                } else if exact_bytes {
                    let mut content = Mask::<i32, 16>::splat(false);
                    for (channel, &background) in border.iter().enumerate() {
                        content |= samples.band(pixel, channel).simd_ne(Simd::splat(background as f32));
                    }
                    content.to_bitmask()
                } else {
                    let mut content = Mask::<i64, 16>::splat(false);
                    for (channel, &background) in border.iter().enumerate() {
                        let values = samples.band_f64(pixel, channel);
                        let matches = if background.is_nan() {
                            values.is_nan()
                        } else {
                            let background = Simd::splat(background);
                            values.simd_eq(background) | (values - background).abs().simd_le(limit)
                        };
                        content |= !matches;
                    }
                    content.to_bitmask()
                };
                if content != 0 {
                    left = left.min(x + content.trailing_zeros());
                    right = right.max(x + (u64::BITS - content.leading_zeros()));
                }
            }
            for x in end..width {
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
                    right = right.max(x + 1);
                }
            }
            (left < right).then_some((left, right))
        };
        let scan = |y| row_bounds(y, width, 0).map(|bounds| (y, bounds));
        let Some((top, (mut left, mut right))) = (0..height).find_map(scan) else {
            return Ok(None);
        };
        let mut bottom = top;
        if let Some((y, (lo, hi))) = (top + 1..height).rev().find_map(scan) {
            bottom = y;
            left = left.min(lo);
            right = right.max(hi);
        }
        for y in top + 1..bottom {
            if left == 0 && right == width {
                break;
            }
            if let Some((lo, hi)) = row_bounds(y, left, right) {
                left = left.min(lo);
                right = right.max(hi);
            }
        }
        Ok(Some((left, top, right, bottom + 1)))
    })
}

fn contrast(samples: &[f64], level: f64) -> f64 {
    let (blocks, tail) = samples.as_chunks::<8>();
    let mut maximum = Simd::<f64, 8>::splat(0.0);
    for &block in blocks {
        maximum = maximum.simd_max((Simd::from_array(block) - Simd::splat(level)).abs());
    }
    tail.iter().map(|v| (v - level).abs()).fold(maximum.reduce_max(), f64::max)
}

fn foreground_mask(samples: &[f64], level: f64, contrast: f64) -> Vec<bool> {
    let (blocks, tail) = samples.as_chunks::<8>();
    let mut mask = Vec::with_capacity(samples.len());
    for &block in blocks {
        let strength = (Simd::from_array(block) - Simd::splat(level)).abs() / Simd::splat(contrast);
        mask.extend(strength.simd_ge(Simd::splat(0.35)).to_array());
    }
    mask.extend(tail.iter().map(|v| (v - level).abs() / contrast >= 0.35));
    mask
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
        if max_angle == 0.0 || width.min(height) < 2 {
            return Ok(0.0);
        }
        let level = border_level(&samples, width, height);
        let contrast = contrast(&samples, level);
        if contrast == 0.0 {
            return Ok(0.0);
        }
        let (mut xs, mut ys, mut weights) = (Vec::new(), Vec::new(), Vec::new());
        for (i, &value) in samples.iter().enumerate() {
            let weight = ((value - level).abs() / contrast - 0.2).max(0.0);
            if weight > 0.0 {
                xs.push((i % width) as f64);
                ys.push((i / width) as f64);
                weights.push(weight);
            }
        }
        if weights.len() < 8 {
            return Ok(0.0);
        }
        let score = |angle: f64, rows: &mut [f64]| {
            rows.fill(0.0);
            let (sin, cos) = angle.to_radians().sin_cos();
            let end = weights.len() / 4 * 4;
            for i in (0..end).step_by(4) {
                let row = Simd::<f64, 4>::from_slice(&ys[i..]) * Simd::splat(cos) - Simd::from_slice(&xs[i..]) * Simd::splat(sin)
                    + Simd::splat(width as f64);
                let floor = row.floor();
                let first = floor.cast::<usize>();
                let fraction = row - floor;
                let weight = Simd::from_slice(&weights[i..]);
                let upper = (Simd::splat(1.0) - fraction) * weight;
                let lower = fraction * weight;
                for lane in 0..4 {
                    let row = first[lane];
                    rows[row] += upper[lane];
                    rows[row + 1] += lower[lane];
                }
            }
            for i in end..weights.len() {
                let row = ys[i] * cos - xs[i] * sin + width as f64;
                let first = row as usize;
                let fraction = row - first as f64;
                rows[first] += (1.0 - fraction) * weights[i];
                rows[first + 1] += fraction * weights[i];
            }
            rows.iter().map(|v| v * v).sum::<f64>()
        };
        let steps = (max_angle / step).ceil() as usize;
        let mut scores = Vec::with_capacity(steps * 2 + 1);
        scores.push((0.0, 0.0));
        for i in 1..=steps {
            let offset = (i as f64 * step).min(max_angle);
            scores.extend([(-offset, 0.0), (offset, 0.0)]);
        }
        let minimum_bytes = if weights.len() >= 4096 { 0 } else { usize::MAX };
        chunks_mut_above(&mut scores, 4, minimum_bytes, |_, scores| {
            let mut rows = vec![0.0; width * 2 + height + 2];
            for (angle, energy) in scores {
                *energy = score(*angle, &mut rows);
            }
        });
        let best = scores.into_iter().reduce(|best, sample| if sample.1 > best.1 { sample } else { best }).unwrap();
        Ok(best.0)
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

fn take_run(row: &mut [bool], x: usize) -> std::ops::Range<usize> {
    let mut start = x;
    let mut end = x + 1;
    while start > 0 && row[start - 1] {
        start -= 1;
    }
    while end < row.len() && row[end] {
        end += 1;
    }
    row[start..end].fill(false);
    start..end
}

#[pyfunction]
fn ops_page_quad(py: Python<'_>, image: &Image) -> PyResult<Option<[Point; 4]>> {
    py.detach(|| {
        let (samples, width, height) = document_samples(image)?;
        if width.min(height) < 3 {
            return Ok(None);
        }
        let level = border_level(&samples, width, height);
        let contrast = contrast(&samples, level);
        if contrast == 0.0 {
            return Ok(None);
        }
        let mut foreground = foreground_mask(&samples, level, contrast);
        let mut pending = Vec::new();
        let mut largest = 0;
        let mut rows = vec![(width, 0); height];
        let mut current = rows.clone();
        let mut dirty = 0..0;
        for seed in 0..foreground.len() {
            if !foreground[seed] {
                continue;
            }
            let top = seed / width;
            pending.push((top, take_run(&mut foreground[top * width..][..width], seed % width)));
            current[dirty].fill((width, 0));
            let mut count = 0;
            let mut bottom = top;
            while let Some((y, run)) = pending.pop() {
                count += run.len();
                bottom = bottom.max(y);
                current[y].0 = current[y].0.min(run.start);
                current[y].1 = current[y].1.max(run.end - 1);
                for next in [y.wrapping_sub(1), y + 1] {
                    if next >= height {
                        continue;
                    }
                    let row = &mut foreground[next * width..][..width];
                    let mut x = run.start;
                    while x < run.end {
                        if row[x] {
                            let neighbor = take_run(row, x);
                            x = neighbor.end;
                            pending.push((next, neighbor));
                        } else {
                            x += 1;
                        }
                    }
                }
            }
            // Raster order guarantees the seed is on the first occupied row.
            dirty = top..bottom + 1;
            if count > largest {
                largest = count;
                std::mem::swap(&mut current, &mut rows);
                dirty = 0..height;
            }
        }
        if largest < (width * height / 20).max(9) {
            return Ok(None);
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
        if hull.len() < 4 || (largest as f64) < hull_area * 0.45 {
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
