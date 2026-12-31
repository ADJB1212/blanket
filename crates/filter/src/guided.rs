use std::simd::StdFloat;
use std::simd::num::SimdFloat;

use blanket_core::Image;
use blanket_core::buffers::{copy, reserved};
use blanket_core::parallel::{CHUNK_PIXELS, chunks_mut_above, min_parallel_bytes};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::simd::{F64, LANES, bands, exp_negative, partial_bands, pixels};
use crate::working::{Color, Grid, Raster, box_mean, mean, zeros};

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(filter_guided, module)?)?;
    module.add_function(wrap_pyfunction!(filter_domain_transform, module)?)
}

fn reduce_guide(source: &Raster<'_>, target: Grid) -> PyResult<Vec<Color>> {
    source.validate()?;
    let grid = source.grid;
    let mut reduced = reserved(target.len())?;
    let (sx, sy) = (grid.width as f64 / target.width as f64, grid.height as f64 / target.height as f64);
    for y in 0..target.height {
        let (top, bottom) = (y as f64 * sy, (y + 1) as f64 * sy);
        for x in 0..target.width {
            let (left, right) = (x as f64 * sx, (x + 1) as f64 * sx);
            let mut color = [0.0; 3];
            for j in top.floor() as usize..(bottom.ceil() as usize).min(grid.height) {
                let wy = bottom.min((j + 1) as f64) - top.max(j as f64);
                for i in left.floor() as usize..(right.ceil() as usize).min(grid.width) {
                    let wx = right.min((i + 1) as f64) - left.max(i as f64);
                    for (value, sample) in color.iter_mut().zip(source.color(grid.index(i, j))) {
                        *value += sample * wx * wy;
                    }
                }
            }
            reduced.push(color.map(|value| value / (sx * sy)));
        }
    }
    Ok(reduced)
}

// Packed Cholesky factor of the regularized guide covariance.
fn factor([rr, rg, rb, gg, gb, bb]: [F64; 6], epsilon: F64) -> [F64; 6] {
    let r = (rr + epsilon).simd_max(epsilon).sqrt();
    let (gr, br) = (rg / r, rb / r);
    let g = (gg + epsilon - gr * gr).simd_max(epsilon).sqrt();
    let bg = (gb - gr * br) / g;
    let b = (bb + epsilon - br * br - bg * bg).simd_max(epsilon).sqrt();
    [r, gr, br, g, bg, b]
}

fn solve([r, gr, br, g, bg, b]: [F64; 6], rhs: [F64; 3]) -> [F64; 3] {
    let y0 = rhs[0] / r;
    let y1 = (rhs[1] - gr * y0) / g;
    let y2 = (rhs[2] - br * y0 - bg * y1) / b;
    let a2 = y2 / b;
    let a1 = (y1 - bg * a2) / g;
    [(y0 - gr * a1 - br * a2) / r, a1, a2]
}

fn moments([r, g, b]: [F64; 3]) -> [F64; 6] {
    [r * r, r * g, r * b, g * g, g * b, b * b]
}

fn dot(a: Color, b: Color) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[pyfunction]
fn filter_guided(py: Python<'_>, image: &Image, guide: &Image, radius: i64, epsilon: f64) -> PyResult<Image> {
    if radius < 0 || !epsilon.is_finite() || epsilon <= 0.0 {
        return Err(PyValueError::new_err("radius must be nonnegative and epsilon must be finite and positive"));
    }
    let radius = usize::try_from(radius).unwrap_or(usize::MAX);
    let epsilon = epsilon.max(1e-12);
    py.detach(|| {
        let source = Raster::new(image)?;
        let guide_raster = Raster::new(guide)?;
        let (grid, target) = (source.grid, guide_raster.grid);
        if target.width < grid.width || target.height < grid.height {
            return Err(PyValueError::new_err("the guide must be at least as large as the source on both axes"));
        }
        let self_guided = std::ptr::eq(image, guide);
        if radius == 0 && grid == target {
            source.validate()?;
            if !self_guided {
                guide_raster.validate()?;
            }
            return blanket_core::buffers::output(image, image.size(), copy(image.raw_data()?)?);
        }
        if radius == 0 {
            let input = source.read()?;
            guide_raster.validate()?;
            let mut output = reserved(target.len())?;
            output.extend((0..target.len()).map(|i| {
                let (x, y) = grid.source_coords(target, i);
                grid.bilinear(x, y, |j| input[j])
            }));
            return source.write(guide.size(), &output);
        }
        if !self_guided {
            source.validate()?;
        }
        let guidance = if grid == target { guide_raster.read()? } else { reduce_guide(&guide_raster, grid)? };
        let mut mean_guide = copy(&guidance)?;
        mean(grid, &mut mean_guide, radius)?;
        let mut covariance: Vec<[f64; 6]> = zeros(grid.len())?;
        for (block, guide) in covariance.chunks_mut(LANES).zip(guidance.chunks(LANES)) {
            block.copy_from_slice(&pixels(moments(partial_bands(guide)))[..block.len()]);
        }
        mean(grid, &mut covariance, radius)?;
        for (block, guide) in covariance.chunks_mut(LANES).zip(mean_guide.chunks(LANES)) {
            let product = moments(partial_bands(guide));
            let covariance = partial_bands(block);
            block.copy_from_slice(&pixels(std::array::from_fn(|c| covariance[c] - product[c]))[..block.len()]);
        }
        if !self_guided {
            for block in covariance.chunks_mut(LANES) {
                block.copy_from_slice(&pixels(factor(partial_bands(block), F64::splat(epsilon)))[..block.len()]);
            }
        }
        let mut output: Vec<Color> = zeros(target.len())?;
        let mut coefficients: Vec<[f64; 4]> = zeros(grid.len())?;
        let mut scratch = crate::working::mean_scratch(grid, radius)?;
        for channel in 0..source.colors {
            if !self_guided {
                for (i, (block, guide)) in coefficients.chunks_mut(LANES).zip(guidance.chunks(LANES)).enumerate() {
                    let [r, g, b] = partial_bands(guide);
                    let p =
                        F64::from_array(std::array::from_fn(|lane| if lane < block.len() { source.sample(i * LANES + lane, channel) } else { 0.0 }));
                    block.copy_from_slice(&pixels([r * p, g * p, b * p, p])[..block.len()]);
                }
                box_mean(grid, &mut coefficients, &mut scratch, radius);
            }
            for ((block, guide), matrix) in coefficients.chunks_mut(LANES).zip(mean_guide.chunks(LANES)).zip(covariance.chunks(LANES)) {
                let guide = partial_bands(guide);
                let [x, y, z] = guide;
                let packed = partial_bands(matrix);
                let (p, rhs, factors) = if self_guided {
                    // Cov(guide, source band) is a column of the guide covariance.
                    let column = [[0, 1, 2], [1, 3, 4], [2, 4, 5]][channel];
                    (guide[channel], column.map(|c| packed[c]), factor(packed, F64::splat(epsilon)))
                } else {
                    let [r, g, b, p] = partial_bands(block);
                    (p, [r - x * p, g - y * p, b - z * p], packed)
                };
                let [a, b, c] = solve(factors, rhs);
                let intercept = p - (a * x + b * y + c * z);
                block.copy_from_slice(&pixels([a, b, c, intercept])[..block.len()]);
            }
            box_mean(grid, &mut coefficients, &mut scratch, radius);
            chunks_mut_above(&mut output, CHUNK_PIXELS, min_parallel_bytes(), |chunk, colors| {
                for (j, color) in colors.iter_mut().enumerate() {
                    let i = chunk * CHUNK_PIXELS + j;
                    let [r, g, b, bias] = if grid == target {
                        coefficients[i]
                    } else {
                        let (x, y) = grid.source_coords(target, i);
                        grid.bilinear(x, y, |k| coefficients[k])
                    };
                    let guide = if grid == target { guidance[i] } else { guide_raster.color(i) };
                    color[channel] = dot([r, g, b], guide) + bias;
                }
            });
        }
        drop((guidance, mean_guide, covariance, coefficients, scratch));
        source.write(guide.size(), &output)
    })
}

fn fill_weights(domain: &[f64], weights: &mut [f64], scale: f64) {
    let (values, tail) = domain.as_chunks::<LANES>();
    let (weights, last) = weights.as_chunks_mut::<LANES>();
    for (&values, output) in values.iter().zip(weights) {
        *output = exp_negative(F64::from_array(values) * F64::splat(-scale)).to_array();
    }
    for (&value, weight) in tail.iter().zip(last) {
        *weight = (-scale * value).exp();
    }
}

fn mix_pixel(dst: &mut Color, previous: Color, weight: f64) {
    let [r, g, b] = *dst;
    let current = F64::from_array([r, g, b, 0.0]);
    let [r, g, b] = previous;
    let other = F64::from_array([r, g, b, 0.0]);
    let [r, g, b, _] = (current + F64::splat(weight) * (other - current)).to_array();
    *dst = [r, g, b];
}

fn mix_rows(current: &mut [Color], previous: &[Color], weights: &[f64]) {
    let (output, tail) = current.as_chunks_mut::<LANES>();
    let (input, last) = previous.as_chunks::<LANES>();
    let (weights, last_weights) = weights.as_chunks::<LANES>();
    for ((output, input), &weights) in output.iter_mut().zip(input).zip(weights) {
        let current = bands(output);
        let previous = bands(input);
        let weights = F64::from_array(weights);
        *output = pixels(std::array::from_fn(|c| current[c] + weights * (previous[c] - current[c])));
    }
    for ((out, &input), &weight) in tail.iter_mut().zip(last).zip(last_weights) {
        mix_pixel(out, input, weight);
    }
}

fn domain_differences(high: &[Color], low: &[Color], output: &mut [f64], range: f64, spatial: f64) {
    let (high, high_tail) = high.as_chunks::<LANES>();
    let (low, low_tail) = low.as_chunks::<LANES>();
    let (blocks, tail) = output.as_chunks_mut::<LANES>();
    for ((high, low), output) in high.iter().zip(low).zip(blocks) {
        let high = bands(high);
        let low = bands(low);
        let [r, g, b]: [F64; 3] = std::array::from_fn(|c| (high[c] - low[c]).abs());
        *output = ((r + g + b) / F64::splat(range) + F64::splat(spatial)).to_array();
    }
    for ((&high, &low), output) in high_tail.iter().zip(low_tail).zip(tail) {
        let difference = high.into_iter().zip(low).map(|(a, b)| (a - b).abs()).sum::<f64>();
        *output = difference / range + spatial;
    }
}

fn recursive_filter(colors: &mut [Color], horizontal: &[f64], vertical: &[f64], weights: &mut [f64], grid: Grid, scale: f64) {
    let width = grid.width;
    if width > 1 {
        fill_weights(horizontal, weights, scale);
        for (row, weights) in colors.chunks_exact_mut(width).zip(weights.chunks_exact(width)) {
            for x in 1..width {
                let previous = row[x - 1];
                mix_pixel(&mut row[x], previous, weights[x]);
            }
            for x in (1..width).rev() {
                let previous = row[x];
                mix_pixel(&mut row[x - 1], previous, weights[x]);
            }
        }
    }
    if grid.height > 1 {
        fill_weights(vertical, weights, scale);
        for y in 1..grid.height {
            let start = y * width;
            let (above, below) = colors.split_at_mut(start);
            mix_rows(&mut below[..width], &above[start - width..], &weights[start..start + width]);
        }
        for y in (1..grid.height).rev() {
            let start = y * width;
            let (above, below) = colors.split_at_mut(start);
            mix_rows(&mut above[start - width..], &below[..width], &weights[start..start + width]);
        }
    }
}

#[pyfunction]
fn filter_domain_transform(py: Python<'_>, image: &Image, guide: &Image, spatial_sigma: f64, range_sigma: f64, iterations: i32) -> PyResult<Image> {
    if !spatial_sigma.is_finite() || spatial_sigma <= 0.0 || !range_sigma.is_finite() || range_sigma <= 0.0 || !(1..=8).contains(&iterations) {
        return Err(PyValueError::new_err("spatial_sigma and range_sigma must be finite and positive, and iterations must be in [1, 8]"));
    }
    py.detach(|| {
        let source = Raster::new(image)?;
        let guide_raster = Raster::new(guide)?;
        let grid = source.grid;
        if grid != guide_raster.grid {
            return Err(PyValueError::new_err("the domain transform requires an equal-sized guide"));
        }
        let guidance = guide_raster.read()?;
        let mut horizontal = if grid.width > 1 { zeros(grid.len())? } else { Vec::new() };
        let mut vertical = if grid.height > 1 { zeros(grid.len())? } else { Vec::new() };
        let spatial = spatial_sigma.recip();
        for (row, output) in guidance.chunks_exact(grid.width).zip(horizontal.chunks_exact_mut(grid.width)) {
            domain_differences(&row[1..], &row[..grid.width - 1], &mut output[1..], range_sigma, spatial);
        }
        if grid.height > 1 {
            domain_differences(&guidance[grid.width..], &guidance[..grid.len() - grid.width], &mut vertical[grid.width..], range_sigma, spatial);
        }
        let mut colors = if std::ptr::eq(image, guide) {
            guidance
        } else {
            drop(guidance);
            source.read()?
        };
        let mut weights = zeros(grid.len())?;
        let normalization = ((4.0_f64.powi(iterations) - 1.0) * 2.0 / 3.0).sqrt();
        for pass in 0..iterations {
            let scale = normalization / 2.0_f64.powi(iterations - pass - 1);
            recursive_filter(&mut colors, &horizontal, &vertical, &mut weights, grid, scale);
        }
        drop((horizontal, vertical, weights));
        source.write(image.size(), &colors)
    })
}
