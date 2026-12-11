use blanket_core::Image;
use blanket_core::buffers::{copy, reserved};
use blanket_core::parallel::{CHUNK_PIXELS, MIN_PARALLEL_BYTES, chunks_mut_above};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::working::{Color, Grid, Raster, box_mean, mean, zeros};

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(filter_guided, module)?)?;
    module.add_function(wrap_pyfunction!(filter_domain_transform, module)?)
}

fn reduce_guide(source: &[Color], grid: Grid, target: Grid) -> PyResult<Vec<Color>> {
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
                    for (value, sample) in color.iter_mut().zip(source[grid.index(i, j)]) {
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
fn factor([rr, rg, rb, gg, gb, bb]: [f64; 6], epsilon: f64) -> [f64; 6] {
    let r = (rr + epsilon).max(epsilon).sqrt();
    let (gr, br) = (rg / r, rb / r);
    let g = (gg + epsilon - gr * gr).max(epsilon).sqrt();
    let bg = (gb - gr * br) / g;
    let b = (bb + epsilon - br * br - bg * bg).max(epsilon).sqrt();
    [r, gr, br, g, bg, b]
}

fn solve([r, gr, br, g, bg, b]: [f64; 6], rhs: Color) -> Color {
    let y0 = rhs[0] / r;
    let y1 = (rhs[1] - gr * y0) / g;
    let y2 = (rhs[2] - br * y0 - bg * y1) / b;
    let a2 = y2 / b;
    let a1 = (y1 - bg * a2) / g;
    [(y0 - gr * a1 - br * a2) / r, a1, a2]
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
        let input = source.read()?;
        let full_guide = if std::ptr::eq(image, guide) { None } else { Some(guide_raster.read()?) };
        if radius == 0 {
            if grid == target {
                return source.write(image.size(), &input);
            }
            let mut output = reserved(target.len())?;
            output.extend((0..target.len()).map(|i| {
                let (x, y) = grid.source_coords(target, i);
                grid.bilinear(x, y, |j| input[j])
            }));
            return source.write(guide.size(), &output);
        }
        let full_guide = full_guide.as_deref().unwrap_or(&input);
        let reduced = if grid == target { None } else { Some(reduce_guide(full_guide, target, grid)?) };
        let guidance = reduced.as_deref().unwrap_or(full_guide);
        let mut mean_guide = copy(guidance)?;
        mean(grid, &mut mean_guide, radius)?;
        let mut factors = reserved(grid.len())?;
        factors.extend(guidance.iter().map(|&[r, g, b]| [r * r, r * g, r * b, g * g, g * b, b * b]));
        mean(grid, &mut factors, radius)?;
        for (covariance, &[r, g, b]) in factors.iter_mut().zip(&mean_guide) {
            for (value, product) in covariance.iter_mut().zip([r * r, r * g, r * b, g * g, g * b, b * b]) {
                *value -= product;
            }
            *covariance = factor(*covariance, epsilon);
        }
        let mut output: Vec<Color> = zeros(target.len())?;
        let mut coefficients = reserved(grid.len())?;
        let mut scratch = zeros(grid.len())?;
        for channel in 0..source.colors {
            coefficients.clear();
            coefficients.extend(guidance.iter().zip(&input).map(|(&[r, g, b], p)| {
                let p = p[channel];
                [r * p, g * p, b * p, p]
            }));
            box_mean(grid, &mut coefficients, &mut scratch, radius);
            for ((coefficient, &guide), &factor) in coefficients.iter_mut().zip(&mean_guide).zip(&factors) {
                let [r, g, b, p] = *coefficient;
                let a = solve(factor, [r - guide[0] * p, g - guide[1] * p, b - guide[2] * p]);
                *coefficient = [a[0], a[1], a[2], p - dot(a, guide)];
            }
            box_mean(grid, &mut coefficients, &mut scratch, radius);
            chunks_mut_above(&mut output, CHUNK_PIXELS, MIN_PARALLEL_BYTES, |chunk, colors| {
                for (j, color) in colors.iter_mut().enumerate() {
                    let i = chunk * CHUNK_PIXELS + j;
                    let [r, g, b, bias] = if grid == target {
                        coefficients[i]
                    } else {
                        let (x, y) = grid.source_coords(target, i);
                        grid.bilinear(x, y, |k| coefficients[k])
                    };
                    color[channel] = dot([r, g, b], full_guide[i]) + bias;
                }
            });
        }
        source.write(guide.size(), &output)
    })
}

fn recursive_pass(colors: &mut [Color], domain: &[f64], start: usize, stride: usize, len: usize, scale: f64) {
    for k in 1..len {
        let i = start + k * stride;
        let previous = colors[i - stride];
        let weight = (-scale * domain[i]).exp();
        for (value, previous) in colors[i].iter_mut().zip(previous) {
            *value += weight * (previous - *value);
        }
    }
    for k in (1..len).rev() {
        let i = start + k * stride;
        let next = colors[i];
        let weight = (-scale * domain[i]).exp();
        for (value, next) in colors[i - stride].iter_mut().zip(next) {
            *value += weight * (next - *value);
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
        let mut colors = source.read()?;
        let guidance = if std::ptr::eq(image, guide) { None } else { Some(guide_raster.read()?) };
        let guidance = guidance.as_deref().unwrap_or(&colors);
        let mut horizontal = zeros(grid.len())?;
        let mut vertical = zeros(grid.len())?;
        let distance = |a: Color, b: Color| a.into_iter().zip(b).map(|(a, b)| (a - b).abs()).sum::<f64>() / range_sigma + spatial_sigma.recip();
        for (i, &color) in guidance.iter().enumerate() {
            let (x, y) = grid.xy(i);
            if x > 0 {
                horizontal[i] = distance(color, guidance[i - 1]);
            }
            if y > 0 {
                vertical[i] = distance(color, guidance[i - grid.width]);
            }
        }
        let normalization = ((4.0_f64.powi(iterations) - 1.0) * 2.0 / 3.0).sqrt();
        for pass in 0..iterations {
            let scale = normalization / 2.0_f64.powi(iterations - pass - 1);
            for y in 0..grid.height {
                recursive_pass(&mut colors, &horizontal, y * grid.width, 1, grid.width, scale);
            }
            for x in 0..grid.width {
                recursive_pass(&mut colors, &vertical, x, grid.width, grid.height, scale);
            }
        }
        source.write(image.size(), &colors)
    })
}
