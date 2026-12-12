use std::simd::cmp::SimdPartialOrd;
use std::simd::num::SimdFloat;
use std::simd::{Select, Simd};

use blanket_core::buffers::{buffer, reserved};
use blanket_core::{Image, PixelMode};
use blanket_kernels::parallel::chunks_mut_above;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

mod noise;
mod sdf;

type Size = (u32, u32);
type Point = (f64, f64);

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(noise::_noise, module)?)?;
    module.add_function(wrap_pyfunction!(_voronoi, module)?)?;
    module.add_function(wrap_pyfunction!(_reaction_diffusion, module)?)?;
    module.add_function(wrap_pyfunction!(sdf::_sdf, module)?)?;
    Ok(())
}

const LANES: usize = 4;
type F<const N: usize> = Simd<f64, N>;

fn positions<const N: usize>(x: usize) -> F<N> {
    Simd::from_array(std::array::from_fn(|lane| (x + lane) as f64))
}

fn grayscale(size: Size, render: impl Fn(usize, &mut [u8]) + Sync) -> PyResult<Image> {
    let mut pixels = buffer(size, 1)?;
    chunks_mut_above(&mut pixels, size.0 as usize, 16384, |y, row| {
        render(y, row);
    });
    Image::from_pixels(size.0, size.1, PixelMode::L, pixels, None)
}

fn byte(value: f64) -> u8 {
    (value * 255.0).round() as u8
}

#[pyfunction]
fn _voronoi(py: Python<'_>, size: Size, sites: Vec<Point>) -> PyResult<Image> {
    if !(1..=256).contains(&sites.len()) {
        return Err(PyValueError::new_err("expected 1 to 256 Voronoi sites"));
    }
    py.detach(|| {
        grayscale(size, |y, row| {
            let (blocks, tail) = row.as_chunks_mut::<LANES>();
            for (i, block) in blocks.iter_mut().enumerate() {
                *block = nearest(&sites, positions(i * LANES), y as f64);
            }
            for (i, pixel) in tail.iter_mut().enumerate() {
                *pixel = nearest::<1>(&sites, positions(blocks.len() * LANES + i), y as f64)[0];
            }
        })
    })
}

fn nearest<const N: usize>(sites: &[Point], x: F<N>, y: f64) -> [u8; N] {
    let mut best = F::splat(f64::INFINITY);
    let mut labels = Simd::<u64, N>::splat(0);
    for (i, &(sx, sy)) in sites.iter().enumerate() {
        let dx = x - F::splat(sx);
        let dy = y - sy;
        let distance = dx * dx + F::splat(dy * dy);
        let closer = distance.simd_lt(best);
        labels = closer.select(Simd::splat(i as u64), labels);
        best = closer.select(distance, best);
    }
    labels.to_array().map(|i| i as u8)
}

fn load_pair(src: &[[f64; 2]], i: usize) -> (F<LANES>, F<LANES>) {
    let data = src[i..i + LANES].as_flattened();
    F::from_slice(data).deinterleave(F::from_slice(&data[LANES..]))
}

fn diffuse_row(current: &[[f64; 2]], row: &mut [[f64; 2]], y: usize, feed: f64, kill: f64) {
    let w = row.len();
    let start = y * w;
    let above = if start == 0 { current.len() - w } else { start - w };
    let below = (start + w) % current.len();
    let scalar = |x: usize| {
        let i = start + x;
        let [u, v] = current[i];
        let left = if x == 0 { i + w - 1 } else { i - 1 };
        let right = if x + 1 == w { i + 1 - w } else { i + 1 };
        let lap = |k: usize| current[left][k] + current[right][k] + current[above + x][k] + current[below + x][k] - 4.0 * current[i][k];
        let reaction = u * v * v;
        [(u + 0.16 * lap(0) - reaction + feed * (1.0 - u)).clamp(0.0, 1.0), (v + 0.08 * lap(1) + reaction - (feed + kill) * v).clamp(0.0, 1.0)]
    };
    row[0] = scalar(0);
    let mut x = 1;
    while x + LANES < w {
        let i = start + x;
        let (u, v) = load_pair(current, i);
        let (lu, lv) = load_pair(current, i - 1);
        let (ru, rv) = load_pair(current, i + 1);
        let (au, av) = load_pair(current, above + x);
        let (bu, bv) = load_pair(current, below + x);
        let du = lu + ru + au + bu - F::splat(4.0) * u;
        let dv = lv + rv + av + bv - F::splat(4.0) * v;
        let reaction = u * v * v;
        let next_u = u + F::splat(0.16) * du - reaction + F::splat(feed) * (F::splat(1.0) - u);
        let next_v = v + F::splat(0.08) * dv + reaction - F::splat(feed + kill) * v;
        let clamp = |values: F<LANES>| values.simd_clamp(F::splat(0.0), F::splat(1.0));
        let (a, b) = clamp(next_u).interleave(clamp(next_v));
        let dst = row[x..x + LANES].as_flattened_mut();
        a.copy_to_slice(&mut dst[..LANES]);
        b.copy_to_slice(&mut dst[LANES..]);
        x += LANES;
    }
    for (offset, pixel) in row[x..].iter_mut().enumerate() {
        *pixel = scalar(x + offset);
    }
}

#[pyfunction]
fn _reaction_diffusion(py: Python<'_>, size: Size, seed: u64, steps: u32, feed: f64, kill: f64) -> PyResult<Image> {
    let (w, h) = (size.0 as usize, size.1 as usize);
    if w == 0 || h == 0 {
        return Err(PyValueError::new_err("expected positive dimensions"));
    }
    py.detach(|| {
        let count = w.checked_mul(h).ok_or_else(|| PyValueError::new_err("image too large"))?;
        let mut current = reserved(count)?;
        let mut next = reserved(count)?;
        next.resize(count, [0.0; 2]);
        for y in 0..h {
            for x in 0..w {
                let spot = noise::hash(!seed, (x / 8) as i64, (y / 8) as i64).is_multiple_of(10);
                let center = x.abs_diff(w / 2) < 4 && y.abs_diff(h / 2) < 4;
                let v = if spot || center { 0.25 + noise::unit(seed, x as i64, y as i64) * 0.25 } else { 0.0 };
                current.push([1.0 - v, v]);
            }
        }
        // Gray-Scott with a periodic five-point Laplacian and unit time step.
        for _ in 0..steps {
            chunks_mut_above(&mut next, w, 1024 * 1024, |y, row| {
                diffuse_row(&current, row, y, feed, kill);
            });
            std::mem::swap(&mut current, &mut next);
        }
        grayscale(size, |y, row| {
            for (pixel, pair) in row.iter_mut().zip(&current[y * w..]) {
                *pixel = byte(pair[1]);
            }
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn diffusion_matches_periodic_scalar_step_and_preserves_guards() {
        for w in 1..=4 * LANES + 3 {
            let samples: Vec<_> = (0..3 * w + 1).map(|i| [noise::unit(1, i as i64, 0), noise::unit(2, i as i64, 0)]).collect();
            let src = &samples[1..];
            let guard = [-1.0; 2];
            let mut dst = vec![guard; w + 2];
            for y in 0..3 {
                diffuse_row(src, &mut dst[1..=w], y, 0.035, 0.062);
                assert_eq!(dst[0], guard);
                assert_eq!(dst[w + 1], guard);
                for x in 0..w {
                    let [u, v] = src[y * w + x];
                    let lap = |k: usize| {
                        src[y * w + (x + w - 1) % w][k] + src[y * w + (x + 1) % w][k] + src[(y + 2) % 3 * w + x][k] + src[(y + 1) % 3 * w + x][k]
                            - 4.0 * src[y * w + x][k]
                    };
                    let expected = [
                        (u + 0.16 * lap(0) - u * v * v + 0.035 * (1.0 - u)).clamp(0.0, 1.0),
                        (v + 0.08 * lap(1) + u * v * v - (0.035 + 0.062) * v).clamp(0.0, 1.0),
                    ];
                    assert_eq!(dst[x + 1], expected);
                }
            }
        }
    }
}
