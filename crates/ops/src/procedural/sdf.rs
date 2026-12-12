use std::simd::Simd;
use std::simd::num::SimdFloat;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use super::{F, Image, LANES, PixelMode, Size, buffer, chunks_mut_above, positions};

enum Op {
    Circle(f64, f64, f64),
    Rectangle(f64, f64, f64, f64),
    Union,
    Intersection,
    Difference,
}

// Keep hypot's rounding at shape boundaries, including subnormal inputs.
fn hypot<const N: usize>(x: F<N>, y: f64) -> F<N> {
    Simd::from_array(x.to_array().map(|dx| dx.hypot(y)))
}

fn evaluate<const N: usize>(ops: &[Op], stack: &mut [F<N>], x: F<N>, y: f64) -> F<N> {
    let mut depth = 0;
    for op in ops {
        match *op {
            Op::Circle(cx, cy, r) => {
                stack[depth] = hypot(x - F::splat(cx), y - cy) - F::splat(r);
                depth += 1;
            }
            Op::Rectangle(left, top, right, bottom) => {
                let dx = (F::splat(left) - x).simd_max(x - F::splat(right));
                let dy = (top - y).max(y - bottom);
                let zero = F::splat(0.0);
                stack[depth] = hypot(dx.simd_max(zero), dy.max(0.0)) + dx.simd_max(F::splat(dy)).simd_min(zero);
                depth += 1;
            }
            _ => {
                depth -= 1;
                let (a, b) = (stack[depth - 1], stack[depth]);
                stack[depth - 1] = match op {
                    Op::Union => a.simd_min(b),
                    Op::Intersection => a.simd_max(b),
                    _ => a.simd_max(-b),
                };
            }
        }
    }
    stack[0]
}

#[pyfunction]
pub(super) fn _sdf(py: Python<'_>, size: Size, program: Vec<(String, Vec<f64>)>, mask: bool) -> PyResult<Image> {
    let mut ops = Vec::new();
    let mut depth = 0;
    let mut max_depth = 0;
    for (name, args) in program {
        let op = match (name.as_str(), args.as_slice()) {
            ("circle", &[x, y, r]) => Op::Circle(x, y, r),
            ("rectangle", &[l, t, r, b]) => Op::Rectangle(l, t, r, b),
            ("union", []) if depth >= 2 => Op::Union,
            ("intersection", []) if depth >= 2 => Op::Intersection,
            ("difference", []) if depth >= 2 => Op::Difference,
            _ => return Err(PyValueError::new_err("invalid SDF expression")),
        };
        if matches!(op, Op::Circle(..) | Op::Rectangle(..)) {
            depth += 1;
            max_depth = max_depth.max(depth);
        } else {
            depth -= 1;
        }
        ops.push(op);
    }
    if depth != 1 {
        return Err(PyValueError::new_err("expected a single SDF result"));
    }
    py.detach(|| {
        let stride = if mask { 1 } else { 4 };
        let mut pixels = buffer(size, stride)?;
        chunks_mut_above(&mut pixels, size.0 as usize * stride, 16384, |y, row| {
            let mut stack = vec![F::<LANES>::splat(0.0); max_depth];
            let write = |pixel: &mut [u8], distance: f64| {
                if mask {
                    pixel[0] = if distance <= 0.0 { 255 } else { 0 };
                } else {
                    pixel.copy_from_slice(&(distance as f32).to_ne_bytes());
                }
            };
            let mut blocks = row.chunks_exact_mut(stride * LANES);
            let mut x = 0;
            for block in &mut blocks {
                let distances = evaluate(&ops, &mut stack, positions(x), y as f64);
                for (pixel, d) in block.chunks_exact_mut(stride).zip(distances.to_array()) {
                    write(pixel, d);
                }
                x += LANES;
            }
            let tail = blocks.into_remainder();
            if !tail.is_empty() {
                let mut scalar = vec![F::<1>::splat(0.0); max_depth];
                for pixel in tail.chunks_exact_mut(stride) {
                    write(pixel, evaluate(&ops, &mut scalar, positions(x), y as f64)[0]);
                    x += 1;
                }
            }
        });
        if mask { Image::from_pixels(size.0, size.1, PixelMode::L, pixels, None) } else { Image::from_float_bytes(size.0, size.1, pixels) }
    })
}
