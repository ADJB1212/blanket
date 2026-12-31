use std::f64::consts::TAU;
use std::simd::Simd;

use blanket_core::buffers::reserved;
use blanket_core::parallel::{CHUNK_PIXELS, chunks_mut_above, min_parallel_bytes};
use pyo3::PyResult;
use rustfft::num_complex::Complex;
use rustfft::{FftDirection, FftPlannerScalar};

pub(super) const LANES: usize = 4;
pub(super) type Float = Simd<f64, LANES>;

pub(super) fn parts(values: &[Complex<f64>; LANES]) -> (Float, Float) {
    (Float::from_array(values.map(|v| v.re)), Float::from_array(values.map(|v| v.im)))
}

pub(super) fn complex(real: Float, imaginary: Float) -> [Complex<f64>; LANES] {
    std::array::from_fn(|i| Complex::new(real[i], imaginary[i]))
}

pub(super) struct Transform {
    transposed: Vec<Complex<f64>>,
    planner: FftPlannerScalar<f64>,
}

impl Transform {
    pub(super) fn new(len: usize, width: usize) -> PyResult<Self> {
        let len = if width == 1 || width == len { 0 } else { len };
        let mut transposed = reserved(len)?;
        transposed.resize(len, Complex::default());
        Ok(Self { transposed, planner: FftPlannerScalar::new() })
    }

    pub(super) fn apply(&mut self, data: &mut [Complex<f64>], width: usize, direction: FftDirection) -> PyResult<()> {
        let height = data.len() / width;
        if width == 1 || height == 1 {
            return rows(data, data.len(), direction, &mut self.planner);
        }
        rows(data, width, direction, &mut self.planner)?;
        transpose(data, &mut self.transposed, width, height);
        rows(&mut self.transposed, height, direction, &mut self.planner)?;
        transpose(&self.transposed, data, height, width);
        Ok(())
    }
}

fn transpose(input: &[Complex<f64>], output: &mut [Complex<f64>], width: usize, height: usize) {
    const TILE: usize = 16;
    let band = CHUNK_PIXELS.div_ceil(height).next_multiple_of(TILE);
    chunks_mut_above(output, band * height, min_parallel_bytes(), |group, rows| {
        for y in (0..height).step_by(TILE) {
            let bottom = (y + TILE).min(height);
            for (i, row) in rows.chunks_exact_mut(height).enumerate() {
                let x = group * band + i;
                for (j, value) in row[y..bottom].iter_mut().enumerate() {
                    *value = input[(y + j) * width + x];
                }
            }
        }
    });
}

fn rows(data: &mut [Complex<f64>], width: usize, direction: FftDirection, planner: &mut FftPlannerScalar<f64>) -> PyResult<()> {
    if width >= 8 && width.is_power_of_two() {
        return radix_two(data, width, direction);
    }
    let plan = planner.plan_fft(width, direction);
    let len = plan.get_inplace_scratch_len();
    let mut scratch = reserved(len)?;
    scratch.resize(len, Complex::default());
    plan.process_with_scratch(data, &mut scratch);
    Ok(())
}

fn radix_two(data: &mut [Complex<f64>], width: usize, direction: FftDirection) -> PyResult<()> {
    let sign = if direction == FftDirection::Forward { -1.0 } else { 1.0 };
    let stages = width.trailing_zeros();
    let shift = usize::BITS - stages;
    let mut roots = reserved(width / LANES)?;
    for stage in 3..=stages {
        let count = 1 << (stage - 1);
        let step = sign * TAU / (2 * count) as f64;
        for first in (0..count).step_by(LANES) {
            let roots_block = std::array::from_fn(|j| {
                let (sin, cos) = (step * (first + j) as f64).sin_cos();
                Complex::new(cos, sin)
            });
            roots.push(parts(&roots_block));
        }
    }
    let group = CHUNK_PIXELS.div_ceil(width) * width;
    chunks_mut_above(data, group, min_parallel_bytes(), |_, rows| {
        for row in rows.chunks_exact_mut(width) {
            for i in 0..width {
                let other = i.reverse_bits() >> shift;
                if i < other {
                    row.swap(i, other);
                }
            }
            for block in row.as_chunks_mut::<4>().0 {
                let [a, b, c, d] = *block;
                let even = a + b;
                let odd = c + d;
                let difference = c - d;
                let twiddled = Complex::new(-sign * difference.im, sign * difference.re);
                *block = [even + odd, (a - b) + twiddled, even - odd, (a - b) - twiddled];
            }
            let mut root_offset = 0;
            for stage in 3..=stages {
                let half = 1 << (stage - 1);
                let count = half / LANES;
                for block in row.chunks_exact_mut(2 * half) {
                    let (left, right) = block.split_at_mut(half);
                    let left = left.as_chunks_mut::<LANES>().0;
                    let right = right.as_chunks_mut::<LANES>().0;
                    for ((a, b), &(wr, wi)) in left.iter_mut().zip(right).zip(&roots[root_offset..root_offset + count]) {
                        let (ar, ai) = parts(a);
                        let (br, bi) = parts(b);
                        let (re, im) = (br * wr - bi * wi, br * wi + bi * wr);
                        *a = complex(ar + re, ai + im);
                        *b = complex(ar - re, ai - im);
                    }
                }
                root_offset += count;
            }
        }
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transpose_handles_partial_bands_and_tiles() {
        for (width, height) in [(17, 31), (257, 139), (129, 1025)] {
            let input: Vec<_> = (0..width * height).map(|i| Complex::new(i as f64, 1.0)).collect();
            let mut output = vec![Complex::default(); input.len()];
            transpose(&input, &mut output, width, height);
            for (i, &value) in output.iter().enumerate() {
                assert_eq!(value, input[(i % height) * width + i / height]);
            }
        }
    }

    #[test]
    fn vector_transforms_match_the_scalar_planner_on_unaligned_inputs() {
        for width in [8, 16, 32, 64, 128, 512, 1024] {
            for direction in [FftDirection::Forward, FftDirection::Inverse] {
                let len = width * if width == 512 { 65 } else { 3 };
                let mut data: Vec<_> = (0..len + 2).map(|i| Complex::new((i * 43 % 109) as f64 / 109.0, (i * 39 % 97) as f64 / 97.0)).collect();
                let guards = (data[0], data[data.len() - 1]);
                let mut expected = data[1..1 + len].to_vec();
                FftPlannerScalar::new().plan_fft(width, direction).process(&mut expected);
                radix_two(&mut data[1..1 + len], width, direction).unwrap();
                for (actual, expected) in data[1..1 + len].iter().zip(expected) {
                    assert!((*actual - expected).norm() <= width as f64 * 2e-15);
                }
                assert_eq!((data[0], data[data.len() - 1]), guards);
            }
        }
    }
}
