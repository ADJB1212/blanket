use std::f64::consts::FRAC_1_SQRT_2;
use std::simd::cmp::{SimdPartialEq, SimdPartialOrd};
use std::simd::num::SimdFloat;
use std::simd::{Select, Simd, StdFloat};

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use super::{F, Image, LANES, Size, byte, grayscale, positions};

// Coordinate hashing keeps samples independent of raster size and worker order.
pub(super) fn hash(seed: u64, x: i64, y: i64) -> u64 {
    let mut z = seed ^ (x as u64).wrapping_mul(0x9e3779b97f4a7c15) ^ (y as u64).wrapping_mul(0xd1b54a32d192ed03);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}

pub(super) fn unit(seed: u64, x: i64, y: i64) -> f64 {
    (hash(seed, x, y) >> 11) as f64 / (1_u64 << 53) as f64
}

fn gradient<const N: usize>(seed: u64, i: F<N>, j: F<N>, x: F<N>, y: F<N>) -> F<N> {
    let codes = Simd::<u64, N>::from_array(std::array::from_fn(|k| hash(seed, i[k] as i64, j[k] as i64)));
    let bit = |mask| (codes & Simd::splat(mask)).simd_ne(Simd::splat(0));
    let (low, high, diagonal) = (bit(1), bit(2), bit(4));
    let axis = high.select(y, x);
    let oblique = (x + (low ^ high).select(-y, y)) * F::splat(FRAC_1_SQRT_2);
    let value = diagonal.select(oblique, axis);
    let negative = (diagonal & high) | (!diagonal & low);
    negative.select(-value, value)
}

fn perlin<const N: usize>(seed: u64, x: F<N>, y: F<N>) -> F<N> {
    let (i, j) = (x.floor(), y.floor());
    let (x, y) = (x - i, y - j);
    let one = F::splat(1.0);
    let fade = |t: F<N>| t * t * t * (t * (F::splat(6.0) * t - F::splat(15.0)) + F::splat(10.0));
    let u = fade(x);
    let row = |j, dy| gradient(seed, i, j, x, dy) * (one - u) + gradient(seed, i + one, j, x - one, dy) * u;
    row(j, y) * (one - fade(y)) + row(j + one, y - one) * fade(y)
}

fn simplex<const N: usize>(seed: u64, x: F<N>, y: F<N>) -> F<N> {
    let skew = F::splat(0.3660254037844386);
    let unskew = F::splat(0.21132486540518713);
    let s = (x + y) * skew;
    let (i, j) = ((x + s).floor(), (y + s).floor());
    let t = (i + j) * unskew;
    let (x, y) = (x - i + t, y - j + t);
    let zero = F::splat(0.0);
    let one = F::splat(1.0);
    let corner = |a: F<N>, b: F<N>| {
        let offset = (a + b) * unskew;
        let dx = x - a + offset;
        let dy = y - b + offset;
        let weight = (F::splat(0.5) - dx * dx - dy * dy).simd_max(zero);
        let squared = weight * weight;
        squared * squared * gradient(seed, i + a, j + b, dx, dy)
    };
    let lower = x.simd_gt(y);
    let middle = corner(lower.select(one, zero), lower.select(zero, one));
    F::splat(99.0) * (corner(zero, zero) + middle + corner(one, one))
}

fn worley<const N: usize>(seed: u64, x: F<N>, y: F<N>) -> F<N> {
    let (first, last) = (x[0].floor() as i64, x[N - 1].floor() as i64);
    let j = y[0].floor() as i64;
    let mut best = F::splat(2.0);
    // Adjacent lanes share feature points. Cells beyond two cannot improve the minimum.
    for a in first - 2..=last + 2 {
        for b in j - 2..=j + 2 {
            let dx = F::splat(a as f64 + unit(seed, a, b)) - x;
            let dy = b as f64 + unit(!seed, a, b) - y[0];
            best = best.simd_min(dx * dx + F::splat(dy * dy));
        }
    }
    best.sqrt()
}

#[derive(Clone, Copy)]
enum Kind {
    Perlin,
    Simplex,
    Worley,
}

struct Noise {
    kind: Kind,
    scale: f64,
    seed: u64,
    octaves: u8,
    persistence: f64,
}

impl Noise {
    fn sample<const N: usize>(&self, x: F<N>, y: f64) -> [u8; N] {
        let (mut frequency, mut weight) = (1.0 / self.scale, 1.0);
        let (mut total, mut weights) = (F::splat(0.0), 0.0);
        for octave in 0..self.octaves {
            let seed = self.seed.wrapping_add(u64::from(octave));
            let px = x * F::splat(frequency);
            let py = F::splat(y * frequency);
            let value = match self.kind {
                Kind::Perlin => perlin(seed, px, py),
                Kind::Simplex => simplex(seed, px, py),
                Kind::Worley if frequency > 2.0 => Simd::from_array(px.to_array().map(|p| worley::<1>(seed, F::splat(p), F::splat(py[0]))[0])),
                Kind::Worley => worley(seed, px, py),
            };
            total += F::splat(weight) * value;
            weights += weight;
            frequency *= 2.0;
            weight *= self.persistence;
        }
        let value = total / F::splat(weights);
        let scaled = match self.kind {
            Kind::Worley => value,
            _ => F::splat(0.5) + value * F::splat(0.5),
        };
        scaled.to_array().map(byte)
    }
}

#[pyfunction]
pub(super) fn _noise(py: Python<'_>, size: Size, kind: &str, scale: f64, seed: u64, octaves: u8, persistence: f64) -> PyResult<Image> {
    if !scale.is_finite() || scale < 1.0 || !(1..=16).contains(&octaves) {
        return Err(PyValueError::new_err("scale must be finite and >= 1, octaves must be 1..16"));
    }
    let kind = match kind {
        "perlin" => Kind::Perlin,
        "simplex" => Kind::Simplex,
        "worley" => Kind::Worley,
        _ => return Err(PyValueError::new_err("unknown noise kind")),
    };
    let noise = Noise { kind, scale, seed, octaves, persistence };
    py.detach(|| {
        grayscale(size, |y, row| {
            let (blocks, tail) = row.as_chunks_mut::<LANES>();
            for (i, block) in blocks.iter_mut().enumerate() {
                *block = noise.sample(positions(i * LANES), y as f64);
            }
            for (i, pixel) in tail.iter_mut().enumerate() {
                *pixel = noise.sample::<1>(positions(blocks.len() * LANES + i), y as f64)[0];
            }
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gradient_matches_all_scalar_directions() {
        let x = F::from_array([0.3, -0.6, -0.1, 0.8]);
        let y = F::from_array([-0.2, 0.4, 0.1, 0.0]);
        let i = positions::<LANES>(0);
        let mut seen = 0;
        for seed in 0..64 {
            let actual = gradient(seed, i, F::splat(2.0), x, y);
            for lane in 0..LANES {
                let code = hash(seed, lane as i64, 2) & 7;
                seen |= 1 << code;
                let (a, b) = (x[lane], y[lane]);
                let expected = match code {
                    0 => a,
                    1 => -a,
                    2 => b,
                    3 => -b,
                    4 => (a + b) * FRAC_1_SQRT_2,
                    5 => (a - b) * FRAC_1_SQRT_2,
                    6 => (b - a) * FRAC_1_SQRT_2,
                    _ => -(a + b) * FRAC_1_SQRT_2,
                };
                assert_eq!(actual[lane], expected);
            }
        }
        assert_eq!(seen, 255);
    }
}
