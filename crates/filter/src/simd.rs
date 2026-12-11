use std::f64::consts::LOG2_E;
use std::simd::cmp::SimdPartialOrd;
use std::simd::num::{SimdFloat, SimdInt};
use std::simd::{Select, Simd, StdFloat};

pub(super) const LANES: usize = 4;
pub(super) type F64 = Simd<f64, LANES>;

#[inline]
pub(super) fn bands<const N: usize>(pixels: &[[f64; N]; LANES]) -> [F64; N] {
    std::array::from_fn(|band| F64::from_array(std::array::from_fn(|lane| pixels[lane][band])))
}

#[inline]
pub(super) fn pixels<const N: usize>(bands: [F64; N]) -> [[f64; N]; LANES] {
    std::array::from_fn(|lane| std::array::from_fn(|band| bands[band][lane]))
}

#[inline]
pub(super) fn partial_bands<const N: usize>(source: &[[f64; N]]) -> [F64; N] {
    if let Ok(block) = source.try_into() {
        return bands(block);
    }
    let mut block = [[0.0; N]; LANES];
    block[..source.len()].copy_from_slice(source);
    bands(&block)
}

// Reduce to [-ln(2)/2, ln(2)/2] before evaluating the Taylor polynomial.
#[inline]
pub(super) fn exp_negative(value: F64) -> F64 {
    const LN2_HI: f64 = 0.693_147_180_369_123_8;
    const LN2_LO: f64 = 1.908_214_929_270_587_7e-10;
    const COEFFICIENTS: [f64; 13] = [
        1.0,
        1.0,
        1.0 / 2.0,
        1.0 / 6.0,
        1.0 / 24.0,
        1.0 / 120.0,
        1.0 / 720.0,
        1.0 / 5040.0,
        1.0 / 40320.0,
        1.0 / 362880.0,
        1.0 / 3628800.0,
        1.0 / 39916800.0,
        1.0 / 479001600.0,
    ];
    let normal = value.simd_ge(F64::splat(-708.0));
    let x = normal.select(value, F64::splat(0.0));
    let exponent = (x * F64::splat(LOG2_E)).round();
    let fraction = (x - exponent * F64::splat(LN2_HI)) - exponent * F64::splat(LN2_LO);
    let power = F64::from_bits(((exponent.cast::<i64>() + Simd::splat(1023)).cast::<u64>()) << 52);
    let polynomial = COEFFICIENTS.into_iter().rev().fold(F64::splat(0.0), |sum, c| sum * fraction + F64::splat(c));
    let mut result = normal.select(polynomial * power, F64::splat(0.0));
    let subnormal = !normal & value.simd_gt(F64::splat(-746.0));
    if subnormal.any() {
        for (lane, x) in value.to_array().into_iter().enumerate() {
            if subnormal.test(lane) {
                result[lane] = x.exp();
            }
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn negative_exponentials_match_scalar_across_ranges() {
        for i in 0..1024 {
            let input = F64::from_array(std::array::from_fn(|lane| -((i * LANES + lane) as f64) * 0.185));
            for (actual, expected) in exp_negative(input).to_array().into_iter().zip(input.to_array().map(f64::exp)) {
                assert!((actual - expected).abs() <= expected * 5e-16, "{actual} != {expected}");
            }
        }
        let limits = F64::from_array([-0.0, f64::NEG_INFINITY, -708.1, -745.0]);
        assert_eq!(exp_negative(limits).to_array(), limits.to_array().map(f64::exp));
    }
}
