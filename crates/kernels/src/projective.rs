//! Batch projection with the same arithmetic order as scalar projective warps.

use std::simd::Simd;

type Coordinates = Simd<f64, 4>;

/// Prebroadcast a row-major homography for four-position transforms.
#[derive(Clone, Copy, Debug)]
pub struct Projection {
    coefficients: [Coordinates; 9],
    affine: bool,
}

impl From<[f64; 9]> for Projection {
    fn from(matrix: [f64; 9]) -> Self {
        Self { coefficients: matrix.map(Simd::splat), affine: matrix[6..] == [0.0, 0.0, 1.0] }
    }
}

impl Projection {
    #[inline]
    pub fn project(self, x: Coordinates, y: Coordinates) -> (Coordinates, Coordinates) {
        let [a, b, c, d, e, f, g, h, i] = self.coefficients;
        let u = a * x + b * y + c;
        let v = d * x + e * y + f;
        if self.affine {
            (u, v)
        } else {
            let divisor = g * x + h * y + i;
            (u / divisor, v / divisor)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn projection_matches_independent_scalar_positions() {
        let xs = [-18.0, 0.0, 13.5, 999.5];
        let ys = [12.0, 0.0, -6.0, 70.5];
        for matrix in [[0.25, -2.0, 10.0, -0.5, 1.0, 5.0, 0.0, 0.0, 1.0], [1.25, -0.02, 52.0, 0.01, 0.95, 2.3, 0.02, 0.04, 0.0]] {
            let (actual_x, actual_y) = Projection::from(matrix).project(Coordinates::from_array(xs), Coordinates::from_array(ys));
            let [a, b, c, d, e, f, g, h, i] = matrix;
            for lane in 0..xs.len() {
                let (x, y) = (xs[lane], ys[lane]);
                let divisor = g * x + h * y + i;
                assert_eq!(actual_x[lane].to_bits(), ((a * x + b * y + c) / divisor).to_bits());
                assert_eq!(actual_y[lane].to_bits(), ((d * x + e * y + f) / divisor).to_bits());
            }
        }
    }
}
