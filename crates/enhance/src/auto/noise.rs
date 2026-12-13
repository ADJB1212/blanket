//! Estimate noise by brightness and remove it with non-local means.

use std::simd::num::SimdFloat;

use super::plane::{self, Floats, LANES, Size, bands};

pub(super) const BANDS: usize = 5;
pub(super) const BLOCK: usize = 8;
/// Fraction of blocks, ranked by roughness, assumed to hold no texture.
const FLAT_BLOCKS: f32 = 0.25;
/// Corrects the low-quantile bias, calibrated on white Gaussian noise.
const QUANTILE_GAIN: f32 = 1.12;
/// Weaker noise is left alone: about three quarters of an 8-bit step.
const FLOOR: f32 = 0.003;
/// Search radius of the 21x21 window recommended by Buades et al.
const SEARCH: usize = 10;
/// Filter strength relative to the noise deviation, also from Buades et al.
const STRENGTH: f32 = 0.55;
/// Fraction of the estimated noise to remove. The remainder avoids a
/// synthetic, textureless look.
const REMOVED: f32 = 0.92;
const BAND_ROWS: usize = 16;
/// Fewest blocks for an estimate of the image and of one brightness band.
const MIN_BLOCKS: (usize, usize) = (16, 8);

/// Noise standard deviation in equal brightness bands, in normalized units.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Noise {
    bands: [f32; BANDS],
}

impl Noise {
    pub(super) fn at(&self, luma: f32) -> f32 {
        let position = (luma * BANDS as f32 - 0.5).clamp(0.0, (BANDS - 1) as f32);
        let low = self.bands[position as usize];
        let high = self.bands[position.ceil() as usize];
        low + position.fract() * (high - low)
    }

    pub(super) fn peak(&self) -> f32 {
        self.bands.into_iter().fold(0.0, f32::max)
    }

    pub(super) fn bands(&self) -> [f32; BANDS] {
        self.bands
    }

    /// Patch radius: larger patches stay discriminative under heavy noise.
    pub(super) fn patch(&self) -> usize {
        if self.peak() > 0.06 { 2 } else { 1 }
    }

    /// Band of a block's mean brightness. Clipping hides noise near the ends
    /// of the range.
    pub(super) fn band(mean: f32) -> Option<usize> {
        (0.03..0.97).contains(&mean).then(|| ((mean * BANDS as f32) as usize).min(BANDS - 1))
    }

    /// Rank 8x8 blocks by the response of Immerkaer's Laplacian-difference
    /// operator, which cancels smooth image structure, and read the noise
    /// level from the flattest blocks of each brightness band.
    pub(super) fn measure(planes: &[Vec<f32>], known: &[bool], size: Size, quantum: f32) -> Self {
        let Size { width, height } = size;
        let mut blocks: [Vec<f32>; BANDS] = Default::default();
        // Mean absolute response to deviation, for a kernel of norm 6.
        let scale = (std::f32::consts::PI / 2.0).sqrt() / 6.0 / (BLOCK * BLOCK) as f32;
        for top in (1..height.saturating_sub(BLOCK)).step_by(BLOCK) {
            for left in (1..width.saturating_sub(BLOCK)).step_by(BLOCK) {
                let visible = (top - 1..top + BLOCK + 1).all(|y| known[y * width + left - 1..][..BLOCK + 2].iter().all(|&k| k));
                if !visible {
                    continue;
                }
                let mut variance = 0.0;
                let mut mean = 0.0;
                for plane in planes {
                    let mut response = 0.0;
                    for y in top..top + BLOCK {
                        let [a, b, c] = [y - 1, y, y + 1].map(|row| &plane[row * width + left - 1..][..BLOCK + 2]);
                        for x in 1..=BLOCK {
                            let cross = a[x] + c[x] + b[x - 1] + b[x + 1];
                            let corners = a[x - 1] + a[x + 1] + c[x - 1] + c[x + 1];
                            response += (corners - 2.0 * cross + 4.0 * b[x]).abs();
                            mean += b[x];
                        }
                    }
                    variance += (response * scale).powi(2);
                }
                mean /= (planes.len() * BLOCK * BLOCK) as f32;
                if let Some(band) = Self::band(mean) {
                    blocks[band].push(variance / planes.len() as f32);
                }
            }
        }
        Self::estimate(blocks, quantum)
    }

    /// Read the level of each band from the block variances it holds.
    pub(super) fn estimate(blocks: [Vec<f32>; BANDS], quantum: f32) -> Self {
        let estimate = |values: &mut [f32]| {
            let rank = (values.len() as f32 * FLAT_BLOCKS) as usize;
            let (_, &mut variance, _) = values.select_nth_unstable_by(rank, f32::total_cmp);
            // Rounding to integer samples adds uniform noise.
            let sigma = (variance * QUANTILE_GAIN * QUANTILE_GAIN - quantum * quantum / 12.0).max(0.0).sqrt();
            if sigma < FLOOR { 0.0 } else { sigma }
        };
        let mut all = blocks.concat();
        if all.len() < MIN_BLOCKS.0 {
            return Self::default();
        }
        let global = estimate(&mut all);
        Self { bands: blocks.map(|mut values| if values.len() < MIN_BLOCKS.1 { global } else { estimate(&mut values) }) }
    }
}

fn padded(plane: &[f32], size: Size, pad: usize) -> Vec<f32> {
    let stride = size.width + 2 * pad;
    let mut output = Vec::with_capacity(stride * (size.height + 2 * pad));
    for y in 0..size.height + 2 * pad {
        let row = &plane[y.saturating_sub(pad).min(size.height - 1) * size.width..][..size.width];
        output.extend(std::iter::repeat_n(row[0], pad));
        output.extend_from_slice(row);
        output.extend(std::iter::repeat_n(row[size.width - 1], pad));
    }
    output
}

/// Average each pixel with others whose surrounding patches match in every
/// channel. Patch distances are scaled by the noise expected at the pixel's
/// brightness, so clean tonal ranges keep their texture.
pub(super) fn denoise(planes: &mut [Vec<f32>], size: Size, noise: &Noise) {
    let channels = planes.len();
    let width = size.width;
    let patch = noise.patch();
    let pad = SEARCH + patch;
    let stride = width + 2 * pad;
    let source: Vec<Vec<f32>> = planes.iter().map(|plane| padded(plane, size, pad)).collect();
    let taps = 2 * patch + 1;
    // Eight squarings of a linear ramp approximate exp(-t / STRENGTH^2).
    let falloff = 1.0 / (8.0 * STRENGTH * STRENGTH);
    let mut output = vec![0.0; size.area() * channels];
    bands(&mut output, width * channels, BAND_ROWS, |top, output| {
        let rows = output.len() / (width * channels);
        let wide = width + 2 * patch;
        let at = |row: usize, col: usize| (top + row + pad) * stride + col + pad;
        let inverse: Vec<f32> = (0..rows * width)
            .map(|i| {
                let center = at(i / width, i % width);
                let luma = source.iter().map(|plane| plane[center]).sum::<f32>() / channels as f32;
                let sigma = noise.at(luma).max(1e-6);
                1.0 / (sigma * sigma * (channels * taps * taps) as f32)
            })
            .collect();
        let mut difference = vec![0.0_f32; (rows + 2 * patch) * wide];
        let mut partial = vec![0.0_f32; (rows + 2 * patch) * width];
        let mut distance = vec![0.0_f32; rows * width];
        let mut weight = vec![0.0_f32; width];
        let mut sum = vec![0.0_f32; rows * width * channels];
        let mut total = vec![0.0_f32; rows * width];
        let mut best = vec![0.0_f32; rows * width];
        for dy in 0..=2 * SEARCH {
            for dx in 0..=2 * SEARCH {
                if (dy, dx) == (SEARCH, SEARCH) {
                    continue;
                }
                // Offset of the compared pixel within the padded plane.
                let shift = dy * stride + dx;
                let origin = |row: usize| (top + row) * stride + SEARCH;
                difference.fill(0.0);
                for plane in &source {
                    for (row, output) in difference.chunks_exact_mut(wide).enumerate() {
                        let a = &plane[origin(row) + SEARCH * stride..][..wide];
                        let b = &plane[origin(row) + shift - SEARCH..][..wide];
                        plane::apply(output, [a, b], |v, [a, b]| v + (a - b) * (a - b), |v, [a, b]| v + (a - b) * (a - b));
                    }
                }
                for (output, input) in partial.chunks_exact_mut(width).zip(difference.chunks_exact(wide)) {
                    output.copy_from_slice(&input[..width]);
                    for tap in 1..taps {
                        plane::add(output, &input[tap..]);
                    }
                }
                for (row, output) in distance.chunks_exact_mut(width).enumerate() {
                    output.copy_from_slice(&partial[row * width..][..width]);
                    for tap in 1..taps {
                        plane::add(output, &partial[(row + tap) * width..]);
                    }
                }
                for row in 0..rows {
                    let span = row * width..(row + 1) * width;
                    let distances = &distance[span.clone()];
                    let scales = &inverse[span.clone()];
                    let totals = &mut total[span.clone()];
                    let maxima = &mut best[span.clone()];
                    // Two noisy copies of one patch differ by twice the variance.
                    let end = width / LANES * LANES;
                    for x in (0..end).step_by(LANES) {
                        let d = Floats::from_slice(&distances[x..]) * Floats::from_slice(&scales[x..]);
                        let excess = (d - Floats::splat(2.0)).simd_max(Floats::splat(0.0));
                        let ramp = (Floats::splat(1.0) - excess * Floats::splat(falloff)).simd_max(Floats::splat(0.0));
                        let squared = ramp * ramp;
                        let fourth = squared * squared;
                        let w = fourth * fourth;
                        w.copy_to_slice(&mut weight[x..]);
                        (Floats::from_slice(&totals[x..]) + w).copy_to_slice(&mut totals[x..]);
                        Floats::from_slice(&maxima[x..]).simd_max(w).copy_to_slice(&mut maxima[x..]);
                    }
                    for x in end..width {
                        let excess = (distances[x] * scales[x] - 2.0).max(0.0);
                        let ramp = (1.0 - excess * falloff).max(0.0);
                        let squared = ramp * ramp;
                        let fourth = squared * squared;
                        weight[x] = fourth * fourth;
                        totals[x] += weight[x];
                        maxima[x] = maxima[x].max(weight[x]);
                    }
                    let start = (top + row + patch) * stride + shift + patch;
                    for (plane, sum) in source.iter().zip(sum.chunks_exact_mut(rows * width)) {
                        plane::apply(&mut sum[span.clone()], [&weight, &plane[start..]], |s, [w, v]| s + w * v, |s, [w, v]| s + w * v);
                    }
                }
            }
        }
        for (i, pixel) in output.chunks_exact_mut(channels).enumerate() {
            // The center counts as much as its best match.
            let own = best[i].max(1e-6);
            for (c, value) in pixel.iter_mut().enumerate() {
                let center = source[c][at(i / width, i % width)];
                let mean = (sum[c * rows * width + i] + own * center) / (total[i] + own);
                *value = center + REMOVED * (mean - center);
            }
        }
    });
    for (c, plane) in planes.iter_mut().enumerate() {
        for (value, pixel) in plane.iter_mut().zip(output.chunks_exact(channels)) {
            *value = pixel[c];
        }
    }
}

#[test]
fn denoise_repeated_columns_match_one_scalar_column() {
    for sigma in [0.04, 0.08] {
        let noise = Noise { bands: [sigma; BANDS] };
        let filter = |width| {
            let size = Size { width, height: BAND_ROWS + 1 };
            let mut planes: Vec<Vec<_>> = (1..=3).map(|c| (0..size.area()).map(|i| ((i / width * c) % 7) as f32 * 0.025).collect()).collect();
            denoise(&mut planes, size, &noise);
            planes
        };
        let width = 2 * LANES + 1;
        for (single, wide) in filter(1).iter().zip(filter(width)) {
            for (expected, row) in single.iter().zip(wide.chunks_exact(width)) {
                assert!(row.iter().all(|v| v.to_bits() == expected.to_bits()));
            }
        }
    }
}
