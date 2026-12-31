use blanket_core::{Image, PixelMode};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

// SplitMix64 constants: https://prng.di.unimi.it/splitmix64.c
const PROJECTION_SEED_STEP: u64 = 0x9e37_79b9_7f4a_7c15;
const MIX_MULTIPLIER_1: u64 = 0xbf58_476d_1ce4_e5b9;
const MIX_MULTIPLIER_2: u64 = 0x94d0_49bb_1331_11eb;

fn mix(mut value: u64) -> u64 {
    value = (value ^ (value >> 30)).wrapping_mul(MIX_MULTIPLIER_1);
    value = (value ^ (value >> 27)).wrapping_mul(MIX_MULTIPLIER_2);
    value ^ (value >> 31)
}

fn project(counts: &[u64], bits: usize) -> Vec<u8> {
    let mut storage = [(0, 0.0); 256];
    let mut used = 0;
    for (i, &count) in counts.iter().enumerate() {
        if count != 0 {
            storage[used] = (i, (count as f64).sqrt());
            used += 1;
        }
    }
    let weights = &storage[..used];
    // Tied projections can accumulate rounding error when counts are scaled.
    let tolerance = weights.iter().map(|&(_, weight)| weight).sum::<f64>() * f64::EPSILON * weights.len() as f64;
    let blocks = (0..bits).step_by(4).flat_map(|start| {
        let seeds = std::array::from_fn::<_, 4, _>(|i| ((start + i) as u64 + 1).wrapping_mul(PROJECTION_SEED_STEP));
        let mut sums = [0.0; 4];
        for &(bin, weight) in weights {
            for i in 0..4 {
                sums[i] += if mix(seeds[i] ^ bin as u64) & 1 == 0 { weight } else { -weight };
            }
        }
        sums.map(|sum| sum > tolerance)
    });
    super::pack_bits(bits, blocks.take(bits))
}

fn combine<const N: usize>(mut left: [u64; N], right: [u64; N]) -> [u64; N] {
    for (a, b) in left.iter_mut().zip(right) {
        *a += b;
    }
    left
}

fn color_counts<const C: usize>(pixels: &[u8]) -> [u64; 64] {
    use blanket_core::parallel::{CHUNK_PIXELS, min_parallel_bytes, should_parallel};
    use rayon::prelude::*;

    let chunk = CHUNK_PIXELS * C;
    if should_parallel(pixels.len(), chunk, min_parallel_bytes()) {
        return pixels.par_chunks(chunk).map(color_block::<C>).reduce(|| [0; 64], combine);
    }
    color_block::<C>(pixels)
}

fn color_block<const C: usize>(pixels: &[u8]) -> [u64; 64] {
    let mut counts = [0; 64];
    for pixel in pixels.as_chunks::<C>().0 {
        let [r, g, b] = [pixel[0], pixel[1], pixel[2]];
        let bin = usize::from(r >> 6) * 16 + usize::from(g >> 6) * 4 + usize::from(b >> 6);
        counts[bin] += 1;
    }
    counts
}

fn texture_counts(pixels: &[u8], width: usize, height: usize) -> [u64; 256] {
    use blanket_core::parallel::{CHUNK_PIXELS, min_parallel_bytes, should_parallel};
    use rayon::prelude::*;

    let rows = CHUNK_PIXELS.div_ceil(width);
    if should_parallel(pixels.len(), rows * width, min_parallel_bytes()) {
        return (1..height - 1)
            .into_par_iter()
            .step_by(rows)
            .map(|start| texture_rows(pixels, width, start..(start + rows).min(height - 1)))
            .reduce(|| [0; 256], combine);
    }
    texture_rows(pixels, width, 1..height - 1)
}

fn texture_rows(pixels: &[u8], width: usize, rows: std::ops::Range<usize>) -> [u64; 256] {
    use std::simd::Select;
    use std::simd::cmp::SimdPartialOrd;

    use blanket_core::pixels::Bytes;

    let mut counts = [0; 256];
    let end = 1 + (width - 2) / 16 * 16;
    for y in rows {
        for x in (1..end).step_by(16) {
            let i = y * width + x;
            let center = Bytes::from_slice(&pixels[i..]);
            let neighbors = [i - width - 1, i - width, i - width + 1, i + 1, i + width + 1, i + width, i + width - 1, i - 1];
            let mut bins = Bytes::splat(0);
            for (bit, index) in neighbors.into_iter().enumerate() {
                let mask = Bytes::from_slice(&pixels[index..]).simd_ge(center);
                bins |= mask.select(Bytes::splat(1 << bit), Bytes::splat(0));
            }
            for bin in bins.to_array() {
                counts[usize::from(bin)] += 1;
            }
        }
        for x in end..width - 1 {
            let i = y * width + x;
            let neighbors = [i - width - 1, i - width, i - width + 1, i + 1, i + width + 1, i + width, i + width - 1, i - 1];
            let mut bin = 0;
            for (bit, index) in neighbors.into_iter().enumerate() {
                bin |= usize::from(pixels[index] >= pixels[i]) << bit;
            }
            counts[bin] += 1;
        }
    }
    counts
}

#[pyfunction]
pub(super) fn image_histogram_hash_native<'py>(py: Python<'py>, image: &Image, size: usize, algorithm: &str) -> PyResult<Bound<'py, PyBytes>> {
    if !(2..=64).contains(&size) {
        return Err(PyValueError::new_err("hash_size must be between 2 and 64"));
    }
    if image.bit_depth() != 8 || image.width() == 0 || image.height() == 0 {
        return Err(PyValueError::new_err("histogram hashes require nonempty 8-bit pixels"));
    }
    match algorithm {
        "color" if matches!(image.pixel_mode(), PixelMode::Rgb | PixelMode::Rgba | PixelMode::Rgbx) => {}
        "crop-resistant" if image.pixel_mode() == PixelMode::L => {
            if image.width() < 3 || image.height() < 3 {
                return Err(PyValueError::new_err("crop-resistant hashes require dimensions of at least 3x3"));
            }
        }
        _ => return Err(PyValueError::new_err("invalid histogram hash algorithm or pixel mode")),
    }
    let pixels = image.pixel_data()?;
    let packed = py.detach(|| match algorithm {
        "color" if image.pixel_mode() == PixelMode::Rgb => project(&color_counts::<3>(pixels), size * size),
        "color" => project(&color_counts::<4>(pixels), size * size),
        _ => project(&texture_counts(pixels, image.width() as usize, image.height() as usize), size * size),
    });
    Ok(PyBytes::new(py, &packed))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn projection_constants_preserve_stored_fingerprints() {
        assert_eq!(mix(PROJECTION_SEED_STEP), 0xe220_a839_7b1d_cdaf);
        let mut counts = [0; 64];
        counts[0] = 1;
        assert_eq!(project(&counts, 64), 0x5550_733c_80e8_5264_u64.to_be_bytes());
    }

    #[test]
    fn color_bins_include_endpoints_and_ignore_order() {
        assert_eq!(color_counts::<3>(&[0, 0, 0, 255, 255, 255, 64, 128, 192, 63, 127, 191]), {
            let mut expected = [0; 64];
            for bin in [0, 63, 27, 6] {
                expected[bin] = 1;
            }
            expected
        });
        assert_eq!(color_counts::<3>(&[0, 255, 0, 255, 0, 0]), color_counts::<3>(&[255, 0, 0, 0, 255, 0]));
    }

    #[test]
    fn texture_blocks_match_scalar_counts() {
        for (width, height) in [(17, 4), (18, 5), (19, 7), (34, 4), (513, 521)] {
            let len = width * height;
            let storage: Vec<_> = (0..len + 2).map(|i| (i * 73 + i / 17) as u8).collect();
            let pixels = &storage[1..=len];
            let mut expected = [0; 256];
            for y in 1..height - 1 {
                for x in 1..width - 1 {
                    let i = y * width + x;
                    let above = i - width;
                    let below = i + width;
                    let mut bin = 0;
                    for pos in [i - 1, below - 1, below, below + 1, i + 1, above + 1, above, above - 1] {
                        bin = 2 * bin + usize::from(pixels[pos] >= pixels[i]);
                    }
                    expected[bin] += 1;
                }
            }
            assert_eq!(texture_counts(pixels, width, height), expected);
        }
    }

    #[test]
    fn local_patterns_use_clockwise_bits_and_inclusive_ties() {
        let mut expected = [0; 256];
        expected[0b1010_0101] = 1;
        assert_eq!(texture_counts(&[5, 4, 6, 8, 5, 0, 1, 9, 2], 3, 3), expected);
        expected = [0; 256];
        expected[255] = 6;
        assert_eq!(texture_counts(&[17; 20], 4, 5), expected);
    }

    #[test]
    fn histogram_projection_preserves_proportions_and_unaligned_inputs() {
        let mut storage = vec![123; 3 + 3 * 65 + 7];
        for (i, value) in storage[3..3 + 3 * 65].iter_mut().enumerate() {
            *value = (i * 37) as u8;
        }
        let counts = color_counts::<3>(&storage[3..3 + 3 * 65]);
        let scaled = counts.map(|count| count * 4);
        for size in [2, 3, 8, 9, 64] {
            assert_eq!(project(&counts, size * size), project(&scaled, size * size));
        }
        assert!(storage[..3].iter().chain(&storage[3 + 3 * 65..]).all(|&value| value == 123));
        assert_eq!(project(&[0; 256], 9), [0, 0]);
    }
}
