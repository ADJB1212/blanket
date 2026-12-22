//! Perceptual hashing and Hamming-distance search.

mod histogram;
mod search;

use std::num::NonZeroUsize;
use std::simd::Simd;
use std::sync::{Arc, LazyLock, Mutex};

use blanket_core::{Image, PixelMode};
use blanket_kernels::cache::ByteLru;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(image_hash, module)?)?;
    module.add_function(wrap_pyfunction!(image_hash_native, module)?)?;
    module.add_function(wrap_pyfunction!(histogram::image_histogram_hash_native, module)?)?;
    module.add_function(wrap_pyfunction!(search::hash_nearest_neighbors, module)?)?;
    module.add_function(wrap_pyfunction!(search::hash_group, module)?)?;
    module.add_function(wrap_pyfunction!(search::hash_cluster_images, module)?)?;
    Ok(())
}

fn pack(bits: impl ExactSizeIterator<Item = bool>) -> Vec<u8> {
    pack_bits(bits.len(), bits)
}

fn pack_bits(count: usize, mut bits: impl Iterator<Item = bool>) -> Vec<u8> {
    let mut result = Vec::with_capacity(count.div_ceil(8));
    let append = |byte: u8, bit: bool| (byte << 1) | u8::from(bit);
    if !count.is_multiple_of(8) {
        result.push(bits.by_ref().take(count % 8).fold(0, append));
    }
    for _ in 0..count / 8 {
        result.push(bits.by_ref().take(8).fold(0, append));
    }
    result
}

fn phash(pixels: &[u8], size: usize, side: usize) -> Vec<u8> {
    phash_impl::<true>(pixels, size, side)
}

type BasisCache = ByteLru<(usize, usize), Arc<[f64]>>;

fn cosine_basis(size: usize, side: usize) -> Arc<[f64]> {
    static CACHE: LazyLock<Mutex<BasisCache>> = LazyLock::new(|| Mutex::new(ByteLru::new(NonZeroUsize::new(16).unwrap(), 512 * 1024)));
    let key = (size, side);
    if let Some(basis) = CACHE.lock().unwrap_or_else(|e| e.into_inner()).get(&key) {
        return Arc::clone(basis);
    }
    // Adjacent frequencies feed one SIMD load in the horizontal pass.
    let basis: Arc<[f64]> =
        (0..side).flat_map(|x| (0..size).map(move |k| (std::f64::consts::PI * k as f64 * (2 * x + 1) as f64 / (2 * side) as f64).cos())).collect();
    CACHE.lock().unwrap_or_else(|e| e.into_inner()).insert(key, Arc::clone(&basis), size_of_val(&*basis));
    basis
}

fn phash_impl<const VECTOR: bool>(pixels: &[u8], size: usize, side: usize) -> Vec<u8> {
    if let Some([value]) = blanket_kernels::ops::constant_pixel::<1>(pixels) {
        return pack((0..size * size).map(|i| i == 0 && value != 0));
    }
    // At most 256 * 256 bytes, so the sum is exact in both u32 and f64.
    let sum: u32 = pixels.iter().map(|&v| u32::from(v)).sum();
    let mean = f64::from(sum) / pixels.len() as f64;
    let cosines = cosine_basis(size, side);
    let mut workspace = vec![0.0; (side + size) * size];
    let (rows, coefficients) = workspace.split_at_mut(side * size);
    for (y, row) in pixels.chunks_exact(side).enumerate() {
        let end = if VECTOR { size / 4 * 4 } else { 0 };
        for k in (0..end).step_by(4) {
            let mut sum = Simd::<f64, 4>::splat(0.0);
            for (x, &v) in row.iter().enumerate() {
                let c = Simd::<f64, 4>::from_slice(&cosines[x * size + k..]);
                sum += Simd::splat(f64::from(v) - mean) * c;
            }
            sum.copy_to_slice(&mut rows[y * size + k..y * size + k + 4]);
        }
        for k in end..size {
            rows[y * size + k] = row.iter().enumerate().map(|(x, &v)| (f64::from(v) - mean) * cosines[x * size + k]).sum();
        }
    }
    for ky in 0..size {
        let end = if VECTOR { size / 4 * 4 } else { 0 };
        for kx in (0..end).step_by(4) {
            let mut sum = Simd::<f64, 4>::splat(0.0);
            for y in 0..side {
                sum += Simd::from_slice(&rows[y * size + kx..]) * Simd::splat(cosines[y * size + ky]);
            }
            sum.copy_to_slice(&mut coefficients[ky * size + kx..ky * size + kx + 4]);
        }
        for kx in end..size {
            coefficients[ky * size + kx] = (0..side).map(|y| rows[y * size + kx] * cosines[y * size + ky]).sum();
        }
    }
    coefficients[0] = mean * pixels.len() as f64;
    // Suppress cancellation noise in mathematically zero AC coefficients.
    let tolerance = 255.0 * pixels.len() as f64 * f64::EPSILON * 32.0;
    for value in &mut coefficients[1..] {
        if value.abs() < tolerance {
            *value = 0.0;
        }
    }
    let scratch = &mut rows[..coefficients.len()];
    scratch.copy_from_slice(coefficients);
    let median = median(scratch);
    pack(coefficients.iter().map(|&value| value > median))
}

fn median(values: &mut [f64]) -> f64 {
    let middle = values.len() / 2;
    let even = values.len().is_multiple_of(2);
    let (lower, median, _) = values.select_nth_unstable_by(middle, f64::total_cmp);
    if even { (*lower.iter().max_by(|a, b| a.total_cmp(b)).unwrap() + *median) / 2.0 } else { *median }
}

#[pyfunction]
fn image_hash(py: Python<'_>, pixels: &[u8], size: usize, side: usize, algorithm: &str) -> PyResult<Vec<u8>> {
    py.detach(|| hash_pixels(pixels, size, side, algorithm))
}

#[pyfunction]
fn image_hash_native<'py>(py: Python<'py>, image: &Image, size: usize, side: usize, algorithm: &str) -> PyResult<Bound<'py, PyBytes>> {
    if image.pixel_mode() != PixelMode::L {
        return Err(PyValueError::new_err("hash thumbnail must be 8-bit L"));
    }
    let pixels = image.pixel_data()?;
    let packed = py.detach(|| hash_pixels(pixels, size, side, algorithm))?;
    Ok(PyBytes::new(py, &packed))
}

fn hash_pixels(pixels: &[u8], size: usize, side: usize, algorithm: &str) -> PyResult<Vec<u8>> {
    if !(2..=64).contains(&size) {
        return Err(PyValueError::new_err("hash_size must be between 2 and 64"));
    }
    let (width, height) = match algorithm {
        "average" => (size, size),
        "difference" => (size + 1, size),
        "perceptual" if (size..=256).contains(&side) => (side, side),
        _ => return Err(PyValueError::new_err("invalid hashing algorithm or thumbnail size")),
    };
    if pixels.len() != width * height {
        return Err(PyValueError::new_err("incorrect hash thumbnail buffer length"));
    }
    Ok(match algorithm {
        "average" => {
            let sum: usize = pixels.iter().map(|&v| usize::from(v)).sum();
            let threshold = (sum / pixels.len()) as u8;
            pack(pixels.iter().map(|&v| v > threshold))
        }
        "difference" if size.is_multiple_of(8) => {
            use std::simd::cmp::SimdPartialOrd;

            let mut result = Vec::with_capacity(size * size / 8);
            for row in pixels.chunks_exact(width) {
                for (left, right) in row.as_chunks::<8>().0.iter().zip(row[1..].as_chunks::<8>().0) {
                    let bits = Simd::from_array(*right).simd_gt(Simd::from_array(*left)).to_bitmask();
                    result.push((bits as u8).reverse_bits());
                }
            }
            result
        }
        "difference" => pack_bits(size * size, pixels.chunks_exact(width).flat_map(|row| row.windows(2).map(|pair| pair[1] > pair[0]))),
        _ => phash(pixels, size, side),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vector_phash_matches_scalar() {
        for size in [2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 63, 64] {
            for side in [size, size * 2 + 1] {
                for offset in 0..4 {
                    for pattern in 0..3 {
                        let mut pixels = vec![123; offset + side * side + 8];
                        for (i, v) in pixels[offset..offset + side * side].iter_mut().enumerate() {
                            *v = match pattern {
                                0 => (i * 7919 + i / side * 17) as u8,
                                1 => {
                                    if i % 2 == 0 {
                                        0
                                    } else {
                                        255
                                    }
                                }
                                _ => 127,
                            };
                        }
                        let input = &pixels[offset..offset + side * side];
                        assert_eq!(phash_impl::<true>(input, size, side), phash_impl::<false>(input, size, side));
                        assert!(pixels[..offset].iter().chain(&pixels[offset + side * side..]).all(|&v| v == 123));
                    }
                }
            }
        }
    }

    #[test]
    fn selected_median_matches_sorted_coefficients() {
        for size in 2..=64 {
            for repeated in [false, true] {
                let mut values: Vec<f64> =
                    (0..size * size).map(|i| if repeated { (i % 3) as f64 } else { ((i * 7919 % 4093) as f64 - 2046.0) / 7.0 }).collect();
                let mut sorted = values.clone();
                sorted.sort_unstable_by(f64::total_cmp);
                let middle = sorted.len() / 2;
                let expected = if sorted.len().is_multiple_of(2) { (sorted[middle - 1] + sorted[middle]) / 2.0 } else { sorted[middle] };
                assert_eq!(median(&mut values), expected);
            }
        }
    }

    #[test]
    fn packing_preserves_leading_padding_and_order() {
        assert_eq!(pack([true, false, false, false, false, false, false, false, true].into_iter()), [1, 1]);
        assert_eq!(pack([true, false, false, false, false, false, false, false].into_iter()), [128]);
    }

    #[test]
    fn constant_phash_has_only_dc() {
        for size in [2, 3, 8, 9] {
            for value in [0, 1, 127, 255] {
                let side = size * 4;
                let actual = phash(&vec![value; side * side], size, side);
                let expected = pack((0..size * size).map(|i| i == 0 && value != 0));
                assert_eq!(actual, expected);
            }
        }
    }

    #[test]
    fn rejects_invalid_native_inputs() {
        assert!(hash_pixels(&[], 0, 0, "average").is_err());
        assert!(hash_pixels(&[], 8, 32, "perceptual").is_err());
        assert!(hash_pixels(&[], 8, usize::MAX, "perceptual").is_err());
        assert!(hash_pixels(&[], 8, 8, "unknown").is_err());
    }
}
