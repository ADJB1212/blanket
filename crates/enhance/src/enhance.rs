//! Native primitives used by the Python `ImageEnhance` API.

use std::simd::Simd;
use std::simd::num::SimdUint;

use blanket_core::color::luminance_simd;
use blanket_core::parallel::{CHUNK_PIXELS, MIN_PARALLEL_BYTES, chunks_mut_above, should_parallel};
use blanket_core::pixels::{Bytes, load};
use blanket_core::raster::{Image, PixelMode, alloc_pixels};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(crate::auto::enhance_auto, module)?)?;
    crate::auto::gpu::register(module)?;
    module.add_function(wrap_pyfunction!(enhance_blend, module)?)?;
    module.add_function(wrap_pyfunction!(enhance_color, module)?)?;
    module.add_function(wrap_pyfunction!(enhance_contrast, module)?)?;
    module.add_function(wrap_pyfunction!(enhance_brightness, module)?)?;
    module.add_function(wrap_pyfunction!(enhance_sharpness, module)?)?;
    Ok(())
}

fn output(image: &Image, pixels: Vec<u8>) -> PyResult<Image> {
    Image::from_pixels(image.width(), image.height(), image.pixel_mode(), pixels, None)
}

fn copy(py: Python<'_>, image: &Image) -> PyResult<Image> {
    let mut result = image.copy(py)?;
    result.set_palette_data(None)?;
    Ok(result)
}

/// Pillow's core blend uses a single-precision alpha and truncates toward zero.
#[pyfunction]
pub fn enhance_blend(py: Python<'_>, first: &Image, second: &Image, factor: f32) -> PyResult<Image> {
    if first.pixel_mode() != second.pixel_mode()
        || first.width() != second.width()
        || first.height() != second.height()
        || first.bit_depth() != second.bit_depth()
    {
        return Err(PyValueError::new_err("images do not match"));
    }
    if blanket_core::samples::supported(first) {
        return crate::high_depth::blend(py, first, second, factor);
    }
    let first_pixels = first.pixel_data()?;
    let second_pixels = second.pixel_data()?;
    if std::ptr::eq(first, second) || factor == 0.0 {
        return copy(py, first);
    }
    if factor == 1.0 {
        return copy(py, second);
    }

    let len = first_pixels.len();
    let mut pixels = blanket_core::buffers::reserved(len)?;
    py.detach(|| {
        chunks_mut_above(&mut pixels.spare_capacity_mut()[..len], CHUNK_PIXELS * first.pixel_mode().channels(), MIN_PARALLEL_BYTES, |i, dst| {
            let start = i * CHUNK_PIXELS * first.pixel_mode().channels();
            blend_bytes_uninit(&first_pixels[start..start + dst.len()], &second_pixels[start..start + dst.len()], dst, factor);
        });
        // Every reserved byte is written by the SIMD kernel or its scalar tail.
        unsafe { pixels.set_len(len) };
    });
    output(first, pixels)
}

fn blend_bytes_uninit(first: &[u8], second: &[u8], output: &mut [std::mem::MaybeUninit<u8>], factor: f32) {
    use std::simd::Simd;
    #[cfg(not(target_arch = "aarch64"))]
    use std::simd::cmp::SimdOrd;
    #[cfg(not(target_arch = "aarch64"))]
    use std::simd::num::SimdInt;
    use std::simd::num::{SimdFloat, SimdUint};
    assert_eq!(first.len(), output.len());
    assert_eq!(second.len(), output.len());
    let done = output.len() / 16 * 16;
    for i in (0..done).step_by(16) {
        let a = Simd::<u8, 16>::from_slice(&first[i..i + 16]).cast::<f32>();
        let b = Simd::<u8, 16>::from_slice(&second[i..i + 16]).cast::<f32>();
        #[cfg(target_arch = "aarch64")]
        let blended = {
            // Preserve the fused rounding of the previous ARM kernel.
            use std::simd::StdFloat;
            Simd::splat(factor).mul_add(b - a, a)
        };
        #[cfg(not(target_arch = "aarch64"))]
        let blended = a + Simd::splat(factor) * (b - a);
        #[cfg(target_arch = "aarch64")]
        let blended = blended.cast::<u8>();
        #[cfg(not(target_arch = "aarch64"))]
        let blended = blended
            .cast::<i32>()
            .simd_clamp(Simd::splat(-32768), Simd::splat(32767))
            .cast::<i16>()
            .simd_clamp(Simd::splat(0), Simd::splat(255))
            .cast::<u8>();
        output[i..i + 16].write_copy_of_slice(&blended.to_array());
    }
    for ((&a, &b), dst) in first[done..].iter().zip(&second[done..]).zip(&mut output[done..]) {
        dst.write(blend_byte(a, b, factor));
    }
}

fn blend_byte(a: u8, b: u8, factor: f32) -> u8 {
    let (a, b) = (f32::from(a), f32::from(b));
    #[cfg(target_arch = "aarch64")]
    let value = factor.mul_add(b - a, a);
    #[cfg(not(target_arch = "aarch64"))]
    let value = a + factor * (b - a);
    value as u8
}

#[cfg(test)]
fn blend_bytes_scalar(first: &[u8], second: &[u8], output: &mut [u8], factor: f32) {
    for ((&a, &b), dst) in first.iter().zip(second).zip(output) {
        *dst = blend_byte(a, b, factor);
    }
}

#[pyfunction]
pub fn enhance_color(py: Python<'_>, image: &Image) -> PyResult<Image> {
    if matches!(image.pixel_mode(), PixelMode::PremulLa | PixelMode::PremulRgba) {
        return Err(PyValueError::new_err("color enhancement does not support premultiplied modes"));
    }
    if blanket_core::samples::supported(image) {
        return crate::high_depth::degenerate(py, image, "color");
    }
    if matches!(image.pixel_mode(), PixelMode::Cmyk | PixelMode::YCbCr | PixelMode::Lab | PixelMode::Rgbx | PixelMode::Hsv) {
        return blanket_image_ops::convert::convert(
            py,
            &blanket_image_ops::convert::convert(py, image, "L", None)?,
            image.pixel_mode().as_str(),
            None,
        );
    }
    let source = image.pixel_data()?;
    if matches!(image.pixel_mode(), PixelMode::One | PixelMode::L | PixelMode::La | PixelMode::Pa) {
        return copy(py, image);
    }

    let mut pixels = blanket_core::buffers::reserved(source.len())?;
    py.detach(|| match image.pixel_mode() {
        PixelMode::One | PixelMode::L | PixelMode::La | PixelMode::Pa => unreachable!(),
        PixelMode::Rgb => color_degenerate::<3>(source, &mut pixels.spare_capacity_mut()[..source.len()]),
        PixelMode::Rgba => color_degenerate::<4>(source, &mut pixels.spare_capacity_mut()[..source.len()]),
        _ => unreachable!(),
    });
    // SAFETY: the color kernel initializes every channel, including alpha.
    unsafe { pixels.set_len(source.len()) };
    output(image, pixels)
}

fn color_degenerate<const C: usize>(source: &[u8], output: &mut [std::mem::MaybeUninit<u8>]) {
    chunks_mut_above(output, CHUNK_PIXELS * C, MIN_PARALLEL_BYTES, |i, dst| {
        let start = i * CHUNK_PIXELS * C;
        let source = &source[start..start + dst.len()];
        let end = dst.len() / (16 * C) * (16 * C);
        for offset in (0..end).step_by(16 * C) {
            let mut pixel = load::<C>(&source[offset..]);
            let gray = luminance(pixel[0], pixel[1], pixel[2]);
            pixel[..3].fill(gray);
            let mut bytes = [0; 64];
            blanket_core::pixels::store::<C>(&mut bytes[..16 * C], pixel);
            dst[offset..offset + 16 * C].write_copy_of_slice(&bytes[..16 * C]);
        }
        for (source, output) in source[end..].as_chunks::<C>().0.iter().zip(dst[end..].as_chunks_mut::<C>().0) {
            let luma = blanket_convert_kernels::simd::pillow_luma(source[0], source[1], source[2]);
            output[0].write(luma);
            output[1].write(luma);
            output[2].write(luma);
            if C == 4 {
                output[3].write(source[3]);
            }
        }
    });
}

#[inline]
fn luminance(r: Bytes, g: Bytes, b: Bytes) -> Bytes {
    luminance_simd(r.cast(), g.cast(), b.cast()).cast()
}

#[pyfunction]
pub fn enhance_contrast(py: Python<'_>, image: &Image) -> PyResult<Image> {
    if matches!(image.pixel_mode(), PixelMode::PremulLa | PixelMode::PremulRgba) {
        return Err(PyValueError::new_err("contrast enhancement does not support premultiplied modes"));
    }
    if blanket_core::samples::supported(image) {
        return crate::high_depth::degenerate(py, image, "contrast");
    }
    if matches!(image.pixel_mode(), PixelMode::Cmyk | PixelMode::YCbCr | PixelMode::Lab | PixelMode::Rgbx | PixelMode::Hsv) {
        let gray = blanket_image_ops::convert::convert(py, image, "L", None)?;
        let source = gray.pixel_data()?;
        let mean = py.detach(|| if source.is_empty() { 0 } else { (byte_sum::<1>(source) as f64 / source.len() as f64 + 0.5) as u8 });
        let gray = py.detach(|| Image::from_pixels(image.width(), image.height(), PixelMode::L, vec![mean; source.len()], None))?;
        return blanket_image_ops::convert::convert(py, &gray, image.pixel_mode().as_str(), None);
    }
    let source = image.pixel_data()?;
    let sum = py.detach(|| match image.pixel_mode() {
        PixelMode::One | PixelMode::L => byte_sum::<1>(source),
        PixelMode::La | PixelMode::Pa => byte_sum::<2>(source),
        PixelMode::Rgb => luminance_sum::<3>(source),
        PixelMode::Rgba => luminance_sum::<4>(source),
        _ => unreachable!(),
    });
    let pixel_count = source.len() / image.pixel_mode().channels();
    let mean = if pixel_count == 0 { 0 } else { (sum as f64 / pixel_count as f64 + 0.5) as u8 };

    let mut pixels = blanket_core::buffers::reserved(source.len())?;
    py.detach(|| {
        chunks_mut_above(&mut pixels.spare_capacity_mut()[..source.len()], CHUNK_PIXELS * image.pixel_mode().channels(), 4 << 20, |i, dst| {
            let start = i * CHUNK_PIXELS * image.pixel_mode().channels();
            match image.pixel_mode() {
                PixelMode::One | PixelMode::L | PixelMode::Rgb => dst.fill(std::mem::MaybeUninit::new(mean)),
                PixelMode::La | PixelMode::Pa => contrast_alpha::<2>(&source[start..start + dst.len()], dst, mean),
                PixelMode::Rgba => contrast_alpha::<4>(&source[start..start + dst.len()], dst, mean),
                _ => unreachable!(),
            }
        });
        // SAFETY: each output byte is initialized to the mean or the source alpha.
        unsafe { pixels.set_len(source.len()) };
    });
    output(image, pixels)
}

fn contrast_alpha<const C: usize>(source: &[u8], output: &mut [std::mem::MaybeUninit<u8>], mean: u8) {
    let mask = Simd::<u8, 64>::from_array(std::array::from_fn(|i| if i % C == C - 1 { 255 } else { 0 }));
    let gray = Simd::splat(mean) & !mask;
    let done = output.len() / 64 * 64;
    for i in (0..done).step_by(64) {
        let values = (Simd::<u8, 64>::from_slice(&source[i..i + 64]) & mask) | gray;
        output[i..i + 64].write_copy_of_slice(&values.to_array());
    }
    for (source, output) in source[done..].as_chunks::<C>().0.iter().zip(output[done..].as_chunks_mut::<C>().0) {
        output.fill(std::mem::MaybeUninit::new(mean));
        output[C - 1].write(source[C - 1]);
    }
}

fn byte_sum<const C: usize>(source: &[u8]) -> u64 {
    const CHUNK: usize = 16 * 1024;
    let sum = |source: &[u8]| {
        let (blocks, tail) = source.as_chunks::<64>();
        let mut sum = Simd::<u16, 64>::splat(0);
        for block in blocks {
            let mut values = Simd::<u8, 64>::from_array(*block);
            if C == 2 {
                values &= Simd::from_array(std::array::from_fn(|i| if i % 2 == 0 { 255 } else { 0 }));
            }
            sum += values.cast::<u16>();
        }
        u64::from(sum.cast::<u32>().reduce_sum()) + tail.iter().step_by(C).map(|&value| u64::from(value)).sum::<u64>()
    };
    if should_parallel(source.len(), CHUNK, 4 * 1024 * 1024) { source.par_chunks(CHUNK).map(sum).sum() } else { source.chunks(CHUNK).map(sum).sum() }
}

fn luminance_sum<const C: usize>(source: &[u8]) -> u64 {
    let sum = |source: &[u8]| {
        let done = source.len() / (16 * C) * 16 * C;
        let mut sum = 0_u64;
        for i in (0..done).step_by(16 * C) {
            let channels = load::<C>(&source[i..]);
            sum += u64::from(luminance(channels[0], channels[1], channels[2]).cast::<u32>().reduce_sum());
        }
        sum + source[done..].as_chunks::<C>().0.iter().map(|p| u64::from(blanket_convert_kernels::simd::pillow_luma(p[0], p[1], p[2]))).sum::<u64>()
    };
    if should_parallel(source.len(), C, MIN_PARALLEL_BYTES) { source.par_chunks(CHUNK_PIXELS * C).map(sum).sum() } else { sum(source) }
}

#[pyfunction]
pub fn enhance_brightness(py: Python<'_>, image: &Image) -> PyResult<Image> {
    if blanket_core::samples::supported(image) {
        return crate::high_depth::degenerate(py, image, "brightness");
    }
    if matches!(image.pixel_mode(), PixelMode::La | PixelMode::Rgba) {
        let source = image.pixel_data()?;
        let mut pixels = blanket_core::buffers::reserved(source.len())?;
        let channels = image.pixel_mode().channels();
        py.detach(|| {
            chunks_mut_above(&mut pixels.spare_capacity_mut()[..source.len()], CHUNK_PIXELS * channels, 4 << 20, |i, dst| {
                let start = i * CHUNK_PIXELS * channels;
                let source = &source[start..start + dst.len()];
                if channels == 2 {
                    contrast_alpha::<2>(source, dst, 0);
                } else {
                    brightness_rgba(source, dst);
                }
            });
            // SAFETY: the kernels write zero color and source alpha for every pixel.
            unsafe { pixels.set_len(source.len()) };
        });
        return output(image, pixels);
    }
    let pixels = alloc_pixels(
        (image.width() as usize)
            .checked_mul(image.height() as usize)
            .and_then(|count| count.checked_mul(image.pixel_mode().channels()))
            .ok_or_else(|| PyValueError::new_err("image dimensions are too large"))?,
    )?;
    output(image, pixels)
}

fn brightness_rgba(source: &[u8], output: &mut [std::mem::MaybeUninit<u8>]) {
    let mask = Simd::<u8, 64>::from_array(std::array::from_fn(|i| if i % 4 == 3 { 255 } else { 0 }));
    let done = output.len() / 64 * 64;
    for i in (0..done).step_by(64) {
        let values = Simd::<u8, 64>::from_slice(&source[i..i + 64]) & mask;
        output[i..i + 64].write_copy_of_slice(&values.to_array());
    }
    for (source, output) in source[done..].as_chunks::<4>().0.iter().zip(output[done..].as_chunks_mut::<4>().0) {
        output.write_copy_of_slice(&[0, 0, 0, source[3]]);
    }
}

#[pyfunction]
pub fn enhance_sharpness(py: Python<'_>, image: &Image) -> PyResult<Image> {
    if blanket_core::samples::supported(image) {
        return crate::high_depth::degenerate(py, image, "sharpness");
    }
    let source = image.pixel_data()?;
    if image.width() < 3 || image.height() < 3 {
        return copy(py, image);
    }
    let mut pixels = blanket_core::buffers::reserved(source.len())?;

    let width = image.width() as usize;
    let spare = &mut pixels.spare_capacity_mut()[..source.len()];
    py.detach(|| match image.pixel_mode() {
        PixelMode::One | PixelMode::L => smooth::<1, 1>(source, spare, width),
        PixelMode::La => smooth::<2, 1>(source, spare, width),
        PixelMode::PremulLa | PixelMode::Pa => smooth::<2, 2>(source, spare, width),
        PixelMode::Rgb | PixelMode::Hsv | PixelMode::YCbCr | PixelMode::Lab => smooth::<3, 3>(source, spare, width),
        PixelMode::Cmyk | PixelMode::PremulRgba | PixelMode::Rgbx => smooth::<4, 4>(source, spare, width),
        PixelMode::Rgba => smooth::<4, 3>(source, spare, width),
        _ => unreachable!(),
    });
    // SAFETY: smooth writes each interior channel and copies borders and alpha.
    unsafe { pixels.set_len(source.len()) };
    output(image, pixels)
}

fn smooth<const C: usize, const B: usize>(source: &[u8], output: &mut [std::mem::MaybeUninit<u8>], width: usize) {
    let row_bytes = width * C;
    let height = source.len() / row_bytes;
    chunks_mut_above(output, row_bytes * 32, MIN_PARALLEL_BYTES, |band, rows| {
        for (i, row) in rows.chunks_exact_mut(row_bytes).enumerate() {
            let y = band * 32 + i;
            let original_row = &source[y * row_bytes..(y + 1) * row_bytes];
            if y == 0 || y + 1 >= height {
                row.write_copy_of_slice(original_row);
                continue;
            }
            row[..C].write_copy_of_slice(&original_row[..C]);
            row[row_bytes - C..].write_copy_of_slice(&original_row[row_bytes - C..]);
            let done = C + (row_bytes - C * 2) / 16 * 16;
            for x in (C..done).step_by(16) {
                let center = y * row_bytes + x;
                let original = Bytes::from_slice(&source[center..]);
                let mut sum = original.cast::<u16>() * Simd::splat(4);
                for dy in [0, row_bytes, row_bytes * 2] {
                    let left = center - row_bytes - C + dy;
                    for dx in [0, C, C * 2] {
                        sum += Bytes::from_slice(&source[left + dx..]).cast::<u16>();
                    }
                }
                let filtered = ((sum + Simd::splat(6)) / Simd::splat(13)).cast::<u8>();
                let filtered = if B == C {
                    filtered
                } else {
                    let mask = Bytes::from_array(std::array::from_fn(|i| if (x + i) % C < B { 255 } else { 0 }));
                    (filtered & mask) | (original & !mask)
                };
                row[x..x + 16].write_copy_of_slice(&filtered.to_array());
            }
            for (x, dst) in row.iter_mut().enumerate().take(row_bytes - C).skip(done) {
                if x % C < B {
                    let center = y * row_bytes + x;
                    let mut sum = u32::from(source[center]) * 4;
                    for dy in [0, row_bytes, row_bytes * 2] {
                        let left = center - row_bytes - C + dy;
                        for dx in [0, C, C * 2] {
                            sum += u32::from(source[left + dx]);
                        }
                    }
                    dst.write(((sum + 6) / 13) as u8);
                } else {
                    dst.write(original_row[x]);
                }
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn contrast_alpha_initializes_unaligned_vectors_tails_and_guards() {
        fn check<const C: usize>() {
            for count in [0, 1, 15, 16, 17, 31, 32, 33, CHUNK_PIXELS + 1] {
                for offset in 0..16 {
                    let source: Vec<u8> = (0..offset + count * C).map(|i| (i * 37) as u8).collect();
                    let mut output = vec![std::mem::MaybeUninit::new(93); offset + count * C + 16];
                    contrast_alpha::<C>(&source[offset..], &mut output[offset..offset + count * C], 129);
                    // SAFETY: guards start initialized and the kernel writes all image bytes.
                    let output: Vec<_> = output.into_iter().map(|value| unsafe { value.assume_init() }).collect();
                    for (src, dst) in source[offset..].as_chunks::<C>().0.iter().zip(output[offset..offset + count * C].as_chunks::<C>().0) {
                        assert!(dst[..C - 1].iter().all(|&value| value == 129));
                        assert_eq!(dst[C - 1], src[C - 1]);
                    }
                    assert!(output[..offset].iter().chain(&output[offset + count * C..]).all(|&value| value == 93));
                }
            }
        }
        check::<2>();
        check::<4>();
    }

    #[test]
    fn byte_sums_preserve_stride_tails_and_maximum_accumulation() {
        for length in [0, 1, 31, 32, 33, 63, 64, 65, 16383, 16384, 16385, 4 * 1024 * 1024 + 2] {
            for offset in [0, 1, 7] {
                let source: Vec<u8> = (0..length + offset).map(|i| if i % 3 == 0 { 255 } else { (i * 37) as u8 }).collect();
                let source = &source[offset..];
                assert_eq!(byte_sum::<1>(source), source.iter().map(|&value| u64::from(value)).sum::<u64>());
                assert_eq!(byte_sum::<2>(source), source.iter().step_by(2).map(|&value| u64::from(value)).sum::<u64>());
            }
        }
        let source = vec![255; 16384 * 3];
        assert_eq!(byte_sum::<1>(&source), source.len() as u64 * 255);
        assert_eq!(byte_sum::<2>(&source), source.len() as u64 / 2 * 255);
    }

    #[test]
    fn brightness_preserves_alpha_with_unaligned_tails_and_guards() {
        for count in [0, 1, 15, 16, 17, 31, 32, 33, CHUNK_PIXELS + 1] {
            for offset in 0..16 {
                let source: Vec<u8> = (0..offset + count * 4).map(|i| (i * 37) as u8).collect();
                let mut output = vec![std::mem::MaybeUninit::new(93); offset + count * 4 + 16];
                brightness_rgba(&source[offset..], &mut output[offset..offset + count * 4]);
                // SAFETY: the guards start initialized and the kernel writes all image bytes.
                let output: Vec<_> = output.into_iter().map(|value| unsafe { value.assume_init() }).collect();
                for (src, dst) in source[offset..].as_chunks::<4>().0.iter().zip(output[offset..offset + count * 4].as_chunks::<4>().0) {
                    assert_eq!(dst, &[0, 0, 0, src[3]]);
                }
                assert!(output[..offset].iter().chain(&output[offset + count * 4..]).all(|&value| value == 93));
            }
        }
    }

    #[test]
    fn color_vectors_preserve_luminance_alpha_tails_and_guards() {
        fn check<const C: usize>() {
            for count in [0, 1, 15, 16, 17, CHUNK_PIXELS + 17] {
                for offset in 0..16 {
                    let source: Vec<u8> = (0..offset + count * C).map(|i| (i * 37 + i / 7) as u8).collect();
                    let mut output = vec![std::mem::MaybeUninit::new(93); offset + count * C + 16];
                    color_degenerate::<C>(&source[offset..], &mut output[offset..offset + count * C]);
                    // SAFETY: guards start initialized and the kernel writes every image byte.
                    let output: Vec<_> = output.into_iter().map(|value| unsafe { value.assume_init() }).collect();
                    for (src, dst) in source[offset..].as_chunks::<C>().0.iter().zip(output[offset..offset + count * C].as_chunks::<C>().0) {
                        let gray = blanket_convert_kernels::simd::pillow_luma(src[0], src[1], src[2]);
                        assert_eq!(&dst[..3], &[gray; 3]);
                        if C == 4 {
                            assert_eq!(dst[3], src[3]);
                        }
                    }
                    assert!(output[..offset].iter().chain(&output[offset + count * C..]).all(|&v| v == 93));
                }
            }
        }
        check::<3>();
        check::<4>();
    }

    #[test]
    fn no_op_enhancements_share_pixels_until_mutation() {
        Python::initialize();
        Python::attach(|py| {
            for depth in [8, 10, 12, 16] {
                let image = Image::from_raw_bytes(2, 1, PixelMode::L, vec![0; if depth == 8 { 2 } else { 4 }], depth).unwrap();
                let other = image.clone();
                for mut result in [
                    enhance_blend(py, &image, &other, 0.0).unwrap(),
                    enhance_blend(py, &other, &image, 1.0).unwrap(),
                    enhance_color(py, &image).unwrap(),
                    enhance_sharpness(py, &image).unwrap(),
                ] {
                    assert_eq!(image.raw_data().unwrap().as_ptr(), result.raw_data().unwrap().as_ptr());
                    result.pixels_mut().unwrap()[0] = 1;
                    assert_eq!(image.raw_data().unwrap()[0], 0);
                    assert_eq!(result.raw_data().unwrap()[0], 1);
                }
            }
        });
    }

    fn blend_bytes(first: &[u8], second: &[u8], output: &mut [u8], factor: f32) {
        let mut storage: Vec<_> = output.iter().copied().map(std::mem::MaybeUninit::new).collect();
        blend_bytes_uninit(first, second, &mut storage, factor);
        for (dst, value) in output.iter_mut().zip(storage) {
            // The kernel initializes every output byte.
            *dst = unsafe { value.assume_init() };
        }
    }

    #[test]
    fn blend_truncates_and_clips_like_pillow() {
        let first = [100, 200, 10];
        let second = [200, 0, 20];
        let mut output = [0; 3];
        blend_bytes(&first, &second, &mut output, 0.5);
        assert_eq!(output, [150, 100, 15]);
        blend_bytes(&first, &second, &mut output, 2.0);
        assert_eq!(output, [255, 0, 30]);
        blend_bytes(&first, &second, &mut output, f32::NAN);
        assert_eq!(output, [0, 0, 0]);
    }

    #[test]
    fn blend_simd_matches_scalar_with_tail() {
        let first: Vec<u8> = (0..35).collect();
        let second: Vec<u8> = (0..35).rev().collect();
        for &factor in &[0.0, 0.25, 0.5, 0.75, 1.0, -0.5, 2.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut expected = vec![0u8; 35];
            blend_bytes_scalar(&first, &second, &mut expected, factor);
            let mut actual = vec![0u8; 35];
            blend_bytes(&first, &second, &mut actual, factor);
            assert_eq!(actual, expected, "factor={factor}");
        }
    }

    #[test]
    fn blend_rounding_is_independent_of_vector_boundaries() {
        let expected = if cfg!(target_arch = "aarch64") { 114 } else { 115 };
        for len in [15, 16, 17, 33] {
            let mut output = vec![0; len];
            blend_bytes(&[250; 33][..len], &[0; 33][..len], &mut output, 0.54);
            assert_eq!(output, vec![expected; len]);
        }
    }

    #[test]
    fn blend_preserves_fractional_rounding() {
        let first: Vec<u8> = (0..=255).flat_map(|a| [a; 256]).collect();
        let second: Vec<u8> = (0..=255).cycle().take(first.len()).collect();
        let mut actual = vec![0; first.len()];
        for factor in [0.1_f32, 0.35, 0.6, -0.6, 1.6] {
            blend_bytes(&first, &second, &mut actual, factor);
            for ((&a, &b), &value) in first.iter().zip(&second).zip(&actual) {
                let (a, b) = (f32::from(a), f32::from(b));
                #[cfg(target_arch = "aarch64")]
                let expected = factor.mul_add(b - a, a) as u8;
                #[cfg(not(target_arch = "aarch64"))]
                let expected = (a + factor * (b - a)) as u8;
                assert_eq!(value, expected);
            }
        }
    }

    #[test]
    fn blend_unaligned_tails_and_guards() {
        for count in [0, 1, 15, 16, 17, 31, 32, 33, 257] {
            for offset in 0..16 {
                let first: Vec<u8> = (0..count + offset).map(|i| (i * 37) as u8).collect();
                let second: Vec<u8> = (0..count + offset).map(|i| (i * 53 + 17) as u8).collect();
                for factor in [0.35_f32, -1.5, 2.5, f32::MAX, f32::NAN, f32::INFINITY] {
                    let mut storage = vec![std::mem::MaybeUninit::new(93); offset + count + 16];
                    blend_bytes_uninit(&first[offset..], &second[offset..], &mut storage[offset..offset + count], factor);
                    // Guards are initialized above; the kernel writes the image bytes.
                    let output: Vec<_> = storage.into_iter().map(|value| unsafe { value.assume_init() }).collect();
                    for i in 0..count {
                        let a = f32::from(first[offset + i]);
                        let b = f32::from(second[offset + i]);
                        #[cfg(target_arch = "aarch64")]
                        let expected = if i < count / 16 * 16 { factor.mul_add(b - a, a) } else { a + factor * (b - a) };
                        #[cfg(not(target_arch = "aarch64"))]
                        let expected = a + factor * (b - a);
                        assert_eq!(output[offset + i], expected as u8);
                    }
                    assert!(output[..offset].iter().all(|&v| v == 93));
                    assert!(output[offset + count..].iter().all(|&v| v == 93));
                }
            }
        }
    }

    #[test]
    fn byte_sum_preserves_unaligned_tails_chunk_limits_and_parallel_totals() {
        for threads in [1, 4] {
            rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap().install(|| {
                for count in [0, 1, 15, 16, 17, 63, 64, 65, CHUNK_PIXELS - 1, CHUNK_PIXELS, CHUNK_PIXELS + 1, 4 * 1024 * 1024 + 17] {
                    for fill in [None, Some(0), Some(255)] {
                        let source: Vec<_> = (0..count + 1).map(|i| fill.unwrap_or((i * 137 + i / 7) as u8)).collect();
                        let expected: u64 = source[1..].iter().map(|&value| u64::from(value)).sum();
                        assert_eq!(byte_sum::<1>(&source[1..]), expected);
                    }
                }
            });
        }
    }

    #[test]
    fn luminance_sum_matches_scalar_with_unaligned_buffers_and_tails() {
        fn check<const C: usize>(count: usize, offset: usize) {
            for fill in [None, Some(0), Some(255)] {
                let source: Vec<u8> = (0..offset + count * C).map(|i| fill.unwrap_or((i * 37 + i / 11) as u8)).collect();
                let source = &source[offset..];
                let sum: u64 =
                    source.as_chunks::<C>().0.iter().map(|p| u64::from(blanket_convert_kernels::simd::pillow_luma(p[0], p[1], p[2]))).sum();
                assert_eq!(luminance_sum::<C>(source), sum);
            }
        }
        for offset in 0..16 {
            for count in [0, 1, 15, 16, 17, 31, 32, 33, 65] {
                check::<3>(count, offset);
                check::<4>(count, offset);
            }
        }
        for count in [CHUNK_PIXELS - 1, CHUNK_PIXELS, CHUNK_PIXELS + 1, MIN_PARALLEL_BYTES + 17] {
            check::<3>(count, 1);
            check::<4>(count, 1);
        }
    }

    #[test]
    fn smooth_matches_scalar_with_unaligned_buffers_tails_and_guards() {
        fn check<const C: usize, const B: usize>(width: usize, height: usize, offset: usize) {
            for fill in [None, Some(0), Some(255)] {
                let source: Vec<u8> = (0..offset + width * height * C + 16).map(|i| fill.unwrap_or((i * 37 + i / 11) as u8)).collect();
                let mut expected = source.clone();
                for y in 1..height - 1 {
                    for x in 1..width - 1 {
                        for c in 0..B {
                            let mut sum = 0_u32;
                            for dy in 0..3 {
                                for dx in 0..3 {
                                    let weight = if dx == 1 && dy == 1 { 5 } else { 1 };
                                    sum += u32::from(source[offset + ((y + dy - 1) * width + x + dx - 1) * C + c]) * weight;
                                }
                            }
                            expected[offset + (y * width + x) * C + c] = ((sum + 6) / 13) as u8;
                        }
                    }
                }
                let mut output: Vec<_> = source.iter().copied().map(std::mem::MaybeUninit::new).collect();
                let end = offset + width * height * C;
                output[offset..end].fill(std::mem::MaybeUninit::uninit());
                smooth::<C, B>(&source[offset..end], &mut output[offset..end], width);
                // SAFETY: guards start initialized and smooth writes every image byte.
                let output: Vec<_> = output.into_iter().map(|value| unsafe { value.assume_init() }).collect();
                assert_eq!(output, expected, "C={C}, B={B}, width={width}, height={height}, offset={offset}");
            }
        }
        for offset in 0..16 {
            for width in 3..36 {
                check::<1, 1>(width, 5, offset);
                check::<2, 2>(width, 5, offset);
                check::<3, 3>(width, 5, offset);
                check::<4, 4>(width, 5, offset);
                check::<4, 3>(width, 5, offset);
            }
        }
        check::<1, 1>(521, 509, 1);
        check::<2, 2>(521, 509, 1);
        check::<3, 3>(521, 509, 1);
        check::<4, 4>(521, 509, 1);
        check::<4, 3>(521, 509, 1);
    }

    #[test]
    fn smooth_copies_borders_and_preserves_alpha() {
        let source: Vec<u8> = (0..100).collect();
        let mut output = vec![std::mem::MaybeUninit::uninit(); source.len()];
        smooth::<4, 3>(&source, &mut output, 5);
        // SAFETY: smooth writes every image byte, including borders and alpha.
        let output: Vec<_> = output.into_iter().map(|value| unsafe { value.assume_init() }).collect();
        assert_eq!(&output[..20], &source[..20]);
        assert_eq!(&output[80..], &source[80..]);
        for (actual, expected) in output.as_chunks::<4>().0.iter().zip(source.as_chunks::<4>().0) {
            assert_eq!(actual[3], expected[3]);
        }
    }
}
