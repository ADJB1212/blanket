//! Fused float32 and float16 tensor snapshots in contiguous HWC or CHW order.

use std::simd::cmp::SimdPartialEq;
use std::simd::num::{SimdInt, SimdUint};
use std::simd::{Select, Simd, ToBytes};

use blanket_core::samples::{SampleReader, export_divisor};
use blanket_core::{Image, PixelMode};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyByteArray;

#[pyfunction(signature = (image, layout, normalize, mean, std, dtype="float32"))]
pub(crate) fn tensor_export<'py>(
    py: Python<'py>, image: &Image, layout: &str, normalize: bool, mean: Option<Vec<f32>>, std: Option<Vec<f32>>, dtype: &str,
) -> PyResult<Bound<'py, PyByteArray>> {
    if !matches!(dtype, "float32" | "float16") {
        return Err(PyValueError::new_err("dtype must be float32 or float16"));
    }
    let channels = image.pixel_mode().channels();
    let planar = match layout {
        "CHW" => true,
        "HWC" => false,
        "HW" if channels == 1 => false,
        _ => return Err(PyValueError::new_err("layout must be HWC, CHW, or HW for a single-band image")),
    };
    let input = TensorInput::new(image, normalize, mean, std)?;
    let element_size = if dtype == "float32" { 4 } else { 2 };
    let len = input.samples.sample_count().checked_mul(element_size).ok_or_else(|| PyValueError::new_err("tensor dimensions are too large"))?;
    PyByteArray::new_with(py, len, |output| {
        let mut write = || {
            if element_size == 4 {
                input.write::<4>(output, planar);
            } else {
                input.write::<2>(output, planar);
            }
        };
        if len < 1024 {
            write();
        } else {
            py.detach(write);
        }
        Ok(())
    })
}

struct TensorInput<'a> {
    samples: SampleReader<'a>,
    mode: PixelMode,
    divisor: f32,
    mean: [f32; 4],
    std: [f32; 4],
}

#[pyfunction]
pub(crate) fn _normalize_image(py: Python<'_>, image: &Image, mean: Option<Vec<f32>>, std: Option<Vec<f32>>) -> PyResult<Image> {
    let mode = match image.pixel_mode() {
        PixelMode::L | PixelMode::F => PixelMode::F,
        PixelMode::Rgb | PixelMode::RgbF => PixelMode::RgbF,
        PixelMode::Rgba | PixelMode::RgbaF => PixelMode::RgbaF,
        _ => return Err(PyValueError::new_err("unsupported normalization mode")),
    };
    py.detach(|| {
        let input = TensorInput::new(image, true, mean, std)?;
        let mut pixels = blanket_core::buffers::buffer(image.size(), 4 * mode.channels())?;
        input.write::<4>(&mut pixels, false);
        if cfg!(target_endian = "big") {
            for word in pixels.as_chunks_mut::<4>().0 {
                word.reverse();
            }
        }
        Image::from_color_float_bytes(image.width(), image.height(), mode, pixels)
    })
}

impl<'a> TensorInput<'a> {
    fn new(image: &'a Image, normalize: bool, mean: Option<Vec<f32>>, std: Option<Vec<f32>>) -> PyResult<Self> {
        let mode = image.pixel_mode();
        let mean = parameters(mean, mode.channels(), 0.0, "mean")?;
        let std = parameters(std, mode.channels(), 1.0, "std")?;
        if std.iter().any(|&v| v <= 0.0) {
            return Err(PyValueError::new_err("std values must be positive"));
        }
        let samples = SampleReader::new(image)?;
        let divisor = if normalize { export_divisor(image) } else { 1.0 };
        Ok(Self { samples, mode, divisor, mean, std })
    }

    fn write<const N: usize>(&self, output: &mut [u8], planar: bool) {
        let Self { ref samples, mode, divisor, mean, std } = *self;
        let channels = mode.channels();
        let source = samples.bytes();
        let pixels = samples.sample_count() / channels;
        if pixels == 0 {
            return;
        }
        let bytes = source.len() / samples.sample_count();
        let read = |index| samples.get(index);
        if planar && bytes == 1 && !matches!(mode, PixelMode::One | PixelMode::Lab) {
            match channels {
                1 => planar_bytes::<1, N>(source, output, divisor, &mean, &std),
                2 => planar_bytes::<2, N>(source, output, divisor, &mean, &std),
                3 => planar_bytes::<3, N>(source, output, divisor, &mean, &std),
                4 => planar_bytes::<4, N>(source, output, divisor, &mean, &std),
                _ => unreachable!("validated image channel count"),
            }
            return;
        }
        if planar {
            for (channel, plane) in output.chunks_exact_mut(pixels * N).enumerate() {
                let center = Simd::splat(mean[channel]);
                let scale = Simd::splat(std[channel]);
                blanket_kernels::parallel::chunks_mut(plane, CHUNK * N, |chunk, output| {
                    let start = chunk * CHUNK;
                    let (blocks, tail) = output.as_chunks_mut::<N>().0.as_chunks_mut::<16>();
                    for (i, dst) in blocks.iter_mut().enumerate() {
                        let values = samples.band(start + i * 16, channel);
                        store_block(dst, (values / Simd::splat(divisor) - center) / scale);
                    }
                    for (i, dst) in tail.iter_mut().enumerate() {
                        let value = read((start + blocks.len() * 16 + i) * channels + channel);
                        store_sample(dst, (value / divisor - mean[channel]) / std[channel]);
                    }
                });
            }
            return;
        }
        let lab_masks: [Simd<u8, 16>; 3] =
            std::array::from_fn(|offset| Simd::from_array(std::array::from_fn(|lane| if (lane + offset).is_multiple_of(3) { 0 } else { 128 })));
        let interleaved_means: [Simd<f32, 16>; 4] =
            std::array::from_fn(|offset| Simd::from_array(std::array::from_fn(|lane| mean[(offset + lane) % channels])));
        let interleaved_stds: [Simd<f32, 16>; 4] =
            std::array::from_fn(|offset| Simd::from_array(std::array::from_fn(|lane| std[(offset + lane) % channels])));
        const CHUNK: usize = 16384;
        blanket_kernels::parallel::chunks_mut(output, CHUNK * N, |chunk, output| {
            let start = chunk * CHUNK;
            let (blocks, tail) = output.as_chunks_mut::<N>().0.as_chunks_mut::<16>();
            for (block, dst) in blocks.iter_mut().enumerate() {
                let index = start + block * 16;
                let values = if bytes == 1 && !matches!(mode, PixelMode::One | PixelMode::Lab) {
                    Simd::<u8, 16>::from_slice(&source[index..]).cast::<f32>()
                } else if bytes == 4 {
                    let block = Simd::<u8, 64>::from_slice(&source[index * 4..]);
                    if mode.is_float() { Simd::<f32, 16>::from_le_bytes(block) } else { Simd::<i32, 16>::from_le_bytes(block).cast() }
                } else if bytes == 2 {
                    let block = &source[index * 2..];
                    if mode.is_big_endian() {
                        blanket_core::pixels::load_u16::<true>(block).cast()
                    } else {
                        blanket_core::pixels::load_u16::<false>(block).cast()
                    }
                } else {
                    let packed = Simd::<u8, 16>::from_slice(&source[index..]);
                    if mode == PixelMode::One {
                        packed.simd_ne(Simd::splat(0)).select(Simd::splat(255.0), Simd::splat(0.0))
                    } else {
                        (packed ^ lab_masks[index % 3]).cast()
                    }
                };
                let means = interleaved_means[index % channels];
                let stds = interleaved_stds[index % channels];
                store_block(dst, (values / Simd::splat(divisor) - means) / stds);
            }
            for (offset, dst) in tail.iter_mut().enumerate() {
                let index = start + blocks.len() * 16 + offset;
                let channel = index % channels;
                store_sample(dst, (read(index) / divisor - mean[channel]) / std[channel]);
            }
        });
    }
}

#[inline]
fn store_sample<const N: usize>(dst: &mut [u8; N], value: f32) {
    if N == 4 {
        dst.copy_from_slice(&value.to_ne_bytes());
    } else {
        dst.copy_from_slice(&(value as f16).to_ne_bytes());
    }
}

#[inline]
fn store_block<const N: usize>(dst: &mut [[u8; N]; 16], values: Simd<f32, 16>) {
    if N == 4 {
        dst.as_flattened_mut().copy_from_slice(&values.to_ne_bytes().to_array());
    } else {
        for (sample, value) in dst.iter_mut().zip(values.to_array()) {
            store_sample(sample, value);
        }
    }
}

fn planar_bytes<const C: usize, const N: usize>(source: &[u8], output: &mut [u8], divisor: f32, mean: &[f32], std: &[f32]) {
    let pixels = source.len() / C;
    if pixels == 0 {
        return;
    }
    const CHUNK: usize = 16384;
    for (channel, plane) in output.chunks_exact_mut(pixels * N).enumerate() {
        let mean = Simd::<f32, 16>::splat(mean[channel]);
        let std = Simd::<f32, 16>::splat(std[channel]);
        blanket_kernels::parallel::chunks_mut(plane, CHUNK * N, |chunk, output| {
            let start = chunk * CHUNK;
            let (blocks, tail) = output.as_chunks_mut::<N>().0.as_chunks_mut::<16>();
            for (block, dst) in blocks.iter_mut().enumerate() {
                let values = blanket_core::pixels::load::<C>(&source[(start + block * 16) * C..])[channel].cast::<f32>();
                store_block(dst, (values / Simd::splat(divisor) - mean) / std);
            }
            for (offset, dst) in tail.iter_mut().enumerate() {
                let value = f32::from(source[(start + blocks.len() * 16 + offset) * C + channel]);
                store_sample(dst, (value / divisor - mean[0]) / std[0]);
            }
        });
    }
}

pub(crate) fn parameters(values: Option<Vec<f32>>, channels: usize, default: f32, name: &str) -> PyResult<[f32; 4]> {
    let mut result = [default; 4];
    if let Some(values) = values {
        if values.len() != channels || values.iter().any(|value| !value.is_finite()) {
            return Err(PyValueError::new_err(format!("{name} must contain {channels} finite float32 values")));
        }
        result[..channels].copy_from_slice(&values);
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn planar_byte_vectors_preserve_normalization_tails_and_guards() {
        fn check<const C: usize>() {
            let mean: [f32; C] = std::array::from_fn(|c| c as f32 / 7.0 - 0.5);
            let std: [f32; C] = std::array::from_fn(|c| c as f32 / 3.0 + 0.25);
            for count in [0, 1, 15, 16, 17, 33, 16385] {
                for offset in 0..4 {
                    let source: Vec<u8> = (0..offset + count * C).map(|i| (i * 37 + i / 7) as u8).collect();
                    for divisor in [1.0, 255.0] {
                        let mut output = vec![93; offset + count * C * 4 + 3];
                        planar_bytes::<C, 4>(&source[offset..], &mut output[offset..offset + count * C * 4], divisor, &mean, &std);
                        for c in 0..C {
                            for pixel in 0..count {
                                let expected = ((f32::from(source[offset + pixel * C + c]) / divisor - mean[c]) / std[c]).to_ne_bytes();
                                let start = offset + (c * count + pixel) * 4;
                                assert_eq!(&output[start..start + 4], &expected);
                            }
                        }
                        assert!(output[..offset].iter().chain(&output[offset + count * C * 4..]).all(|&v| v == 93));
                    }
                }
            }
        }
        check::<1>();
        check::<2>();
        check::<3>();
        check::<4>();
    }
}
