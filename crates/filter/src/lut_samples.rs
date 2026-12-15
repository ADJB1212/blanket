use std::simd::Simd;
use std::simd::cmp::SimdOrd;
use std::simd::num::{SimdFloat, SimdUint};

use blanket_core::pixels::Samples;
use blanket_core::{Image, PixelMode, samples};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

pub(crate) fn lut(image: &Image, mode: &str, channels: usize, size: (usize, usize, usize), table: &[f32]) -> PyResult<Image> {
    let target = PixelMode::parse(mode)?;
    let dimensions = <[usize; 3]>::from(size);
    let input_channels = image.pixel_mode().channels();
    let output_channels = target.channels();
    if !matches!(image.pixel_mode(), PixelMode::Rgb | PixelMode::Rgba)
        || !matches!(target, PixelMode::Rgb | PixelMode::Rgba)
        || !(3..=4).contains(&channels)
        || output_channels < channels
        || output_channels > channels && output_channels > input_channels
    {
        return Err(PyValueError::new_err("image has wrong mode"));
    }
    if dimensions.iter().any(|s| !(2..=65).contains(s)) {
        return Err(PyValueError::new_err("Table size in any dimension should be from 2 to 65"));
    }
    if table.len() != channels * size.0 * size.1 * size.2 {
        return Err(PyValueError::new_err("table has wrong number of elements"));
    }
    let source = samples::view(image)?;
    let maximum = f64::from(samples::maximum(image));
    let strides = [channels, channels * size.0, channels * size.0 * size.1];
    const CHUNK: usize = 4096;
    let mut pixels = blanket_core::buffers::buffer(image.size(), output_channels * 2)?;
    blanket_core::parallel::chunks_mut(&mut pixels, CHUNK * output_channels * 2, |chunk, values| {
        let count = values.len() / (output_channels * 2);
        let source = &source[chunk * CHUNK * input_channels..][..count * input_channels];
        let end = count / 16 * 16;
        for i in (0..end).step_by(16) {
            use std::simd::StdFloat;
            let input = if input_channels == 4 {
                blanket_core::pixels::load_samples::<4>(&source[i * 4..])
            } else {
                let rgb = blanket_core::pixels::load_samples::<3>(&source[i * 3..]);
                [rgb[0], rgb[1], rgb[2], Samples::splat(0)]
            };
            let positions: [Simd<f64, 16>; 3] =
                std::array::from_fn(|c| input[c].cast::<f64>() / Simd::splat(maximum) * Simd::splat((dimensions[c] - 1) as f64));
            let lower: [Simd<usize, 16>; 3] = std::array::from_fn(|c| positions[c].cast::<usize>().simd_min(Simd::splat(dimensions[c] - 2)));
            let fractions: [Simd<f64, 16>; 3] = std::array::from_fn(|c| positions[c] - lower[c].cast::<f64>());
            let mut result = [Simd::splat(0.0); 4];
            for corner in 0..8 {
                let mut index = Simd::splat(0);
                let mut weight = Simd::splat(1.0);
                for axis in 0..3 {
                    let upper = (corner >> axis) & 1;
                    index += (lower[axis] + Simd::splat(upper)) * Simd::splat(strides[axis]);
                    weight *= if upper == 1 { fractions[axis] } else { Simd::splat(1.0) - fractions[axis] };
                }
                for (c, value) in result[..channels].iter_mut().enumerate() {
                    *value += Simd::<f32, 16>::gather_or_default(table, index + Simd::splat(c)).cast::<f64>() * weight;
                }
            }
            let mut result = result.map(|value| (value * Simd::splat(maximum)).round().cast::<u16>().simd_min(Samples::splat(maximum as u16)));
            if channels < output_channels {
                result[3] = input[3];
            }
            if output_channels == 4 {
                blanket_core::pixels::store_sample_bytes(&mut values[i * 8..], result);
            } else {
                blanket_core::pixels::store_sample_bytes(&mut values[i * 6..], [result[0], result[1], result[2]]);
            }
        }
        for (pixel, dst) in source[end * input_channels..]
            .chunks_exact(input_channels)
            .zip(values[end * output_channels * 2..].as_chunks_mut::<2>().0.chunks_exact_mut(output_channels))
        {
            let positions: [f64; 3] = std::array::from_fn(|c| f64::from(pixel[c]) / maximum * (dimensions[c] - 1) as f64);
            let lower: [usize; 3] = std::array::from_fn(|c| (positions[c] as usize).min(dimensions[c] - 2));
            let fractions: [f64; 3] = std::array::from_fn(|c| positions[c] - lower[c] as f64);
            for (c, dst) in dst.iter_mut().enumerate() {
                if c >= channels {
                    *dst = pixel[c].to_le_bytes();
                    continue;
                }
                let mut value = 0.0;
                for corner in 0..8 {
                    let mut index = c;
                    let mut weight = 1.0;
                    for axis in 0..3 {
                        let upper = (corner >> axis) & 1;
                        index += (lower[axis] + upper) * strides[axis];
                        weight *= if upper == 1 { fractions[axis] } else { 1.0 - fractions[axis] };
                    }
                    value += f64::from(table[index]) * weight;
                }
                *dst = ((value * maximum).round().clamp(0.0, maximum) as u16).to_le_bytes();
            }
        }
    });
    Image::from_sample_bytes(image.width(), image.height(), target, pixels, image.bit_depth(), None)
}
