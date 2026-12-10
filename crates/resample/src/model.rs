//! Aspect-preserving resampling directly into a planar model tensor.

use std::simd::num::SimdFloat;
use std::simd::{Simd, ToBytes, simd_swizzle};

use blanket_core::samples::{SampleReader, export_divisor};
use blanket_core::{Image, PixelMode};
use blanket_kernels::parallel::chunks_mut_above;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyByteArray;

use super::{ResampleWeights, normalized_weights};

type Size = (u32, u32);
type Box = (u32, u32, u32, u32);

#[pyfunction]
pub(super) fn _letterbox_tensor<'py>(
    py: Python<'py>, image: &Image, size: Size, method: u8, mode: &str, channels: (Vec<f32>, Vec<f32>, Vec<f32>),
) -> PyResult<(Bound<'py, PyByteArray>, Box)> {
    let count = match mode {
        "L" => 1,
        "RGB" => 3,
        _ => return Err(PyValueError::new_err("letterbox output mode must be L or RGB")),
    };
    let (fill, mean, std) = channels;
    for (name, values) in [("fill", &fill), ("mean", &mean), ("std", &std)] {
        if values.len() != count || values.iter().any(|value| !value.is_finite()) {
            return Err(PyValueError::new_err(format!("{name} must contain {count} finite float32 values")));
        }
    }
    if std.iter().any(|&value| value <= 0.0) {
        return Err(PyValueError::new_err("std values must be positive"));
    }
    let source_size = (image.width(), image.height());
    if source_size.0 == 0 || source_size.1 == 0 || size.0 == 0 || size.1 == 0 || method > 7 {
        return Err(PyValueError::new_err("letterbox requires positive dimensions and a valid resampling method"));
    }
    let source_mode = image.pixel_mode();
    let palette = image.palette().as_ref();
    let gray = match source_mode {
        PixelMode::One
        | PixelMode::L
        | PixelMode::La
        | PixelMode::I
        | PixelMode::F
        | PixelMode::I16
        | PixelMode::I16L
        | PixelMode::I16B
        | PixelMode::I16N => true,
        PixelMode::Rgb | PixelMode::Rgba | PixelMode::Rgbx | PixelMode::RgbF | PixelMode::RgbaF => false,
        PixelMode::Pa if palette.is_some() => false,
        _ => return Err(PyValueError::new_err("unsupported letterbox source mode; convert the image to RGB or L first")),
    };
    let source = SampleReader::new(image)?;
    let divisor = export_divisor(image);
    let source_channels = source_mode.channels();
    let (width, height) = (size.0 as usize, size.1 as usize);
    let len = width
        .checked_mul(height)
        .and_then(|n| n.checked_mul(count * 4))
        .filter(|&bytes| bytes <= isize::MAX as usize)
        .ok_or_else(|| PyValueError::new_err("tensor dimensions are too large"))?;
    let fitted = fit(source_size, size);
    let left = (size.0 - fitted.0) / 2;
    let top = (size.1 - fitted.1) / 2;
    let right = left + fitted.0;
    let bottom = top + fitted.1;
    let data = PyByteArray::new_with(py, len, |output| {
        py.detach(|| {
            let x_axis = Axis::new(source_size.0, fitted.0, method);
            let y_axis = Axis::new(source_size.1, fitted.1, method);
            for (channel, plane) in output.chunks_exact_mut(width * height * 4).enumerate() {
                let normalization = Normalization { divisor, mean: mean[channel], std: std[channel] };
                let destination = Plane { width, content: (left, top, right, bottom), x_axis: &x_axis, y_axis: &y_axis };
                let pad = ((fill[channel] - mean[channel]) / std[channel]).to_ne_bytes();
                let palette = palette.map(|(mode, entries)| {
                    let stride = mode.channels();
                    std::array::from_fn(|i| {
                        let base = i * stride;
                        let entry = |c| entries.get(base + c).copied().map_or(0.0, f32::from);
                        if count == 1 { luma(entry(0), entry(1), entry(2)) } else { entry(channel) }
                    })
                });
                let color = if let Some(table) = &palette {
                    Color::Palette(table)
                } else if gray {
                    Color::Band(0)
                } else if count == 1 {
                    Color::Luma
                } else {
                    Color::Band(channel)
                };
                let samples = ModelSamples { source: &source, color, channels: source_channels, width: source_size.0 as usize };
                destination.write(plane, pad, samples, normalization);
            }
        });
        Ok(())
    })?;
    Ok((data, (left, top, right, bottom)))
}

fn luma(r: f32, g: f32, b: f32) -> f32 {
    0.299 * r + 0.587 * g + 0.114 * b
}

fn common_stride(columns: &[(usize, &[f32]); 4]) -> usize {
    let step = columns[1].0 - columns[0].0;
    if !(1..=4).contains(&step) {
        return 0;
    }
    if columns.iter().enumerate().all(|(i, &(start, weights))| start == columns[0].0 + i * step && weights == columns[0].1) { step } else { 0 }
}

fn horizontal_four<const STEP: usize>(source: &[f32], weights: &[f32]) -> [f32; 4] {
    let mut sum = Simd::<f32, 4>::splat(0.0);
    for (tap, &weight) in weights.iter().enumerate() {
        if weight != 0.0 {
            let input = Simd::<f32, 16>::from_slice(&source[tap..]);
            let values = match STEP {
                1 => simd_swizzle!(input, [0, 1, 2, 3]),
                2 => simd_swizzle!(input, [0, 2, 4, 6]),
                3 => simd_swizzle!(input, [0, 3, 6, 9]),
                4 => simd_swizzle!(input, [0, 4, 8, 12]),
                _ => unreachable!("validated horizontal stride"),
            };
            sum += values * Simd::splat(weight);
        }
    }
    sum.to_array()
}

fn horizontal_scalar(row: &[f32], weights: &[f32]) -> f32 {
    let mut sum = 0.0;
    for (&sample, &weight) in row.iter().zip(weights) {
        if weight != 0.0 {
            sum += sample * weight;
        }
    }
    sum
}

const LANES: usize = 16;
type Samples = Simd<f32, LANES>;

enum Color<'a> {
    Band(usize),
    Luma,
    Palette(&'a [f32; 256]),
}

struct ModelSamples<'a> {
    source: &'a SampleReader<'a>,
    color: Color<'a>,
    channels: usize,
    width: usize,
}

impl ModelSamples<'_> {
    fn read(&self, pixel: usize) -> f32 {
        let index = pixel * self.channels;
        match self.color {
            Color::Band(channel) => self.source.get(index + channel),
            Color::Luma => luma(self.source.get(index), self.source.get(index + 1), self.source.get(index + 2)),
            Color::Palette(table) => table[self.source.bytes()[index] as usize],
        }
    }

    fn block(&self, pixel: usize) -> Samples {
        let band = |channel| self.source.band(pixel, channel);
        match self.color {
            Color::Band(channel) => band(channel),
            Color::Luma => band(0) * Simd::splat(0.299) + band(1) * Simd::splat(0.587) + band(2) * Simd::splat(0.114),
            Color::Palette(table) => Simd::gather_or_default(table, band(0).cast()),
        }
    }
}

#[derive(Clone, Copy)]
struct Normalization {
    divisor: f32,
    mean: f32,
    std: f32,
}

impl Normalization {
    fn sample(self, value: f32) -> [u8; 4] {
        ((value / self.divisor - self.mean) / self.std).to_ne_bytes()
    }

    fn block(self, values: Samples, output: &mut [[u8; 4]; LANES]) {
        let standardized = (values / Simd::splat(self.divisor) - Simd::splat(self.mean)) / Simd::splat(self.std);
        output.as_flattened_mut().copy_from_slice(&standardized.to_ne_bytes().to_array());
    }
}

struct Plane<'a> {
    width: usize,
    content: Box,
    x_axis: &'a Axis,
    y_axis: &'a Axis,
}

impl Plane<'_> {
    fn write(&self, plane: &mut [u8], pad: [u8; 4], samples: ModelSamples<'_>, normalization: Normalization) {
        let [left, top, right, bottom] = <[u32; 4]>::from(self.content).map(|n| n as usize);
        let stride = self.width * 4;
        plane[..top * stride].as_chunks_mut::<4>().0.fill(pad);
        plane[bottom * stride..].as_chunks_mut::<4>().0.fill(pad);
        let content = &mut plane[top * stride..bottom * stride];
        if matches!((self.x_axis, self.y_axis), (Axis::Nearest { .. }, Axis::Nearest { .. })) {
            let identity_x = samples.width == right - left;
            chunks_mut_above(content, stride, 64 * 1024, |row, output| {
                let output = output.as_chunks_mut::<4>().0;
                output[..left].fill(pad);
                output[right..].fill(pad);
                let base = self.y_axis.at(row as u32).0 * samples.width;
                let (blocks, tail) = output[left..right].as_chunks_mut::<LANES>();
                for (block, dst) in blocks.iter_mut().enumerate() {
                    let column = block * LANES;
                    let values = if identity_x {
                        samples.block(base + column)
                    } else {
                        Samples::from_array(std::array::from_fn(|i| samples.read(base + self.x_axis.at((column + i) as u32).0)))
                    };
                    normalization.block(values, dst);
                }
                for (offset, dst) in tail.iter_mut().enumerate() {
                    let column = blocks.len() * LANES + offset;
                    *dst = normalization.sample(samples.read(base + self.x_axis.at(column as u32).0));
                }
            });
            return;
        }
        const ROWS: usize = 8;
        const COLS: usize = 64;
        let band_rows = if matches!(self.y_axis, Axis::Nearest { .. }) { 1 } else { ROWS };
        let block_bytes = band_rows.saturating_mul(stride);
        chunks_mut_above(content, block_bytes, 64 * 1024, |band, output| {
            let rows = output.len() / stride;
            let mut vertical = [(0, &[][..]); ROWS];
            for (row, (destination, weights)) in output.chunks_exact_mut(stride).zip(&mut vertical[..rows]).enumerate() {
                *weights = self.y_axis.at((band * band_rows + row) as u32);
                let destination = destination.as_chunks_mut::<4>().0;
                destination[..left].fill(pad);
                destination[right..].fill(pad);
            }
            let (last, tail) = vertical[rows - 1];
            // Reuse each horizontally filtered strip across the band's adjacent rows.
            for x in (0..right - left).step_by(COLS) {
                let cols = (right - left - x).min(COLS);
                let mut horizontal = [(0, &[][..]); COLS];
                for (column, weights) in horizontal[..cols].iter_mut().enumerate() {
                    *weights = self.x_axis.at((x + column) as u32);
                }
                let source_start = horizontal[0].0;
                let (last_column, last_weights) = horizontal[cols - 1];
                let span = last_column + last_weights.len() - source_start;
                let mut decoded = [0.0; 1024];
                let (groups, _) = horizontal[..cols].as_chunks::<4>();
                let mut strides = [0; COLS / 4];
                if span + 15 <= decoded.len() {
                    for (stride, columns) in strides.iter_mut().zip(groups) {
                        *stride = common_stride(columns);
                    }
                }
                let mut accumulated = [[0.0; COLS]; ROWS];
                for sy in vertical[0].0..last + tail.len() {
                    let mut intermediate = [0.0; COLS];
                    let base = sy * samples.width;
                    if let Some(row) = decoded.get_mut(..span) {
                        let (blocks, tail) = row.as_chunks_mut::<LANES>();
                        for (i, block) in blocks.iter_mut().enumerate() {
                            *block = samples.block(base + source_start + i * LANES).to_array();
                        }
                        for (i, value) in tail.iter_mut().enumerate() {
                            *value = samples.read(base + source_start + blocks.len() * LANES + i);
                        }
                        let (blocks, tail) = intermediate[..cols].as_chunks_mut::<4>();
                        for ((dst, columns), &step) in blocks.iter_mut().zip(groups).zip(&strides) {
                            let (start, weights) = columns[0];
                            let source = &decoded[start - source_start..];
                            *dst = match step {
                                1 => horizontal_four::<1>(source, weights),
                                2 => horizontal_four::<2>(source, weights),
                                3 => horizontal_four::<3>(source, weights),
                                4 => horizontal_four::<4>(source, weights),
                                _ => columns.map(|(start, weights)| horizontal_scalar(&decoded[start - source_start..], weights)),
                            };
                        }
                        for (value, &(start, weights)) in tail.iter_mut().zip(&horizontal[groups.len() * 4..]) {
                            *value = horizontal_scalar(&decoded[start - source_start..], weights);
                        }
                    } else {
                        for (value, &(start, weights)) in intermediate[..cols].iter_mut().zip(&horizontal) {
                            for (offset, &weight) in weights.iter().enumerate() {
                                if weight != 0.0 {
                                    *value += samples.read(base + start + offset) * weight;
                                }
                            }
                        }
                    }
                    for (values, &(start, weights)) in accumulated.iter_mut().zip(&vertical[..rows]) {
                        if let Some(&weight) = sy.checked_sub(start).and_then(|i| weights.get(i)).filter(|&&w| w != 0.0) {
                            let (blocks, tail) = values[..cols].as_chunks_mut::<LANES>();
                            let (source_blocks, source_tail) = intermediate[..cols].as_chunks::<LANES>();
                            for (dst, &src) in blocks.iter_mut().zip(source_blocks) {
                                *dst = (Samples::from_array(*dst) + Samples::from_array(src) * Simd::splat(weight)).to_array();
                            }
                            for (value, intermediate) in tail.iter_mut().zip(source_tail) {
                                *value += intermediate * weight;
                            }
                        }
                    }
                }
                for (destination, values) in output.chunks_exact_mut(stride).zip(&accumulated) {
                    let start = (left + x) * 4;
                    let (blocks, tail) = destination[start..start + cols * 4].as_chunks_mut::<4>().0.as_chunks_mut::<LANES>();
                    let (source_blocks, source_tail) = values[..cols].as_chunks::<LANES>();
                    for (dst, &src) in blocks.iter_mut().zip(source_blocks) {
                        normalization.block(Samples::from_array(src), dst);
                    }
                    for (dst, &value) in tail.iter_mut().zip(source_tail) {
                        *dst = normalization.sample(value);
                    }
                }
            }
        });
    }
}

fn fit((width, height): Size, (target_width, target_height): Size) -> Size {
    let w = u64::from(width) * u64::from(target_height);
    let h = u64::from(height) * u64::from(target_width);
    if h <= w {
        let divisor = u64::from(width);
        (target_width, ((h + divisor / 2) / divisor).max(1) as u32)
    } else {
        let divisor = u64::from(height);
        (((w + divisor / 2) / divisor).max(1) as u32, target_height)
    }
}

enum Axis {
    Nearest { input: u32, output: u32 },
    Filtered(ResampleWeights<f32>),
}

impl Axis {
    fn new(input: u32, output: u32, method: u8) -> Self {
        if method == 0 || input == output {
            Self::Nearest { input, output }
        } else {
            Self::Filtered(normalized_weights(input, output, 0.0, f64::from(input), method, |v| v as f32))
        }
    }

    fn at(&self, index: u32) -> (usize, &[f32]) {
        match self {
            Self::Nearest { input, output } => {
                let source = ((f64::from(index) + 0.5) * f64::from(*input) / f64::from(*output)) as u32;
                (source.min(*input - 1) as usize, &[1.0])
            }
            Self::Filtered(weights) => weights.get(index as usize),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn compare<const STEP: usize>() {
        let mut source: Vec<_> = (0..73).map(|i| ((i * 13) % 23) as f32 / 7.0).collect();
        source[9] = f32::NAN;
        source[17] = f32::INFINITY;
        for offset in [0, 1, 2, 5, 9] {
            for len in 1..13 {
                let weights: Vec<_> = (0..len).map(|i| if i % 3 == 0 { 0.0 } else { (i as f32 - 3.0) / 13.0 }).collect();
                let actual = horizontal_four::<STEP>(&source[offset..], &weights);
                for (lane, value) in actual.into_iter().enumerate() {
                    let expected = horizontal_scalar(&source[offset + lane * STEP..], &weights);
                    assert!(value.to_bits() == expected.to_bits() || value.is_nan() && expected.is_nan());
                }
            }
        }
    }

    #[test]
    fn horizontal_repeated_phases_keep_scalar_order_and_skip_zero_weights() {
        compare::<1>();
        compare::<2>();
        compare::<3>();
        compare::<4>();
    }
}
