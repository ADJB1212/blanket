//! Direct NCHW extraction and overlap-add for sliding windows.

use std::borrow::Cow;
use std::ops::Range;
use std::simd::num::SimdFloat;
use std::simd::{Simd, ToBytes};

use blanket_core::Image;
use blanket_core::samples::{SampleReader, export_divisor};
use blanket_kernels::parallel::chunks_mut;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyByteArray, PyBytes};

use crate::tensor::parameters;

type Size = (u32, u32);
type Geometry = (Size, Size, Size, Size);

struct Axis {
    length: usize,
    core: usize,
    step: usize,
    halo: usize,
    count: usize,
    tile: usize,
}

impl Axis {
    fn new(length: u32, core: u32, step: u32, halo: u32) -> PyResult<Self> {
        if length == 0 || step == 0 || step > core {
            return Err(PyValueError::new_err("tile dimensions must be positive and stride cannot exceed core size"));
        }
        let tile = halo.checked_mul(2).and_then(|n| core.checked_add(n)).ok_or_else(too_large)?;
        Ok(Self {
            length: length as usize,
            core: core as usize,
            step: step as usize,
            halo: halo as usize,
            count: (length.saturating_sub(core).div_ceil(step) + 1) as usize,
            tile: tile as usize,
        })
    }

    fn covering(&self, position: usize) -> Range<usize> {
        let first = (position + 1).saturating_sub(self.core).div_ceil(self.step);
        first..(position / self.step + 1).min(self.count)
    }

    fn source(&self, tile: usize, local: usize) -> Option<usize> {
        let position = (tile * self.step) as i64 + local as i64 - self.halo as i64;
        (0..self.length as i64).contains(&position).then_some(position as usize)
    }
}

struct Grid {
    x: Axis,
    y: Axis,
}

impl Grid {
    fn new((size, core, stride, halo): Geometry) -> PyResult<Self> {
        Ok(Self { x: Axis::new(size.0, core.0, stride.0, halo.0)?, y: Axis::new(size.1, core.1, stride.1, halo.1)? })
    }
}

fn too_large() -> PyErr {
    PyValueError::new_err("tile tensor dimensions are too large")
}

fn byte_count(dimensions: &[usize]) -> PyResult<usize> {
    dimensions.iter().try_fold(4_usize, |product, &n| product.checked_mul(n)).filter(|&bytes| bytes <= isize::MAX as usize).ok_or_else(too_large)
}

#[pyfunction]
pub(crate) fn _tile_export<'py>(
    py: Python<'py>, image: &Image, geometry: Geometry, normalize: bool, mean: Option<Vec<f32>>, std: Option<Vec<f32>>, fill: f32,
) -> PyResult<Bound<'py, PyByteArray>> {
    if geometry.0 != (image.width(), image.height()) || !fill.is_finite() {
        return Err(PyValueError::new_err("tile plan must match image size and fill must be finite"));
    }
    let Grid { x, y } = Grid::new(geometry)?;
    let channels = image.pixel_mode().channels();
    let mean = parameters(mean, channels, 0.0, "mean")?;
    let std = parameters(std, channels, 1.0, "std")?;
    if std.iter().any(|&value| value <= 0.0) {
        return Err(PyValueError::new_err("std values must be positive"));
    }
    let len = byte_count(&[x.count, y.count, channels, x.tile, y.tile])?;
    let samples = SampleReader::new(image)?;
    let divisor = if normalize { export_divisor(image) } else { 1.0 };
    PyByteArray::new_with(py, len, |output| {
        py.detach(|| {
            chunks_mut(output, x.tile * 4, |row, output| {
                let local_y = row % y.tile;
                let plane = row / y.tile;
                let channel = plane % channels;
                let tile = plane / channels;
                let standardize = |value: f32| ((value - mean[channel]) / std[channel]).to_ne_bytes();
                let pad = standardize(fill);
                let output = output.as_chunks_mut::<4>().0;
                if let Some(sy) = y.source(tile / x.count, local_y) {
                    let origin = ((tile % x.count) * x.step) as i64 - x.halo as i64;
                    let start = (-origin).clamp(0, x.tile as i64) as usize;
                    let end = (x.length as i64 - origin).clamp(start as i64, x.tile as i64) as usize;
                    output[..start].fill(pad);
                    output[end..].fill(pad);
                    let source_pixel = sy * x.length + (origin + start as i64).max(0) as usize;
                    let (blocks, tail) = output[start..end].as_chunks_mut::<16>();
                    for (block, dst) in blocks.iter_mut().enumerate() {
                        let values = samples.band(source_pixel + block * 16, channel);
                        let scaled = (values / Simd::splat(divisor) - Simd::splat(mean[channel])) / Simd::splat(std[channel]);
                        *dst = scaled.to_ne_bytes().to_array().as_chunks::<4>().0.try_into().unwrap();
                    }
                    for (i, dst) in tail.iter_mut().enumerate() {
                        let sample = (source_pixel + blocks.len() * 16 + i) * channels + channel;
                        *dst = standardize(samples.get(sample) / divisor);
                    }
                } else {
                    output.fill(pad);
                }
            })
        });
        Ok(())
    })
}

#[pyfunction]
pub(crate) fn _tile_stitch<'py>(
    py: Python<'py>, data: &Bound<'py, PyAny>, geometry: Geometry, shape: (usize, usize, usize, usize), blend: &str,
) -> PyResult<Bound<'py, PyByteArray>> {
    let Grid { x, y } = Grid::new(geometry)?;
    let (count, channels, height, width) = shape;
    let full = (width, height) == (x.tile, y.tile);
    if Some(count) != x.count.checked_mul(y.count) || channels == 0 || !(full || (width, height) == (x.core, y.core)) {
        return Err(PyValueError::new_err("prediction shape must match the tile count and full tile or core size"));
    }
    let hann = match blend {
        "hann" => true,
        "feather" => false,
        _ => return Err(PyValueError::new_err("blend must be hann or feather")),
    };
    let required = byte_count(&[count, channels, height, width])?;
    let source =
        if let Ok(bytes) = data.cast::<PyBytes>() { Cow::Borrowed(bytes.as_bytes()) } else { Cow::Owned(data.cast::<PyByteArray>()?.to_vec()) };
    if source.len() != required {
        return Err(PyValueError::new_err("prediction buffer length does not match shape"));
    }
    let len = byte_count(&[channels, x.length, y.length])?;
    let offset_x = if full { x.halo } else { 0 };
    let offset_y = if full { y.halo } else { 0 };
    PyByteArray::new_with(py, len, |output| {
        py.detach(|| -> PyResult<()> {
            let wx = window(&x, hann)?;
            let wy = window(&y, hann)?;
            chunks_mut(output, x.length * 4, |row, output| {
                let channel = row / y.length;
                let py = row % y.length;
                let y_tiles = y.covering(py);
                let byte_offset = |tx, ty, local_x, local_y| {
                    let tile = ty * x.count + tx;
                    (((tile * channels + channel) * height + local_y + offset_y) * width + local_x + offset_x) * 4
                };
                let scalar = |px| {
                    let mut sum = 0.0;
                    let mut total = 0.0;
                    for ty in y_tiles.clone() {
                        let local_y = py - ty * y.step;
                        for tx in x.covering(px) {
                            let local_x = px - tx * x.step;
                            let weight = wy[local_y] * wx[local_x];
                            let index = byte_offset(tx, ty, local_x, local_y);
                            let bytes = source[index..index + 4].try_into().expect("four-byte prediction");
                            sum += f64::from(f32::from_ne_bytes(bytes)) * weight;
                            total += weight;
                        }
                    }
                    ((sum / total) as f32).to_ne_bytes()
                };
                let (blocks, tail) = output.as_chunks_mut::<16>();
                for (block, dst) in blocks.iter_mut().enumerate() {
                    let px = block * 4;
                    let x_tiles = x.covering(px);
                    if x_tiles != x.covering(px + 3) {
                        let values: [[u8; 4]; 4] = std::array::from_fn(|i| scalar(px + i));
                        dst.copy_from_slice(values.as_flattened());
                        continue;
                    }
                    let mut sum = Simd::<f64, 4>::splat(0.0);
                    let mut total = sum;
                    for ty in y_tiles.clone() {
                        let local_y = py - ty * y.step;
                        for tx in x_tiles.clone() {
                            let local_x = px - tx * x.step;
                            let weight = Simd::splat(wy[local_y]) * Simd::from_slice(&wx[local_x..]);
                            let index = byte_offset(tx, ty, local_x, local_y);
                            let values = Simd::<f32, 4>::from_ne_bytes(Simd::from_slice(&source[index..])).cast::<f64>();
                            sum += values * weight;
                            total += weight;
                        }
                    }
                    *dst = (sum / total).cast::<f32>().to_ne_bytes().to_array();
                }
                for (i, dst) in tail.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                    *dst = scalar(blocks.len() * 4 + i);
                }
            });
            Ok(())
        })
    })
}

fn window(axis: &Axis, hann: bool) -> PyResult<Vec<f64>> {
    let n = axis.core;
    let mut weights = blanket_core::buffers::reserved(n.min(axis.length))?;
    for i in 0..n.min(axis.length) {
        let weight = if hann {
            ((i as f64 + 0.5) * std::f64::consts::PI / n as f64).sin().powi(2)
        } else {
            (i.min(n - i - 1) + 1).min(n - axis.step + 1) as f64
        };
        weights.push(weight);
    }
    Ok(weights)
}
