//! Aspect-preserving resampling directly into a planar model tensor.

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
                let standardize = |value: f32| ((value - mean[channel]) / std[channel]).to_ne_bytes();
                let destination = Plane { width, content: (left, top, right, bottom), x_axis: &x_axis, y_axis: &y_axis };
                let store = |value| standardize(value / divisor);
                let pad = standardize(fill[channel]);
                if let Some((mode, entries)) = palette {
                    let stride = mode.channels();
                    let table: [f32; 256] = std::array::from_fn(|i| {
                        let base = i * stride;
                        let entry = |c| entries.get(base + c).copied().map_or(0.0, f32::from);
                        if count == 1 { luma(entry(0), entry(1), entry(2)) } else { entry(channel) }
                    });
                    destination.write(plane, source_size.0 as usize, pad, |i| table[source.bytes()[i * source_channels] as usize], store);
                } else if image.raw_bytes_per_pixel() == source_channels && source_mode != PixelMode::One && (gray || count == 3) {
                    let band = if gray { 0 } else { channel };
                    destination.write(plane, source_size.0 as usize, pad, |i| f32::from(source.bytes()[i * source_channels + band]), store);
                } else {
                    let read = |i| {
                        let index = i * source_channels;
                        if gray {
                            source.get(index)
                        } else if count == 1 {
                            luma(source.get(index), source.get(index + 1), source.get(index + 2))
                        } else {
                            source.get(index + channel)
                        }
                    };
                    destination.write(plane, source_size.0 as usize, pad, read, store);
                }
            }
        });
        Ok(())
    })?;
    Ok((data, (left, top, right, bottom)))
}

fn luma(r: f32, g: f32, b: f32) -> f32 {
    0.299 * r + 0.587 * g + 0.114 * b
}

struct Plane<'a> {
    width: usize,
    content: Box,
    x_axis: &'a Axis,
    y_axis: &'a Axis,
}

impl Plane<'_> {
    fn write(&self, plane: &mut [u8], input_width: usize, pad: [u8; 4], read: impl Fn(usize) -> f32 + Sync, store: impl Fn(f32) -> [u8; 4] + Sync) {
        let [left, top, right, bottom] = <[u32; 4]>::from(self.content).map(|n| n as usize);
        let stride = self.width * 4;
        plane[..top * stride].as_chunks_mut::<4>().0.fill(pad);
        plane[bottom * stride..].as_chunks_mut::<4>().0.fill(pad);
        let content = &mut plane[top * stride..bottom * stride];
        if matches!((self.x_axis, self.y_axis), (Axis::Nearest { .. }, Axis::Nearest { .. })) {
            chunks_mut_above(content, stride, 64 * 1024, |row, output| {
                let output = output.as_chunks_mut::<4>().0;
                output[..left].fill(pad);
                output[right..].fill(pad);
                let base = self.y_axis.at(row as u32).0 * input_width;
                for (column, dst) in output[left..right].iter_mut().enumerate() {
                    *dst = store(read(base + self.x_axis.at(column as u32).0));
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
                let mut accumulated = [[0.0; COLS]; ROWS];
                for sy in vertical[0].0..last + tail.len() {
                    let mut intermediate = [0.0; COLS];
                    let base = sy * input_width;
                    for (value, &(start, weights)) in intermediate[..cols].iter_mut().zip(&horizontal) {
                        for (offset, &weight) in weights.iter().enumerate() {
                            if weight != 0.0 {
                                *value += read(base + start + offset) * weight;
                            }
                        }
                    }
                    for (values, &(start, weights)) in accumulated.iter_mut().zip(&vertical[..rows]) {
                        if let Some(&weight) = sy.checked_sub(start).and_then(|i| weights.get(i)).filter(|&&w| w != 0.0) {
                            for (value, intermediate) in values[..cols].iter_mut().zip(&intermediate) {
                                *value += intermediate * weight;
                            }
                        }
                    }
                }
                for (destination, values) in output.chunks_exact_mut(stride).zip(&accumulated) {
                    let start = (left + x) * 4;
                    for (dst, &value) in destination[start..start + cols * 4].as_chunks_mut::<4>().0.iter_mut().zip(values) {
                        *dst = store(value);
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
