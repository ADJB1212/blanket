use std::sync::Arc;

use pyo3::buffer::PyBuffer;
use pyo3::exceptions::{PyIndexError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::sync::critical_section::with_critical_section;
use pyo3::types::{PyByteArray, PyBytes, PyDict, PyList, PyMemoryView, PySlice, PyTuple};
use rustc_hash::FxHashMap;

use super::pixels::{
    byte_pixel_data, float_value, integer_bytes, integer_value, packed_pixel_data, parse_pixel, pixel_sequence, put_pixels, put_sample_pixel,
    wide_pixel_data,
};
use super::queries::{bounding_box_packed, count_colors, count_colors_map, extrema, float_extrema, integer_extrema, sample_extrema};
use super::validation::expected_len;
use super::{Image, PixelMode};

impl Image {
    fn put_wide_bytes(&mut self, py: Python<'_>, source: &[u8], scale: f64, offset: f64) -> PyResult<()> {
        let mode = self.mode;
        let stride = self.raw_bytes_per_pixel();
        let depth = self.bit_depth;
        let length = source.len();
        if length == self.width as usize * self.height as usize && self.pixels.as_ref().is_none_or(|pixels| Arc::strong_count(pixels) > 1) {
            self.pixels = Some(Arc::new(super::alloc_pixels(length * stride)?));
            self.shared_pixels = None;
        } else {
            self.ensure_owned()?;
        }
        let target = &mut self.write_pixels(py)?[..length * stride];
        let mut write = || {
            let convert = |v: u8| {
                let value = f64::from(v) * scale + offset;
                match mode {
                    PixelMode::F => (value as f32).to_le_bytes(),
                    PixelMode::L => (value.clamp(0.0, f64::from((1_u32 << depth) - 1)) as u32).to_le_bytes(),
                    _ => integer_bytes(mode, value as i64),
                }
            };
            if length < 512 {
                for (dst, &v) in target.chunks_exact_mut(stride).zip(source) {
                    dst.copy_from_slice(&convert(v)[..stride]);
                }
                return;
            }
            let table: [[u8; 4]; 256] = std::array::from_fn(|i| convert(i as u8));
            if stride == 4 {
                for (dst, &v) in target.as_chunks_mut::<4>().0.iter_mut().zip(source) {
                    *dst = table[usize::from(v)];
                }
            } else {
                for (dst, &v) in target.as_chunks_mut::<2>().0.iter_mut().zip(source) {
                    let [a, b, ..] = table[usize::from(v)];
                    *dst = [a, b];
                }
            }
        };
        if length < 512 {
            write();
        } else {
            py.detach(write);
        }
        Ok(())
    }

    pub(super) fn pixel_at(&self, py: Python<'_>, pixels: &[u8], index: usize) -> PyResult<Py<PyAny>> {
        let channels = self.mode.channels();
        let offset = index * channels;
        if self.mode.is_float() && channels > 1 {
            return Ok(PyTuple::new(py, (0..channels).map(|c| float_value(&pixels[(offset + c) * 4..(offset + c + 1) * 4])))?.into_any().unbind());
        }
        if self.mode == PixelMode::F {
            return Ok(float_value(&pixels[offset * 4..offset * 4 + 4]).into_pyobject(py)?.into_any().unbind());
        }
        if self.mode.is_integer() {
            let start = offset * self.mode.sample_bytes();
            return Ok(integer_value(self.mode, &pixels[start..start + self.mode.sample_bytes()]).into_pyobject(py)?.into_any().unbind());
        }
        if self.bit_depth > 8 {
            let sample = |i: usize| u16::from_le_bytes([pixels[2 * i], pixels[2 * i + 1]]);
            return Ok(match self.mode {
                PixelMode::One | PixelMode::L => sample(offset).into_pyobject(py)?.into_any().unbind(),
                PixelMode::La | PixelMode::PremulLa | PixelMode::Pa => (sample(offset), sample(offset + 1)).into_pyobject(py)?.into_any().unbind(),
                PixelMode::Rgb | PixelMode::Hsv | PixelMode::YCbCr | PixelMode::Lab => {
                    (sample(offset), sample(offset + 1), sample(offset + 2)).into_pyobject(py)?.into_any().unbind()
                }
                PixelMode::Rgba | PixelMode::PremulRgba | PixelMode::Rgbx | PixelMode::Cmyk => {
                    (sample(offset), sample(offset + 1), sample(offset + 2), sample(offset + 3)).into_pyobject(py)?.into_any().unbind()
                }
                _ => unreachable!(),
            });
        }
        Ok(match self.mode {
            PixelMode::One | PixelMode::L => pixels[offset].into_pyobject(py)?.into_any().unbind(),
            PixelMode::La | PixelMode::PremulLa | PixelMode::Pa => (pixels[offset], pixels[offset + 1]).into_pyobject(py)?.into_any().unbind(),
            PixelMode::Rgb | PixelMode::Hsv | PixelMode::YCbCr | PixelMode::Lab => {
                (pixels[offset], pixels[offset + 1], pixels[offset + 2]).into_pyobject(py)?.into_any().unbind()
            }
            PixelMode::Rgba | PixelMode::PremulRgba | PixelMode::Rgbx | PixelMode::Cmyk => {
                (pixels[offset], pixels[offset + 1], pixels[offset + 2], pixels[offset + 3]).into_pyobject(py)?.into_any().unbind()
            }
            _ => unreachable!(),
        })
    }

    fn put_byte_data(&mut self, data: &Bound<'_, PyAny>, length: usize, scale: f64, offset: f64) -> PyResult<bool> {
        let py = data.py();
        let bytes = data.cast_exact::<PyBytes>().ok().map(|b| b.as_bytes());
        let buffer = if data.is_exact_instance_of::<PyByteArray>() {
            Some((PyBuffer::<u8>::get(data)?, data.clone()))
        } else if let Ok(view) = data.cast_exact::<PyMemoryView>()
            && view.getattr("format")?.extract::<&str>()? == "B"
            && view.getattr("ndim")?.extract::<usize>()? == 1
        {
            Some((PyBuffer::<u8>::get(data)?, view.getattr("obj")?))
        } else if bytes.is_some() {
            None
        } else {
            return Ok(false);
        };
        let identity = scale == 1.0 && offset == 0.0;
        let replace = length == self.width as usize * self.height as usize && self.pixels.as_ref().is_none_or(|p| Arc::strong_count(p) > 1);
        if replace
            && identity
            && let Some(source) = bytes
        {
            self.pixels = Some(Arc::new(py.detach(|| crate::buffers::copy(source))?));
            self.shared_pixels = None;
            return Ok(true);
        }
        let mut replacement = replace.then(|| super::alloc_pixels(length)).transpose()?;
        let target = if let Some(pixels) = &mut replacement {
            pixels.as_mut_slice()
        } else {
            self.ensure_owned()?;
            &mut self.write_pixels(py)?[..length]
        };
        if let Some((buffer, exporter)) = buffer {
            with_critical_section(&exporter, || buffer.copy_to_slice(py, target))?;
        }
        py.detach(|| {
            if identity {
                if let Some(source) = bytes {
                    target.copy_from_slice(source);
                }
                return;
            }
            let convert = |v: u8| (f64::from(v) * scale + offset).clamp(0.0, 255.0) as u8;
            if length < 256 {
                for (i, dst) in target.iter_mut().enumerate() {
                    *dst = convert(bytes.map_or(*dst, |source| source[i]));
                }
                return;
            }
            let table: [u8; 256] = std::array::from_fn(|v| convert(v as u8));
            if let Some(source) = bytes {
                blanket_kernels::ops::lut::<1>(source, target, &table);
            } else {
                for value in target {
                    *value = table[usize::from(*value)];
                }
            }
        });
        if let Some(replacement) = replacement {
            self.pixels = Some(Arc::new(replacement));
            self.shared_pixels = None;
        }
        Ok(true)
    }
}

#[pymethods]
impl Image {
    pub fn getextrema_float(&self, py: Python<'_>) -> PyResult<Vec<(f32, f32)>> {
        if !matches!(self.mode, PixelMode::RgbF | PixelMode::RgbaF) {
            return Err(PyValueError::new_err("float color image required"));
        }
        let data = self.raw_data()?;
        if data.is_empty() {
            return Ok(Vec::new());
        }
        Ok(py.detach(|| match self.mode {
            PixelMode::RgbF => float_extrema::<3>(data).to_vec(),
            PixelMode::RgbaF => float_extrema::<4>(data).to_vec(),
            _ => unreachable!(),
        }))
    }

    pub fn getextrema_scalar(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        if !self.mode.is_wide_scalar() || self.mode.channels() != 1 {
            return Err(PyValueError::new_err("scalar extrema require a wide scalar mode"));
        }
        let data = self.raw_data()?;
        if data.is_empty() {
            return Ok(None);
        }
        if self.mode == PixelMode::F {
            let [(lo, hi)] = py.detach(|| float_extrema::<1>(data));
            return Ok(Some((lo, hi).into_pyobject(py)?.into_any().unbind()));
        }
        let mode = self.mode;
        let (lo, hi) = py.detach(|| integer_extrema(data, mode));
        Ok(Some((lo, hi).into_pyobject(py)?.into_any().unbind()))
    }

    pub fn getextrema(&self, py: Python<'_>) -> PyResult<Vec<(u16, u16)>> {
        if self.mode.is_integer() {
            return Err(PyValueError::new_err("integer extrema require getdata"));
        }
        let data = self.raw_data()?;
        Ok(py.detach(|| {
            if data.is_empty() {
                return Vec::new();
            }
            if self.bit_depth == 8 {
                // Once every band spans the entire domain, no later pixel
                // can change the answer. Check only once per block.
                return match self.mode {
                    PixelMode::One | PixelMode::L => extrema::<1>(data),
                    PixelMode::La | PixelMode::PremulLa | PixelMode::Pa => extrema::<2>(data),
                    PixelMode::Rgb | PixelMode::Hsv | PixelMode::YCbCr | PixelMode::Lab => extrema::<3>(data),
                    PixelMode::Rgba | PixelMode::PremulRgba | PixelMode::Rgbx | PixelMode::Cmyk => extrema::<4>(data),
                    _ => unreachable!(),
                };
            }
            let maximum = ((1_u32 << self.bit_depth) - 1) as u16;
            match self.mode.channels() {
                1 => sample_extrema::<1>(data, maximum),
                3 => sample_extrema::<3>(data, maximum),
                4 => sample_extrema::<4>(data, maximum),
                _ => unreachable!("validated sample channels"),
            }
        }))
    }

    pub fn getchannel(&self, py: Python<'_>, channel: usize) -> PyResult<Self> {
        if self.mode.is_float() && self.mode.channels() > 1 {
            if channel >= self.mode.channels() {
                return Err(PyValueError::new_err("band index out of range"));
            }
            let data = self.raw_data()?;
            let pixels = py.detach(|| super::pixels::float_channel(data, self.mode.channels(), channel));
            return Self::from_float_bytes(self.width, self.height, pixels);
        }
        if self.mode.is_wide_scalar() {
            return if channel == 0 { self.copy(py) } else { Err(PyValueError::new_err("band index out of range")) };
        }
        let data = self.raw_data()?;
        let channels = self.mode.channels();
        if channel >= channels {
            return Err(PyValueError::new_err("band index out of range"));
        }
        if matches!(self.mode, PixelMode::One | PixelMode::L) {
            let mut band = self.copy(py)?;
            band.mode = PixelMode::L;
            band.palette = None;
            return Ok(band);
        }
        py.detach(|| {
            if self.bit_depth == 8 {
                let pixels = match self.mode {
                    PixelMode::La | PixelMode::PremulLa | PixelMode::Pa => crate::pixels::extract_two_channel(data, channel),
                    PixelMode::Rgb | PixelMode::Hsv | PixelMode::YCbCr | PixelMode::Lab => crate::pixels::extract_channel::<3>(data, channel),
                    PixelMode::Rgba | PixelMode::PremulRgba | PixelMode::Rgbx | PixelMode::Cmyk => crate::pixels::extract_channel::<4>(data, channel),
                    _ => unreachable!(),
                };
                Self::from_pixels(self.width, self.height, PixelMode::L, pixels, None)
            } else {
                let pixels = crate::pixels::extract_sample_channel(data, channels, channel);
                Self::from_sample_bytes(self.width, self.height, PixelMode::L, pixels, self.bit_depth, None)
            }
        })
    }

    pub fn getdata(&self, py: Python<'_>) -> PyResult<Py<PyList>> {
        let data = self.raw_data()?;
        if self.bit_depth == 8 && self.mode.channels() > 1 {
            let result = match self.mode.channels() {
                2 => packed_pixel_data::<2>(py, data, false)?,
                3 => packed_pixel_data::<3>(py, data, false)?,
                4 => packed_pixel_data::<4>(py, data, false)?,
                _ => unreachable!(),
            };
            return Ok(result.cast_into::<PyList>()?.unbind());
        }
        if self.mode == PixelMode::F {
            return Ok(PyList::new(py, data.as_chunks::<4>().0.iter().map(|bytes| float_value(bytes)))?.unbind());
        }
        if self.mode.is_integer() {
            return Ok(PyList::new(py, data.chunks_exact(self.mode.sample_bytes()).map(|bytes| integer_value(self.mode, bytes)))?.unbind());
        }
        if self.bit_depth == 8 {
            if data.len() >= 1024 {
                return Ok(byte_pixel_data(py, data.iter().copied(), false)?.cast_into::<PyList>()?.unbind());
            }
            return Ok(PyList::new(py, data.iter().copied())?.unbind());
        }
        Ok(wide_pixel_data(py, self, false)?.cast_into::<PyList>()?.unbind())
    }

    pub fn get_flattened_data(&self, py: Python<'_>) -> PyResult<Py<PyTuple>> {
        let data = self.raw_data()?;
        if self.bit_depth == 8 && self.mode.channels() > 1 {
            let result = match self.mode.channels() {
                2 => packed_pixel_data::<2>(py, data, true)?,
                3 => packed_pixel_data::<3>(py, data, true)?,
                4 => packed_pixel_data::<4>(py, data, true)?,
                _ => unreachable!(),
            };
            return Ok(result.cast_into::<PyTuple>()?.unbind());
        }
        if self.mode == PixelMode::F {
            return Ok(PyTuple::new(py, data.as_chunks::<4>().0.iter().map(|bytes| float_value(bytes)))?.unbind());
        }
        if self.mode.is_integer() {
            return Ok(PyTuple::new(py, data.chunks_exact(self.mode.sample_bytes()).map(|bytes| integer_value(self.mode, bytes)))?.unbind());
        }
        if self.bit_depth == 8 {
            if data.len() >= 1024 {
                return Ok(byte_pixel_data(py, data.iter().copied(), true)?.cast_into::<PyTuple>()?.unbind());
            }
            return Ok(PyTuple::new(py, data.iter().copied())?.unbind());
        }
        Ok(wide_pixel_data(py, self, true)?.cast_into::<PyTuple>()?.unbind())
    }

    pub fn getbanddata<'py>(&self, py: Python<'py>, channel: usize, tuple: bool) -> PyResult<Bound<'py, PyAny>> {
        let data = self.raw_data()?;
        if channel >= self.mode.channels() {
            return Err(PyValueError::new_err("band index out of range"));
        }
        let stride = self.raw_bytes_per_pixel();
        let sample_bytes = stride / self.mode.channels();
        if sample_bytes == 1 && data.len() >= 1024 * stride {
            return byte_pixel_data(py, data[channel..].iter().step_by(stride).copied(), tuple);
        }
        let items = data.chunks_exact(stride).map(|pixel| {
            let sample = &pixel[channel * sample_bytes..(channel + 1) * sample_bytes];
            if self.mode.is_float() {
                Ok(float_value(sample).into_pyobject(py)?.into_any())
            } else if self.mode.is_integer() {
                Ok(integer_value(self.mode, sample).into_pyobject(py)?.into_any())
            } else if sample_bytes == 2 {
                Ok(u16::from_le_bytes([sample[0], sample[1]]).into_pyobject(py)?.into_any())
            } else {
                Ok(sample[0].into_pyobject(py)?.into_any())
            }
        });
        pixel_sequence(py, items, tuple)
    }

    pub fn getcolors(&self, py: Python<'_>, maxcolors: usize) -> PyResult<Option<Py<PyList>>> {
        let data = self.raw_data()?;
        if data.is_empty() {
            return Ok(Some(PyList::empty(py).unbind()));
        }
        if maxcolors == 0 {
            return Ok(None);
        }
        let stride = self.raw_bytes_per_pixel();
        if stride == 1 {
            let Some(counts) = py.detach(|| super::queries::byte_counts(data, maxcolors)) else { return Ok(None) };
            return Ok(Some(PyList::new(py, counts.into_iter().enumerate().filter(|&(_, n)| n != 0).map(|(v, n)| (n, v)))?.unbind()));
        }
        if data.len() >= 4096 && py.detach(|| data[stride..] == data[..data.len() - stride]) {
            let pixel = self.pixel_at(py, data, 0)?;
            return Ok(Some(PyList::new(py, [(data.len() / stride, pixel)])?.unbind()));
        }
        if maxcolors <= 256 && stride <= 8 {
            // A bounded open-addressed table avoids hashing a byte slice and
            // allocating a map entry for each distinct small pixel value.
            let counts = py.detach(|| match stride {
                2 => count_colors::<2>(data, maxcolors),
                3 => count_colors::<3>(data, maxcolors),
                4 => count_colors::<4>(data, maxcolors),
                6 => count_colors::<6>(data, maxcolors),
                8 => count_colors::<8>(data, maxcolors),
                _ => return None,
            });
            let Some(counts) = counts else { return Ok(None) };
            let entries: Vec<_> = counts.into_iter().filter(|entry| entry.1 != 0).map(|(_, count, i)| (count, i)).collect();
            return Ok(Some(self.color_count_list(py, data, entries)?.unbind()));
        }
        let counts = py.detach(|| match stride {
            2 => count_colors_map::<2>(data, maxcolors),
            3 => count_colors_map::<3>(data, maxcolors),
            4 => count_colors_map::<4>(data, maxcolors),
            6 => count_colors_map::<6>(data, maxcolors),
            8 => count_colors_map::<8>(data, maxcolors),
            _ => {
                let mut counts = FxHashMap::<&[u8], (usize, usize)>::default();
                for (i, pixel) in data.chunks_exact(stride).enumerate() {
                    let entry = counts.entry(pixel).or_insert((0, i));
                    entry.0 += 1;
                    if counts.len() > maxcolors {
                        return None;
                    }
                }
                Some(counts.into_values().collect())
            }
        });
        let Some(counts) = counts else { return Ok(None) };
        Ok(Some(self.color_count_list(py, data, counts)?.unbind()))
    }

    pub fn putpixel(&mut self, xy: (i64, i64), value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.raw_data()?;
        let x = if xy.0 < 0 { xy.0 + i64::from(self.width) } else { xy.0 };
        let y = if xy.1 < 0 { xy.1 + i64::from(self.height) } else { xy.1 };
        if x < 0 || y < 0 || x >= i64::from(self.width) || y >= i64::from(self.height) {
            return Err(PyIndexError::new_err("image index out of range"));
        }
        self.ensure_owned()?;
        if self.mode.is_float() && self.mode.channels() > 1 {
            let mut components = [0.0_f32; 4];
            let values = &mut components[..self.mode.channels()];
            if let Ok(tuple) = value.cast_exact::<PyTuple>()
                && tuple.len() == values.len()
            {
                for (dst, src) in values.iter_mut().zip(tuple.iter_borrowed()) {
                    *dst = src.extract()?;
                }
            } else {
                let samples: Vec<f32> = value.extract()?;
                if samples.len() != values.len() {
                    return Err(PyValueError::new_err("wrong number of color components"));
                }
                values.copy_from_slice(&samples);
            }
            let start = (y as usize * self.width as usize + x as usize) * self.raw_bytes_per_pixel();
            let pixels = self.write_pixels(value.py())?;
            for (sample, value) in pixels[start..start + values.len() * 4].as_chunks_mut::<4>().0.iter_mut().zip(values) {
                *sample = value.to_le_bytes();
            }
            return Ok(());
        }
        if self.mode == PixelMode::F {
            let start = (y as usize * self.width as usize + x as usize) * 4;
            let sample = value.extract::<f64>()? as f32;
            self.write_pixels(value.py())?[start..start + 4].copy_from_slice(&sample.to_le_bytes());
            return Ok(());
        }
        if self.mode.is_integer() {
            let bytes = integer_bytes(self.mode, value.extract::<i64>()?);
            let stride = self.mode.sample_bytes();
            let offset = (y as usize * self.width as usize + x as usize) * stride;
            self.write_pixels(value.py())?[offset..offset + stride].copy_from_slice(&bytes[..stride]);
            return Ok(());
        }
        if crate::samples::supported(self) {
            let channels = self.mode.channels();
            let maximum = crate::samples::maximum(self);
            let start = (y as usize * self.width as usize + x as usize) * channels * 2;
            return put_sample_pixel(&mut self.write_pixels(value.py())?[start..start + channels * 2], value, channels, maximum, 1.0, 0.0);
        }
        self.pixel_data()?;
        let channels = self.mode.channels();
        let pixel = if self.mode == PixelMode::One { [value.extract::<i64>()?.clamp(0, 255) as u8, 0, 0, 0] } else { parse_pixel(value, channels)? };
        let offset = (y as usize * self.width as usize + x as usize) * channels;
        self.write_pixels(value.py())?[offset..offset + channels].copy_from_slice(&pixel[..channels]);
        Ok(())
    }

    pub fn putdata(&mut self, data: &Bound<'_, PyAny>, scale: f64, offset: f64) -> PyResult<()> {
        self.raw_data()?;
        let length = data.len()?;
        if length > self.width as usize * self.height as usize {
            return Err(PyTypeError::new_err("too many data entries"));
        }
        if length == 0 && !self.mode.is_float() && !self.mode.is_integer() {
            return Ok(());
        }
        if self.bit_depth == 8 && self.mode.channels() == 1 && self.put_byte_data(data, length, scale, offset)? {
            return Ok(());
        }
        if (self.mode.is_integer() || self.mode == PixelMode::F || self.mode == PixelMode::L && self.bit_depth > 8)
            && let Ok(bytes) = data.cast_exact::<PyBytes>()
        {
            return self.put_wide_bytes(data.py(), bytes.as_bytes(), scale, offset);
        }
        self.ensure_owned()?;
        if crate::samples::supported(self) && !self.mode.is_integer() {
            let channels = self.mode.channels();
            let maximum = crate::samples::maximum(self);
            let pixels = self.write_pixels(data.py())?;
            let rows = pixels.chunks_exact_mut(channels * 2).take(length);
            if let Ok(tuple) = data.cast_exact::<PyTuple>() {
                for (dst, item) in rows.zip(tuple.iter_borrowed()) {
                    put_sample_pixel(dst, &item, channels, maximum, scale, offset)?;
                }
            } else {
                for (i, dst) in rows.enumerate() {
                    put_sample_pixel(dst, &data.get_item(i)?, channels, maximum, scale, offset)?;
                }
            }
            return Ok(());
        }
        if self.mode.is_float() && self.mode.channels() > 1 {
            let channels = self.mode.channels();
            let stride = channels * 4;
            let identity = scale == 1.0 && offset == 0.0;
            let pixels = self.write_pixels(data.py())?;
            for (i, item) in data.try_iter()?.enumerate() {
                if i >= length {
                    return Err(PyTypeError::new_err("too many data entries"));
                }
                let item = item?;
                let mut values = [0.0; 4];
                let values = &mut values[..channels];
                if let Ok(tuple) = item.cast_exact::<PyTuple>()
                    && tuple.len() == channels
                {
                    for (c, value) in values.iter_mut().enumerate() {
                        *value = tuple.get_borrowed_item(c)?.extract::<f64>()?;
                    }
                } else if let Ok(list) = item.cast_exact::<PyList>()
                    && list.len() == channels
                {
                    for (c, value) in values.iter_mut().enumerate() {
                        *value = list.get_item(c)?.extract::<f64>()?;
                    }
                } else {
                    let samples: Vec<f64> = item.extract()?;
                    if samples.len() != channels {
                        return Err(PyValueError::new_err("wrong number of color components"));
                    }
                    values.copy_from_slice(&samples);
                }
                for (&value, dst) in values.iter().zip(pixels[i * stride..(i + 1) * stride].as_chunks_mut::<4>().0) {
                    let value = if identity { value } else { value * scale + offset };
                    *dst = (value as f32).to_le_bytes();
                }
            }
            return Ok(());
        }
        if self.mode == PixelMode::F {
            let pixels = self.write_pixels(data.py())?;
            for (i, item) in data.try_iter()?.enumerate() {
                if i >= length {
                    return Err(PyTypeError::new_err("too many data entries"));
                }
                let value = (item?.extract::<f64>()? * scale + offset) as f32;
                pixels[i * 4..i * 4 + 4].copy_from_slice(&value.to_le_bytes());
            }
            return Ok(());
        }
        if self.mode.is_integer() {
            let mode = self.mode;
            let stride = mode.sample_bytes();
            let pixels = self.write_pixels(data.py())?;
            for (i, item) in data.try_iter()?.enumerate() {
                if i >= length {
                    return Err(PyTypeError::new_err("too many data entries"));
                }
                let value = (item?.extract::<f64>()? * scale + offset) as i64;
                let bytes = integer_bytes(mode, value);
                pixels[i * stride..(i + 1) * stride].copy_from_slice(&bytes[..stride]);
            }
            return Ok(());
        }
        self.pixel_data()?;
        let mode = self.mode;
        let pixels = self.write_pixels(data.py())?;
        match mode {
            PixelMode::One | PixelMode::L => put_pixels::<1>(pixels, data, length, scale, offset),
            PixelMode::La | PixelMode::PremulLa | PixelMode::Pa => put_pixels::<2>(pixels, data, length, scale, offset),
            PixelMode::Rgb | PixelMode::Hsv | PixelMode::YCbCr | PixelMode::Lab => put_pixels::<3>(pixels, data, length, scale, offset),
            PixelMode::Rgba | PixelMode::PremulRgba | PixelMode::Rgbx | PixelMode::Cmyk => put_pixels::<4>(pixels, data, length, scale, offset),
            _ => unreachable!(),
        }
    }

    pub fn point_float(&self, function: &Bound<'_, PyAny>) -> PyResult<Self> {
        if self.mode != PixelMode::F {
            return Err(PyValueError::new_err("point operation requires F mode"));
        }
        let source = self.raw_data()?;
        let mut pixels = crate::buffers::reserved(source.len())?;
        for bytes in source.as_chunks::<4>().0 {
            let value = function.call1((float_value(bytes),))?.extract::<f64>()? as f32;
            pixels.extend_from_slice(&value.to_le_bytes());
        }
        Self::from_float_bytes(self.width, self.height, pixels)
    }

    pub fn getbbox(&self, py: Python<'_>, alpha_only: bool) -> PyResult<Option<(u32, u32, u32, u32)>> {
        let pixels = self.raw_data()?;
        let channels = self.mode.channels();
        let sample_bytes = if self.mode.is_wide_scalar() {
            self.mode.sample_bytes()
        } else if self.bit_depth == 8 {
            1
        } else {
            2
        };
        Ok(py.detach(|| {
            if self.width == 0 || self.height == 0 {
                return None;
            }
            let stride = channels * sample_bytes;
            let alpha = alpha_only
                && matches!(
                    self.mode,
                    PixelMode::Rgba | PixelMode::PremulRgba | PixelMode::RgbaF | PixelMode::La | PixelMode::PremulLa | PixelMode::Pa
                );
            let width = self.width as usize;
            // Float color compares numerically, so both signs of zero are empty.
            // Scalar F retains its existing bitwise check.
            let float_mask = [255, 255, 255, 127];
            let bounds = match (stride, alpha) {
                (1, _) => bounding_box_packed(pixels, width, [255]),
                (2, true) => bounding_box_packed(pixels, width, [0, 255]),
                (2, false) => bounding_box_packed(pixels, width, [255; 2]),
                (3, _) => bounding_box_packed(pixels, width, [255; 3]),
                (4, true) => bounding_box_packed(pixels, width, [0, 0, 0, 255]),
                (4, false) => bounding_box_packed(pixels, width, [255; 4]),
                (6, _) => bounding_box_packed(pixels, width, [255; 6]),
                (8, true) => bounding_box_packed(pixels, width, [0, 0, 0, 0, 0, 0, 255, 255]),
                (8, false) => bounding_box_packed(pixels, width, [255; 8]),
                (12, _) => bounding_box_packed::<12>(pixels, width, std::array::from_fn(|i| float_mask[i % 4])),
                (16, true) => bounding_box_packed(pixels, width, [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 255, 127]),
                (16, false) => bounding_box_packed::<16>(pixels, width, std::array::from_fn(|i| float_mask[i % 4])),
                _ => unreachable!("validated pixel stride"),
            };
            bounds.map(|(left, top, right, bottom)| (left as u32, top as u32, right as u32, bottom as u32))
        }))
    }

    #[getter]
    pub fn bit_depth(&self) -> u8 {
        self.bit_depth
    }

    #[getter]
    pub fn mode(&self) -> &'static str {
        if self.mode == PixelMode::Pa {
            "PA"
        } else if self.palette.is_some() {
            "P"
        } else {
            self.mode.as_str()
        }
    }

    #[getter]
    pub fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    #[getter]
    pub fn width(&self) -> u32 {
        self.width
    }

    #[getter]
    pub fn height(&self) -> u32 {
        self.height
    }

    #[getter]
    pub fn format(&self) -> Option<&str> {
        self.format.as_deref()
    }

    #[getter]
    pub fn info(&self, py: Python<'_>) -> Py<PyDict> {
        PyDict::new(py).unbind()
    }

    pub fn load(&self) -> PyResult<()> {
        self.raw_data().map(|_| ())
    }

    #[staticmethod]
    #[pyo3(signature = (mode, size, bit_depth=None))]
    fn _mapped_layout(mode: &str, size: (u32, u32), bit_depth: Option<u8>) -> PyResult<Self> {
        // The Python mapping supplies pixels separately.
        let palette = (mode == "P").then(|| (PixelMode::Rgb, Vec::new()));
        let mode = if mode == "P" { PixelMode::L } else { PixelMode::parse(mode)? };
        let bit_depth = bit_depth.unwrap_or_else(|| (mode.sample_bytes() * 8) as u8);
        let sample_bytes = if mode.is_wide_scalar() && bit_depth as usize == mode.sample_bytes() * 8 {
            mode.sample_bytes()
        } else if !mode.is_wide_scalar() && bit_depth == 8 {
            1
        } else if matches!(mode, PixelMode::L | PixelMode::Rgb | PixelMode::Rgba) && matches!(bit_depth, 10 | 12 | 16) {
            2
        } else {
            return Err(PyValueError::new_err("invalid mapped sample bit depth"));
        };
        expected_len(size.0, size.1, mode)?.checked_mul(sample_bytes).ok_or_else(|| PyValueError::new_err("image dimensions are too large"))?;
        Ok(Self { width: size.0, height: size.1, mode, pixels: None, bit_depth, palette, .. })
    }

    fn _write_mapped_rows(&self, data: &Bound<'_, PyMemoryView>, mode: &str, stride: usize, orientation: i8) -> PyResult<()> {
        let source = self.raw_data()?;
        if self.mode.as_str() != mode && !(self.mode == PixelMode::L && mode == "P") {
            return Err(PyValueError::new_err("mapped buffer mode does not match"));
        }
        let row_bytes = self.width as usize * self.raw_bytes_per_pixel();
        let height = self.height as usize;
        let required = stride.checked_mul(height).ok_or_else(|| PyValueError::new_err("image dimensions are too large"))?;
        let buffer = PyBuffer::<u8>::get(data.as_any())?;
        if stride < row_bytes
            || !matches!(orientation, -1 | 1)
            || !buffer.is_c_contiguous()
            || buffer.dimensions() != 1
            || buffer.len_bytes() != required
        {
            return Err(PyValueError::new_err("invalid mapped buffer layout"));
        }
        if source.is_empty() {
            return Ok(());
        }
        let py = data.py();
        if stride == row_bytes && orientation == 1 {
            return buffer.copy_from_slice(py, source);
        }
        for (row, source) in source.chunks_exact(row_bytes).enumerate() {
            let row = if orientation == 1 { row } else { height - 1 - row };
            let offset = row * stride;
            let view = data.get_item(PySlice::new(py, offset as isize, (offset + row_bytes) as isize, 1))?;
            PyBuffer::<u8>::get(&view)?.copy_from_slice(py, source)?;
        }
        Ok(())
    }

    fn _replace_pixels(&mut self, mut replacement: PyRefMut<'_, Self>) -> PyResult<()> {
        if self.size() != replacement.size() || self.mode != replacement.mode || self.bit_depth != replacement.bit_depth {
            return Err(PyValueError::new_err("replacement image layout does not match"));
        }
        self.raw_data()?;
        replacement.raw_data()?;
        std::mem::swap(&mut self.pixels, &mut replacement.pixels);
        std::mem::swap(&mut self.shared_pixels, &mut replacement.shared_pixels);
        std::mem::swap(&mut self.sample_validation, &mut replacement.sample_validation);
        Ok(())
    }

    fn _copy_palette(&mut self, source: &Self) {
        self.copy_palette_from(source);
    }

    fn _bilevel_array_bytes(&self, py: Python<'_>) -> PyResult<Py<PyBytes>> {
        let source = self.raw_data()?;
        PyBytes::new_with(py, source.len(), |output| {
            py.detach(|| crate::pixels::bilevel_to_l_into(source, output));
            Ok(())
        })
        .map(Bound::unbind)
    }

    fn _writable_samples<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyByteArray>> {
        Ok(PyByteArray::new(py, self.raw_data()?))
    }

    pub fn pixels_equal(&self, py: Python<'_>, other: &Self) -> PyResult<bool> {
        let first = self.raw_data()?;
        let second = other.raw_data()?;
        if self.mode != other.mode || self.size() != other.size() || self.bit_depth != other.bit_depth {
            return Ok(false);
        }
        if std::ptr::eq(first, second) {
            return Ok(true);
        }
        Ok(py.detach(|| if self.mode == PixelMode::One { super::queries::bilevel_equal(first, second) } else { first == second }))
    }

    pub fn copy(&self, py: Python<'_>) -> PyResult<Self> {
        let source = self.raw_data()?;
        let pixels = if let Some(pixels) = &self.pixels {
            Arc::clone(pixels)
        } else {
            let mut pixels = crate::buffers::reserved::<u8>(source.len())?;
            let chunk = 256 * 1024;
            py.detach(|| {
                if source.len() < 4 << 20 {
                    pixels.extend_from_slice(source);
                    return;
                }
                crate::parallel::chunks_mut_above(&mut pixels.spare_capacity_mut()[..source.len()], chunk, 4 << 20, |i, dst| {
                    dst.write_copy_of_slice(&source[i * chunk..i * chunk + dst.len()]);
                });
            });
            // SAFETY: Every byte is initialized above, including any partial final partition.
            unsafe { pixels.set_len(source.len()) };
            Arc::new(pixels)
        };
        Ok(Self {
            width: self.width,
            height: self.height,
            mode: self.mode,
            pixels: Some(pixels),
            bit_depth: self.bit_depth,
            palette: self.palette.as_ref().map(|(mode, data)| crate::buffers::copy(data).map(|data| (*mode, data))).transpose()?,
            ..
        })
    }

    pub fn getpixel(&self, py: Python<'_>, xy: (i64, i64)) -> PyResult<Py<PyAny>> {
        let pixels = self.raw_data()?;
        let x = if xy.0 < 0 { xy.0 + i64::from(self.width) } else { xy.0 };
        let y = if xy.1 < 0 { xy.1 + i64::from(self.height) } else { xy.1 };
        if x < 0 || y < 0 || x >= i64::from(self.width) || y >= i64::from(self.height) {
            return Err(PyIndexError::new_err("image index out of range"));
        }
        self.pixel_at(py, pixels, y as usize * self.width as usize + x as usize)
    }

    pub fn palette_data<'py>(&self, py: Python<'py>) -> Option<(&'static str, Bound<'py, PyBytes>)> {
        self.palette.as_ref().map(|(mode, data)| (mode.as_str(), PyBytes::new(py, data)))
    }

    pub fn set_palette(&mut self, mode: &str, data: std::borrow::Cow<'_, [u8]>) -> PyResult<()> {
        self.pixel_data()?;
        let mode = PixelMode::parse(mode)?;
        if !matches!(self.mode, PixelMode::L | PixelMode::Pa)
            || !matches!(mode, PixelMode::Rgb | PixelMode::Rgba)
            || data.len() > 256 * mode.channels()
            || !data.len().is_multiple_of(mode.channels())
        {
            return Err(PyValueError::new_err("invalid palette"));
        }
        if let Some((old_mode, old_data)) = &mut self.palette {
            *old_mode = mode;
            if old_data.as_slice() != data.as_ref() {
                old_data.clear();
                old_data.extend_from_slice(&data);
            }
        } else {
            self.palette = Some((mode, data.into_owned()));
        }
        Ok(())
    }

    #[pyo3(signature = (alpha=None, index=None))]
    pub fn set_palette_alpha(&mut self, alpha: Option<std::borrow::Cow<'_, [u8]>>, index: Option<u8>) -> PyResult<()> {
        self.pixel_data()?;
        let output = self.alpha_palette(alpha.as_deref(), index)?;
        self.palette = Some((PixelMode::Rgba, output));
        Ok(())
    }

    pub fn close(&mut self) {
        self.pixels = None;
        self.shared_pixels = None;
    }

    pub fn __enter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    pub fn __exit__(&mut self, _exc_type: &Bound<'_, PyAny>, _exc_value: &Bound<'_, PyAny>, _traceback: &Bound<'_, PyAny>) {
        self.close();
    }

    pub fn __repr__(&self) -> String {
        format!("<blanket.Image.Image image mode={} size={}x{}>", self.mode.as_str(), self.width, self.height)
    }
}
