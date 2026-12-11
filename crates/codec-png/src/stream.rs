use std::io::{self, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use blanket_codec_common::{codec_error, validate_dimensions, with_stream_bytes};
use pyo3::exceptions::{PyBlockingIOError, PyOSError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyInt};

struct Sink {
    object: Py<PyAny>,
    error: Arc<Mutex<Option<PyErr>>>,
    active: Arc<AtomicBool>,
}

// SAFETY: Python objects are accessed only inside Python::attach in Write::write.
unsafe impl pyo3::marker::Ungil for Sink {}

impl Write for Sink {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        if !self.active.load(Ordering::Relaxed) {
            return Err(io::Error::other("closed PNG output"));
        }
        if data.is_empty() {
            return Ok(0);
        }
        Python::attach(|py| {
            let result = self.object.call_method1(py, "write", (PyBytes::new(py, data),)).and_then(|count| {
                let count = count.bind(py);
                let written = if count.is_none() {
                    Some(0)
                } else if count.is_instance_of::<PyInt>() && !count.is_instance_of::<PyBool>() {
                    count.extract::<usize>().ok()
                } else {
                    None
                };
                match written {
                    Some(0) => Err(PyBlockingIOError::new_err("image output write made no progress")),
                    Some(written) if written <= data.len() => Ok(written),
                    _ => Err(PyOSError::new_err("write() returned an invalid byte count")),
                }
            });
            match result {
                Ok(count) => Ok(count),
                Err(error) => {
                    self.active.store(false, Ordering::Relaxed);
                    *self.error.lock().expect("sink error lock") = Some(error);
                    Err(io::Error::other("PNG output write failed"))
                }
            }
        })
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[pyclass]
pub struct PngStreamWriter {
    writer: Option<png::StreamWriter<'static, Sink>>,
    error: Arc<Mutex<Option<PyErr>>>,
    active: Arc<AtomicBool>,
    stride: usize,
    remaining: usize,
    depth: u8,
    converted: Vec<u8>,
}

impl std::fmt::Debug for PngStreamWriter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PngStreamWriter")
            .field("open", &self.writer.is_some())
            .field("stride", &self.stride)
            .field("remaining", &self.remaining)
            .field("depth", &self.depth)
            .finish_non_exhaustive()
    }
}

impl Drop for PngStreamWriter {
    fn drop(&mut self) {
        self.active.store(false, Ordering::Relaxed);
    }
}

fn layout(mode: &str, size: (u32, u32), bit_depth: u8, compress_level: u8) -> PyResult<(png::ColorType, usize, u8)> {
    let (width, height) = size;
    if width == 0 || height == 0 {
        return Err(PyValueError::new_err("PNG dimensions must be positive"));
    }
    validate_dimensions(width, height).map_err(PyValueError::new_err)?;
    if !matches!(bit_depth, 8 | 10 | 12 | 16) || compress_level > 9 {
        return Err(PyValueError::new_err("invalid bit depth or compression level"));
    }
    let (color, channels) = match mode {
        "1" if bit_depth == 8 => (png::ColorType::Grayscale, 1),
        "L" => (png::ColorType::Grayscale, 1),
        "LA" if bit_depth == 8 => (png::ColorType::GrayscaleAlpha, 2),
        "RGB" => (png::ColorType::Rgb, 3),
        "RGBA" => (png::ColorType::Rgba, 4),
        _ => return Err(PyValueError::new_err("unsupported mode for streaming PNG")),
    };
    Ok((color, channels, if mode == "1" { 1 } else { bit_depth }))
}

#[pymethods]
impl PngStreamWriter {
    #[staticmethod]
    fn validate(mode: &str, size: (u32, u32), bit_depth: u8, compress_level: u8) -> PyResult<()> {
        layout(mode, size, bit_depth, compress_level).map(|_| ())
    }

    #[new]
    fn new(py: Python<'_>, sink: Py<PyAny>, mode: &str, size: (u32, u32), bit_depth: u8, compress_level: u8) -> PyResult<Self> {
        let (width, height) = size;
        let (color, channels, depth) = layout(mode, size, bit_depth, compress_level)?;
        let stride = if depth == 1 { (width as usize).div_ceil(8) } else { width as usize * channels * if depth > 8 { 2 } else { 1 } };
        let error = Arc::new(Mutex::new(None));
        let active = Arc::new(AtomicBool::new(true));
        let mut encoder = png::Encoder::new(Sink { object: sink, error: Arc::clone(&error), active: Arc::clone(&active) }, width, height);
        encoder.set_color(color);
        encoder.set_depth(if depth == 1 {
            png::BitDepth::One
        } else if depth > 8 {
            png::BitDepth::Sixteen
        } else {
            png::BitDepth::Eight
        });
        encoder.set_deflate_compression(if compress_level == 0 {
            png::DeflateCompression::NoCompression
        } else {
            png::DeflateCompression::Level(compress_level)
        });
        let result = py.detach(move || {
            (|| {
                let mut writer = encoder.write_header()?;
                if matches!(depth, 10 | 12) {
                    writer.write_chunk(png::chunk::sBIT, &[depth; 4][..channels])?;
                }
                writer.into_stream_writer()
            })()
            .map_err(|error| error.to_string())
        });
        let writer = result.map_err(|err| error.lock().expect("sink error lock").take().unwrap_or_else(|| codec_error(err)))?;
        Ok(Self { writer: Some(writer), error, active, stride, remaining: stride * height as usize, depth, converted: Vec::new() })
    }

    fn write(&mut self, py: Python<'_>, data: &Bound<'_, PyAny>) -> PyResult<()> {
        if self.writer.is_none() {
            return Err(PyValueError::new_err("closed PNG writer"));
        }
        with_stream_bytes(data, |data| self.write_rows(py, data))
    }

    fn close(&mut self, py: Python<'_>) -> PyResult<()> {
        let Some(writer) = self.writer.take() else { return Ok(()) };
        if self.remaining > 0 {
            self.active.store(false, Ordering::Relaxed);
            return Err(PyOSError::new_err("incomplete PNG rows"));
        }
        py.detach(move || writer.finish().map_err(|error| error.to_string()))
            .map_err(|error| self.error.lock().expect("sink error lock").take().unwrap_or_else(|| codec_error(error)))?;
        let error = self.error.lock().expect("sink error lock").take();
        if let Some(error) = error {
            return Err(error);
        }
        Ok(())
    }

    fn abort(&mut self) {
        self.active.store(false, Ordering::Relaxed);
        self.writer = None;
    }
}

impl PngStreamWriter {
    fn write_rows(&mut self, py: Python<'_>, data: &[u8]) -> PyResult<()> {
        if !data.len().is_multiple_of(self.stride) || data.len() > self.remaining {
            return Err(PyValueError::new_err("write requires complete rows within the declared image size"));
        }
        let depth = self.depth;
        let stride = self.stride;
        if matches!(depth, 10 | 12) && !py.detach(|| blanket_convert_kernels::simd::samples_in_range(data, depth)) {
            return Err(PyValueError::new_err("sample exceeds bit depth"));
        }
        let writer = self.writer.as_mut().expect("writer checked above");
        let converted = &mut self.converted;
        let result = py.detach(|| {
            let result = if depth > 8 {
                let mut result = Ok(());
                converted.resize(stride, 0);
                for row in data.chunks_exact(stride) {
                    blanket_convert_kernels::simd::samples_to_be16(row, converted, depth);
                    if let Err(error) = writer.write_all(converted) {
                        result = Err(error);
                        break;
                    }
                }
                result
            } else {
                writer.write_all(data)
            };
            result.map_err(|error| error.to_string())
        });
        if let Err(error) = result {
            let error = self.error.lock().expect("sink error lock").take().unwrap_or_else(|| codec_error(error));
            self.active.store(false, Ordering::Relaxed);
            self.writer = None;
            return Err(error);
        }
        self.remaining -= data.len();
        Ok(())
    }
}
