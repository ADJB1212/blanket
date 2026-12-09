//! Bit-plane visualization and explicit payload access in unsigned rasters.

use blanket_core::buffers::{copy, output};
use blanket_core::raster::alloc_pixels;
use blanket_core::{Image, PixelMode};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(ops_bit_plane, module)?)?;
    module.add_function(wrap_pyfunction!(ops_extract_lsb, module)?)?;
    module.add_function(wrap_pyfunction!(ops_embed_lsb, module)?)?;
    Ok(())
}

struct SampleBit {
    stride: usize,
    offset: usize,
    mask: u8,
}

impl SampleBit {
    fn new(image: &Image, channel: usize, bit: u8) -> PyResult<Self> {
        let mode = image.pixel_mode();
        if image.palette().is_some()
            || !matches!(
                mode,
                PixelMode::L
                    | PixelMode::La
                    | PixelMode::Rgb
                    | PixelMode::Rgba
                    | PixelMode::I16
                    | PixelMode::I16L
                    | PixelMode::I16B
                    | PixelMode::I16N
            )
        {
            return Err(PyValueError::new_err("bit planes require L, LA, RGB, RGBA, or an I;16 mode"));
        }
        let channels = mode.channels();
        if channel >= channels {
            return Err(PyValueError::new_err("band index out of range"));
        }
        if bit >= image.bit_depth() {
            return Err(PyValueError::new_err("bit index out of range for image depth"));
        }
        let stride = image.raw_bytes_per_pixel();
        let sample_bytes = stride / channels;
        let byte = usize::from(bit / 8);
        let byte = if mode.is_big_endian() { sample_bytes - 1 - byte } else { byte };
        Ok(Self { stride, offset: channel * sample_bytes + byte, mask: 1 << (bit % 8) })
    }

    fn payload_stride(&self) -> usize {
        self.stride * 8
    }

    fn check_capacity(&self, source: &[u8], length: usize) -> PyResult<()> {
        if length > source.len() / self.payload_stride() {
            return Err(PyValueError::new_err("payload exceeds the selected band's capacity"));
        }
        Ok(())
    }
}

#[pyfunction]
fn ops_bit_plane(py: Python<'_>, image: &Image, channel: usize, bit: u8) -> PyResult<Image> {
    let sample = SampleBit::new(image, channel, bit)?;
    let source = image.raw_data()?;
    py.detach(|| {
        let mut pixels = alloc_pixels(source.len() / sample.stride)?;
        for (target, pixel) in pixels.iter_mut().zip(source.chunks_exact(sample.stride)) {
            *target = if pixel[sample.offset] & sample.mask == 0 { 0 } else { 255 };
        }
        Image::from_pixels(image.width(), image.height(), PixelMode::L, pixels, None)
    })
}

#[pyfunction]
fn ops_extract_lsb<'py>(py: Python<'py>, image: &Image, channel: usize, length: usize) -> PyResult<Bound<'py, PyBytes>> {
    let sample = SampleBit::new(image, channel, 0)?;
    let source = image.raw_data()?;
    sample.check_capacity(source, length)?;
    let payload = py.detach(|| {
        let mut payload = alloc_pixels(length)?;
        for (target, group) in payload.iter_mut().zip(source.chunks_exact(sample.payload_stride())) {
            *target = group.chunks_exact(sample.stride).fold(0, |value, pixel| (value << 1) | (pixel[sample.offset] & 1));
        }
        Ok::<_, PyErr>(payload)
    })?;
    Ok(PyBytes::new(py, &payload))
}

#[pyfunction]
fn ops_embed_lsb(py: Python<'_>, image: &Image, channel: usize, payload: &[u8]) -> PyResult<Image> {
    let sample = SampleBit::new(image, channel, 0)?;
    let source = image.raw_data()?;
    sample.check_capacity(source, payload.len())?;
    if payload.is_empty() {
        return image.copy(py);
    }
    py.detach(|| {
        let mut pixels = copy(source)?;
        for (group, &value) in pixels.chunks_exact_mut(sample.payload_stride()).zip(payload) {
            for (bit, pixel) in group.chunks_exact_mut(sample.stride).enumerate() {
                pixel[sample.offset] = (pixel[sample.offset] & !1) | ((value >> (7 - bit)) & 1);
            }
        }
        output(image, image.size(), pixels)
    })
}
