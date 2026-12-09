mod encoder;

use std::num::NonZeroU32;

use blanket_core::{Image, PixelMode};
use blanket_video::Video;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyIterator;

use crate::encoder::Encoder;

#[pyfunction]
fn _encode_hevc(py: Python<'_>, mut frames: Bound<'_, PyIterator>, fps: i64, crf: i64) -> PyResult<Video> {
    let fps = u32::try_from(fps).ok().and_then(NonZeroU32::new).ok_or_else(|| PyValueError::new_err("fps must be a positive 32-bit integer"))?;
    let crf = u8::try_from(crf).ok().filter(|&crf| crf <= 51).ok_or_else(|| PyValueError::new_err("crf must be between 0 and 51"))?;

    let first = frames.next().ok_or_else(|| PyValueError::new_err("at least one video frame is required"))??;
    let (width, height) = {
        let image = first.cast::<Image>()?.try_borrow()?;
        (image.width(), image.height())
    };
    let mut encoder = py.detach(|| Encoder::new(width, height, fps, crf))?;
    for (index, frame) in std::iter::once(Ok(first)).chain(frames).enumerate() {
        let image = frame?.cast_into::<Image>()?;
        let image = image.try_borrow()?;
        if (image.width(), image.height()) != (width, height) {
            return Err(PyValueError::new_err(format!("frame {index} has size {}x{}; expected {width}x{height}", image.width(), image.height())));
        }
        let converted;
        let image = if image.pixel_mode() == PixelMode::YCbCr && image.bit_depth() == 8 {
            &*image
        } else {
            converted = blanket_image_ops::convert::convert(py, &image, "YCbCr", Some(8))?;
            &converted
        };
        let pixels = image.pixel_data()?;
        py.detach(|| encoder.push(pixels, index as i64))?;
    }
    py.detach(|| encoder.finish())
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(_encode_hevc, module)?)
}
