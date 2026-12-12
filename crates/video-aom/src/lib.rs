mod decoder;
mod encoder;
mod obu;

use std::path::PathBuf;

use blanket_video::{EncodedVideoParts, FrameFormat, VideoCodec, encode_frames, register_decoder};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::decoder::Av1Decoder;
use crate::encoder::Encoder;

#[pyfunction]
#[pyo3(signature = (frames, rate, crf, progress=None, *, path=None))]
fn _encode_av1(
    py: Python<'_>, frames: &Bound<'_, PyAny>, rate: (i64, i64), crf: i64, progress: Option<Py<PyAny>>, path: Option<PathBuf>,
) -> PyResult<EncodedVideoParts> {
    let crf = u32::try_from(crf).ok().filter(|&crf| crf <= 63).ok_or_else(|| PyValueError::new_err("AV1 crf must be between 0 and 63"))?;
    encode_frames(py, frames, rate, progress, FrameFormat::Ycbcr8, |width, height, rate| Encoder::new(width, height, rate, crf, path))
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    register_decoder(VideoCodec::Av1, Av1Decoder::open)?;
    module.add_function(wrap_pyfunction!(_encode_av1, module)?)
}
