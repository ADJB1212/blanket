mod decoder;
mod encoder;
mod sps;

use std::path::PathBuf;

use blanket_video::{EncodedVideoParts, FrameFormat, VideoCodec, encode_frames, register_decoder};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

#[pyfunction]
#[pyo3(signature = (frames, rate, crf, progress=None, *, path=None))]
fn _encode_h264(
    py: Python<'_>, frames: &Bound<'_, PyAny>, rate: (i64, i64), crf: i64, progress: Option<Py<PyAny>>, path: Option<PathBuf>,
) -> PyResult<EncodedVideoParts> {
    // Lossless x264 uses High 4:4:4 Predictive, which OpenH264 cannot decode.
    let crf =
        u8::try_from(crf).ok().filter(|crf| (1..=51).contains(crf)).ok_or_else(|| PyValueError::new_err("H.264 crf must be between 1 and 51"))?;
    encode_frames(py, frames, rate, progress, FrameFormat::Ycbcr8, |width, height, rate| encoder::Encoder::new(width, height, rate, crf, path))
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    register_decoder(VideoCodec::H264, decoder::H264Decoder::open)?;
    module.add_function(wrap_pyfunction!(_encode_h264, module)?)
}
