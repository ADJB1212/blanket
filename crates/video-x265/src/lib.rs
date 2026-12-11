mod encoder;

use std::path::PathBuf;

use blanket_video::{EncodedVideoParts, FrameFormat, encode_frames};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::encoder::Encoder;

#[pyfunction]
#[pyo3(signature = (frames, rate, crf, progress=None, *, bit_depth=8, path=None))]
fn _encode_hevc(
    py: Python<'_>, frames: &Bound<'_, PyAny>, rate: (i64, i64), crf: i64, progress: Option<Py<PyAny>>, bit_depth: u8, path: Option<PathBuf>,
) -> PyResult<EncodedVideoParts> {
    let crf = u8::try_from(crf).ok().filter(|&crf| crf <= 51).ok_or_else(|| PyValueError::new_err("crf must be between 0 and 51"))?;
    let format = match bit_depth {
        8 => FrameFormat::Ycbcr8,
        10 | 12 => FrameFormat::Rgb16(bit_depth),
        _ => return Err(PyValueError::new_err("HEVC bit_depth must be 8, 10, or 12")),
    };
    encode_frames(py, frames, rate, progress, format, |width, height, rate| Encoder::new(width, height, rate, crf, bit_depth, path))
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(_encode_hevc, module)?)
}
