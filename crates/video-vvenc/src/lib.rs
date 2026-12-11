#![feature(portable_simd)]

mod encoder;
mod nal;

use std::path::PathBuf;

use blanket_video::{EncodedVideoParts, FrameFormat, encode_frames};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::encoder::Encoder;

#[pyfunction]
#[pyo3(signature = (frames, rate, crf, progress=None, *, path=None))]
fn _encode_vvc(
    py: Python<'_>, frames: &Bound<'_, PyAny>, rate: (i64, i64), crf: i64, progress: Option<Py<PyAny>>, path: Option<PathBuf>,
) -> PyResult<EncodedVideoParts> {
    let qp = i32::try_from(crf).ok().filter(|qp| (0..=63).contains(qp)).ok_or_else(|| PyValueError::new_err("crf must be between 0 and 63"))?;
    encode_frames(py, frames, rate, progress, FrameFormat::Ycbcr8, |width, height, rate| Encoder::new(width, height, rate, qp, path))
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(_encode_vvc, module)?)
}
