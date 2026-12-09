mod encoder;

use blanket_video::{Video, encode_frames};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyIterator;

use crate::encoder::Encoder;

#[pyfunction]
fn _encode_hevc(py: Python<'_>, frames: Bound<'_, PyIterator>, rate: (i64, i64), crf: i64) -> PyResult<Video> {
    let crf = u8::try_from(crf).ok().filter(|&crf| crf <= 51).ok_or_else(|| PyValueError::new_err("crf must be between 0 and 51"))?;
    encode_frames(py, frames, rate, |width, height, rate| Encoder::new(width, height, rate, crf))
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(_encode_hevc, module)?)
}
