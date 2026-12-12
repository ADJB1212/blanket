mod decoder;

use blanket_video::{VideoCodec, register_decoder};
use pyo3::prelude::*;

use crate::decoder::VvcDecoder;

pub fn register(_module: &Bound<'_, PyModule>) -> PyResult<()> {
    register_decoder(VideoCodec::Vvc, VvcDecoder::open)?;
    Ok(())
}
