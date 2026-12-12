mod decoder;

use blanket_video::{VideoCodec, register_decoder};
use pyo3::prelude::*;

use crate::decoder::HevcDecoder;

pub fn register(_module: &Bound<'_, PyModule>) -> PyResult<()> {
    register_decoder(VideoCodec::Hevc, HevcDecoder::open)?;
    Ok(())
}
