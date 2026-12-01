#![feature(default_field_values, portable_simd)]

pub mod compressor;
pub mod compressor_simd;
pub mod lossy_compressor;
pub mod report;

pub use compressor::Compressor;
use pyo3::prelude::*;

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    report::register(module)?;
    compressor::register(module)
}
