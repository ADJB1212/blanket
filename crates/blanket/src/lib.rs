mod encode;
mod features;
mod sequence;
mod xmp;
mod xmp_filter;

use blanket_codecs::open_bytes;
use blanket_core::{Image, UnidentifiedImageError};
use blanket_draw::Path;
use pyo3::prelude::*;

#[pyfunction]
fn _edge_paths(py: Python<'_>, image: &Image, low: f64, high: f64, sigma: f64) -> PyResult<Vec<Path>> {
    Ok(blanket_filter::filter_edge_paths(py, image, low, high, sigma)?.into_iter().map(Path::from).collect())
}

#[pyfunction]
fn _isoline_paths(py: Python<'_>, image: &Image, level: f64) -> PyResult<Vec<Path>> {
    Ok(blanket_filter::filter_isolines(py, image, level)?.into_iter().map(Path::from).collect())
}

#[pyfunction]
fn _corner_path(py: Python<'_>, image: &Image, method: &str, threshold: f64) -> PyResult<Path> {
    blanket_filter::filter_corners(py, image, method, threshold, None).map(Path::from)
}

#[pyfunction]
fn _deterministic_seed() -> Option<u64> {
    blanket_core::parallel::deterministic_seed()
}

#[pyfunction]
fn _set_deterministic(enabled: bool) {
    blanket_core::parallel::set_deterministic(enabled);
}

#[pyfunction]
fn _min_parallel_bytes() -> usize {
    blanket_core::parallel::min_parallel_bytes()
}

#[pyfunction]
fn _set_min_parallel_bytes(bytes: usize) {
    blanket_core::parallel::set_min_parallel_bytes(bytes);
}

#[pyfunction]
fn _max_image_pixels() -> usize {
    blanket_codec_common::max_image_pixels()
}

#[pyfunction]
fn _set_max_image_pixels(limit: std::num::NonZeroU32) {
    blanket_codec_common::set_max_image_pixels(limit);
}

#[pyfunction]
fn _max_gpu_pixels() -> u32 {
    blanket_gpu::max_pixels()
}

#[pyfunction]
fn _set_max_gpu_pixels(limit: u32) -> PyResult<()> {
    blanket_gpu::set_max_pixels(limit).map_err(|error| pyo3::exceptions::PyValueError::new_err(error.to_string()))
}

/// Native implementation details for the public `blanket` Python package.
#[pymodule]
fn _blanket(module: &Bound<'_, PyModule>) -> PyResult<()> {
    #[cfg(any(feature = "gpu-metal", feature = "gpu-cuda"))]
    blanket_gpu_python::register(module)?;
    module.add("__version__", env!("CARGO_PKG_VERSION"))?;
    module.add("UnidentifiedImageError", module.py().get_type::<UnidentifiedImageError>())?;
    module.add_class::<Image>()?;
    module.add_function(wrap_pyfunction!(_set_deterministic, module)?)?;
    module.add_function(wrap_pyfunction!(_min_parallel_bytes, module)?)?;
    module.add_function(wrap_pyfunction!(_set_min_parallel_bytes, module)?)?;
    module.add_function(wrap_pyfunction!(_max_image_pixels, module)?)?;
    module.add_function(wrap_pyfunction!(_set_max_image_pixels, module)?)?;
    module.add_function(wrap_pyfunction!(_max_gpu_pixels, module)?)?;
    module.add_function(wrap_pyfunction!(_set_max_gpu_pixels, module)?)?;
    module.add_function(wrap_pyfunction!(_deterministic_seed, module)?)?;
    module.add_class::<blanket_core::raster::PixelAccess>()?;
    blanket_image_ops::register(module)?;
    blanket_core_python::register(module)?;
    module.add_class::<blanket_codecs::stream::StreamingDecoder>()?;
    module.add_class::<blanket_codecs::PngStreamWriter>()?;
    blanket_cms::register(module)?;
    module.add_function(wrap_pyfunction!(open_bytes, module)?)?;
    blanket_codecs::scientific::register(module)?;
    module.add_function(wrap_pyfunction!(blanket_codecs::codecs::_inspect, module)?)?;
    module.add_function(wrap_pyfunction!(blanket_codecs::codecs::_decode_svg, module)?)?;
    module.add_function(wrap_pyfunction!(blanket_codecs::codecs::_decode_region, module)?)?;
    module.add_function(wrap_pyfunction!(blanket_codecs::_transform_jpeg, module)?)?;
    module.add_function(wrap_pyfunction!(blanket_codecs::_draft_jpeg, module)?)?;
    module.add_function(wrap_pyfunction!(blanket_codecs::_draft_webp, module)?)?;
    module.add_function(wrap_pyfunction!(blanket_codecs::codecs::_open_sequence, module)?)?;
    module.add_function(wrap_pyfunction!(blanket_codecs::codecs::_index_sequence, module)?)?;
    module.add_function(wrap_pyfunction!(blanket_codecs::codecs::_encode_sequence, module)?)?;
    module.add_function(wrap_pyfunction!(sequence::_png_frame_plan, module)?)?;
    module.add_function(wrap_pyfunction!(sequence::_validate_frame_edit, module)?)?;
    module.add_function(wrap_pyfunction!(sequence::_validate_animation, module)?)?;
    module.add_function(wrap_pyfunction!(encode::_encode, module)?)?;
    module.add_function(wrap_pyfunction!(blanket_codecs::metadata::_write_metadata, module)?)?;
    module.add_function(wrap_pyfunction!(blanket_codecs::metadata::_rewrite_metadata, module)?)?;
    module.add_function(wrap_pyfunction!(blanket_codecs::metadata::_container_previews, module)?)?;
    module.add_function(wrap_pyfunction!(blanket_codecs::metadata::_container_auxiliary, module)?)?;
    module.add_function(wrap_pyfunction!(blanket_codecs::metadata::_gain_map, module)?)?;
    module.add_function(wrap_pyfunction!(blanket_codecs::metadata::_resolve_resolution, module)?)?;
    module.add_function(wrap_pyfunction!(blanket_codecs::metadata::_get_gps, module)?)?;
    module.add_function(wrap_pyfunction!(blanket_codecs::metadata::_set_gps, module)?)?;
    module.add_function(wrap_pyfunction!(blanket_codecs::metadata::_get_capture_time, module)?)?;
    module.add_function(wrap_pyfunction!(blanket_codecs::metadata::_set_capture_time, module)?)?;
    module.add_function(wrap_pyfunction!(blanket_codecs::metadata::_get_iptc, module)?)?;
    module.add_function(wrap_pyfunction!(blanket_codecs::metadata::_rewrite_iptc, module)?)?;
    module.add_function(wrap_pyfunction!(blanket_codecs::metadata::_get_geometry, module)?)?;
    module.add_function(wrap_pyfunction!(blanket_codecs::metadata::_tiff_doubles_finite, module)?)?;
    module.add_function(wrap_pyfunction!(blanket_codecs::codecs::_get_c2pa, module)?)?;
    module.add_function(wrap_pyfunction!(blanket_codecs::metadata::_read_xmp_sidecar, module)?)?;
    module.add_function(wrap_pyfunction!(blanket_codecs::metadata::_write_xmp_sidecar, module)?)?;
    module.add_function(wrap_pyfunction!(blanket_codecs::metadata::_exif_orientation, module)?)?;
    module.add_function(wrap_pyfunction!(blanket_codecs::metadata::_encode_hdr, module)?)?;
    module.add_function(wrap_pyfunction!(blanket_codecs::metadata::_decode_hdr, module)?)?;
    module.add_function(wrap_pyfunction!(blanket_codecs::metadata::_read_native_metadata, module)?)?;
    module.add_function(wrap_pyfunction!(features::_feature_info, module)?)?;
    module.add_function(wrap_pyfunction!(xmp::_getxmp, module)?)?;
    module.add_function(wrap_pyfunction!(xmp_filter::_filter_xmp, module)?)?;
    module.add_function(wrap_pyfunction!(xmp_filter::_metadata_location, module)?)?;
    blanket_enhance::enhance::register(module)?;
    blanket_enhance::hdr::register(module)?;
    blanket_composite::chops::register(module)?;
    blanket_composite::composite::register(module)?;
    module.add("OperationCancelledError", module.py().get_type::<blanket_core::OperationCancelledError>())?;
    blanket_compressor::register(module)?;
    blanket_filter::filter::register(module)?;
    blanket_ops::math::register(module)?;
    blanket_ops::hash::register(module)?;
    blanket_ops::metrics::register(module)?;
    blanket_ops::ops::register(module)?;
    blanket_ops::smart_crop::register(module)?;
    blanket_palette::palette::register(module)?;
    blanket_palette::quantize::register(module)?;
    blanket_stat::stat::register(module)?;
    blanket_draw::draw::register(module)?;
    module.add_function(wrap_pyfunction!(_edge_paths, module)?)?;
    module.add_function(wrap_pyfunction!(_isoline_paths, module)?)?;
    module.add_function(wrap_pyfunction!(_corner_path, module)?)?;
    blanket_font::register(module)?;
    blanket_resample::register(module)?;
    module.add_class::<blanket_video::VideoDecoder>()?;
    module.add_class::<blanket_video::VideoSource>()?;
    blanket_video_aom::register(module)?;
    blanket_video_de265::register(module)?;
    blanket_video_h264::register(module)?;
    blanket_video_x265::register(module)?;
    blanket_video_vvdec::register(module)?;
    blanket_video_vvenc::register(module)?;
    Ok(())
}
