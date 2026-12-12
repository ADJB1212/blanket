mod encode;
mod features;
mod sequence;
mod xmp;
mod xmp_filter;

use blanket_codecs::open_bytes;
use blanket_core::{Image, UnidentifiedImageError};
use pyo3::prelude::*;

#[pyfunction]
fn _deterministic_seed() -> Option<u64> {
    blanket_core::parallel::deterministic_seed()
}

/// Native implementation details for the public `blanket` Python package.
#[pymodule]
fn _blanket(module: &Bound<'_, PyModule>) -> PyResult<()> {
    #[cfg(any(feature = "gpu-metal", feature = "gpu-cuda"))]
    blanket_gpu_python::register(module)?;
    module.add("__version__", env!("CARGO_PKG_VERSION"))?;
    module.add("UnidentifiedImageError", module.py().get_type::<UnidentifiedImageError>())?;
    module.add_class::<Image>()?;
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
