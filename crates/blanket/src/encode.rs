use std::io::{BufWriter, Write};

use blanket_codecs::codecs::{self, ImageFormat, SaveOptions, output_error, output_path, write_path};
use blanket_compressor::Compressor;
use blanket_compressor::report::{CompressionReport, Recorder, Search};
use blanket_core::progress::Progress;
use blanket_core::{Image, PixelMode};
use pyo3::exceptions::{PyOSError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;

#[pyfunction(name = "_encode")]
#[pyo3(signature = (image, format, quality, compress_level, lossless, effort, compressor=None, tiff_compression=0, output=None, icc_profile=None, metadata_exif=None, metadata_xmp=None, attach_metadata=false, metadata_chunks=Vec::new(), jpeg_subsampling=-1, jpeg_optimize=false, jpeg_progressive=false, jpeg_keep_rgb=false, jpeg_qtables=Vec::new(), jpeg_smooth=0, jpeg_qtable_quality=-1, jpeg_restart_marker_blocks=0, jpeg_restart_marker_rows=0, jpeg_streamtype=0, target_size=None, pdf_dpi=72.0, svg_mode="spline", svg_color_precision=6, svg_filter_speckle=4, svg_layer_difference=16, svg_corner_threshold=60.0, svg_length_threshold=4.0, svg_splice_threshold=45.0, svg_path_precision=2, svg_alpha_threshold=128, progress=None, exr_sample_type="float", return_report=false, *, tiff_big=false, tiff_tile_size=None, tiff_predictor=1))]
pub(crate) fn _encode(
    py: Python<'_>, image: &Image, format: &str, quality: u8, compress_level: u8, lossless: bool, effort: u8, compressor: Option<Compressor>,
    tiff_compression: u8, output: Option<Bound<'_, PyAny>>, icc_profile: Option<&[u8]>, metadata_exif: Option<&[u8]>, metadata_xmp: Option<&[u8]>,
    attach_metadata: bool, metadata_chunks: Vec<blanket_codecs::metadata::PngChunk>, jpeg_subsampling: i8, jpeg_optimize: bool,
    jpeg_progressive: bool, jpeg_keep_rgb: bool, jpeg_qtables: Vec<[u16; 64]>, jpeg_smooth: i32, jpeg_qtable_quality: i16,
    jpeg_restart_marker_blocks: u32, jpeg_restart_marker_rows: u32, jpeg_streamtype: i32, target_size: Option<u64>, pdf_dpi: f64, svg_mode: &str,
    svg_color_precision: u8, svg_filter_speckle: u32, svg_layer_difference: u32, svg_corner_threshold: f64, svg_length_threshold: f64,
    svg_splice_threshold: f64, svg_path_precision: u8, svg_alpha_threshold: u8, progress: Option<Py<PyAny>>, exr_sample_type: &str,
    return_report: bool, tiff_big: bool, tiff_tile_size: Option<(u32, u32)>, tiff_predictor: u16,
) -> PyResult<(Option<Py<PyBytes>>, Option<CompressionReport>)> {
    if target_size == Some(0) {
        return Err(PyValueError::new_err("target_size must be positive"));
    }
    let progress = Progress::new(py, progress)?;
    let format = ImageFormat::parse(format)?;
    let options = SaveOptions {
        quality,
        compress_level,
        lossless,
        effort,
        tiff_compression,
        tiff_big,
        tiff_tile_size,
        tiff_predictor,
        exr_sample_type,
        jpeg_subsampling,
        jpeg_optimize,
        jpeg_progressive,
        jpeg_keep_rgb,
        jpeg_smooth,
        jpeg_qtables: &jpeg_qtables,
        jpeg_qtable_quality,
        jpeg_restart_marker_blocks,
        jpeg_restart_marker_rows,
        jpeg_streamtype,
        pdf_dpi,
        svg_mode,
        svg_color_precision,
        svg_filter_speckle,
        svg_layer_difference,
        svg_corner_threshold,
        svg_length_threshold,
        svg_splice_threshold,
        svg_path_precision,
        svg_alpha_threshold,
        icc_profile: icc_profile.unwrap_or_default(),
        exif: metadata_exif.unwrap_or_default(),
        xmp: metadata_xmp.unwrap_or_default(),
    };
    if let Some(output) = output.as_ref()
        && format == ImageFormat::Png
        && compressor.is_none()
        && !return_report
        && target_size.is_none()
        && !attach_metadata
        && image.bit_depth() == 8
        && image.palette().is_none()
        && matches!(image.pixel_mode(), PixelMode::L | PixelMode::La | PixelMode::Rgb | PixelMode::Rgba)
        && image.width() > 0
        && image.height() > 0
        && u64::from(image.width()) * u64::from(image.height()) * image.pixel_mode().channels() as u64 >= 256 * 1024
    {
        let pixels = image.pixel_data()?;
        let path = output_path(py, output)?;
        py.detach(|| {
            let io_error = |error: std::io::Error| (error.raw_os_error(), error.to_string());
            let file = std::fs::File::create(path).map_err(io_error)?;
            let mut writer = BufWriter::with_capacity(64 * 1024, file);
            let result = blanket_codecs::encode_png_to(image, pixels, compress_level, &mut writer);
            if result.is_ok() {
                writer.flush().map_err(io_error)?;
            }
            Ok(result)
        })
        .map_err(|error| output_error(error, output))?
        .map_err(|error| blanket_codecs::encode_error(error, format.as_str()))?;
        return Ok((None, None));
    }
    let recorder = return_report.then(Recorder::default);
    let metric = return_report.then(|| compressor.as_ref().and_then(Compressor::metric)).flatten();
    let mut search = Search::new(&progress, recorder.as_ref());
    progress.checkpoint()?;
    let encoded = encode_image(py, image, format, options, compressor, &mut search)
        .map_err(|error| if progress.failed() { error } else { blanket_codecs::encode_error(error, format.as_str()) })?;
    let encoded = if attach_metadata && !(format == ImageFormat::Jpeg && jpeg_streamtype == 1) {
        py.detach(|| {
            let (xmp, icc) =
                if format == ImageFormat::Jpeg && jpeg_streamtype == 2 { (&[][..], &[][..]) } else { (options.xmp, options.icc_profile) };
            blanket_codecs::metadata::encode_metadata(encoded, format.as_str(), options.exif, xmp, icc, &metadata_chunks)
        })?
    } else {
        encoded
    };
    if let Some(target_size) = target_size
        && encoded.len() as u64 > target_size
    {
        return Err(PyValueError::new_err(format!(
            "target_size of {target_size} bytes cannot be reached by this search; smallest qualifying candidate is {} bytes",
            encoded.len()
        )));
    }
    progress.checkpoint()?;
    if return_report && search.selected.is_none() {
        search.baseline(format, options, encoded.len());
    }
    let selected = search.selected;
    let report = recorder
        .map(|recorder| {
            let index = selected.ok_or_else(|| PyValueError::new_err("missing compression selection"))?;
            recorder.finish(format, index, encoded.len(), target_size, metric)
        })
        .transpose()?;
    if let Some(output) = output {
        write_path(py, &output, encoded)?;
        return Ok((None, report));
    }
    Ok((Some(PyBytes::new(py, &encoded).unbind()), report))
}

fn encode_image(
    py: Python<'_>, image: &Image, format: ImageFormat, options: SaveOptions, compressor: Option<Compressor>, search: &mut Search<'_>,
) -> PyResult<Vec<u8>> {
    if format == ImageFormat::Jpeg && matches!(options.jpeg_streamtype, 1 | 2) && compressor.is_some() {
        return Err(PyValueError::new_err("compression optimization requires a complete JPEG stream"));
    }
    let compress_level = options.compress_level;
    if image.pixel_mode() == PixelMode::One && format == ImageFormat::Png {
        return py.detach(|| codecs::encode_one_png(image, compress_level));
    }
    if matches!(image.pixel_mode(), PixelMode::One | PixelMode::La | PixelMode::Pa)
        && !matches!(
            (image.pixel_mode(), format),
            (
                PixelMode::One,
                ImageFormat::Ppm
                    | ImageFormat::Pam
                    | ImageFormat::Jpeg2000
                    | ImageFormat::Pcx
                    | ImageFormat::Xbm
                    | ImageFormat::Msp
                    | ImageFormat::Palm
            ) | (PixelMode::La, ImageFormat::Pam | ImageFormat::Tga | ImageFormat::Jpeg2000)
        )
    {
        let target = if image.pixel_mode() == PixelMode::One {
            "L"
        } else if format == ImageFormat::Png && image.pixel_mode() == PixelMode::La && compressor.is_none() {
            "LA"
        } else {
            "RGBA"
        };
        if target != "LA" {
            let expanded = blanket_image_ops::convert::convert(py, image, target, None)?;
            return py.detach(|| match compressor {
                Some(compressor) => compressor.encode_with_search(&expanded, format, options, search),
                None => codecs::encode(&expanded, format, options),
            });
        }
    }
    if let Some((palette_mode, _)) = image.palette() {
        if format == ImageFormat::Gif {
            return py.detach(|| codecs::encode(image, format, options));
        }
        if matches!(format, ImageFormat::Pcx | ImageFormat::Palm) && *palette_mode == PixelMode::Rgb {
            return py.detach(|| codecs::encode(image, format, options));
        }
        if format == ImageFormat::Png {
            return py.detach(|| codecs::encode_palette_png(image, compress_level));
        }
        if format == ImageFormat::Jpeg {
            return Err(PyOSError::new_err("cannot write mode P as JPEG"));
        }
        let mode = palette_mode.as_str();
        let expanded = blanket_image_ops::convert::convert(py, image, mode, None)?;
        return py.detach(|| match compressor {
            Some(compressor) => compressor.encode_with_search(&expanded, format, options, search),
            None => codecs::encode(&expanded, format, options),
        });
    }
    py.detach(|| match compressor {
        Some(compressor) => compressor.encode_with_search(image, format, options, search),
        None => codecs::encode(image, format, options),
    })
}
