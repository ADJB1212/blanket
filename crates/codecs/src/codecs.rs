use std::path::PathBuf;

use blanket_codec_avif::{decode_avif, encode_avif};
use blanket_codec_bmp_ico::{decode_bmp, decode_ico, encode_bmp, encode_ico};
pub use blanket_codec_common::SaveOptions;
use blanket_codec_common::{CodecErrorKind, DecodeError, decode_error};
use blanket_codec_extended::{decode_dds, decode_eps, decode_pnm, decode_qoi, decode_tga, encode_extended, encode_wide_pnm, is_tga};
use blanket_codec_gif::{decode_gif, encode_gif};
pub use blanket_codec_heif::{PreparedHeif, encode_heif_with_preset};
use blanket_codec_heif::{decode_heif, encode_heif};
pub use blanket_codec_jpeg::{JpegCoding, encode_jpeg_variant};
use blanket_codec_jpeg::{decode_jpeg, encode_jpeg_options};
use blanket_codec_jpeg2000::{decode_jpeg2000, encode_jpeg2000};
pub use blanket_codec_jxl::{JXL_PARALLEL_MIN_BYTES, JxlThreads, PreparedJxl, jxl_candidate_threads};
use blanket_codec_jxl::{decode_jxl, encode_jxl};
use blanket_codec_pdf::encode_pdf;
use blanket_codec_png::{decode_png, encode_wide_png};
pub use blanket_codec_png::{encode_one_png, encode_palette_png, encode_png, frame_delay};
use blanket_codec_tiff::{decode_tiff, encode_float_tiff, encode_lab_tiff, encode_raw_tiff, encode_tiff, encode_wide_tiff, is_dng};
pub use blanket_codec_webp::encode_webp_variant;
use blanket_codec_webp::{decode_webp, encode_webp};
use blanket_core::progress::Progress;
use blanket_core::{Image, PixelMode, UnidentifiedImageError};
use pyo3::exceptions::{PyOSError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;

use crate::scientific::dicom;

fn check_backend(format: ImageFormat, operation: &str) -> PyResult<()> {
    let available = match format {
        ImageFormat::Heif => {
            let backend = crate::heif_backend_info();
            if operation == "encode" { backend.encode } else { backend.decode }
        }
        _ => true,
    };
    if available {
        Ok(())
    } else {
        Err(CodecErrorKind::MissingBackend.into_pyerr(
            format!("{} {operation} backend is unavailable", format.as_str()),
            Some(format.as_str()),
            operation,
        ))
    }
}

const PNG_SIGNATURE: &[u8] = b"\x89PNG\r\n\x1a\n";
const JXL_CONTAINER_SIGNATURE: &[u8] = b"\0\0\0\x0cJXL \r\n\x87\n";

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ImageFormat {
    Bmp,
    Gif,
    Ico,
    Png,
    Jpeg,
    Jxl,
    Tiff,
    Exr,
    Webp,
    Heif,
    Avif,
    Pdf,
    Svg,
    Ppm,
    Pam,
    Tga,
    Dds,
    Eps,
    Qoi,
    Jpeg2000,
    Pcx,
    Sgi,
    Xbm,
    Xpm,
    Fits,
    Dicom,
    Spider,
    Pixar,
    Msp,
    Palm,
    Sun,
}

impl ImageFormat {
    pub fn parse(value: &str) -> PyResult<Self> {
        Self::lookup(value).ok_or_else(|| PyValueError::new_err(format!("unsupported image format {value:?}")))
    }

    fn lookup(value: &str) -> Option<Self> {
        let mut name = [0; "JPEG2000".len()];
        let name = name.get_mut(..value.len())?;
        name.copy_from_slice(value.as_bytes());
        name.make_ascii_uppercase();
        match &*name {
            b"PCX" => Some(Self::Pcx),
            b"SGI" => Some(Self::Sgi),
            b"XBM" => Some(Self::Xbm),
            b"XPM" => Some(Self::Xpm),
            b"FITS" => Some(Self::Fits),
            b"DICOM" => Some(Self::Dicom),
            b"SPIDER" => Some(Self::Spider),
            b"PIXAR" => Some(Self::Pixar),
            b"MSP" => Some(Self::Msp),
            b"PALM" => Some(Self::Palm),
            b"SUN" => Some(Self::Sun),
            b"BMP" => Some(Self::Bmp),
            b"PPM" | b"PNM" | b"PGM" | b"PBM" => Some(Self::Ppm),
            b"PAM" => Some(Self::Pam),
            b"TGA" | b"TARGA" => Some(Self::Tga),
            b"DDS" => Some(Self::Dds),
            b"EPS" | b"PS" => Some(Self::Eps),
            b"QOI" => Some(Self::Qoi),
            b"JPEG2000" | b"JP2" | b"J2K" | b"J2C" | b"JPC" => Some(Self::Jpeg2000),
            b"GIF" => Some(Self::Gif),
            b"ICO" => Some(Self::Ico),
            b"PDF" => Some(Self::Pdf),
            b"SVG" => Some(Self::Svg),
            b"AVIF" => Some(Self::Avif),
            b"TIFF" | b"TIF" => Some(Self::Tiff),
            b"EXR" | b"OPENEXR" => Some(Self::Exr),
            b"WEBP" => Some(Self::Webp),
            b"HEIF" | b"HEIC" => Some(Self::Heif),
            b"PNG" => Some(Self::Png),
            b"JPEG" | b"JPG" => Some(Self::Jpeg),
            b"JXL" | b"JPEGXL" | b"JPEG XL" => Some(Self::Jxl),
            _ => None,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pcx => "PCX",
            Self::Sgi => "SGI",
            Self::Xbm => "XBM",
            Self::Xpm => "XPM",
            Self::Fits => "FITS",
            Self::Dicom => "DICOM",
            Self::Spider => "SPIDER",
            Self::Pixar => "PIXAR",
            Self::Msp => "MSP",
            Self::Palm => "PALM",
            Self::Sun => "SUN",
            Self::Bmp => "BMP",
            Self::Ppm => "PPM",
            Self::Pam => "PAM",
            Self::Tga => "TGA",
            Self::Dds => "DDS",
            Self::Eps => "EPS",
            Self::Qoi => "QOI",
            Self::Jpeg2000 => "JPEG2000",
            Self::Gif => "GIF",
            Self::Ico => "ICO",
            Self::Pdf => "PDF",
            Self::Svg => "SVG",
            Self::Avif => "AVIF",
            Self::Tiff => "TIFF",
            Self::Exr => "EXR",
            Self::Webp => "WEBP",
            Self::Heif => "HEIF",
            Self::Png => "PNG",
            Self::Jpeg => "JPEG",
            Self::Jxl => "JXL",
        }
    }

    fn detect(data: &[u8]) -> Option<Self> {
        if dicom::detect(data) {
            Some(Self::Dicom)
        } else if data.starts_with(b"qoif") {
            Some(Self::Qoi)
        } else if data.starts_with(blanket_codec_exr::SIGNATURE) {
            Some(Self::Exr)
        } else if data.starts_with(b"DDS ") {
            Some(Self::Dds)
        } else if data.starts_with(b"%!PS") || data.starts_with(b"\xc5\xd0\xd3\xc6") {
            Some(Self::Eps)
        } else if data.starts_with(b"\0\0\0\x0cjP  \r\n\x87\n") || data.starts_with(b"\xff\x4f\xff\x51") {
            Some(Self::Jpeg2000)
        } else if data.len() >= 3 && data[0] == b'P' && matches!(data[1], b'1'..=b'7') && data[2].is_ascii_whitespace() {
            Some(Self::Ppm)
        } else if data.starts_with(b"BM") {
            Some(Self::Bmp)
        } else if data.starts_with(b"GIF87a") || data.starts_with(b"GIF89a") {
            Some(Self::Gif)
        } else if data.starts_with(b"\0\0\x01\0") {
            Some(Self::Ico)
        } else if data.starts_with(PNG_SIGNATURE) {
            Some(Self::Png)
        } else if data.starts_with(&[0xff, 0xd8, 0xff]) {
            Some(Self::Jpeg)
        } else if data.starts_with(&[0xff, 0x0a]) || data.starts_with(JXL_CONTAINER_SIGNATURE) {
            Some(Self::Jxl)
        } else if data.starts_with(b"II*\0") || data.starts_with(b"MM\0*") || data.starts_with(b"II+\0") || data.starts_with(b"MM\0+") {
            if is_dng(data) { None } else { Some(Self::Tiff) }
        } else if data.starts_with(b"RIFF") && data.get(8..12) == Some(b"WEBP") {
            Some(Self::Webp)
        } else if is_avif(data) {
            Some(Self::Avif)
        } else if is_heif(data) {
            Some(Self::Heif)
        } else if blanket_codec_svg::detect(data) {
            Some(Self::Svg)
        } else if let Some(format) = blanket_codec_extended::legacy::detect(data) {
            Self::lookup(format)
        } else if is_tga(data) {
            Some(Self::Tga)
        } else {
            None
        }
    }
}
#[pyfunction]
pub fn open_bytes(py: Python<'_>, data: &[u8], formats: Option<Vec<String>>) -> PyResult<Image> {
    let format = input_format(data, formats)?;
    check_backend(format, "decode")?;
    if format == ImageFormat::Svg {
        return py.detach(|| blanket_codec_svg::decode(data)).map_err(|error| error.kind().into_pyerr(error.to_string(), Some("SVG"), "decode"));
    }
    py.detach(|| decode(data, format)).map_err(|error| error.into_pyerr(Some(format.as_str())))
}

fn input_format(data: &[u8], formats: Option<Vec<String>>) -> PyResult<ImageFormat> {
    let format = ImageFormat::detect(data).ok_or_else(|| UnidentifiedImageError::new_err("cannot identify image file"))?;
    if let Some(formats) = formats {
        let allowed = formats
            .iter()
            .filter_map(|name| ImageFormat::lookup(name))
            .any(|candidate| candidate == format || (candidate == ImageFormat::Pam && format == ImageFormat::Ppm && data.starts_with(b"P7")));
        if !allowed {
            return Err(UnidentifiedImageError::new_err(format!("image format {} is not in formats", format.as_str())));
        }
    }

    Ok(format)
}

type Inspection = (String, (u32, u32), String, u8);

#[pyfunction]
#[pyo3(signature = (data, formats=None, size=None, dpi=96.0, progress=None, size_check=None))]
pub fn _decode_svg(
    py: Python<'_>, data: &[u8], formats: Option<Vec<String>>, size: Option<(u32, u32)>, dpi: f32, progress: Option<Py<PyAny>>,
    size_check: Option<Py<PyAny>>,
) -> PyResult<Image> {
    let format = input_format(data, formats)?;
    if format != ImageFormat::Svg {
        return Err(PyValueError::new_err("SVG rasterization options require SVG input"));
    }
    let progress = Progress::new(py, progress)?;
    progress.checkpoint()?;
    let decode_error = |error: blanket_codec_svg::Error| error.kind().into_pyerr(error.to_string(), Some("SVG"), "decode");
    let options = blanket_codec_svg::RenderOptions { size, dpi };
    let image = if let Some(size_check) = size_check {
        let document = py.detach(|| blanket_codec_svg::prepare(data, options)).map_err(decode_error)?;
        size_check.call1(py, (document.size(),))?;
        py.detach(|| document.into_image()).map_err(decode_error)?
    } else {
        py.detach(|| blanket_codec_svg::decode_options(data, options)).map_err(decode_error)?
    };
    progress.checkpoint()?;
    Ok(image)
}

#[pyfunction(signature = (data, bounds, formats, progress=None))]
pub fn _decode_region(
    py: Python<'_>, data: &[u8], bounds: (u32, u32, u32, u32), formats: Option<Vec<String>>, progress: Option<Py<PyAny>>,
) -> PyResult<Option<Image>> {
    let format = input_format(data, formats)?;
    if format == ImageFormat::Tiff {
        let progress = Progress::new(py, progress)?;
        py.detach(|| blanket_codec_tiff::decode_region_with_progress(data, bounds, &progress))
            .map_err(|error| error.into_pyerr(Some(format.as_str())))
    } else {
        Ok(None)
    }
}

#[pyfunction]
pub fn _get_c2pa<'py>(py: Python<'py>, data: &[u8]) -> PyResult<Option<crate::metadata::C2PAReport<'py>>> {
    let format = input_format(data, None)?;
    crate::metadata::inspect_c2pa(py, data, format.as_str())
}

#[pyfunction]
pub fn _inspect(py: Python<'_>, data: &[u8], formats: Option<Vec<String>>) -> PyResult<Inspection> {
    let format = input_format(data, formats)?;
    if format == ImageFormat::Svg {
        let header =
            py.detach(|| blanket_codec_svg::inspect(data)).map_err(|error| error.kind().into_pyerr(error.to_string(), Some("SVG"), "inspect"))?;
        return Ok(("SVG".into(), (header.width, header.height), header.mode.into(), header.bit_depth));
    }
    if format == ImageFormat::Dicom {
        let header = py.detach(|| dicom::inspect(data)).map_err(|error| error.kind().into_pyerr(error.to_string(), Some("DICOM"), "inspect"))?;
        return Ok(("DICOM".into(), (header.width, header.height), header.mode.into(), header.bit_depth));
    }
    let header = py
        .detach(|| match format {
            ImageFormat::Png => blanket_codec_png::inspect(data),
            ImageFormat::Jpeg => blanket_codec_jpeg::inspect(data),
            ImageFormat::Jxl => blanket_codec_jxl::inspect(data),
            ImageFormat::Tiff => blanket_codec_tiff::inspect(data),
            ImageFormat::Exr => blanket_codec_exr::inspect(data),
            ImageFormat::Webp => blanket_codec_webp::inspect(data),
            ImageFormat::Heif | ImageFormat::Avif => blanket_codec_heif::inspect(data),
            ImageFormat::Jpeg2000 => blanket_codec_jpeg2000::inspect(data),
            ImageFormat::Bmp => blanket_codec_bmp_ico::inspect_bmp(data),
            ImageFormat::Ico => blanket_codec_bmp_ico::inspect_ico(data),
            ImageFormat::Gif => {
                let header = data.get(..13).ok_or_else(|| "truncated GIF header".to_owned());
                header.and_then(|h| {
                    blanket_codec_common::ImageHeader::new(
                        u32::from(u16::from_le_bytes([h[6], h[7]])),
                        u32::from(u16::from_le_bytes([h[8], h[9]])),
                        "P",
                        8,
                    )
                })
            }
            _ => blanket_codec_extended::inspect(data, format.as_str()),
        })
        .map_err(|message| decode_error(message, Some(format.as_str()), "inspect"))?;
    let name = if format == ImageFormat::Ppm && data.starts_with(b"P7") { "PAM" } else { format.as_str() };
    Ok((name.into(), (header.width, header.height), header.mode.into(), header.bit_depth))
}

type OpenSequence = (Vec<Image>, Vec<(Option<f64>, u8, u8)>, Option<u32>, bool);
type SequenceIndex = (usize, Option<u32>, bool, Option<Vec<u64>>);
type AnimationRegions = ((u32, u32), Vec<(u32, u32)>);

fn check_tiff_size(callback: Option<&Py<PyAny>>, size: (u32, u32)) -> Result<(), DecodeError> {
    if let Some(callback) = callback {
        Python::attach(|py| callback.call1(py, (size,))).map_err(DecodeError::from_callback)?;
    }
    Ok(())
}

#[pyfunction(signature = (data, formats, tiff_size_check=None))]
pub fn _index_sequence(py: Python<'_>, data: &[u8], formats: Option<Vec<String>>, tiff_size_check: Option<Py<PyAny>>) -> PyResult<SequenceIndex> {
    let format = input_format(data, formats)?;
    if format == ImageFormat::Tiff {
        let offsets = py
            .detach(|| blanket_codec_tiff::index_pages(data, |size| check_tiff_size(tiff_size_check.as_ref(), size)))
            .map_err(|error| error.into_pyerr(Some("TIFF")))?;
        return Ok((offsets.len(), None, false, Some(offsets)));
    }
    let sequence = py
        .detach(|| match format {
            ImageFormat::Gif => blanket_codec_gif::index_sequence(data).map_err(DecodeError::from),
            ImageFormat::Webp => blanket_codec_webp::index_sequence(data).map_err(DecodeError::from),
            ImageFormat::Png => blanket_codec_png::index_sequence(data).map_err(DecodeError::from),
            _ => Err("lazy frame access is not supported for this format".into()),
        })
        .map_err(|error| error.into_pyerr(Some(format.as_str())))?;
    Ok((sequence.count, sequence.loop_count, sequence.default_image, None))
}

#[pyfunction(signature = (data, formats, frame, progress=None, tiff_size_check=None, *, tiff_offset=None))]
pub fn _open_sequence(
    py: Python<'_>, data: &[u8], formats: Option<Vec<String>>, frame: Option<usize>, progress: Option<Py<PyAny>>, tiff_size_check: Option<Py<PyAny>>,
    tiff_offset: Option<u64>,
) -> PyResult<OpenSequence> {
    use blanket_codec_common::Sequence;
    let format = input_format(data, formats)?;
    check_backend(format, "decode")?;
    let progress = Progress::new(py, progress)?;
    progress.checkpoint()?;
    let sequence = py
        .detach(|| match format {
            ImageFormat::Gif => blanket_codec_gif::decode_frames(data, frame, &progress),
            ImageFormat::Webp => blanket_codec_webp::decode_frames(data, frame, &progress),
            ImageFormat::Png => blanket_codec_png::decode_frames(data, frame, &progress),
            ImageFormat::Tiff => match tiff_offset {
                Some(offset) => blanket_codec_tiff::decode_indexed_page(data, offset, &progress).map(Sequence::single),
                None => {
                    blanket_codec_tiff::decode_frames_with_size_check(data, frame, &progress, |size| check_tiff_size(tiff_size_check.as_ref(), size))
                }
            },
            _ => decode(data, format).map(Sequence::single),
        })
        .map_err(|error| error.into_pyerr(Some(format.as_str())))?;
    let (images, metadata) = sequence.frames.into_iter().map(|frame| (frame.image, (frame.duration, frame.disposal, frame.blend))).unzip();
    progress.checkpoint()?;
    Ok((images, metadata, sequence.loop_count, sequence.default_image))
}

#[pyfunction]
#[pyo3(signature = (images, format, durations, disposals, blends, loop_count, default_image, quality, compress_level, lossless, regions=None, pdf_dpi=72.0, output=None, metadata_exif=None, metadata_xmp=None, icc_profile=None, metadata_chunks=Vec::new(), optimize_frames=false, choose_disposal=false))]
pub fn _encode_sequence(
    py: Python<'_>, images: Vec<PyRef<'_, Image>>, format: &str, durations: Vec<f64>, disposals: Vec<u8>, blends: Vec<u8>, loop_count: Option<u32>,
    default_image: bool, quality: u8, compress_level: u8, lossless: bool, regions: Option<AnimationRegions>, pdf_dpi: f64,
    output: Option<Bound<'_, PyAny>>, metadata_exif: Option<&[u8]>, metadata_xmp: Option<&[u8]>, icc_profile: Option<&[u8]>,
    metadata_chunks: Vec<crate::metadata::PngChunk>, optimize_frames: bool, choose_disposal: bool,
) -> PyResult<Option<Py<PyBytes>>> {
    use blanket_codec_common::{Frame, Sequence, validate_frame_budget};
    let format = ImageFormat::parse(format)?;
    if images.is_empty() || durations.len() != images.len() || disposals.len() != images.len() || blends.len() != images.len() {
        return Err(PyValueError::new_err("invalid frame arrays"));
    }
    let mut total = 0;
    let first = &images[0];
    let canvas = regions.as_ref().map_or_else(|| first.size(), |(size, _)| *size);
    if regions.as_ref().is_some_and(|(_, offsets)| offsets.len() != images.len()) {
        return Err(PyValueError::new_err("invalid animation regions"));
    }
    for (i, image) in images.iter().enumerate() {
        let (width, height) = if format == ImageFormat::Png { canvas } else { (image.width(), image.height()) };
        validate_frame_budget(&mut total, width, height)
            .map_err(|message| CodecErrorKind::ResourceLimit.into_pyerr(message, Some(format.as_str()), "encode"))?;
        image.raw_data()?;
        if image.width() == 0 || image.height() == 0 {
            return Err(PyValueError::new_err("cannot encode empty image"));
        }
        let valid_mode = if format == ImageFormat::Png {
            matches!(image.pixel_mode(), PixelMode::One | PixelMode::L | PixelMode::La | PixelMode::Rgb | PixelMode::Rgba)
        } else if format == ImageFormat::Pdf {
            matches!(image.pixel_mode(), PixelMode::L | PixelMode::Rgb | PixelMode::Rgba | PixelMode::Cmyk)
        } else if format == ImageFormat::Webp {
            matches!(image.pixel_mode(), PixelMode::Rgb | PixelMode::Rgba)
        } else {
            image.pixel_mode() == PixelMode::Rgba
                || (format == ImageFormat::Gif
                    && image.pixel_mode() == PixelMode::L
                    && image
                        .palette()
                        .as_ref()
                        .is_some_and(|(mode, entries)| matches!(mode, PixelMode::Rgb | PixelMode::Rgba) && !entries.is_empty()))
        };
        if !valid_mode || (format != ImageFormat::Png && image.bit_depth() != 8) {
            return Err(CodecErrorKind::Unsupported.into_pyerr(
                "unsupported multi-frame mode or sample depth".into(),
                Some(format.as_str()),
                "encode",
            ));
        }
        let offset = regions.as_ref().map_or((0, 0), |(_, offsets)| offsets[i]);
        if format == ImageFormat::Png
            && (offset.0.checked_add(image.width()).is_none_or(|right| right > canvas.0)
                || offset.1.checked_add(image.height()).is_none_or(|bottom| bottom > canvas.1)
                || image.bit_depth() != first.bit_depth())
        {
            return Err(PyValueError::new_err("animation frames must fit the canvas and have matching sample depths"));
        }
        if !matches!(format, ImageFormat::Pdf | ImageFormat::Png)
            && (image.width() != first.width() || image.height() != first.height() || image.bit_depth() != first.bit_depth())
        {
            return Err(PyValueError::new_err("animation frames must have matching dimensions and sample depths"));
        }
        let maximum = match format {
            ImageFormat::Gif => 655350.0,
            ImageFormat::Png => 65535000.0,
            _ => f64::from(i32::MAX),
        };
        if !durations[i].is_finite() || !(0.0..=maximum).contains(&durations[i]) {
            return Err(PyValueError::new_err(if format == ImageFormat::Png { "cannot write duration" } else { "invalid frame duration" }));
        }
    }
    if format == ImageFormat::Gif && loop_count.is_some_and(|n| n > 65535) {
        return Err(PyValueError::new_err("GIF loop must be between 0 and 65535"));
    }
    if format == ImageFormat::Webp && loop_count.is_some_and(|n| n > 65535) {
        return Err(PyValueError::new_err("WebP loop must be between 0 and 65535"));
    }
    if format == ImageFormat::Png && loop_count.is_some_and(|n| n > i32::MAX as u32) {
        return Err(PyValueError::new_err("APNG loop exceeds 2147483647"));
    }
    if default_image && (format != ImageFormat::Png || images.len() < 2) {
        return Err(PyValueError::new_err("default_image requires PNG with at least one animation frame"));
    }
    let sequence = Sequence {
        frames: images
            .iter()
            .enumerate()
            .map(|(i, image)| Frame { image: &**image, duration: Some(durations[i]), disposal: disposals[i], blend: blends[i] })
            .collect(),
        loop_count,
        default_image,
    };
    let options = SaveOptions { quality, compress_level, lossless, ..Default::default() };
    let encoded = py
        .detach(|| match format {
            ImageFormat::Gif => {
                use blanket_codec_gif::SequenceDelta;
                let delta = match (optimize_frames, choose_disposal) {
                    (false, _) => SequenceDelta::Disabled,
                    (true, false) => SequenceDelta::PreserveDisposal,
                    (true, true) => SequenceDelta::Automatic,
                };
                blanket_codec_gif::encode_sequence_with_delta(&sequence, delta)
            }
            ImageFormat::Webp => blanket_codec_webp::encode_sequence(&sequence, options),
            ImageFormat::Png => {
                if sequence.frames.len() == 1 && !default_image {
                    let image = sequence.frames[0].image;
                    if image.bit_depth() > 8 {
                        blanket_codec_png::encode_wide_png(image, image.raw_data()?, options)
                    } else if image.palette().is_some() {
                        blanket_codec_png::encode_palette_png(image, options.compress_level)
                    } else if image.pixel_mode() == PixelMode::One {
                        blanket_codec_png::encode_one_png(image, options.compress_level)
                    } else {
                        blanket_codec_png::encode_png(image, image.pixel_data()?, options.compress_level)
                    }
                } else if let Some((size, offsets)) = &regions {
                    blanket_codec_png::encode_sequence_regions(&sequence, options, *size, offsets)
                } else {
                    blanket_codec_png::encode_sequence(&sequence, options)
                }
            }
            ImageFormat::Pdf => {
                let pages = sequence.frames.iter().map(|frame| Ok((frame.image, frame.image.pixel_data()?))).collect::<PyResult<Vec<_>>>()?;
                blanket_codec_pdf::encode_pages(&pages, pdf_dpi)
            }
            _ => Err(PyValueError::new_err("unsupported multi-frame output format")),
        })
        .map_err(|error| blanket_codec_common::encode_error(error, format.as_str()))?;
    let encoded = py.detach(|| {
        crate::metadata::encode_metadata(
            encoded,
            format.as_str(),
            metadata_exif.unwrap_or_default(),
            metadata_xmp.unwrap_or_default(),
            icc_profile.unwrap_or_default(),
            &metadata_chunks,
        )
    })?;
    if let Some(output) = output {
        write_path(py, &output, encoded)?;
        return Ok(None);
    }
    Ok(Some(PyBytes::new(py, &encoded).unbind()))
}

pub fn output_path(py: Python<'_>, output: &Bound<'_, PyAny>) -> PyResult<PathBuf> {
    let path = if output.is_instance_of::<PyBytes>() {
        py.import("os")?.call_method1("fsdecode", (output,))?.extract::<PathBuf>()?
    } else {
        output.extract::<PathBuf>()?
    };
    if path.as_os_str().as_encoded_bytes().contains(&0) {
        return Err(PyValueError::new_err("embedded null byte"));
    }
    Ok(path)
}

pub fn output_error((errno, message): (Option<i32>, String), output: &Bound<'_, PyAny>) -> PyErr {
    match errno {
        Some(errno) => PyOSError::new_err((errno, message, output.clone().unbind())),
        None => PyOSError::new_err(message),
    }
}

pub fn write_path(py: Python<'_>, output: &Bound<'_, PyAny>, encoded: Vec<u8>) -> PyResult<()> {
    let path = output_path(py, output)?;
    py.detach(move || std::fs::write(path, encoded).map_err(|error| (error.raw_os_error(), error.to_string())))
        .map_err(|error| output_error(error, output))
}

pub fn decode(data: &[u8], format: ImageFormat) -> Result<Image, DecodeError> {
    match format {
        ImageFormat::Dicom => dicom::prepare(data)?.decode(None, 8),
        ImageFormat::Jxl => decode_jxl(data),
        ImageFormat::Png => decode_png(data),
        ImageFormat::Jpeg => decode_jpeg(data),
        ImageFormat::Heif => decode_heif(data),
        ImageFormat::Pcx
        | ImageFormat::Sgi
        | ImageFormat::Xbm
        | ImageFormat::Xpm
        | ImageFormat::Fits
        | ImageFormat::Spider
        | ImageFormat::Pixar
        | ImageFormat::Msp
        | ImageFormat::Palm
        | ImageFormat::Sun => blanket_codec_extended::legacy::decode(data, format.as_str()).map_err(DecodeError::from),
        ImageFormat::Ppm | ImageFormat::Pam => decode_pnm(data),
        ImageFormat::Tga => decode_tga(data),
        ImageFormat::Dds => decode_dds(data),
        ImageFormat::Eps => decode_eps(data),
        ImageFormat::Qoi => decode_qoi(data),
        ImageFormat::Jpeg2000 => decode_jpeg2000(data),
        ImageFormat::Bmp => decode_bmp(data),
        ImageFormat::Gif => decode_gif(data).map_err(DecodeError::from),
        ImageFormat::Ico => decode_ico(data),
        ImageFormat::Pdf => Err("PDF is a write-only format".into()),
        ImageFormat::Svg => blanket_codec_svg::decode(data).map_err(DecodeError::with_source),
        ImageFormat::Avif => decode_avif(data),
        ImageFormat::Tiff => decode_tiff(data),
        ImageFormat::Exr => blanket_codec_exr::decode(data),
        ImageFormat::Webp => decode_webp(data),
    }
}

pub fn encode(image: &Image, format: ImageFormat, options: SaveOptions) -> PyResult<Vec<u8>> {
    check_backend(format, "encode")?;
    encode_inner(image, format, options).map_err(|error| blanket_codec_common::encode_error(error, format.as_str()))
}

fn encode_inner(image: &Image, format: ImageFormat, options: SaveOptions) -> PyResult<Vec<u8>> {
    if format == ImageFormat::Dicom {
        return Err(PyOSError::new_err("DICOM encoding is unsupported"));
    }
    if format == ImageFormat::Svg {
        return blanket_codec_svg::encode(image, options);
    }
    if format == ImageFormat::Exr {
        return blanket_codec_exr::encode(image, options.exr_sample_type);
    }
    if format == ImageFormat::Tiff {
        if options.tiff_big || options.tiff_tile_size.is_some() || options.tiff_predictor != 1 {
            return blanket_codec_tiff::encode_layout(image, options);
        }
        if options.tiff_compression != 0 {
            return blanket_codec_tiff::encode_compressed_tiff(image, options);
        }
    }
    if image.pixel_mode() == PixelMode::Lab {
        if format != ImageFormat::Tiff {
            return Err(PyOSError::new_err(format!("cannot write mode LAB as {}", format.as_str())));
        }
        return encode_lab_tiff(image);
    }
    if matches!(image.pixel_mode(), PixelMode::Cmyk | PixelMode::YCbCr) {
        match (image.pixel_mode(), format) {
            (_, ImageFormat::Jpeg) => return encode_jpeg_options(image, image.pixel_data()?, options),
            (PixelMode::Cmyk, ImageFormat::Tiff) => return encode_raw_tiff(image, image.pixel_data()?),
            (PixelMode::Cmyk, ImageFormat::Pdf) => return encode_pdf(image, image.pixel_data()?, options.pdf_dpi),
            _ => {}
        }
        return Err(PyOSError::new_err(format!("cannot write mode {} as {}", image.pixel_mode().as_str(), format.as_str())));
    }
    if image.pixel_mode().is_float() {
        if format != ImageFormat::Tiff {
            return Err(PyOSError::new_err(format!("cannot write mode F as {}", format.as_str())));
        }
        return encode_float_tiff(image);
    }
    if format == ImageFormat::Heif {
        return encode_heif(image, options);
    }
    if format == ImageFormat::Jpeg2000 {
        return encode_jpeg2000(image);
    }
    if image.bit_depth() > 8 {
        if matches!(format, ImageFormat::Ppm | ImageFormat::Pam) {
            let pnm = if format == ImageFormat::Pam { blanket_codec_extended::PnmFormat::Pam } else { blanket_codec_extended::PnmFormat::Ppm };
            return encode_wide_pnm(image, pnm);
        }
        return encode_wide(image, format, options);
    }
    let pixels = image.pixel_data()?;
    match format {
        ImageFormat::Pcx
        | ImageFormat::Sgi
        | ImageFormat::Xbm
        | ImageFormat::Xpm
        | ImageFormat::Fits
        | ImageFormat::Spider
        | ImageFormat::Pixar
        | ImageFormat::Msp
        | ImageFormat::Palm
        | ImageFormat::Sun => blanket_codec_extended::legacy::encode(image, pixels, format.as_str()).map_err(PyOSError::new_err),
        ImageFormat::Ppm | ImageFormat::Pam | ImageFormat::Tga | ImageFormat::Dds | ImageFormat::Eps | ImageFormat::Qoi => {
            encode_extended(image, pixels, format.as_str())
        }
        ImageFormat::Jpeg2000 => unreachable!(),
        ImageFormat::Dicom => unreachable!(),
        ImageFormat::Bmp => encode_bmp(image, pixels),
        ImageFormat::Gif => encode_gif(image, pixels),
        ImageFormat::Ico => encode_ico(image, pixels),
        ImageFormat::Pdf => encode_pdf(image, pixels, options.pdf_dpi),
        ImageFormat::Svg => unreachable!(),
        ImageFormat::Exr => unreachable!(),
        ImageFormat::Avif => encode_avif(image, pixels, options),
        ImageFormat::Heif => unreachable!(),
        ImageFormat::Tiff => encode_tiff(image, pixels),
        ImageFormat::Webp => encode_webp(image, pixels, options),
        ImageFormat::Png => encode_png(image, pixels, options.compress_level),
        ImageFormat::Jpeg => encode_jpeg_options(image, pixels, options),
        ImageFormat::Jxl => encode_jxl(image, pixels, options),
    }
}
fn is_avif(data: &[u8]) -> bool {
    ftyp_has_brand(data, |brand| matches!(brand, b"avif" | b"avis"))
}

fn ftyp_has_brand(data: &[u8], matches_brand: impl Fn(&[u8]) -> bool) -> bool {
    if data.get(4..8) != Some(b"ftyp") || data.len() < 16 {
        return false;
    }
    let size = u32::from_be_bytes(data[..4].try_into().unwrap()) as usize;
    if size < 16 || size > data.len() || !size.is_multiple_of(4) {
        return false;
    }
    std::iter::once(&data[8..12]).chain(data[16..size].as_chunks::<4>().0.iter().map(<[u8; 4]>::as_slice)).any(matches_brand)
}

fn is_heif(data: &[u8]) -> bool {
    ftyp_has_brand(data, |brand| matches!(brand, b"heic" | b"heix" | b"hevc" | b"hevx" | b"heim" | b"heis" | b"hevm" | b"hevs" | b"mif1" | b"msf1"))
}

fn encode_wide(image: &Image, format: ImageFormat, options: SaveOptions) -> PyResult<Vec<u8>> {
    let pixels = image.raw_data()?;
    if !matches!(format, ImageFormat::Png | ImageFormat::Tiff | ImageFormat::Jxl) {
        return Err(PyValueError::new_err(
            "high-bit-depth saving supports HEIF, PNG, TIFF, or JXL; convert to bit_depth=8 explicitly for this format",
        ));
    }
    if format == ImageFormat::Jxl {
        return PreparedJxl::new(image)?.encode(options);
    }
    match format {
        ImageFormat::Png => encode_wide_png(image, pixels, options),
        ImageFormat::Tiff => encode_wide_tiff(image),
        _ => unreachable!(),
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn format_lookup_handles_aliases_and_invalid_allowlist_entries() {
        assert_eq!(ImageFormat::lookup("Jpeg2000"), Some(ImageFormat::Jpeg2000));
        assert_eq!(ImageFormat::lookup("jpeg xl"), Some(ImageFormat::Jxl));
        assert_eq!(ImageFormat::lookup("pNg"), Some(ImageFormat::Png));
        assert_eq!(ImageFormat::lookup("invalid format"), None);
        assert_eq!(ImageFormat::lookup("pńg"), None);
    }

    #[test]
    fn decoder_adapters_preserve_native_causes() {
        use std::error::Error;

        for (format, data) in [
            (ImageFormat::Bmp, b"BM".as_slice()),
            (ImageFormat::Ppm, b"P6\n1 1\n255\n"),
            (ImageFormat::Tga, &[0; 18]),
            (ImageFormat::Dds, b"DDS "),
            (ImageFormat::Qoi, b"qoif"),
            (ImageFormat::Tiff, b"II*\0"),
            (ImageFormat::Avif, b""),
        ] {
            let error = decode(data, format).unwrap_err();
            assert!(error.source().is_some(), "{format:?}: {error}");
        }
    }

    #[test]
    fn svg_native_dispatch_preserves_pixels_and_format() {
        let format = ImageFormat::parse("svg").unwrap();
        assert_eq!(format, ImageFormat::Svg);
        assert_eq!(format.as_str(), "SVG");
        let image =
            decode(b"<svg xmlns='http://www.w3.org/2000/svg' width='1' height='1'><rect width='1' height='1' fill='red'/></svg>", format).unwrap();
        assert_eq!(image.format.as_deref(), Some("SVG"));
        assert_eq!(image.pixel_data().unwrap(), &[255, 0, 0, 255]);
        assert!(
            decode(b"<svg xmlns='http://www.w3.org/2000/svg' width='4097' height='1'/>", format)
                .err()
                .unwrap()
                .to_string()
                .contains("limit exceeded")
        );
    }

    #[test]
    fn binary_signatures_precede_legacy_text_hints_in_metadata() {
        let image = Image::from_pixels(17, 19, PixelMode::Rgb, vec![137; 17 * 19 * 3], None).unwrap();
        let xmp = b"<description>_width _height</description>";
        for format in [ImageFormat::Png, ImageFormat::Jpeg, ImageFormat::Jxl, ImageFormat::Tiff, ImageFormat::Webp] {
            let data = encode(&image, format, SaveOptions { effort: 1, ..Default::default() }).unwrap();
            let encoded = crate::metadata::encode_metadata(data, format.as_str(), &[], xmp, &[], &[]).unwrap();
            assert_eq!(ImageFormat::detect(&encoded), Some(format));
        }
        assert_eq!(
            ImageFormat::detect(b"#define example_width 1\n#define example_height 1\nstatic char example_bits[] = {0};"),
            Some(ImageFormat::Xbm)
        );
    }

    #[test]
    fn detects_avif_brands_before_generic_heif() {
        for data in [b"\0\0\0\x14ftypavif\0\0\0\0mif1".as_slice(), b"\0\0\0\x14ftypmif1\0\0\0\0avif", b"\0\0\0\x10ftypavis\0\0\0\0"] {
            assert_eq!(ImageFormat::detect(data), Some(ImageFormat::Avif));
        }
        assert_eq!(ImageFormat::detect(b"\0\0\0\x20ftypavif\0\0\0\0"), None);
        assert_eq!(ImageFormat::detect(b"\0\0\0\x10ftypxxxxavif"), None);
        assert_eq!(ImageFormat::detect(b"\0\0\0\x10ftypxxxx\0\0\0\0avif"), None);
    }

    #[test]
    fn detects_supported_signatures() {
        for (data, format) in [
            (b"P1\n".as_slice(), ImageFormat::Ppm),
            (b"P7\n", ImageFormat::Ppm),
            (b"qoif", ImageFormat::Qoi),
            (b"DDS ", ImageFormat::Dds),
            (b"%!PS-Adobe-3.0 EPSF-3.0", ImageFormat::Eps),
            (b"\0\0\0\x0cjP  \r\n\x87\n", ImageFormat::Jpeg2000),
            (b"\xff\x4f\xff\x51", ImageFormat::Jpeg2000),
        ] {
            assert_eq!(ImageFormat::detect(data), Some(format));
        }
        assert_eq!(ImageFormat::detect(PNG_SIGNATURE), Some(ImageFormat::Png));
        assert_eq!(ImageFormat::detect(&[0xff, 0xd8, 0xff]), Some(ImageFormat::Jpeg));
        assert_eq!(ImageFormat::detect(&[0xff, 0x0a]), Some(ImageFormat::Jxl));
        assert_eq!(ImageFormat::detect(b"not an image"), None);
        assert_eq!(ImageFormat::detect(b"\0\0\0\x14ftypxxxx\0\0\0\0heix"), Some(ImageFormat::Heif));
        assert_eq!(ImageFormat::detect(b"\0\0\0\x10ftypheic\0\0\0\0"), Some(ImageFormat::Heif));
        assert_eq!(ImageFormat::detect(b"\0\0\0\x20ftypheic\0\0\0\0"), None);
    }
}
