//! TIFF and BigTIFF chunk layout encoding.

use std::borrow::Cow;
use std::io::{Cursor, Seek, Write};

use blanket_codec_common::{CodecErrorKind, SaveOptions, codec_error, u16_bytes};
use blanket_core::{Image, PixelMode};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use tiff::encoder::{TiffEncoder, TiffKind};
use tiff::tags::Tag;
use zerocopy::IntoBytes;

const STRIP_TARGET_BYTES: usize = 1_000_000;
// Leave room for compression overhead under the decoder's chunk buffer limit.
const MAX_TILE_BYTES: usize = 64 * 1024 * 1024;

/// Encode a single TIFF page with explicit offset width, chunks, or prediction.
///
/// Returns an error for incompatible compression, sample formats, or tile dimensions.
pub fn encode_layout(image: &Image, options: SaveOptions) -> PyResult<Vec<u8>> {
    if image.width() == 0 || image.height() == 0 {
        return Err(PyValueError::new_err("cannot encode an empty image"));
    }
    match (options.tiff_predictor, options.tiff_compression) {
        (1, 0..=3) => {}
        (2 | 3, 1 | 2) => {}
        (2 | 3, _) => return Err(unsupported("TIFF predictors require LZW or Deflate compression")),
        _ => return Err(unsupported("unsupported TIFF predictor or compression")),
    }
    if options.tiff_tile_size.is_some() && options.tiff_compression == 3 {
        return Err(unsupported("JPEG TIFF compression requires a strip layout"));
    }
    match (options.tiff_predictor, image.pixel_mode().is_float()) {
        (2, true) => return Err(unsupported("horizontal TIFF prediction requires integer samples")),
        (3, false) => return Err(unsupported("floating-point TIFF prediction requires float samples")),
        _ => {}
    }

    let mut output = Cursor::new(Vec::new());
    if options.tiff_big {
        write_layout(&mut TiffEncoder::new_big(&mut output).map_err(codec_error)?, image, options)?;
    } else {
        write_layout(&mut TiffEncoder::new(&mut output).map_err(codec_error)?, image, options)?;
    }
    Ok(output.into_inner())
}

fn unsupported(message: &str) -> PyErr {
    CodecErrorKind::Unsupported.into_pyerr(message.into(), Some("TIFF"), "encode")
}

fn write_layout<W: Write + Seek, K: TiffKind>(encoder: &mut TiffEncoder<W, K>, image: &Image, options: SaveOptions) -> PyResult<()> {
    if options.tiff_compression == 3 {
        return write_jpeg_strip(encoder, image, options.quality);
    }
    let mode = image.pixel_mode();
    let photometric = match mode {
        PixelMode::One | PixelMode::L | PixelMode::F => 1_u16,
        PixelMode::Rgb | PixelMode::Rgba | PixelMode::RgbF | PixelMode::RgbaF => 2,
        PixelMode::Cmyk => 5,
        PixelMode::Lab => 8,
        _ => return Err(unsupported("unsupported image mode for TIFF layout")),
    };
    let channels = mode.channels();
    let sample_bytes = image.raw_bytes_per_pixel() / channels;
    let stride = channels * sample_bytes;
    let (width, height) = image.size();
    let tiled = options.tiff_tile_size.is_some();
    let (chunk_width, chunk_height) = if let Some((tw, th)) = options.tiff_tile_size {
        if tw == 0 || th == 0 || !tw.is_multiple_of(16) || !th.is_multiple_of(16) {
            return Err(PyValueError::new_err("TIFF tile dimensions must be positive multiples of 16"));
        }
        (tw, th)
    } else {
        let rows = STRIP_TARGET_BYTES.div_ceil(width as usize * stride) as u32;
        (width, rows.min(height))
    };
    let row_bytes = (chunk_width as usize).checked_mul(stride).ok_or_else(|| PyValueError::new_err("TIFF row is too large"))?;
    let chunk_bytes = row_bytes.checked_mul(chunk_height as usize).ok_or_else(|| PyValueError::new_err("TIFF chunk is too large"))?;
    if tiled && chunk_bytes > MAX_TILE_BYTES {
        return Err(CodecErrorKind::ResourceLimit.into_pyerr("TIFF tile exceeds 64 MiB of uncompressed samples".into(), Some("TIFF"), "encode"));
    }
    let source = image.raw_data()?;
    let samples;
    let floats;
    let lab;
    let source = if mode.is_float() {
        floats = super::float_samples(source);
        floats.as_bytes()
    } else if sample_bytes == 2 {
        samples = if image.bit_depth() == 16 {
            blanket_core::samples::view(image)?
        } else {
            Cow::Owned(blanket_convert_kernels::simd::normalize_u16(source, image.bit_depth()))
        };
        u16_bytes(&samples)
    } else if mode == PixelMode::Lab {
        lab = blanket_core::raster::lab_raw_bytes(source);
        &lab
    } else {
        source
    };

    let mut directory = encoder.image_directory().map_err(codec_error)?;
    for (tag, value) in [(Tag::ImageWidth, width), (Tag::ImageLength, height)] {
        directory.write_tag(tag, value).map_err(codec_error)?;
    }
    for (tag, value) in [
        (Tag::Compression, [1, 5, 8][usize::from(options.tiff_compression)]),
        (Tag::PhotometricInterpretation, photometric),
        (Tag::SamplesPerPixel, channels as u16),
        (Tag::PlanarConfiguration, 1),
        (Tag::Predictor, options.tiff_predictor),
    ] {
        directory.write_tag(tag, value).map_err(codec_error)?;
    }
    directory.write_tag(Tag::BitsPerSample, &[(sample_bytes * 8) as u16; 4][..channels]).map_err(codec_error)?;
    directory.write_tag(Tag::SampleFormat, &[if mode.is_float() { 3_u16 } else { 1 }; 4][..channels]).map_err(codec_error)?;
    if matches!(mode, PixelMode::Rgba | PixelMode::RgbaF) {
        directory.write_tag(Tag::ExtraSamples, 2_u16).map_err(codec_error)?;
    }
    let (offset_tag, count_tag) = if tiled {
        directory.write_tag(Tag::TileWidth, chunk_width).map_err(codec_error)?;
        directory.write_tag(Tag::TileLength, chunk_height).map_err(codec_error)?;
        (Tag::TileOffsets, Tag::TileByteCounts)
    } else {
        directory.write_tag(Tag::RowsPerStrip, chunk_height).map_err(codec_error)?;
        (Tag::StripOffsets, Tag::StripByteCounts)
    };

    let count = (width.div_ceil(chunk_width) as usize)
        .checked_mul(height.div_ceil(chunk_height) as usize)
        .ok_or_else(|| PyValueError::new_err("too many TIFF chunks"))?;
    let mut offsets = blanket_core::buffers::reserved(count)?;
    let mut counts = blanket_core::buffers::reserved(count)?;
    let mut chunk = blanket_core::raster::alloc_pixels(chunk_bytes)?;
    let mut shuffled = if options.tiff_predictor == 3 { blanket_core::raster::alloc_pixels(row_bytes)? } else { Vec::new() };
    // BigTIFF's out-of-line offset arrays and directory follow the aligned chunks.
    let alignment = if size_of::<K::OffsetType>() == 8 { 8 } else { 2 };
    for y in (0..height).step_by(chunk_height as usize) {
        for x in (0..width).step_by(chunk_width as usize) {
            let rows = chunk_height.min(height - y) as usize;
            let columns = chunk_width.min(width - x) as usize;
            let length = if tiled { chunk_bytes } else { rows * row_bytes };
            let block = &mut chunk[..length];
            for (row, output) in block.chunks_exact_mut(row_bytes).enumerate() {
                if row >= rows {
                    output.fill(0);
                    continue;
                }
                let start = (((y as usize + row) * width as usize) + x as usize) * stride;
                let copied = columns * stride;
                output[..copied].copy_from_slice(&source[start..start + copied]);
                output[copied..].fill(0);
                match options.tiff_predictor {
                    2 => horizontal_predict(output, channels, sample_bytes),
                    3 => float_predict(output, &mut shuffled, channels),
                    _ => {}
                }
            }
            let encoded =
                if options.tiff_compression == 0 { Cow::Borrowed(&*block) } else { Cow::Owned(compress_chunk(block, options.tiff_compression)?) };
            let offset = directory.write_data(encoded.as_ref()).map_err(codec_error)?;
            offsets.push(K::convert_offset(offset).map_err(codec_error)?);
            counts.push(K::convert_offset(encoded.len() as u64).map_err(codec_error)?);
            let padding = encoded.len().next_multiple_of(alignment) - encoded.len();
            if padding != 0 {
                directory.write_data(&[0_u8; 8][..padding]).map_err(codec_error)?;
            }
        }
    }
    directory.write_tag(offset_tag, K::convert_slice(&offsets)).map_err(codec_error)?;
    directory.write_tag(count_tag, K::convert_slice(&counts)).map_err(codec_error)?;
    directory.finish().map_err(codec_error)
}

fn horizontal_predict(row: &mut [u8], channels: usize, sample_bytes: usize) {
    if sample_bytes == 1 {
        for i in (channels..row.len()).rev() {
            row[i] = row[i].wrapping_sub(row[i - channels]);
        }
    } else {
        let samples = row.as_chunks_mut::<2>().0;
        for i in (channels..samples.len()).rev() {
            samples[i] = u16::from_ne_bytes(samples[i]).wrapping_sub(u16::from_ne_bytes(samples[i - channels])).to_ne_bytes();
        }
    }
}

fn float_predict(row: &mut [u8], shuffled: &mut [u8], channels: usize) {
    // TIFF float prediction groups sample bytes from most to least significant.
    let samples = row.as_chunks::<4>().0;
    for (plane, output) in shuffled.chunks_exact_mut(samples.len()).enumerate() {
        let byte = if cfg!(target_endian = "little") { 3 - plane } else { plane };
        for (output, sample) in output.iter_mut().zip(samples) {
            *output = sample[byte];
        }
    }
    for i in (channels..shuffled.len()).rev() {
        shuffled[i] = shuffled[i].wrapping_sub(shuffled[i - channels]);
    }
    row.copy_from_slice(shuffled);
}

pub(super) fn compress_chunk(chunk: &[u8], compression: u8) -> PyResult<Vec<u8>> {
    if compression == 1 {
        return weezl::encode::Encoder::with_tiff_size_switch(weezl::BitOrder::Msb, 8).encode(chunk).map_err(codec_error);
    }
    let mut output = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::new(6));
    output.write_all(chunk).map_err(codec_error)?;
    output.finish().map_err(codec_error)
}

pub(super) fn write_jpeg_strip<W: Write + Seek, K: TiffKind>(encoder: &mut TiffEncoder<W, K>, image: &Image, quality: u8) -> PyResult<()> {
    if image.bit_depth() != 8 || !matches!(image.pixel_mode(), PixelMode::L | PixelMode::Rgb) {
        return Err(unsupported("JPEG TIFF requires 8-bit L or RGB"));
    }
    let jpeg = blanket_codec_jpeg::encode_jpeg(image, image.pixel_data()?, quality)?;
    let mut directory = encoder.image_directory().map_err(codec_error)?;
    let offset = directory.write_data(jpeg.as_slice()).map_err(codec_error)?;
    if size_of::<K::OffsetType>() == 8 && !jpeg.len().is_multiple_of(8) {
        directory.write_data(&[0_u8; 8][..8 - jpeg.len() % 8]).map_err(codec_error)?;
    }
    let channels = image.pixel_mode().channels();
    for (tag, value) in [(Tag::ImageWidth, image.width()), (Tag::ImageLength, image.height()), (Tag::RowsPerStrip, image.height())] {
        directory.write_tag(tag, value).map_err(codec_error)?;
    }
    for (tag, value) in [(Tag::StripOffsets, offset), (Tag::StripByteCounts, jpeg.len() as u64)] {
        directory.write_tag(tag, K::convert_slice(&[K::convert_offset(value).map_err(codec_error)?])).map_err(codec_error)?;
    }
    directory.write_tag(Tag::BitsPerSample, &[8_u16; 3][..channels]).map_err(codec_error)?;
    directory.write_tag(Tag::Compression, 7_u16).map_err(codec_error)?;
    directory.write_tag(Tag::PhotometricInterpretation, if channels == 1 { 1_u16 } else { 6 }).map_err(codec_error)?;
    directory.write_tag(Tag::SamplesPerPixel, channels as u16).map_err(codec_error)?;
    directory.write_tag(Tag::PlanarConfiguration, 1_u16).map_err(codec_error)?;
    if channels == 3 {
        directory.write_tag(Tag::Unknown(530), &[2_u16, 2][..]).map_err(codec_error)?;
    }
    directory.finish().map_err(codec_error)
}
