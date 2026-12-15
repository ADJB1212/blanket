#![feature(portable_simd)]

use std::io::{Cursor, Write};

mod encode;
pub mod stream;

use blanket_codec_common::{DecodeError, SaveOptions, codec_error, decode_checkpoint, validate_dimensions};
use blanket_core::progress::Progress;
use blanket_core::{Image, PixelMode};
use pyo3::exceptions::{PyOSError, PyValueError};
use pyo3::prelude::*;

pub fn inspect(data: &[u8]) -> Result<blanket_codec_common::ImageHeader, String> {
    let mut decoder = png::Decoder::new(std::io::Cursor::new(data));
    let header = decoder.read_header_info().map_err(|e| e.to_string())?;
    let mode = match header.color_type {
        png::ColorType::Grayscale if header.bit_depth == png::BitDepth::One => "1",
        png::ColorType::Grayscale => "L",
        png::ColorType::GrayscaleAlpha => "LA",
        png::ColorType::Indexed => "P",
        png::ColorType::Rgb => "RGB",
        png::ColorType::Rgba => "RGBA",
    };
    blanket_codec_common::ImageHeader::new(header.width, header.height, mode, header.bit_depth as u8)
}

fn decoder(data: &[u8]) -> png::Decoder<Cursor<&[u8]>> {
    let mut decoder = png::Decoder::new(Cursor::new(data));
    // Public metadata parsing retains these chunks independently of the raster.
    decoder.set_ignore_text_chunk(true);
    decoder.set_ignore_iccp_chunk(true);
    decoder
}

pub fn encode_palette_png(image: &Image, compress_level: u8) -> PyResult<Vec<u8>> {
    let pixels = image.pixel_data()?;
    let (mode, palette) = image.palette().as_ref().ok_or_else(|| PyValueError::new_err("image has no palette"))?;
    if !matches!(mode, PixelMode::Rgb | PixelMode::Rgba) {
        return Err(PyValueError::new_err("unsupported PNG palette mode"));
    }
    let mut encoded = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut encoded, image.width(), image.height());
        encoder.set_color(png::ColorType::Indexed);
        encoder.set_depth(png::BitDepth::Eight);
        encoder.set_compression(match compress_level {
            0 => png::Compression::NoCompression,
            1..=3 => png::Compression::Fast,
            4..=6 => png::Compression::Balanced,
            _ => png::Compression::High,
        });
        let mut rgb = Vec::new();
        let mut alpha = Vec::new();
        for color in palette.chunks_exact(mode.channels()) {
            rgb.extend_from_slice(&color[..3]);
            if *mode == PixelMode::Rgba {
                alpha.push(color[3]);
            }
        }
        let entries = usize::from(pixels.iter().copied().max().unwrap_or(0)) + 1;
        rgb.resize(rgb.len().max(entries * 3), 0);
        encoder.set_palette(rgb);
        if !alpha.is_empty() {
            encoder.set_trns(alpha);
        }
        let mut writer = encoder.write_header().map_err(|e| PyOSError::new_err(e.to_string()))?;
        writer.write_image_data(pixels).map_err(|e| PyOSError::new_err(e.to_string()))?;
    }
    Ok(encoded)
}

/// Decode packed rows of non-interlaced, opaque 1-bit grayscale PNGs.
fn decode_bilevel_png(data: &[u8], progress: &Progress) -> Result<Option<Image>, DecodeError> {
    // IHDR bit depth, color type, and interlace method.
    if data.get(24..29).is_none_or(|header| header[0] != 1 || header[1] != 0 || header[4] != 0) {
        return Ok(None);
    }
    let mut decoder = decoder(data);
    decoder.set_transformations(png::Transformations::IDENTITY);
    let mut reader = decoder.read_info().map_err(|error| error.to_string())?;
    if reader.info().trns.is_some() {
        return Ok(None);
    }
    let (width, height) = reader.info().size();
    validate_dimensions(width, height)?;
    let mut packed = vec![0; reader.output_buffer_size().ok_or("image dimensions overflow addressable memory")?];
    if progress.enabled() {
        read_frame(&mut reader, &mut packed, progress)?;
    } else {
        reader.next_frame(&mut packed).map_err(|error| error.to_string())?;
    }
    let pixels = blanket_core::raster::unpack_bilevel(&packed, width as usize, height as usize);
    Image::from_pixels(width, height, PixelMode::One, pixels, Some("PNG".into())).map(Some).map_err(DecodeError::with_diagnostic_source)
}

pub fn encode_png(image: &Image, pixels: &[u8], compress_level: u8) -> PyResult<Vec<u8>> {
    validate_encode_input(image, pixels)?;
    encode::encode(image, pixels, compress_level)
}

pub fn encode_png_to(image: &Image, pixels: &[u8], compress_level: u8, output: impl Write) -> PyResult<()> {
    validate_encode_input(image, pixels)?;
    encode::encode_to(image, pixels, compress_level, output)
}

fn validate_encode_input(image: &Image, pixels: &[u8]) -> PyResult<()> {
    if !matches!(image.pixel_mode(), PixelMode::One | PixelMode::L | PixelMode::La | PixelMode::Rgb | PixelMode::Rgba) {
        return Err(PyValueError::new_err("unsupported PNG mode"));
    }
    let length = (image.width() as usize).checked_mul(image.height() as usize).and_then(|n| n.checked_mul(image.pixel_mode().channels()));
    if length != Some(pixels.len()) {
        return Err(PyValueError::new_err("invalid PNG input buffer"));
    }
    Ok(())
}

pub fn encode_one_png(image: &Image, compress_level: u8) -> PyResult<Vec<u8>> {
    let width = image.width() as usize;
    let packed = blanket_core::raster::pack_bilevel(image.pixel_data()?, width, image.height() as usize);
    let mut output = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut output, image.width(), image.height());
        encoder.set_color(png::ColorType::Grayscale);
        encoder.set_depth(png::BitDepth::One);
        encoder.set_compression(match compress_level {
            0 => png::Compression::NoCompression,
            1..=3 => png::Compression::Fast,
            4..=6 => png::Compression::Balanced,
            _ => png::Compression::High,
        });
        encoder.set_filter(png::Filter::NoFilter);
        encoder.write_header().map_err(codec_error)?.write_image_data(&packed).map_err(codec_error)?;
    }
    Ok(output)
}

pub fn decode_png(data: &[u8]) -> Result<Image, DecodeError> {
    decode_png_with_progress(data, &Progress::default())
}

fn unpack_indices<const N: usize>(packed: &[u8], width: usize, stride: usize) -> Vec<u8> {
    // PNG stores the leftmost index in the most significant bits.
    let table = const {
        let bits = 8 / N;
        let mut table = [[0u8; N]; 256];
        let mut byte = 0;
        while byte < 256 {
            let mut i = 0;
            while i < N {
                table[byte][i] = ((byte >> ((N - 1 - i) * bits)) & ((1 << bits) - 1)) as u8;
                i += 1;
            }
            byte += 1;
        }
        table
    };
    let mut pixels = vec![0; width * (packed.len() / stride)];
    for (src, dst) in packed.chunks_exact(stride).zip(pixels.chunks_exact_mut(width)) {
        let (groups, tail) = dst.as_chunks_mut::<N>();
        for (&byte, group) in src.iter().zip(groups.iter_mut()) {
            *group = table[byte as usize];
        }
        if !tail.is_empty() {
            tail.copy_from_slice(&table[src[groups.len()] as usize][..tail.len()]);
        }
    }
    pixels
}

fn decode_png_with_progress(data: &[u8], progress: &Progress) -> Result<Image, DecodeError> {
    if let Some(image) = decode_bilevel_png(data, progress)? {
        return Ok(image);
    }
    let mut decoder = decoder(data);
    let header = decoder.read_header_info().map_err(DecodeError::with_diagnostic_source)?;
    validate_dimensions(header.width, header.height)?;
    if header.color_type == png::ColorType::Indexed {
        return decode_indexed(decoder.read_info().map_err(DecodeError::with_diagnostic_source)?, progress);
    }
    let bilevel = header.color_type == png::ColorType::Grayscale && header.bit_depth == png::BitDepth::One;
    decoder.set_transformations(png::Transformations::EXPAND);
    let reader = decoder.read_info().map_err(DecodeError::with_diagnostic_source)?;
    decode_png_reader(reader, bilevel, progress)
}

fn decode_indexed(mut reader: png::Reader<Cursor<&[u8]>>, progress: &Progress) -> Result<Image, DecodeError> {
    validate_dimensions(reader.info().width, reader.info().height)?;
    let palette = reader.info().palette.as_deref().ok_or("missing PNG palette")?.to_vec();
    let mut packed = vec![0; reader.output_buffer_size().ok_or("image dimensions overflow addressable memory")?];
    let frame = read_frame(&mut reader, &mut packed, progress)?;
    packed.truncate(frame.buffer_size());
    let width = frame.width as usize;
    let pixels = match frame.bit_depth {
        png::BitDepth::One => unpack_indices::<8>(&packed, width, frame.line_size),
        png::BitDepth::Two => unpack_indices::<4>(&packed, width, frame.line_size),
        png::BitDepth::Four => unpack_indices::<2>(&packed, width, frame.line_size),
        png::BitDepth::Eight => packed,
        png::BitDepth::Sixteen => return Err("invalid indexed PNG depth".into()),
    };
    let mut image =
        Image::from_pixels(frame.width, frame.height, PixelMode::L, pixels, Some("PNG".into())).map_err(DecodeError::with_diagnostic_source)?;
    image.set_palette_data(Some((PixelMode::Rgb, palette))).map_err(DecodeError::with_diagnostic_source)?;
    Ok(image)
}

fn read_frame(reader: &mut png::Reader<Cursor<&[u8]>>, pixels: &mut [u8], progress: &Progress) -> Result<png::OutputInfo, DecodeError> {
    if !progress.enabled() {
        return reader.next_frame(pixels).map_err(DecodeError::with_diagnostic_source);
    }
    let info = reader.info();
    let (width, height) = info.frame_control.map_or((info.width, info.height), |frame| (frame.width, frame.height));
    let (color_type, bit_depth) = reader.output_color_type();
    let line_size = reader.output_line_size(width).ok_or("PNG row size overflow")?;
    let bits_per_pixel = color_type.samples() as u8 * bit_depth as u8;
    let mut rows = 0;
    while let Some(row) = reader.next_interlaced_row().map_err(DecodeError::with_diagnostic_source)? {
        if let png::InterlaceInfo::Adam7(pass) = row.interlace() {
            png::expand_interlaced_row(pixels, line_size, row.data(), pass, bits_per_pixel);
        } else {
            pixels[rows * line_size..][..line_size].copy_from_slice(row.data());
        }
        rows += 1;
        if rows % 16 == 0 {
            decode_checkpoint(progress)?;
        }
    }
    if rows % 16 != 0 {
        decode_checkpoint(progress)?;
    }
    Ok(png::OutputInfo { width, height, color_type, bit_depth, line_size })
}

fn decode_png_reader(mut reader: png::Reader<Cursor<&[u8]>>, bilevel: bool, progress: &Progress) -> Result<Image, DecodeError> {
    let (width, height) = reader.info().size();
    validate_dimensions(width, height)?;
    let mut pixels = vec![0; reader.output_buffer_size().ok_or("image dimensions overflow addressable memory")?];
    let frame = read_frame(&mut reader, &mut pixels, progress)?;
    pixels.truncate(frame.buffer_size());
    let mode = match frame.color_type {
        png::ColorType::Grayscale if bilevel => PixelMode::One,
        png::ColorType::Grayscale => PixelMode::L,
        png::ColorType::GrayscaleAlpha if frame.bit_depth == png::BitDepth::Eight => PixelMode::La,
        png::ColorType::GrayscaleAlpha | png::ColorType::Rgba => PixelMode::Rgba,
        png::ColorType::Rgb => PixelMode::Rgb,
        png::ColorType::Indexed => return Err("unexpanded PNG palette".into()),
    };
    if frame.bit_depth == png::BitDepth::Sixteen {
        let info = reader.info();
        let depth = info
            .sbit
            .as_deref()
            .filter(|bits| {
                info.color_type != png::ColorType::GrayscaleAlpha
                    && bits.len() == info.color_type.samples()
                    && matches!(bits[0], 10 | 12)
                    && bits.iter().all(|&b| b == bits[0])
            })
            .map_or(16, |bits| bits[0]);
        if frame.color_type == png::ColorType::GrayscaleAlpha {
            pixels = if depth == 16 {
                blanket_codec_common::expand_gray_alpha::<true, true>(&pixels)?
            } else {
                blanket_convert_kernels::simd::samples_from_be16(&mut pixels, depth);
                blanket_codec_common::expand_gray_alpha::<true, false>(&pixels)?
            };
        } else {
            blanket_convert_kernels::simd::samples_from_be16(&mut pixels, depth);
        }
        return Image::from_sample_bytes(frame.width, frame.height, mode, pixels, depth, Some("PNG".into()))
            .map_err(DecodeError::with_diagnostic_source);
    }
    Image::from_pixels(frame.width, frame.height, mode, pixels, Some("PNG".into())).map_err(DecodeError::with_diagnostic_source)
}

pub fn encode_wide_png(image: &Image, pixels: &[u8], options: SaveOptions) -> PyResult<Vec<u8>> {
    let mut output = Vec::new();
    {
        let mut info = png::Info::with_size(image.width(), image.height());
        info.bit_depth = png::BitDepth::Sixteen;
        info.color_type = match image.pixel_mode() {
            PixelMode::L => png::ColorType::Grayscale,
            PixelMode::Rgb => png::ColorType::Rgb,
            PixelMode::Rgba => png::ColorType::Rgba,
            _ => return Err(PyValueError::new_err("unsupported high-bit-depth mode")),
        };
        let mut encoder = png::Encoder::with_info(&mut output, info).map_err(codec_error)?;
        encoder.set_filter(png::Filter::Sub);
        encoder.set_deflate_compression(if options.compress_level == 0 {
            png::DeflateCompression::NoCompression
        } else {
            png::DeflateCompression::Level(options.compress_level)
        });
        let mut writer = encoder.write_header().map_err(codec_error)?;
        writer.write_chunk(png::chunk::sBIT, &[image.bit_depth(); 4][..image.pixel_mode().channels()]).map_err(codec_error)?;
        let mut stream = writer.stream_writer_with_size(128 * 1024).map_err(codec_error)?;
        let stride = image.width() as usize * image.pixel_mode().channels() * 2;
        let mut samples = vec![0; stride];
        for row in pixels.chunks_exact(stride) {
            blanket_convert_kernels::simd::samples_to_be16(row, &mut samples, image.bit_depth());
            stream.write_all(&samples).map_err(codec_error)?;
        }
        stream.finish().map_err(codec_error)?;
        writer.finish().map_err(codec_error)?;
    }
    Ok(output)
}
mod sequence;
pub use sequence::{decode_frame, decode_frames, decode_sequence, encode_sequence, encode_sequence_regions, frame_delay, index_sequence};
