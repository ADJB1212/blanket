use std::borrow::Cow;
use std::io::{self, BufReader, Cursor, Read, Seek, SeekFrom};

use blanket_codec_common::{
    CodecErrorKind, DecodeError, SaveOptions, codec_error, decode_checkpoint, u16_bytes, validate_dimensions, validate_frame_budget,
};
use blanket_codec_image::{LumaMode, color_type, decode_pixels};
use blanket_core::progress::Progress;
use blanket_core::{Image, PixelMode};
use image::{ExtendedColorType, ImageEncoder, ImageFormat as RustFormat};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;
#[cfg(target_endian = "little")]
use zerocopy::FromBytes;

mod layout;

pub use layout::encode_layout;

pub fn decode_region(data: &[u8], bounds: (u32, u32, u32, u32)) -> Result<Option<Image>, String> {
    decode_region_with_progress(data, bounds, &Progress::default()).map_err(String::from)
}

pub fn decode_region_with_progress(data: &[u8], bounds: (u32, u32, u32, u32), progress: &Progress) -> Result<Option<Image>, DecodeError> {
    use tiff::tags::Tag;
    let mut decoder = tiff::decoder::Decoder::new(Cursor::new(data)).map_err(DecodeError::with_diagnostic_source)?;
    if decoder.get_tag_u32(Tag::Orientation).is_ok_and(|value| (2..=8).contains(&value)) {
        return Ok(None);
    }
    let (width, height) = decoder.dimensions().map_err(DecodeError::with_diagnostic_source)?;
    validate_dimensions(width, height)?;
    let (left, top, right, bottom) = bounds;
    if left >= right || top >= bottom || right > width || bottom > height {
        return Err("region must be a nonempty rectangle inside the image".into());
    }
    if decoder.get_tag_u32(Tag::PlanarConfiguration).unwrap_or(1) != 1
        || decoder.get_tag_u32(Tag::PhotometricInterpretation).is_ok_and(|v| !matches!(v, 1 | 2))
        || decoder.get_tag_u16_vec(Tag::SampleFormat).is_ok_and(|v| v.iter().any(|&f| f != 1))
        || decoder.get_tag_u16_vec(Tag::ExtraSamples).is_ok_and(|v| v.contains(&1))
    {
        return Ok(None);
    }
    let (mode, depth) = match decoder.colortype().map_err(DecodeError::with_diagnostic_source)? {
        tiff::ColorType::Gray(8) => (PixelMode::L, 8),
        tiff::ColorType::Gray(16) => (PixelMode::I16, 16),
        tiff::ColorType::RGB(d @ (8 | 16)) => (PixelMode::Rgb, d),
        tiff::ColorType::RGBA(d @ (8 | 16)) => (PixelMode::Rgba, d),
        _ => return Ok(None),
    };
    let (cw, ch) = decoder.chunk_dimensions();
    if cw == 0 || ch == 0 {
        return Err("invalid TIFF chunk dimensions".into());
    }
    let across = width.div_ceil(cw);
    let stride = mode.channels() * (depth as usize / 8);
    let ow = (right - left) as usize;
    decode_checkpoint(progress)?;
    let mut pixels = blanket_core::raster::alloc_pixels(ow * (bottom - top) as usize * stride)
        .map_err(|error| DecodeError::with_source(error).with_kind(CodecErrorKind::ResourceLimit))?;
    for cy in top / ch..=(bottom - 1) / ch {
        for cx in left / cw..=(right - 1) / cw {
            let index = cy * across + cx;
            let decoded = decoder
                .read_chunk(index)
                .map_err(|error| DecodeError::with_diagnostic_source(error).with_context(format_args!("TIFF chunk {index}")))?;
            let byte_count = match &decoded {
                tiff::decoder::DecodingResult::U8(v) => v.len(),
                tiff::decoder::DecodingResult::U16(v) => v.len() * 2,
                _ => return Err("unexpected TIFF sample type".into()),
            };
            let (w, h) = decoder.chunk_data_dimensions(index);
            if byte_count != w as usize * h as usize * stride {
                return Err("invalid TIFF chunk sample count".into());
            }
            let x0 = left.max(cx * cw);
            let x1 = right.min(cx * cw + w);
            for y in top.max(cy * ch)..bottom.min(cy * ch + h) {
                let src = ((y - cy * ch) as usize * w as usize + (x0 - cx * cw) as usize) * stride;
                let dst = ((y - top) as usize * ow + (x0 - left) as usize) * stride;
                let len = (x1 - x0) as usize * stride;
                let output = &mut pixels[dst..dst + len];
                match &decoded {
                    tiff::decoder::DecodingResult::U8(bytes) => output.copy_from_slice(&bytes[src..src + len]),
                    tiff::decoder::DecodingResult::U16(values) => {
                        for (bytes, value) in output.as_chunks_mut::<2>().0.iter_mut().zip(&values[src / 2..(src + len) / 2]) {
                            *bytes = value.to_le_bytes();
                        }
                    }
                    _ => unreachable!("validated TIFF sample type"),
                }
            }
            decode_checkpoint(progress)?;
        }
    }
    let result = if depth == 8 {
        Image::from_pixels(right - left, bottom - top, mode, pixels, Some("TIFF".into()))
    } else if mode == PixelMode::I16 {
        Image::from_integer_bytes(right - left, bottom - top, mode, pixels).map(|mut image| {
            image.format = Some("TIFF".into());
            image
        })
    } else {
        Image::from_sample_bytes(right - left, bottom - top, mode, pixels, depth, Some("TIFF".into()))
    };
    result.map(Some).map_err(DecodeError::with_source)
}

pub fn inspect(data: &[u8]) -> Result<blanket_codec_common::ImageHeader, String> {
    use tiff::tags::Tag;
    let mut decoder = tiff::decoder::Decoder::new(Cursor::new(data)).map_err(|e| e.to_string())?;
    let (mut width, mut height) = decoder.dimensions().map_err(|e| e.to_string())?;
    if decoder.get_tag_u32(Tag::Orientation).is_ok_and(|value| (5..=8).contains(&value)) {
        std::mem::swap(&mut width, &mut height);
    }
    let bits = decoder.get_tag_u16_vec(Tag::BitsPerSample).unwrap_or_else(|_| vec![1]);
    let depth = *bits.first().ok_or("missing TIFF sample depth")?;
    if bits.iter().any(|&b| b != depth) {
        return Err("mixed TIFF sample depths".into());
    }
    let channels = decoder.get_tag_u32(Tag::SamplesPerPixel).unwrap_or(1);
    let photo = decoder.get_tag_u32(Tag::PhotometricInterpretation).map_err(|e| e.to_string())?;
    let sample_format = decoder.get_tag_u16_vec(Tag::SampleFormat).unwrap_or_else(|_| vec![1]);
    let sample_format = *sample_format.first().ok_or("missing TIFF sample format")?;
    let mode = match (photo, channels, depth, sample_format) {
        (0 | 1, 1, 1, _) => "1",
        (0 | 1, 1, 32 | 64, 3) => "F",
        (2, 3, 32, 3) => "RGB;F",
        (2, 4, 32, 3) => "RGBA;F",
        (0 | 1, 1, 32, _) => "I",
        (0 | 1, 1, 16, 1) => "I;16",
        (0 | 1, 1, _, _) => "L",
        (0 | 1, 2, _, _) => "LA",
        (2 | 6, 3, _, _) => "RGB",
        (2, 4, _, _) => "RGBA",
        (3, 1, _, _) => "P",
        (5, 4, _, _) => "CMYK",
        (8 | 9, 3, _, _) => "LAB",
        _ => return Err("unsupported TIFF header layout".into()),
    };
    blanket_codec_common::ImageHeader::new(width, height, mode, depth.try_into().map_err(|_| "invalid TIFF depth")?)
}

fn decode_special_tiff(
    data: &[u8], decoder: &mut tiff::decoder::Decoder<impl Read + Seek>, progress: &Progress,
) -> Result<Option<Image>, DecodeError> {
    let photometric = decoder.get_tag_u32(tiff::tags::Tag::PhotometricInterpretation).ok();
    if decoder.get_tag_u32(tiff::tags::Tag::Compression).ok() == Some(7) {
        return decode_jpeg_tiff(data, decoder, progress).map(Some);
    }
    if matches!(photometric, Some(8 | 9)) {
        let signed = photometric == Some(8);
        // Decode LAB as raw three-channel samples; the TIFF crate cannot read LAB buffers.
        let directory = current_directory(decoder)?;
        let mut reader = PageReader::new(data, directory)?;
        reader.photometric = Some(lab_photometric_patch(data, directory)?);
        let mut decoder = tiff::decoder::Decoder::new(reader).map_err(DecodeError::with_diagnostic_source)?;
        if decoder.colortype().map_err(|error| error.to_string())? != tiff::ColorType::RGB(8) {
            return Err("only 8-bit LAB TIFF images are supported".into());
        }
        let (width, height) = decoder.dimensions().map_err(|error| error.to_string())?;
        validate_dimensions(width, height)?;
        let tiff::decoder::DecodingResult::U8(pixels) = decoder.read_image().map_err(|error| error.to_string())? else {
            return Err("invalid LAB TIFF samples".into());
        };
        let pixels = if signed { blanket_core::raster::lab_raw_bytes(&pixels) } else { pixels };
        return Image::from_pixels(width, height, PixelMode::Lab, pixels, Some("TIFF".into())).map(Some).map_err(|error| error.to_string().into());
    }
    if decoder.colortype().ok() == Some(tiff::ColorType::CMYK(8)) {
        let (width, height) = decoder.dimensions().map_err(|error| error.to_string())?;
        validate_dimensions(width, height)?;
        let tiff::decoder::DecodingResult::U8(pixels) = decoder.read_image().map_err(|error| error.to_string())? else {
            return Err("invalid CMYK TIFF samples".into());
        };
        return Image::from_pixels(width, height, PixelMode::Cmyk, pixels, Some("TIFF".into())).map(Some).map_err(|error| error.to_string().into());
    }
    if !progress.enabled()
        && decoder.get_tag_u32(tiff::tags::Tag::Compression).ok() == Some(5)
        && let Some(image) = decode_lzw_strips(data, decoder)?
    {
        return Ok(Some(image));
    }
    if let Some(image) = decode_direct_tiff(decoder, progress)? {
        return Ok(Some(image));
    }
    let mode = match decoder.colortype().ok() {
        Some(tiff::ColorType::Gray(32)) => PixelMode::F,
        Some(tiff::ColorType::RGB(32)) => PixelMode::RgbF,
        Some(tiff::ColorType::RGBA(32)) => PixelMode::RgbaF,
        _ => return Ok(None),
    };
    let (width, height) = decoder.dimensions().map_err(|error| error.to_string())?;
    validate_dimensions(width, height)?;
    let tiff::decoder::DecodingResult::F32(values) = decoder.read_image().map_err(|error| error.to_string())? else {
        return Ok(None);
    };
    let mut image = Image::from_color_float_bytes(width, height, mode, values.into_iter().flat_map(f32::to_le_bytes).collect())
        .map_err(|error| error.to_string())?;
    image.format = Some("TIFF".to_owned());
    Ok(Some(image))
}

fn decode_direct_tiff(decoder: &mut tiff::decoder::Decoder<impl Read + Seek>, progress: &Progress) -> Result<Option<Image>, DecodeError> {
    use tiff::tags::SampleFormat;

    let (mode, depth) = match decoder.colortype().map_err(|error| error.to_string())? {
        tiff::ColorType::Gray(depth @ (8 | 16)) => (PixelMode::L, depth),
        tiff::ColorType::GrayA(8) => (PixelMode::La, 8),
        tiff::ColorType::RGB(depth @ (8 | 16)) => (PixelMode::Rgb, depth),
        tiff::ColorType::RGBA(depth @ (8 | 16)) => (PixelMode::Rgba, depth),
        tiff::ColorType::Gray(32) => (PixelMode::F, 32),
        tiff::ColorType::RGB(32) => (PixelMode::RgbF, 32),
        tiff::ColorType::RGBA(32) => (PixelMode::RgbaF, 32),
        _ => return Ok(None),
    };
    let layout = decoder.image_buffer_layout().map_err(|error| error.to_string())?;
    let sample_format = if mode.is_float() { SampleFormat::IEEEFP } else { SampleFormat::Uint };
    if layout.planes != 1 || layout.sample_format != sample_format {
        return Ok(None);
    }
    let (width, height) = decoder.dimensions().map_err(|error| error.to_string())?;
    validate_dimensions(width, height)?;
    let sample_bytes = usize::from(depth / 8);
    let length = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(mode.channels() * sample_bytes))
        .ok_or("TIFF image buffer size overflow")?;
    if layout.complete_len != length {
        return Err("invalid TIFF image buffer layout".into());
    }
    let limit = if mode.is_float() {
        tiff::decoder::Limits::default().decoding_buffer_size as u64
    } else {
        image::Limits::default().max_alloc.unwrap_or(u64::MAX)
    };
    if length as u64 > limit {
        return Err("TIFF decoding buffer limit exceeded".into());
    }
    let mut pixels = blanket_core::buffers::buffer((width, height), mode.channels() * sample_bytes).map_err(|error| error.to_string())?;
    if progress.enabled() {
        read_chunks(decoder, &mut pixels, (width, height), mode.channels() * sample_bytes, progress)?;
    } else {
        decoder.read_image_bytes(&mut pixels).map_err(|error| error.to_string())?;
    }
    if cfg!(target_endian = "big") && sample_bytes > 1 {
        for sample in pixels.chunks_exact_mut(sample_bytes) {
            sample.reverse();
        }
    }
    let image = if mode.is_float() {
        Image::from_color_float_bytes(width, height, mode, pixels).map(|mut image| {
            image.format = Some("TIFF".into());
            image
        })
    } else if depth == 8 {
        Image::from_pixels(width, height, mode, pixels, Some("TIFF".into()))
    } else {
        Image::from_sample_bytes(width, height, mode, pixels, depth, Some("TIFF".into()))
    };
    image.map(Some).map_err(|error| error.to_string().into())
}

fn read_chunks(
    decoder: &mut tiff::decoder::Decoder<impl Read + Seek>, pixels: &mut [u8], (width, height): (u32, u32), stride: usize, progress: &Progress,
) -> Result<(), DecodeError> {
    let (cw, ch) = decoder.chunk_dimensions();
    if cw == 0 || ch == 0 {
        return Err("invalid TIFF chunk dimensions".into());
    }
    let across = width.div_ceil(cw);
    let count = across * height.div_ceil(ch);
    let mut tile = Vec::new();
    for index in 0..count {
        let x = index % across * cw;
        let y = index / across * ch;
        let (w, h) = decoder.chunk_data_dimensions(index);
        if w != cw.min(width - x) || h != ch.min(height - y) {
            return Err("invalid TIFF chunk dimensions".into());
        }
        let row_bytes = w as usize * stride;
        let offset = (y as usize * width as usize + x as usize) * stride;
        if w == width {
            decoder.read_chunk_bytes(index, &mut pixels[offset..][..row_bytes * h as usize]).map_err(DecodeError::with_diagnostic_source)?;
        } else {
            tile.resize(row_bytes * h as usize, 0);
            decoder.read_chunk_bytes(index, &mut tile).map_err(DecodeError::with_diagnostic_source)?;
            for (row, source) in tile.chunks_exact(row_bytes).enumerate() {
                let offset = offset + row * width as usize * stride;
                pixels[offset..][..row_bytes].copy_from_slice(source);
            }
        }
        decode_checkpoint(progress)?;
    }
    Ok(())
}

fn decode_lzw_strips(data: &[u8], decoder: &mut tiff::decoder::Decoder<impl Read + Seek>) -> Result<Option<Image>, String> {
    use tiff::tags::Tag;

    let mode = match decoder.colortype().map_err(|e| e.to_string())? {
        tiff::ColorType::Gray(8) => PixelMode::L,
        tiff::ColorType::RGB(8) => PixelMode::Rgb,
        tiff::ColorType::RGBA(8) => PixelMode::Rgba,
        _ => return Ok(None),
    };
    if decoder.get_tag_u32(Tag::PlanarConfiguration).unwrap_or(1) != 1 || decoder.get_tag_u32(Tag::TileWidth).is_ok() {
        return Ok(None);
    }
    let (width, height) = decoder.dimensions().map_err(|e| e.to_string())?;
    validate_dimensions(width, height)?;
    let rows = decoder.get_tag_u32(Tag::RowsPerStrip).unwrap_or(height).min(height);
    if width == 0 || rows == 0 {
        return Ok(None);
    }
    let stride = width as usize * mode.channels();
    let length = stride * height as usize;
    if !blanket_core::parallel::should_parallel(length, stride * rows as usize, 256 * 1024) {
        return Ok(None);
    }
    if decoder.strip_count().map_err(|e| e.to_string())? != height.div_ceil(rows) {
        return Err("invalid TIFF strip count".into());
    }
    let directory = current_directory(decoder).map_err(String::from)?;
    let mut pixels = vec![0; length];
    let strips_per_worker = height.div_ceil(rows).div_ceil(rayon::current_num_threads() as u32) as usize;
    pixels.par_chunks_mut(stride * rows as usize * strips_per_worker).enumerate().try_for_each(|(index, output)| {
        let reader = PageReader::new(data, directory).map_err(String::from)?;
        let mut decoder = tiff::decoder::Decoder::new(reader).map_err(|e| e.to_string())?;
        for (strip, output) in output.chunks_mut(stride * rows as usize).enumerate() {
            decoder.read_chunk_bytes((index * strips_per_worker + strip) as u32, output).map_err(|e| e.to_string())?;
        }
        Ok::<_, String>(())
    })?;
    Image::from_pixels(width, height, mode, pixels, Some("TIFF".into())).map(Some).map_err(|e| e.to_string())
}

fn decode_jpeg_tiff(data: &[u8], decoder: &mut tiff::decoder::Decoder<impl Read + Seek>, progress: &Progress) -> Result<Image, DecodeError> {
    use tiff::tags::Tag;

    let (width, height) = decoder.dimensions().map_err(|e| e.to_string())?;
    validate_dimensions(width, height)?;
    if width == 0 || height == 0 || decoder.get_tag_u32(Tag::PlanarConfiguration).unwrap_or(1) != 1 {
        return Err("unsupported JPEG TIFF layout".into());
    }
    let samples = decoder.get_tag_u32(Tag::SamplesPerPixel).unwrap_or(1);
    let mode = match samples {
        1 => PixelMode::L,
        3 => PixelMode::Rgb,
        _ => return Err("unsupported JPEG TIFF channels".into()),
    };
    if decoder.get_tag_u16_vec(Tag::BitsPerSample).map_err(|e| e.to_string())?.iter().any(|&v| v != 8) {
        return Err("JPEG TIFF requires 8-bit samples".into());
    }
    let tiled = decoder.get_tag_u32(Tag::TileWidth).is_ok();
    let (chunk_width, chunk_height) = if tiled {
        (decoder.get_tag_u32(Tag::TileWidth).map_err(|e| e.to_string())?, decoder.get_tag_u32(Tag::TileLength).map_err(|e| e.to_string())?)
    } else {
        (width, decoder.get_tag_u32(Tag::RowsPerStrip).unwrap_or(height).min(height))
    };
    if chunk_width == 0 || chunk_height == 0 {
        return Err("invalid JPEG TIFF chunk size".into());
    }
    let across = width.div_ceil(chunk_width);
    let count = across.checked_mul(height.div_ceil(chunk_height)).ok_or("invalid JPEG TIFF chunk count")?;
    let offsets = decoder.get_tag_u64_vec(if tiled { Tag::TileOffsets } else { Tag::StripOffsets }).map_err(|e| e.to_string())?;
    let lengths = decoder.get_tag_u64_vec(if tiled { Tag::TileByteCounts } else { Tag::StripByteCounts }).map_err(|e| e.to_string())?;
    if offsets.len() != count as usize || lengths.len() != offsets.len() {
        return Err("invalid JPEG TIFF chunk table".into());
    }
    let tables = decoder.get_tag_u8_vec(Tag::JPEGTables).unwrap_or_default();
    if !tables.is_empty() && (!tables.starts_with(b"\xff\xd8") || !tables.ends_with(b"\xff\xd9")) {
        return Err("invalid TIFF JPEG tables".into());
    }
    let photometric = decoder.get_tag_u32(Tag::PhotometricInterpretation).ok();
    // An Adobe marker with no transform keeps unmarked streams from being read as YCbCr.
    const RGB_MARKER: &[u8] = b"\xff\xee\0\x0eAdobe\0\x64\0\0\0\0\0";
    let stored_rgb = mode == PixelMode::Rgb && photometric == Some(2);
    let channels = mode.channels();
    let mut pixels = vec![0; width as usize * height as usize * channels];
    for (index, (&offset, &length)) in offsets.iter().zip(&lengths).enumerate() {
        let start = usize::try_from(offset).map_err(|_| "invalid JPEG TIFF offset")?;
        let end = usize::try_from(offset.checked_add(length).ok_or("invalid JPEG TIFF length")?).map_err(|_| "invalid JPEG TIFF length")?;
        let source = data.get(start..end).ok_or("truncated JPEG TIFF chunk")?;
        let combined;
        let jpeg = if tables.is_empty() && !stored_rgb {
            source
        } else {
            let marker = if stored_rgb { RGB_MARKER } else { &[] };
            let tables = if tables.is_empty() { &[] } else { &tables[2..tables.len() - 2] };
            combined = [b"\xff\xd8", marker, tables, source.strip_prefix(b"\xff\xd8").unwrap_or(source)].concat();
            &combined
        };
        let decoded = blanket_codec_jpeg::decode_jpeg(jpeg)?;
        let x = (index as u32 % across) * chunk_width;
        let y = (index as u32 / across) * chunk_height;
        let rows = chunk_height.min(height - y);
        let columns = chunk_width.min(width - x);
        if decoded.pixel_mode() != mode
            || decoded.width() < columns
            || decoded.height() < rows
            || decoded.width() > chunk_width
            || decoded.height() > chunk_height
        {
            return Err("invalid JPEG TIFF chunk dimensions".into());
        }
        let raw = decoded.pixel_data().map_err(|e| e.to_string())?;
        for row in 0..rows as usize {
            let dst = ((y as usize + row) * width as usize + x as usize) * channels;
            let src = row * decoded.width() as usize * channels;
            pixels[dst..dst + columns as usize * channels].copy_from_slice(&raw[src..src + columns as usize * channels]);
        }
        decode_checkpoint(progress)?;
    }
    if mode == PixelMode::L && photometric == Some(0) {
        pixels.iter_mut().for_each(|value| *value = !*value);
    }
    Image::from_pixels(width, height, mode, pixels, Some("TIFF".into())).map_err(|e| e.to_string().into())
}

fn current_directory(decoder: &mut tiff::decoder::Decoder<impl Read + Seek>) -> Result<u64, DecodeError> {
    decoder.ifd_pointer().map(|pointer| pointer.0).ok_or_else(|| "missing TIFF directory".into())
}

fn is_big_tiff(data: &[u8]) -> bool {
    matches!(data.get(2..4), Some(b"+\0" | b"\0+"))
}

// Present a selected page as the first IFD without copying the encoded file.
struct PageReader<'a> {
    source: Cursor<&'a [u8]>,
    directory: [u8; 8],
    directory_field: usize,
    photometric: Option<(usize, [u8; 2])>,
}

impl<'a> PageReader<'a> {
    fn new(data: &'a [u8], offset: u64) -> Result<Self, DecodeError> {
        let mut directory = [0; 8];
        let little = data.starts_with(b"II");
        let directory_field = if is_big_tiff(data) {
            directory = if little { offset.to_le_bytes() } else { offset.to_be_bytes() };
            8
        } else {
            let offset = u32::try_from(offset).map_err(|_| "invalid classic TIFF directory offset")?;
            directory[..4].copy_from_slice(&if little { offset.to_le_bytes() } else { offset.to_be_bytes() });
            4
        };
        Ok(Self { source: Cursor::new(data), directory, directory_field, photometric: None })
    }
}

impl Read for PageReader<'_> {
    fn read(&mut self, output: &mut [u8]) -> io::Result<usize> {
        let start = self.source.position();
        let length = self.source.read(output)?;
        if length != 0 {
            let start = start as usize;
            let output = &mut output[..length];
            replace_bytes(start, output, self.directory_field, &self.directory[..self.directory_field]);
            if let Some((offset, value)) = &self.photometric {
                replace_bytes(start, output, *offset, value);
            }
        }
        Ok(length)
    }
}

impl Seek for PageReader<'_> {
    fn seek(&mut self, position: SeekFrom) -> io::Result<u64> {
        self.source.seek(position)
    }
}

fn replace_bytes(start: usize, output: &mut [u8], offset: usize, value: &[u8]) {
    let first = start.max(offset);
    let end = (start + output.len()).min(offset + value.len());
    if first < end {
        output[first - start..end - start].copy_from_slice(&value[first - offset..end - offset]);
    }
}

fn lab_photometric_patch(data: &[u8], directory: u64) -> Result<(usize, [u8; 2]), String> {
    let little = data.starts_with(b"II");
    let read = |offset: usize, count: usize| -> Result<usize, String> {
        let bytes = data.get(offset..offset.checked_add(count).ok_or("invalid TIFF offset")?).ok_or("truncated TIFF directory")?;
        let value = if little {
            bytes.iter().rev().fold(0_u64, |value, &byte| (value << 8) | u64::from(byte))
        } else {
            bytes.iter().fold(0_u64, |value, &byte| (value << 8) | u64::from(byte))
        };
        usize::try_from(value).map_err(|_| "invalid TIFF offset".into())
    };
    let big = is_big_tiff(data);
    let offset = usize::try_from(directory).map_err(|_| "invalid TIFF directory offset")?;
    let (count_bytes, entry_bytes, value_offset) = if big { (8, 20, 12) } else { (2, 12, 8) };
    let count = read(offset, count_bytes)?;
    let start = offset.checked_add(count_bytes).ok_or("invalid TIFF offset")?;
    if count > data.len().saturating_sub(start) / entry_bytes {
        return Err("truncated TIFF directory".into());
    }
    for i in 0..count {
        let entry = start + i * entry_bytes;
        if read(entry, 2)? == 262 {
            if read(entry + 2, 2)? != 3 || read(entry + 4, if big { 8 } else { 4 })? != 1 {
                return Err("invalid TIFF photometric tag".into());
            }
            return Ok((entry + value_offset, if little { 2_u16.to_le_bytes() } else { 2_u16.to_be_bytes() }));
        }
    }
    Err("missing TIFF photometric tag".into())
}

// DNGVersion identifies raw camera containers in the first classic TIFF IFD.
const DNG_VERSION_TAG: u16 = 50706;
// Classic TIFF directory entries contain a tag, type, count, and value/offset.
const IFD_ENTRY_BYTES: usize = 12;

// Read only the bounded directory, never scan compressed image payloads for tag bytes.
// Reject DNG containers instead of opening their previews as ordinary TIFFs.
#[must_use]
pub fn is_dng(data: &[u8]) -> bool {
    if !data.starts_with(b"II*\0") && !data.starts_with(b"MM\0*") {
        return false;
    }
    let le = data.starts_with(b"II");
    let u16_at = |offset: usize| -> Option<u16> {
        let bytes = data.get(offset..offset.checked_add(2)?)?.try_into().ok()?;
        Some(if le { u16::from_le_bytes(bytes) } else { u16::from_be_bytes(bytes) })
    };
    let Some(bytes) = data.get(4..8).and_then(|v| v.try_into().ok()) else {
        return false;
    };
    let offset = if le { u32::from_le_bytes(bytes) } else { u32::from_be_bytes(bytes) } as usize;
    let Some(count) = u16_at(offset) else { return false };
    (0..usize::from(count)).any(|i| offset.checked_add(2 + i * IFD_ENTRY_BYTES).and_then(u16_at) == Some(DNG_VERSION_TAG))
}

/// Uncompressed little-endian TIFF with one strip preceding the directory.
pub fn encode_raw_tiff(image: &Image, pixels: &[u8]) -> PyResult<Vec<u8>> {
    if image.width() == 0 || image.height() == 0 {
        return Err(PyValueError::new_err("cannot encode an empty image"));
    }
    let (samples, bits, photometric) = match image.pixel_mode() {
        PixelMode::L => (1_u16, 8_u16, 1_u16),
        PixelMode::F => (1, 32, 1),
        PixelMode::RgbF => (3, 32, 2),
        PixelMode::RgbaF => (4, 32, 2),
        PixelMode::Rgb => (3, 8, 2),
        PixelMode::Rgba => (4, 8, 2),
        PixelMode::Cmyk => (4, 8, 5),
        _ => unreachable!("caller validates raw TIFF modes"),
    };
    let too_large = || PyValueError::new_err("image is too large for TIFF");
    let length = u32::try_from(pixels.len()).map_err(|_| too_large())?;
    let bits_offset = 8 + pixels.len().next_multiple_of(2);
    let ifd_offset = bits_offset + if samples > 2 { usize::from(samples) * 2 } else { 0 };
    let mut entries: Vec<(u16, u16, u32, u32)> = vec![
        (256, 4, 1, image.width()),
        (257, 4, 1, image.height()),
        (258, 3, u32::from(samples), if samples > 2 { u32::try_from(bits_offset).map_err(|_| too_large())? } else { u32::from(bits) }),
        (259, 3, 1, 1),
        (262, 3, 1, u32::from(photometric)),
        (273, 4, 1, 8),
        (277, 3, 1, u32::from(samples)),
        (278, 4, 1, image.height()),
        (279, 4, 1, length),
        (284, 3, 1, 1),
    ];
    if matches!(image.pixel_mode(), PixelMode::Rgba | PixelMode::RgbaF) {
        entries.push((338, 3, 1, 2));
    }
    if image.pixel_mode().is_float() {
        entries.push((339, 3, 1, 3));
    }
    let size = ifd_offset + 2 + entries.len() * 12 + 4;
    u32::try_from(size).map_err(|_| too_large())?;
    let mut output = Vec::with_capacity(size);
    output.extend_from_slice(b"II*\0");
    output.extend_from_slice(&(ifd_offset as u32).to_le_bytes());
    output.extend_from_slice(pixels);
    output.resize(bits_offset, 0);
    if samples > 2 {
        for _ in 0..samples {
            output.extend_from_slice(&bits.to_le_bytes());
        }
    }
    output.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    for (tag, kind, count, value) in entries {
        output.extend_from_slice(&tag.to_le_bytes());
        output.extend_from_slice(&kind.to_le_bytes());
        output.extend_from_slice(&count.to_le_bytes());
        if kind == 3 && count == 1 {
            output.extend_from_slice(&(value as u16).to_le_bytes());
            output.extend_from_slice(&[0, 0]);
        } else {
            output.extend_from_slice(&value.to_le_bytes());
        }
    }
    output.extend_from_slice(&[0; 4]);
    Ok(output)
}

pub fn decode_tiff(data: &[u8]) -> Result<Image, DecodeError> {
    decode_tiff_with_progress(data, &Progress::default())
}

fn decode_tiff_with_progress(data: &[u8], progress: &Progress) -> Result<Image, DecodeError> {
    let mut decoder = tiff::decoder::Decoder::new(Cursor::new(data)).map_err(DecodeError::with_diagnostic_source)?;
    decode_current_page(data, &mut decoder, progress)
}

fn decode_current_page(data: &[u8], decoder: &mut tiff::decoder::Decoder<impl Read + Seek>, progress: &Progress) -> Result<Image, DecodeError> {
    let orientation = decoder.get_tag_u32(tiff::tags::Tag::Orientation).unwrap_or(1);
    let mut image = if let Some(image) = decode_special_tiff(data, decoder, progress)? {
        image
    } else {
        let reader = PageReader::new(data, current_directory(decoder)?)?;
        let fallback =
            image::ImageReader::with_format(BufReader::new(reader), RustFormat::Tiff).into_decoder().map_err(DecodeError::with_diagnostic_source)?;
        decode_pixels(fallback, "TIFF", None, LumaMode::Grayscale)?
    };
    if image.pixel_mode() == PixelMode::L && image.bit_depth() == 16 {
        image.reinterpret_mode(PixelMode::I16).map_err(DecodeError::with_source)?;
    }
    if matches!(image.pixel_mode(), PixelMode::La | PixelMode::Rgba | PixelMode::RgbaF)
        && decoder.get_tag_u16_vec(tiff::tags::Tag::ExtraSamples).is_ok_and(|values| values.first() == Some(&1))
    {
        image = unpremultiply(&image)?;
    }
    if !(2..=8).contains(&orientation) {
        return Ok(image);
    }
    let source = image.raw_data().map_err(DecodeError::with_source)?;
    let size = if orientation >= 5 { (image.height(), image.width()) } else { (image.width(), image.height()) };
    let mut pixels = blanket_core::raster::alloc_pixels(source.len()).map_err(DecodeError::with_source)?;
    macro_rules! orient {
        ($channels:literal) => {
            blanket_image_ops::geometry::transpose::<$channels>(
                source,
                &mut pixels,
                image.width() as usize,
                image.height() as usize,
                orientation as u8,
            )
        };
    }
    match image.raw_bytes_per_pixel() {
        1 => orient!(1),
        2 => orient!(2),
        3 => orient!(3),
        4 => orient!(4),
        6 => orient!(6),
        8 => orient!(8),
        12 => orient!(12),
        16 => orient!(16),
        _ => return Err("unsupported TIFF pixel layout".into()),
    }
    let mut result = blanket_core::buffers::output(&image, size, pixels).map_err(DecodeError::with_source)?;
    result.format = Some("TIFF".into());
    Ok(result)
}

fn unpremultiply(image: &Image) -> Result<Image, DecodeError> {
    let source = image.raw_data().map_err(DecodeError::with_source)?;
    let mut pixels = blanket_core::raster::alloc_pixels(source.len()).map_err(DecodeError::with_source)?;
    match (image.pixel_mode(), image.bit_depth()) {
        (PixelMode::La, 8) => blanket_convert_kernels::alpha::convert::<2>(source, &mut pixels, false),
        (PixelMode::Rgba, 8) => blanket_convert_kernels::alpha::convert::<4>(source, &mut pixels, false),
        (PixelMode::RgbaF, _) => {
            for (input, output) in source.as_chunks::<16>().0.iter().zip(pixels.as_chunks_mut::<16>().0) {
                let mut values: [f32; 4] = std::array::from_fn(|i| f32::from_le_bytes(input.as_chunks::<4>().0[i]));
                if values[3] != 0.0 {
                    let alpha = values[3];
                    values[..3].iter_mut().for_each(|value| *value /= alpha);
                }
                output.as_chunks_mut::<4>().0.iter_mut().zip(values).for_each(|(bytes, value)| *bytes = value.to_le_bytes());
            }
        }
        (mode, _) => {
            let channels = mode.channels();
            for (input, output) in source.chunks_exact(channels * 2).zip(pixels.chunks_exact_mut(channels * 2)) {
                output.copy_from_slice(input);
                let (color, alpha) = output.as_chunks_mut::<2>().0.split_at_mut(channels - 1);
                let alpha = u32::from(u16::from_le_bytes(alpha[0]));
                for bytes in color {
                    let value = u32::from(u16::from_le_bytes(*bytes));
                    *bytes = ((value * 65535).checked_div(alpha).unwrap_or(value).min(65535) as u16).to_le_bytes();
                }
            }
        }
    }
    let mut result = blanket_core::buffers::output(image, (image.width(), image.height()), pixels).map_err(DecodeError::with_source)?;
    result.format = Some("TIFF".into());
    Ok(result)
}

pub fn decode_sequence(data: &[u8]) -> Result<blanket_codec_common::Sequence, DecodeError> {
    decode_frames(data, None, &Progress::default())
}

pub fn index_sequence(data: &[u8]) -> Result<blanket_codec_common::SequenceInfo, String> {
    index_sequence_with_size_check(data, |_| Ok(())).map_err(String::from)
}

pub fn index_sequence_with_size_check(
    data: &[u8], mut check_size: impl FnMut((u32, u32)) -> Result<(), DecodeError>,
) -> Result<blanket_codec_common::SequenceInfo, DecodeError> {
    let mut sequence = blanket_codec_common::SequenceInfo::default();
    visit_pages(data, |_, size| {
        check_size(size)?;
        sequence.count += 1;
        Ok(())
    })?;
    Ok(sequence)
}

/// Validate the sequence and collect directory offsets for direct page access.
pub fn index_pages(data: &[u8], mut check_size: impl FnMut((u32, u32)) -> Result<(), DecodeError>) -> Result<Vec<u64>, DecodeError> {
    let mut offsets = Vec::new();
    visit_pages(data, |decoder, size| {
        check_size(size)?;
        offsets.try_reserve(1).map_err(|error| DecodeError::with_source(error).with_kind(CodecErrorKind::ResourceLimit))?;
        offsets.push(current_directory(decoder)?);
        Ok(())
    })?;
    Ok(offsets)
}

pub fn decode_frame(data: &[u8], target: usize) -> Result<blanket_codec_common::Sequence, DecodeError> {
    decode_frames(data, Some(target), &Progress::default())
}

pub fn decode_frames(data: &[u8], target: Option<usize>, progress: &Progress) -> Result<blanket_codec_common::Sequence, DecodeError> {
    decode_frames_with_size_check(data, target, progress, |_| Ok(()))
}

pub fn decode_frames_with_size_check(
    data: &[u8], target: Option<usize>, progress: &Progress, mut check_size: impl FnMut((u32, u32)) -> Result<(), DecodeError>,
) -> Result<blanket_codec_common::Sequence, DecodeError> {
    use blanket_codec_common::{Frame, Sequence};
    let mut sequence = Sequence::default();
    let mut index = 0;
    visit_pages(data, |decoder, size| {
        if target.is_none_or(|target| index == target) {
            check_size(size)?;
            sequence.frames.push(Frame { image: decode_current_page(data, decoder, progress)?, duration: None, disposal: 0, blend: 0 });
            decode_checkpoint(progress)?;
        }
        index += 1;
        Ok(())
    })?;
    Ok(sequence)
}

/// Decode one page from an offset returned by indexing the same encoded data.
pub fn decode_indexed_page(data: &[u8], offset: u64, progress: &Progress) -> Result<Image, DecodeError> {
    let reader = PageReader::new(data, offset)?;
    let mut decoder = tiff::decoder::Decoder::new(reader).map_err(DecodeError::with_diagnostic_source)?;
    let image = decode_current_page(data, &mut decoder, progress)?;
    decode_checkpoint(progress)?;
    Ok(image)
}

fn visit_pages<'a>(
    data: &'a [u8], mut visit: impl FnMut(&mut tiff::decoder::Decoder<Cursor<&'a [u8]>>, (u32, u32)) -> Result<(), DecodeError>,
) -> Result<(), DecodeError> {
    let mut decoder = tiff::decoder::Decoder::new(Cursor::new(data)).map_err(DecodeError::with_diagnostic_source)?;
    let mut total = 0;
    loop {
        let (width, height) = decoder.dimensions().map_err(DecodeError::with_diagnostic_source)?;
        validate_frame_budget(&mut total, width, height)?;
        visit(&mut decoder, (width, height))?;
        if !decoder.more_images() {
            return Ok(());
        }
        decoder.next_image().map_err(DecodeError::with_diagnostic_source)?;
    }
}
pub fn encode_lab_tiff(image: &Image) -> PyResult<Vec<u8>> {
    if image.width() == 0 || image.height() == 0 {
        return Err(PyValueError::new_err("cannot encode an empty image"));
    }
    let mut output = Cursor::new(Vec::new());
    {
        let mut encoder = tiff::encoder::TiffEncoder::new(&mut output).map_err(codec_error)?;
        let mut frame = encoder.new_image::<tiff::encoder::colortype::RGB8>(image.width(), image.height()).map_err(codec_error)?;
        frame.encoder().write_tag(tiff::tags::Tag::PhotometricInterpretation, 8_u16).map_err(codec_error)?;
        frame.write_data(&blanket_core::raster::lab_raw_bytes(image.pixel_data()?)).map_err(codec_error)?;
    }
    return Ok(output.into_inner());
}

pub fn encode_float_tiff(image: &Image) -> PyResult<Vec<u8>> {
    if image.width() == 0 || image.height() == 0 {
        return Err(PyValueError::new_err("cannot encode an empty image"));
    }
    encode_raw_tiff(image, image.raw_data()?)
}

pub fn encode_tiff(image: &Image, pixels: &[u8]) -> PyResult<Vec<u8>> {
    if matches!(image.pixel_mode(), PixelMode::L | PixelMode::Rgb | PixelMode::Rgba) {
        return encode_raw_tiff(image, pixels);
    }
    let mut output = Cursor::new(Vec::with_capacity(pixels.len().saturating_add(1024)));
    image::codecs::tiff::TiffEncoder::new(&mut output)
        .write_image(pixels, image.width(), image.height(), color_type(image.pixel_mode()).map_err(codec_error)?)
        .map_err(codec_error)?;
    Ok(output.into_inner())
}

fn float_samples(bytes: &[u8]) -> Cow<'_, [f32]> {
    #[cfg(target_endian = "little")]
    if let Ok(values) = <[f32]>::ref_from_bytes(bytes) {
        return Cow::Borrowed(values);
    }
    Cow::Owned(bytes.as_chunks::<4>().0.iter().map(|bytes| f32::from_le_bytes(*bytes)).collect())
}

pub fn encode_compressed_tiff(image: &Image, options: SaveOptions) -> PyResult<Vec<u8>> {
    use tiff::encoder::{Compression, TiffEncoder, colortype};
    use tiff::tags::Tag;

    if image.width() == 0 || image.height() == 0 {
        return Err(PyValueError::new_err("cannot encode an empty image"));
    }
    let mut output = Cursor::new(Vec::new());
    if options.tiff_compression == 3 {
        layout::write_jpeg_strip(&mut TiffEncoder::new(&mut output).map_err(codec_error)?, image, options.quality)?;
        return Ok(output.into_inner());
    }
    let compression = match options.tiff_compression {
        1 => Compression::Lzw,
        2 => Compression::Deflate(Default::default()),
        _ => return Err(PyValueError::new_err("unsupported TIFF compression")),
    };
    {
        let mut encoder = TiffEncoder::new(&mut output).map_err(codec_error)?.with_compression(compression);
        if image.pixel_mode().is_float() {
            let values = float_samples(image.raw_data()?);
            match image.pixel_mode() {
                PixelMode::F => encoder.write_image::<colortype::Gray32Float>(image.width(), image.height(), &values),
                PixelMode::RgbF => encoder.write_image::<colortype::RGB32Float>(image.width(), image.height(), &values),
                _ => encoder.write_image::<colortype::RGBA32Float>(image.width(), image.height(), &values),
            }
            .map_err(codec_error)?;
        } else if image.bit_depth() > 8 {
            let values = if image.bit_depth() == 16 {
                blanket_core::samples::view(image)?
            } else {
                Cow::Owned(blanket_convert_kernels::simd::normalize_u16(image.raw_data()?, image.bit_depth()))
            };
            match image.pixel_mode() {
                PixelMode::L => encoder.write_image::<colortype::Gray16>(image.width(), image.height(), &values),
                PixelMode::Rgb => encoder.write_image::<colortype::RGB16>(image.width(), image.height(), &values),
                PixelMode::Rgba => encoder.write_image::<colortype::RGBA16>(image.width(), image.height(), &values),
                _ => return Err(PyValueError::new_err("unsupported compressed TIFF mode")),
            }
            .map_err(codec_error)?;
        } else if image.pixel_mode() == PixelMode::Lab {
            let mut frame = encoder.new_image::<colortype::RGB8>(image.width(), image.height()).map_err(codec_error)?;
            frame.encoder().write_tag(Tag::PhotometricInterpretation, 8_u16).map_err(codec_error)?;
            frame.write_data(&blanket_core::raster::lab_raw_bytes(image.pixel_data()?)).map_err(codec_error)?;
        } else if let Some(photometric) = match image.pixel_mode() {
            PixelMode::L | PixelMode::One => Some(1_u16),
            PixelMode::Rgb | PixelMode::Rgba => Some(2),
            PixelMode::Cmyk => Some(5),
            _ => None,
        } {
            write_compressed_strips(&mut encoder, image, photometric, options.tiff_compression)?;
        } else {
            let pixels = image.pixel_data()?;
            match image.pixel_mode() {
                PixelMode::L | PixelMode::One => encoder.write_image::<colortype::Gray8>(image.width(), image.height(), pixels),
                PixelMode::Rgb => encoder.write_image::<colortype::RGB8>(image.width(), image.height(), pixels),
                PixelMode::Rgba => encoder.write_image::<colortype::RGBA8>(image.width(), image.height(), pixels),
                PixelMode::Cmyk => encoder.write_image::<colortype::CMYK8>(image.width(), image.height(), pixels),
                _ => return Err(PyValueError::new_err("unsupported compressed TIFF mode")),
            }
            .map_err(codec_error)?;
        }
    }
    Ok(output.into_inner())
}

/// Compress 8-bit strips in parallel, matching the tags and strip layout of `tiff::ImageEncoder`.
fn write_compressed_strips<W: std::io::Write + std::io::Seek>(
    encoder: &mut tiff::encoder::TiffEncoder<W>, image: &Image, photometric: u16, compression: u8,
) -> PyResult<()> {
    use tiff::encoder::Rational;
    use tiff::tags::Tag;

    let pixels = image.pixel_data()?;
    let channels = image.pixel_mode().channels();
    let row_bytes = image.width() as usize * channels;
    let rows_per_strip = 1_000_000_usize.div_ceil(row_bytes);
    let compress = |strip: &[u8]| layout::compress_chunk(strip, compression);
    let strips = &pixels[..row_bytes * image.height() as usize];
    let strip_bytes = rows_per_strip * row_bytes;
    let strips: Vec<Vec<u8>> = if blanket_core::parallel::should_parallel(strips.len(), strip_bytes, 0) {
        strips.par_chunks(strip_bytes).map(compress).collect::<PyResult<_>>()?
    } else {
        strips.chunks(strip_bytes).map(compress).collect::<PyResult<_>>()?
    };
    // Out-of-line tag values are written immediately, so keep the serial encoder's order.
    let mut directory = encoder.image_directory().map_err(codec_error)?;
    directory.write_tag(Tag::ImageWidth, image.width()).map_err(codec_error)?;
    directory.write_tag(Tag::ImageLength, image.height()).map_err(codec_error)?;
    directory.write_tag(Tag::Compression, if compression == 1 { 5_u16 } else { 8 }).map_err(codec_error)?;
    directory.write_tag(Tag::Predictor, 1_u16).map_err(codec_error)?;
    directory.write_tag(Tag::PhotometricInterpretation, photometric).map_err(codec_error)?;
    directory.write_tag(Tag::RowsPerStrip, u32::try_from(rows_per_strip).map_err(codec_error)?).map_err(codec_error)?;
    directory.write_tag(Tag::SamplesPerPixel, channels as u16).map_err(codec_error)?;
    directory.write_tag(Tag::XResolution, Rational { n: 1, d: 1 }).map_err(codec_error)?;
    directory.write_tag(Tag::YResolution, Rational { n: 1, d: 1 }).map_err(codec_error)?;
    directory.write_tag(Tag::ResolutionUnit, 1_u16).map_err(codec_error)?;
    let mut offsets = Vec::with_capacity(strips.len());
    for strip in &strips {
        offsets.push(u32::try_from(directory.write_data(strip.as_slice()).map_err(codec_error)?).map_err(codec_error)?);
    }
    let counts = strips.iter().map(|strip| u32::try_from(strip.len())).collect::<Result<Vec<_>, _>>().map_err(codec_error)?;
    directory.write_tag(Tag::BitsPerSample, vec![8_u16; channels].as_slice()).map_err(codec_error)?;
    directory.write_tag(Tag::SampleFormat, vec![1_u16; channels].as_slice()).map_err(codec_error)?;
    directory.write_tag(Tag::StripOffsets, offsets.as_slice()).map_err(codec_error)?;
    directory.write_tag(Tag::StripByteCounts, counts.as_slice()).map_err(codec_error)?;
    directory.finish().map_err(codec_error)
}

pub fn encode_wide_tiff(image: &Image) -> PyResult<Vec<u8>> {
    let color = match image.pixel_mode() {
        PixelMode::L => ExtendedColorType::L16,
        PixelMode::Rgb => ExtendedColorType::Rgb16,
        PixelMode::Rgba => ExtendedColorType::Rgba16,
        _ => return Err(PyValueError::new_err("unsupported high-bit-depth mode")),
    };
    let raw = image.raw_data()?;
    let normalized;
    let samples = if image.bit_depth() == 16 && cfg!(target_endian = "little") {
        raw
    } else {
        normalized = blanket_convert_kernels::simd::normalize_u16(raw, image.bit_depth());
        u16_bytes(&normalized)
    };
    let mut output = Cursor::new(Vec::with_capacity(samples.len().saturating_add(1024)));
    image::codecs::tiff::TiffEncoder::new(&mut output).write_image(samples, image.width(), image.height(), color).map_err(codec_error)?;
    return Ok(output.into_inner());
}

#[cfg(test)]
mod tests {
    use blanket_codec_image::decode_rust_image;

    use super::*;

    #[test]
    fn indexed_pages_decode_mixed_layouts_in_any_order() {
        use tiff::encoder::{TiffEncoder, TiffKind, colortype};

        fn write_pages<K: TiffKind>(mut encoder: TiffEncoder<&mut Cursor<Vec<u8>>, K>) {
            encoder.write_image::<colortype::Gray8>(2, 1, &[17, 23]).unwrap();
            let mut lab = encoder.new_image::<colortype::RGB8>(1, 1).unwrap();
            lab.encoder().write_tag(tiff::tags::Tag::PhotometricInterpretation, 8_u16).unwrap();
            lab.write_data(&[87, 128, 255]).unwrap();
        }

        for big in [false, true] {
            let mut output = Cursor::new(Vec::new());
            if big {
                write_pages(TiffEncoder::new_big(&mut output).unwrap());
            } else {
                write_pages(TiffEncoder::new(&mut output).unwrap());
            }
            let data = output.into_inner();
            let mut sizes = Vec::new();
            let offsets = index_pages(&data, |size| {
                sizes.push(size);
                Ok(())
            })
            .unwrap();
            assert_eq!(sizes, [(2, 1), (1, 1)]);
            let pages = decode_sequence(&data).unwrap();
            assert_eq!(pages.frames[1].image.pixel_mode(), PixelMode::Lab);
            for index in [1, 0, 1] {
                let image = decode_indexed_page(&data, offsets[index], &Progress::default()).unwrap();
                let expected = &pages.frames[index].image;
                assert_eq!(image.pixel_mode(), expected.pixel_mode());
                assert_eq!(image.raw_data().unwrap(), expected.raw_data().unwrap());
            }
        }
    }

    #[test]
    fn region_decode_preserves_native_errors() {
        let error = decode_region_with_progress(b"II", (0, 0, 1, 1), &Progress::default()).unwrap_err();
        assert!(std::error::Error::source(&error).is_some());
    }

    #[test]
    fn float_samples_borrow_only_aligned_native_storage() {
        let bits = [0_u32, 0x8000_0000, 0x3f80_0000, 0x7fc0_1234, 0x7f80_0000, 0xff80_0000];
        for offset in 0..8 {
            let mut storage = vec![173; bits.len() * 4 + 8];
            for (dst, value) in storage[offset..offset + bits.len() * 4].as_chunks_mut::<4>().0.iter_mut().zip(bits) {
                *dst = value.to_le_bytes();
            }
            let bytes = &storage[offset..offset + bits.len() * 4];
            let samples = float_samples(bytes);
            assert_eq!(samples.iter().map(|value| value.to_bits()).collect::<Vec<_>>(), bits);
            assert_eq!(matches!(samples, Cow::Borrowed(_)), cfg!(target_endian = "little") && bytes.as_ptr().align_offset(4) == 0);
            assert_eq!(storage[offset + bits.len() * 4], 173);
        }
    }

    #[test]
    fn parallel_strips_match_serial_encoder_bytes() {
        use tiff::encoder::{Compression, TiffEncoder, colortype};
        for (width, height) in [(1, 1), (17, 3), (601, 1700)] {
            for mode in [PixelMode::L, PixelMode::Rgb, PixelMode::Rgba, PixelMode::Cmyk] {
                let pixels: Vec<u8> = (0..width * height * mode.channels()).map(|i| ((i * 31) ^ (i >> 9)) as u8).collect();
                let image = Image::from_pixels(width as u32, height as u32, mode, pixels.clone(), None).unwrap();
                for tiff_compression in [1, 2] {
                    let mut expected = Cursor::new(Vec::new());
                    let compression = if tiff_compression == 1 { Compression::Lzw } else { Compression::Deflate(Default::default()) };
                    let mut encoder = TiffEncoder::new(&mut expected).unwrap().with_compression(compression);
                    let (w, h) = (width as u32, height as u32);
                    match mode {
                        PixelMode::L => encoder.write_image::<colortype::Gray8>(w, h, &pixels),
                        PixelMode::Rgb => encoder.write_image::<colortype::RGB8>(w, h, &pixels),
                        PixelMode::Rgba => encoder.write_image::<colortype::RGBA8>(w, h, &pixels),
                        _ => encoder.write_image::<colortype::CMYK8>(w, h, &pixels),
                    }
                    .unwrap();
                    let actual = encode_compressed_tiff(&image, SaveOptions { tiff_compression, ..Default::default() }).unwrap();
                    assert!(actual == expected.into_inner(), "{mode:?} {width}x{height} compression={tiff_compression}");
                }
            }
        }
    }

    #[test]
    fn direct_decoding_preserves_common_modes_and_depths() {
        for mode in [PixelMode::L, PixelMode::Rgb, PixelMode::Rgba] {
            for depth in [8, 10, 12, 16] {
                let maximum = (1_u32 << depth) - 1;
                let values: Vec<u16> = (0..257 * 259 * mode.channels()).map(|i| ((i as u32 * 719 + 257) & maximum) as u16).collect();
                let image = if depth == 8 {
                    Image::from_pixels(257, 259, mode, values.into_iter().map(|v| v as u8).collect(), None).unwrap()
                } else {
                    Image::from_samples(257, 259, mode, values, depth, None).unwrap()
                };
                for compression in [0, 1, 2] {
                    let encoded = if compression != 0 {
                        encode_compressed_tiff(&image, SaveOptions { tiff_compression: compression, ..Default::default() }).unwrap()
                    } else if depth == 8 {
                        encode_tiff(&image, image.raw_data().unwrap()).unwrap()
                    } else {
                        encode_wide_tiff(&image).unwrap()
                    };
                    let reference = decode_rust_image(&encoded, RustFormat::Tiff, "TIFF").unwrap();
                    let decoded = decode_tiff(&encoded).unwrap();
                    assert_eq!(decoded.bit_depth(), reference.bit_depth());
                    assert_eq!(decoded.raw_data().unwrap(), reference.raw_data().unwrap());
                }
            }
        }
    }

    #[test]
    fn lzw_strip_decoding_matches_serial_with_partial_last_strip() {
        fn check<C: tiff::encoder::colortype::ColorType<Inner = u8>>(mode: PixelMode, rows_per_strip: u32) {
            let (width, height) = (513, 517);
            let pixels: Vec<_> = (0..width * height * mode.channels()).map(|i| (i * 37 + i / 7) as u8).collect();
            let mut data = Cursor::new(Vec::new());
            {
                let mut encoder = tiff::encoder::TiffEncoder::new(&mut data).unwrap().with_compression(tiff::encoder::Compression::Lzw);
                let mut image = encoder.new_image::<C>(width as u32, height as u32).unwrap();
                image.rows_per_strip(rows_per_strip).unwrap();
                image.write_data(&pixels).unwrap();
            }
            for threads in [1, 4] {
                rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap().install(|| {
                    let decoded = decode_tiff(data.get_ref()).unwrap();
                    assert_eq!(decoded.pixel_mode(), mode);
                    assert_eq!(decoded.pixel_data().unwrap(), pixels);
                    let mut decoder = tiff::decoder::Decoder::new(Cursor::new(data.get_ref().as_slice())).unwrap();
                    assert_eq!(decode_lzw_strips(data.get_ref(), &mut decoder).unwrap().is_some(), threads > 1);
                });
            }
        }
        for rows in [1, 17, 128] {
            check::<tiff::encoder::colortype::Gray8>(PixelMode::L, rows);
            check::<tiff::encoder::colortype::RGB8>(PixelMode::Rgb, rows);
            check::<tiff::encoder::colortype::RGBA8>(PixelMode::Rgba, rows);
        }
    }

    #[test]
    fn lab_tiff_directory_bounds_and_byte_order() {
        for little in [false, true] {
            for big in [false, true] {
                let mut data = if little { b"II".to_vec() } else { b"MM".to_vec() };
                let push = |data: &mut Vec<u8>, value: u64, count: usize| {
                    if little {
                        data.extend_from_slice(&value.to_le_bytes()[..count]);
                    } else {
                        data.extend_from_slice(&value.to_be_bytes()[8 - count..]);
                    }
                };
                push(&mut data, if big { 43 } else { 42 }, 2);
                if big {
                    push(&mut data, 8, 2);
                    push(&mut data, 0, 2);
                }
                push(&mut data, if big { 16 } else { 8 }, if big { 8 } else { 4 });
                push(&mut data, 1, if big { 8 } else { 2 });
                push(&mut data, 262, 2);
                push(&mut data, 3, 2);
                push(&mut data, 1, if big { 8 } else { 4 });
                let value_offset = data.len();
                push(&mut data, 8, 2);
                push(&mut data, 0, if big { 6 } else { 2 });
                let mut expected = data.clone();
                expected[value_offset..value_offset + 2].copy_from_slice(&if little { 2_u16.to_le_bytes() } else { 2_u16.to_be_bytes() });
                let directory = if big { 16 } else { 8 };
                let mut reader = PageReader::new(&data, directory).unwrap();
                reader.photometric = Some(lab_photometric_patch(&data, directory).unwrap());
                let mut actual = Vec::new();
                reader.read_to_end(&mut actual).unwrap();
                assert_eq!(actual, expected);
                reader.seek(SeekFrom::Start(value_offset as u64 + 1)).unwrap();
                let mut byte = [0];
                reader.read_exact(&mut byte).unwrap();
                assert_eq!(byte[0], expected[value_offset + 1]);
                for length in 0..data.len() {
                    assert!(lab_photometric_patch(&data[..length], directory).is_err());
                }
            }
        }
    }
}
