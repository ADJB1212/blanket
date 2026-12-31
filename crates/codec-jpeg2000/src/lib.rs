#![feature(default_field_values)]

use std::ffi::{CStr, c_void};
use std::ptr;

use blanket_codec_common::{CodecErrorKind, DecodeError, codec_error, validate_dimensions};
use blanket_core::parallel::deterministic;
use blanket_core::{Image, PixelMode};
use openjpeg_sys::*;
use pyo3::exceptions::PyOSError;
use pyo3::prelude::*;

struct Handles {
    codec: *mut opj_codec_t,
    stream: *mut opj_stream_t,
    image: *mut opj_image_t,
}

impl Drop for Handles {
    fn drop(&mut self) {
        // SAFETY: Each non-null handle is owned by this struct and freed once.
        unsafe {
            if !self.codec.is_null() {
                opj_destroy_codec(self.codec);
            }
            if !self.stream.is_null() {
                opj_stream_destroy(self.stream);
            }
            if !self.image.is_null() {
                opj_image_destroy(self.image);
            }
        }
    }
}

struct Buffer<'a> {
    input: &'a [u8] = &[],
    output: Vec<u8> = Vec::new(),
    position: usize = 0,
    writing: bool = false,
}

/// # Safety
/// `context` must exclusively reference a live Buffer. `buffer` must be writable
/// for `count` bytes and must not overlap the input slice.
unsafe extern "C" fn read(buffer: *mut c_void, count: usize, context: *mut c_void) -> usize {
    // SAFETY: OpenJPEG supplies a writable count-byte buffer and the live Buffer context.
    unsafe {
        let state = &mut *context.cast::<Buffer<'_>>();
        let count = count.min(state.input.len().saturating_sub(state.position));
        if count == 0 {
            return usize::MAX;
        }
        ptr::copy_nonoverlapping(state.input.as_ptr().add(state.position), buffer.cast(), count);
        state.position += count;
        count
    }
}

/// # Safety
/// `context` must exclusively reference a live Buffer. `buffer` must be readable
/// for `count` bytes and must not overlap the output allocation.
unsafe extern "C" fn write(buffer: *mut c_void, count: usize, context: *mut c_void) -> usize {
    // SAFETY: OpenJPEG supplies count readable bytes and the live Buffer context.
    unsafe {
        let state = &mut *context.cast::<Buffer<'_>>();
        let Some(end) = state.position.checked_add(count).filter(|&end| end <= i32::MAX as usize) else {
            return usize::MAX;
        };
        if end > state.output.len() {
            if state.output.try_reserve(end - state.output.len()).is_err() {
                return usize::MAX;
            }
            state.output.resize(end, 0);
        }
        ptr::copy_nonoverlapping(buffer.cast(), state.output.as_mut_ptr().add(state.position), count);
        state.position = end;
        count
    }
}

/// # Safety
/// `context` must exclusively reference a live Buffer.
unsafe extern "C" fn seek(position: i64, context: *mut c_void) -> i32 {
    // SAFETY: The context is the Buffer registered on this synchronous stream.
    let state = unsafe { &mut *context.cast::<Buffer<'_>>() };
    let limit = if state.writing { i32::MAX as usize } else { state.input.len() };
    match usize::try_from(position) {
        Ok(position) if position <= limit => {
            state.position = position;
            1
        }
        _ => 0,
    }
}

/// # Safety
/// `context` must exclusively reference a live Buffer.
unsafe extern "C" fn skip(offset: i64, context: *mut c_void) -> i64 {
    // SAFETY: The context is live; seek validates the resulting position.
    unsafe {
        let position = (*context.cast::<Buffer<'_>>()).position as i64;
        match position.checked_add(offset) {
            Some(next) if seek(next, context) != 0 => offset,
            _ => -1,
        }
    }
}

impl Handles {
    fn configure_threads(&self) {
        let threads = if deterministic() {
            0
        } else if std::env::var_os("OPJ_NUM_THREADS").is_none() {
            let threads = std::thread::available_parallelism().map_or(1, |count| count.get().min(8));
            if threads <= 1 {
                return;
            }
            threads as i32
        } else {
            return;
        };
        // SAFETY: The codec is live, configured, and has not started processing tiles.
        unsafe {
            opj_codec_set_threads(self.codec, threads);
        }
    }

    fn new(format: CODEC_FORMAT, buffer: &mut Buffer<'_>) -> Result<Self, String> {
        // SAFETY: The buffer outlives all synchronous codec calls. No callback owns it.
        unsafe {
            let handles = Self {
                codec: if buffer.writing { opj_create_compress(format) } else { opj_create_decompress(format) },
                stream: opj_stream_default_create(i32::from(!buffer.writing)),
                image: ptr::null_mut(),
            };
            if handles.codec.is_null() || handles.stream.is_null() {
                return Err("could not allocate OpenJPEG handles".into());
            }
            opj_stream_set_user_data(handles.stream, ptr::from_mut(buffer).cast(), None);
            opj_stream_set_user_data_length(handles.stream, buffer.input.len() as u64);
            opj_stream_set_read_function(handles.stream, Some(read));
            opj_stream_set_write_function(handles.stream, Some(write));
            opj_stream_set_seek_function(handles.stream, Some(seek));
            opj_stream_set_skip_function(handles.stream, Some(skip));
            Ok(handles)
        }
    }
}

#[must_use]
pub fn backend_version() -> String {
    // SAFETY: OpenJPEG returns a static, nul-terminated version string.
    unsafe { format!("OpenJPEG {}", CStr::from_ptr(opj_version()).to_string_lossy()) }
}

pub fn inspect(data: &[u8]) -> Result<blanket_codec_common::ImageHeader, String> {
    let format = if data.starts_with(&[0xff, 0x4f]) { CODEC_FORMAT::OPJ_CODEC_J2K } else { CODEC_FORMAT::OPJ_CODEC_JP2 };
    let mut buffer = Buffer { input: data, .. };
    let mut handles = Handles::new(format, &mut buffer)?;
    // SAFETY: The handles own the initialized decoder and header. No pixel decode is requested.
    unsafe {
        let mut parameters = std::mem::zeroed();
        opj_set_default_decoder_parameters(&raw mut parameters);
        if opj_setup_decoder(handles.codec, &raw mut parameters) == 0
            || opj_read_header(handles.stream, handles.codec, &raw mut handles.image) == 0
            || handles.image.is_null()
        {
            return Err("invalid JPEG 2000 header".into());
        }
        let header = &*handles.image;
        if header.comps.is_null() || !(1..=4).contains(&header.numcomps) {
            return Err("unsupported JPEG 2000 component layout".into());
        }
        let components = std::slice::from_raw_parts(header.comps, header.numcomps as usize);
        let depth = components[0].prec;
        if !(1..=16).contains(&depth) || components.iter().any(|c| c.prec != depth || c.sgnd != 0) {
            return Err("unsupported JPEG 2000 sample precision".into());
        }
        let mode = match header.numcomps {
            1 => "L",
            2 => "LA",
            3 => "RGB",
            _ => "RGBA",
        };
        blanket_codec_common::ImageHeader::new(
            header.x1.checked_sub(header.x0).ok_or("invalid JPEG 2000 width")?,
            header.y1.checked_sub(header.y0).ok_or("invalid JPEG 2000 height")?,
            mode,
            depth as u8,
        )
    }
}

pub fn decode_jpeg2000(data: &[u8]) -> Result<Image, DecodeError> {
    let format = if data.starts_with(&[0xff, 0x4f]) { CODEC_FORMAT::OPJ_CODEC_J2K } else { CODEC_FORMAT::OPJ_CODEC_JP2 };
    let mut buffer = Buffer { input: data, .. };
    let mut handles = Handles::new(format, &mut buffer).map_err(|message| DecodeError::from(message).with_kind(CodecErrorKind::ResourceLimit))?;
    // SAFETY: OpenJPEG initializes parameters and owns all image/component allocations.
    // Header dimensions and component layouts are validated before reading sample buffers.
    unsafe {
        let mut parameters = std::mem::zeroed();
        opj_set_default_decoder_parameters(&raw mut parameters);
        if opj_setup_decoder(handles.codec, &raw mut parameters) == 0 {
            return Err("invalid JPEG 2000 decoder parameters".into());
        }
        if data.len() >= 32 * 1024 {
            handles.configure_threads();
        }
        if opj_read_header(handles.stream, handles.codec, &raw mut handles.image) == 0 || handles.image.is_null() {
            return Err("invalid JPEG 2000 header".into());
        }
        let header = &*handles.image;
        let width = header.x1.checked_sub(header.x0).ok_or("invalid JPEG 2000 width")?;
        let height = header.y1.checked_sub(header.y0).ok_or("invalid JPEG 2000 height")?;
        validate_dimensions(width, height).map_err(|message| DecodeError::from(message).with_kind(CodecErrorKind::ResourceLimit))?;
        if width == 0 || height == 0 || header.comps.is_null() {
            return Err("invalid JPEG 2000 component layout".into());
        }
        if !(1..=4).contains(&header.numcomps) {
            return Err(DecodeError::from("unsupported JPEG 2000 component layout").with_kind(CodecErrorKind::Unsupported));
        }
        if !matches!(
            header.color_space,
            COLOR_SPACE::OPJ_CLRSPC_UNKNOWN | COLOR_SPACE::OPJ_CLRSPC_UNSPECIFIED | COLOR_SPACE::OPJ_CLRSPC_SRGB | COLOR_SPACE::OPJ_CLRSPC_GRAY
        ) {
            return Err(DecodeError::from("JPEG 2000 requires grayscale or RGB color space").with_kind(CodecErrorKind::Unsupported));
        }
        let channels = header.numcomps as usize;
        let components = std::slice::from_raw_parts(header.comps, channels);
        let depth = components[0].prec;
        if !(1..=16).contains(&depth)
            || components.iter().any(|c| c.prec != depth || c.sgnd != 0 || c.w != width || c.h != height || c.dx != 1 || c.dy != 1)
        {
            return Err(DecodeError::from("unsupported JPEG 2000 sample precision or subsampling").with_kind(CodecErrorKind::Unsupported));
        }
        if opj_decode(handles.codec, handles.stream, handles.image) == 0 || opj_end_decompress(handles.codec, handles.stream) == 0 {
            return Err("could not decode JPEG 2000 pixels".into());
        }
        let header = &*handles.image;
        if header.comps.is_null() {
            return Err("missing JPEG 2000 component data".into());
        }
        if header.numcomps as usize != channels {
            return Err(DecodeError::from("unsupported JPEG 2000 channel mapping").with_kind(CodecErrorKind::Unsupported));
        }
        let components = std::slice::from_raw_parts(header.comps, channels);
        if components.iter().any(|c| c.data.is_null() || c.w != width || c.h != height) {
            return Err("invalid JPEG 2000 component data".into());
        }
        // Palette expansion replaces the component precision.
        let depth = components[0].prec;
        if !(1..=16).contains(&depth) || components.iter().any(|c| c.prec != depth || c.sgnd != 0) {
            return Err(DecodeError::from("unsupported JPEG 2000 palette precision").with_kind(CodecErrorKind::Unsupported));
        }
        let count = width as usize * height as usize;
        let planes: Vec<_> = components.iter().map(|c| std::slice::from_raw_parts(c.data, count)).collect();
        let mode = match channels {
            1 => PixelMode::L,
            2 => PixelMode::La,
            3 => PixelMode::Rgb,
            _ => PixelMode::Rgba,
        };
        let maximum = (1_i32 << depth) - 1;
        let pack = |wide: bool, output: &mut [u8]| {
            macro_rules! convert {
                ($wide:literal) => {
                    match channels {
                        1 => blanket_core::pixels::pack_i32_planes::<1, $wide>([planes[0]], maximum, output),
                        2 => blanket_core::pixels::pack_i32_planes::<2, $wide>([planes[0], planes[1]], maximum, output),
                        3 => blanket_core::pixels::pack_i32_planes::<3, $wide>([planes[0], planes[1], planes[2]], maximum, output),
                        4 => blanket_core::pixels::pack_i32_planes::<4, $wide>([planes[0], planes[1], planes[2], planes[3]], maximum, output),
                        _ => unreachable!(),
                    }
                };
            }
            if wide {
                convert!(true);
            } else {
                convert!(false);
            }
        };
        let wide = depth > 8;
        let output_mode = if wide && channels == 2 { PixelMode::Rgba } else { mode };
        let length = count * output_mode.channels() * if wide { 2 } else { 1 };
        let mut pixels =
            blanket_core::raster::alloc_pixels(length).map_err(|error| DecodeError::with_source(error).with_kind(CodecErrorKind::ResourceLimit))?;
        pack(wide, &mut pixels);
        if wide {
            Image::from_sample_bytes(width, height, output_mode, pixels, 16, Some("JPEG2000".into()))
        } else {
            Image::from_pixels(width, height, output_mode, pixels, Some("JPEG2000".into()))
        }
        .map_err(DecodeError::with_source)
    }
}

pub fn encode_jpeg2000(image: &Image) -> PyResult<Vec<u8>> {
    if image.width() == 0
        || image.height() == 0
        || !matches!(image.pixel_mode(), PixelMode::One | PixelMode::L | PixelMode::La | PixelMode::Rgb | PixelMode::Rgba)
    {
        return Err(PyOSError::new_err("JPEG 2000 requires a nonempty grayscale or RGB image"));
    }
    let mut buffer = Buffer { writing: true, .. };
    let mut handles = Handles::new(CODEC_FORMAT::OPJ_CODEC_JP2, &mut buffer).map_err(codec_error)?;
    let channels = image.pixel_mode().channels();
    let depth = u32::from(image.bit_depth());
    // SAFETY: OpenJPEG initializes all C structures, owns planar allocations, and
    // receives validated image dimensions. Handles frees resources on every exit.
    unsafe {
        let mut components =
            vec![
                opj_image_cmptparm_t { dx: 1, dy: 1, w: image.width(), h: image.height(), x0: 0, y0: 0, prec: depth, bpp: depth, sgnd: 0 };
                channels
            ];
        handles.image = opj_image_create(
            channels as u32,
            components.as_mut_ptr(),
            if channels <= 2 { COLOR_SPACE::OPJ_CLRSPC_GRAY } else { COLOR_SPACE::OPJ_CLRSPC_SRGB },
        );
        if handles.image.is_null() {
            return Err(PyOSError::new_err("could not allocate JPEG 2000 image"));
        }
        (*handles.image).x1 = image.width();
        (*handles.image).y1 = image.height();
        let planes = std::slice::from_raw_parts_mut((*handles.image).comps, channels);
        let pixels = image.raw_data()?;
        for (channel, plane) in planes.iter_mut().enumerate() {
            if plane.data.is_null() {
                return Err(PyOSError::new_err("could not allocate JPEG 2000 samples"));
            }
            plane.alpha = u16::from(channel == channels - 1 && matches!(channels, 2 | 4));
            let output = std::slice::from_raw_parts_mut(plane.data, image.width() as usize * image.height() as usize);
            macro_rules! extract {
                ($wide:literal) => {
                    match channels {
                        1 => blanket_core::pixels::extract_i32_channel::<1, $wide>(pixels, output, channel),
                        2 => blanket_core::pixels::extract_i32_channel::<2, $wide>(pixels, output, channel),
                        3 => blanket_core::pixels::extract_i32_channel::<3, $wide>(pixels, output, channel),
                        4 => blanket_core::pixels::extract_i32_channel::<4, $wide>(pixels, output, channel),
                        _ => unreachable!(),
                    }
                };
            }
            if depth > 8 {
                extract!(true);
            } else {
                extract!(false);
            }
        }
        let mut parameters = std::mem::zeroed();
        opj_set_default_encoder_parameters(&raw mut parameters);
        parameters.tcp_numlayers = 1;
        parameters.cp_disto_alloc = 1;
        parameters.tcp_rates[0] = 0.0;
        parameters.numresolution = (image.width().min(image.height()).ilog2() + 1).min(6) as i32;
        if opj_setup_encoder(handles.codec, &raw mut parameters, handles.image) == 0 {
            return Err(PyOSError::new_err("could not configure JPEG 2000 encoder"));
        }
        if u64::from(image.width()) * u64::from(image.height()) >= 256 * 1024 {
            handles.configure_threads();
        }
        if opj_start_compress(handles.codec, handles.image, handles.stream) == 0
            || opj_encode(handles.codec, handles.stream) == 0
            || opj_end_compress(handles.codec, handles.stream) == 0
        {
            return Err(PyOSError::new_err("could not encode JPEG 2000 image"));
        }
    }
    drop(handles);
    Ok(buffer.output)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jp2_color_space_errors_are_unsupported() {
        let image = Image::from_pixels(2, 2, PixelMode::Rgb, vec![0; 12], None).unwrap();
        let mut data = encode_jpeg2000(&image).unwrap();
        let rgb_color = b"colr\x01\0\0\0\0\0\x10";
        let offset = data.windows(rgb_color.len()).position(|bytes| bytes == rgb_color).unwrap();
        data[offset + rgb_color.len() - 1] = 18; // Enumerated sYCC color space.
        let error = decode_jpeg2000(&data).unwrap_err();
        assert_eq!(error.kind(), CodecErrorKind::Unsupported);
        assert_eq!(error.to_string(), "JPEG 2000 requires grayscale or RGB color space");
    }

    #[test]
    fn input_callbacks_bound_reads_and_preserve_failed_seek_position() {
        let mut buffer = Buffer { input: &[1, 2, 3], .. };
        let context = ptr::from_mut(&mut buffer).cast();
        let mut output = [0xcc_u8; 8];
        // SAFETY: All buffers and the context remain live and match the requested sizes.
        unsafe {
            assert_eq!(read(output.as_mut_ptr().add(1).cast(), 6, context), 3);
            assert_eq!(output, [0xcc, 1, 2, 3, 0xcc, 0xcc, 0xcc, 0xcc]);
            assert_eq!(read(output.as_mut_ptr().cast(), 1, context), usize::MAX);
            assert_eq!(seek(-1, context), 0);
            assert_eq!(seek(4, context), 0);
            assert_eq!(buffer.position, 3);
            assert_eq!(skip(-2, context), -2);
            assert_eq!(read(output.as_mut_ptr().cast(), 1, context), 1);
            assert_eq!(output[0], 2);
        }
    }

    #[test]
    fn output_callbacks_support_header_rewrites_and_zero_filled_holes() {
        let mut buffer = Buffer { writing: true, .. };
        let context = ptr::from_mut(&mut buffer).cast();
        let mut input = [1_u8, 2, 3];
        // SAFETY: The callback only reads the provided input and writes its live context.
        unsafe {
            assert_eq!(write(input.as_mut_ptr().cast(), input.len(), context), 3);
            assert_eq!(seek(1, context), 1);
            assert_eq!(write(input.as_mut_ptr().cast(), 1, context), 1);
            assert_eq!(seek(5, context), 1);
            assert_eq!(write(input.as_mut_ptr().cast(), 1, context), 1);
            assert_eq!(buffer.output, [1, 1, 3, 0, 0, 1]);
            assert_eq!(seek(i64::MAX, context), 0);
            assert_eq!(buffer.position, 6);
        }
    }
}
