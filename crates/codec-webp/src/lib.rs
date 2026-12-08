use std::borrow::Borrow;
use std::marker::PhantomData;
use std::mem::MaybeUninit;
use std::ptr::NonNull;

use blanket_codec_common::{DecodeError, SaveOptions, codec_error, validate_dimensions};
use blanket_core::parallel::deterministic;
use blanket_core::{Image, PixelMode};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

const MAX_FRAME_DURATION_MS: u32 = (1 << 24) - 1;
const MAX_WEBP_DIMENSION: u32 = libwebp_sys::WEBP_MAX_DIMENSION;
const MAX_INPUT_BYTES: usize = 64 * 1024 * 1024;
const MAX_CANVAS_PIXELS: u64 = 64 * 1024 * 1024;
const MAX_ANIMATION_PIXELS: u64 = 256 * 1024 * 1024;
const MAX_ANIMATION_FRAMES: u32 = 4096;

struct Features {
    width: u32,
    height: u32,
    has_alpha: bool,
    has_animation: bool,
}

fn features(data: &[u8]) -> Result<Features, DecodeError> {
    let mut features = MaybeUninit::<libwebp_sys::WebPBitstreamFeatures>::zeroed();
    // SAFETY: input and output are valid for the call. Success initializes the features.
    let features = unsafe {
        let status = libwebp_sys::WebPGetFeatures(data.as_ptr(), data.len(), features.as_mut_ptr());
        if status != libwebp_sys::VP8StatusCode::VP8_STATUS_OK {
            return Err(DecodeError::with_diagnostic_source(std::io::Error::other(format!("invalid WebP bitstream: {status:?}"))));
        }
        features.assume_init()
    };
    if features.width <= 0 || features.height <= 0 {
        return Err("invalid WebP dimensions".into());
    }
    Ok(Features {
        width: features.width as u32,
        height: features.height as u32,
        has_alpha: features.has_alpha != 0,
        has_animation: features.has_animation != 0,
    })
}

fn check_decode_limits(data: &[u8], width: u32, height: u32) -> Result<(), DecodeError> {
    if data.len() > MAX_INPUT_BYTES {
        return Err(format!("WebP input size limit exceeded ({MAX_INPUT_BYTES} bytes)").into());
    }
    if width > MAX_WEBP_DIMENSION || height > MAX_WEBP_DIMENSION || u64::from(width) * u64::from(height) > MAX_CANVAS_PIXELS {
        return Err(format!("WebP canvas size limit exceeded ({MAX_WEBP_DIMENSION} per side, {MAX_CANVAS_PIXELS} pixels)").into());
    }
    Ok(())
}

pub fn inspect(data: &[u8]) -> Result<blanket_codec_common::ImageHeader, String> {
    let info = features(data)?;
    blanket_codec_common::ImageHeader::new(info.width, info.height, if info.has_alpha { "RGBA" } else { "RGB" }, 8)
}

pub fn decode_webp(data: &[u8]) -> Result<Image, DecodeError> {
    decode_with_size(data, None)
}

pub fn decode_scaled(data: &[u8], size: (u32, u32)) -> Result<Image, DecodeError> {
    decode_with_size(data, Some(size))
}

fn decode_with_size(data: &[u8], size: Option<(u32, u32)>) -> Result<Image, DecodeError> {
    let features = features(data)?;
    validate_dimensions(features.width, features.height)?;
    // Preserve the existing first-frame behavior for animated containers.
    if features.has_animation {
        if size.is_some() {
            return Err("scaled decoding is unsupported for animated WebP".into());
        }
        check_decode_limits(data, features.width, features.height)?;
        let (mut decoder, info) = AnimDecoder::new(data)?;
        let blends = features.has_alpha && decoder.first_frame_blends()?;
        let (pixels, _) = decoder.next_frame()?;
        let (mode, pixels) = if features.has_alpha {
            let mut pixels = pixels.to_vec();
            if blends {
                // Frame zero blends onto transparent black. libwebp skips that blend.
                for pixel in pixels.as_chunks_mut::<4>().0 {
                    if pixel[3] == 0 {
                        *pixel = [0; 4];
                    }
                }
            }
            (PixelMode::Rgba, pixels)
        } else {
            (PixelMode::Rgb, pixels.as_chunks::<4>().0.iter().flat_map(|&[r, g, b, _]| [r, g, b]).collect())
        };
        return Image::from_pixels(info.canvas_width, info.canvas_height, mode, pixels, Some("WEBP".into())).map_err(DecodeError::with_source);
    }
    check_decode_limits(data, features.width, features.height)?;
    let (width, height) = size.unwrap_or((features.width, features.height));
    if width == 0 || height == 0 || width > features.width || height > features.height {
        return Err("invalid scaled WebP dimensions".into());
    }
    let mode = if features.has_alpha { PixelMode::Rgba } else { PixelMode::Rgb };
    let stride = (width as usize).checked_mul(mode.channels()).ok_or("WebP row size overflow")?;
    let length = stride.checked_mul(height as usize).ok_or("WebP buffer size overflow")?;
    let stride = i32::try_from(stride).map_err(DecodeError::with_source)?;
    let mut pixels = Vec::<u8>::new();
    pixels.try_reserve_exact(length).map_err(DecodeError::with_source)?;
    if (width, height) != (features.width, features.height) {
        let mut config = libwebp_sys::WebPDecoderConfig::new().map_err(|()| "cannot initialize WebP decoder")?;
        config.options.use_scaling = 1;
        config.options.scaled_width = width as i32;
        config.options.scaled_height = height as i32;
        config.output.colorspace = if features.has_alpha { libwebp_sys::WEBP_CSP_MODE::MODE_RGBA } else { libwebp_sys::WEBP_CSP_MODE::MODE_RGB };
        config.output.is_external_memory = 1;
        config.output.u.RGBA = libwebp_sys::WebPRGBABuffer { rgba: pixels.as_mut_ptr(), stride, size: length };
        // SAFETY: the initialized decoder writes into the externally owned buffer,
        // whose capacity and stride cover the requested output. FreeDecBuffer never
        // frees external storage and is called on both success and failure.
        let status = unsafe {
            let status = libwebp_sys::WebPDecode(data.as_ptr(), data.len(), &raw mut config);
            libwebp_sys::WebPFreeDecBuffer(&raw mut config.output);
            status
        };
        if status != libwebp_sys::VP8StatusCode::VP8_STATUS_OK {
            if status == libwebp_sys::VP8StatusCode::VP8_STATUS_OUT_OF_MEMORY {
                return Err("WebP decoder memory limit exceeded".into());
            }
            if status == libwebp_sys::VP8StatusCode::VP8_STATUS_UNSUPPORTED_FEATURE {
                return Err("unsupported WebP scaled decoding feature".into());
            }
            return Err(format!("WebP scaled decode failed: {status:?}").into());
        }
        // SAFETY: successful decoding initialized every requested output sample.
        unsafe { pixels.set_len(length) };
        return Image::from_pixels(width, height, mode, pixels, Some("WEBP".into())).map_err(DecodeError::with_source);
    }
    // SAFETY: dimensions and capacity cover every packed output row. The Into
    // APIs write the entire buffer on success and never retain its pointer.
    let output = unsafe {
        if features.has_alpha {
            libwebp_sys::WebPDecodeRGBAInto(data.as_ptr(), data.len(), pixels.as_mut_ptr(), length, stride)
        } else {
            libwebp_sys::WebPDecodeRGBInto(data.as_ptr(), data.len(), pixels.as_mut_ptr(), length, stride)
        }
    };
    if output.is_null() {
        return Err("invalid WebP bitstream".into());
    }
    // SAFETY: successful decoding initialized all length bytes above.
    unsafe { pixels.set_len(length) };
    Image::from_pixels(width, height, mode, pixels, Some("WEBP".into())).map_err(DecodeError::with_source)
}

pub fn encode_webp(image: &Image, pixels: &[u8], options: SaveOptions) -> PyResult<Vec<u8>> {
    encode_webp_config(image, pixels, options, None)
}

pub fn encode_webp_variant(image: &Image, options: SaveOptions, method: u8) -> PyResult<Vec<u8>> {
    encode_webp_config(image, image.pixel_data()?, options, Some(method.min(6)))
}

fn encode_webp_config(image: &Image, pixels: &[u8], options: SaveOptions, method: Option<u8>) -> PyResult<Vec<u8>> {
    let mode = image.pixel_mode();
    match mode {
        PixelMode::L | PixelMode::Rgb | PixelMode::Rgba => {}
        _ => return Err(PyValueError::new_err("unsupported mode for WebP")),
    }
    let quality = if options.lossless { 75.0 } else { f32::from(options.quality.min(100)) };
    let mut config = encoder_config(options.lossless, quality)?;
    config.method = i32::from(method.unwrap_or(4));
    config.exact = i32::from(method.is_some() || mode == PixelMode::L);
    let mut picture = Picture::new(image.width(), image.height())?;
    picture.import(pixels, mode)?;
    let mut writer = MemoryWriter::new();
    picture.0.writer = Some(libwebp_sys::WebPMemoryWrite);
    picture.0.custom_ptr = (&raw mut writer.0).cast();
    // SAFETY: config, picture, and writer are initialized and live through the call.
    // WebPEncode validates the config before encoding.
    if unsafe { libwebp_sys::WebPEncode(&raw const config, &raw mut picture.0) } == 0 {
        return Err(codec_error(format!("WebP encode failed: {:?}", picture.0.error_code)));
    }
    if writer.0.mem.is_null() {
        return Err(codec_error("WebP encoder returned no data"));
    }
    // SAFETY: the writer owns these initialized bytes and frees them after the copy.
    Ok(unsafe { std::slice::from_raw_parts(writer.0.mem, writer.0.size) }.to_vec())
}

#[must_use]
pub fn backend_version() -> String {
    // SAFETY: this version query takes no arguments.
    let version = unsafe { libwebp_sys::WebPGetDecoderVersion() } as u32;
    let (major, minor, patch) = ((version >> 16) & 0xff, (version >> 8) & 0xff, version & 0xff);
    format!("{major}.{minor}.{patch}")
}

pub fn decode_sequence(data: &[u8]) -> Result<blanket_codec_common::Sequence, DecodeError> {
    decode_frames(data, None, &blanket_core::progress::Progress::default())
}

pub fn index_sequence(data: &[u8]) -> Result<blanket_codec_common::SequenceInfo, String> {
    use blanket_codec_common::{SequenceInfo, validate_frame_budget};
    let info = features(data)?;
    validate_dimensions(info.width, info.height)?;
    let (count, loop_count) = if info.has_animation {
        let input = libwebp_sys::WebPData { bytes: data.as_ptr(), size: data.len() };
        // SAFETY: Input outlives the demuxer; a nonnull demuxer is deleted after querying it.
        unsafe {
            let demuxer = libwebp_sys::WebPDemuxInternal(&raw const input, 0, std::ptr::null_mut(), libwebp_sys::WEBP_DEMUX_ABI_VERSION as i32);
            if demuxer.is_null() {
                return Err("invalid WebP animation".into());
            }
            let count = libwebp_sys::WebPDemuxGetI(demuxer, libwebp_sys::WebPFormatFeature::WEBP_FF_FRAME_COUNT);
            let loop_count = libwebp_sys::WebPDemuxGetI(demuxer, libwebp_sys::WebPFormatFeature::WEBP_FF_LOOP_COUNT);
            libwebp_sys::WebPDemuxDelete(demuxer);
            (count, Some(loop_count))
        }
    } else {
        (1, None)
    };
    let mut total = 0;
    for _ in 0..count {
        validate_frame_budget(&mut total, info.width, info.height)?;
    }
    if count == 0 {
        return Err("WebP contains no frames".into());
    }
    Ok(SequenceInfo { count: count as usize, loop_count, default_image: false })
}

pub fn decode_frame(data: &[u8], target: usize) -> Result<blanket_codec_common::Sequence, DecodeError> {
    decode_frames(data, Some(target), &blanket_core::progress::Progress::default())
}

pub fn decode_frames(
    data: &[u8], target: Option<usize>, progress: &blanket_core::progress::Progress,
) -> Result<blanket_codec_common::Sequence, DecodeError> {
    use blanket_codec_common::{Frame, Sequence, decode_checkpoint, validate_frame_budget};
    let info = features(data)?;
    if !info.has_animation {
        return decode_webp(data).map(Sequence::single);
    }
    check_decode_limits(data, info.width, info.height)?;
    let (mut decoder, anim_info) = AnimDecoder::new(data)?;
    let (width, height) = (anim_info.canvas_width, anim_info.canvas_height);
    let canvas_pixels = u64::from(width) * u64::from(height);
    if anim_info.frame_count > MAX_ANIMATION_FRAMES || canvas_pixels * u64::from(anim_info.frame_count) > MAX_ANIMATION_PIXELS {
        return Err(format!("WebP animation limit exceeded ({MAX_ANIMATION_FRAMES} frames, {MAX_ANIMATION_PIXELS} decoded pixels)").into());
    }
    let mut sequence = Sequence { loop_count: Some(anim_info.loop_count), ..Sequence::default() };
    let mut timestamp = 0;
    let mut total = 0;
    let mut frame_index = 0;
    while decoder.has_more_frames() {
        validate_frame_budget(&mut total, width, height)?;
        let (pixels, end) = decoder.next_frame()?;
        let duration = end.checked_sub(timestamp).filter(|d| (0..=MAX_FRAME_DURATION_MS as i32).contains(d)).ok_or(if end < 0 {
            "WebP animation duration limit exceeded"
        } else {
            "invalid WebP timestamp"
        })?;
        timestamp = end;
        if target.is_none_or(|target| target == frame_index) {
            sequence.frames.push(Frame {
                image: Image::from_pixels(width, height, PixelMode::Rgba, pixels.to_vec(), Some("WEBP".into())).map_err(DecodeError::with_source)?,
                duration: Some(f64::from(duration)),
                disposal: 0,
                blend: 0,
            });
        }
        decode_checkpoint(progress)?;
        if target == Some(frame_index) {
            return Ok(sequence);
        }
        frame_index += 1;
    }
    Ok(sequence)
}

struct AnimDecoder<'a> {
    ptr: NonNull<libwebp_sys::WebPAnimDecoder>,
    input: PhantomData<&'a [u8]>,
    frame_bytes: usize,
}

impl<'a> AnimDecoder<'a> {
    fn new(data: &'a [u8]) -> Result<(Self, libwebp_sys::WebPAnimInfo), DecodeError> {
        let mut options = MaybeUninit::<libwebp_sys::WebPAnimDecoderOptions>::zeroed();
        // SAFETY: options are initialized before use. The decoder borrows data for 'a.
        let ptr = unsafe {
            if libwebp_sys::WebPAnimDecoderOptionsInit(options.as_mut_ptr()) == 0 {
                return Err("cannot initialize WebP animation decoder".into());
            }
            let mut options = options.assume_init();
            options.color_mode = libwebp_sys::WEBP_CSP_MODE::MODE_RGBA;
            options.use_threads = i32::from(!deterministic());
            let input = libwebp_sys::WebPData { bytes: data.as_ptr(), size: data.len() };
            libwebp_sys::WebPAnimDecoderNew(&raw const input, &raw const options)
        };
        let mut decoder = Self { ptr: NonNull::new(ptr).ok_or("invalid WebP animation")?, input: PhantomData, frame_bytes: 0 };
        let mut info = libwebp_sys::WebPAnimInfo::default();
        // SAFETY: the decoder is live and info is writable.
        if unsafe { libwebp_sys::WebPAnimDecoderGetInfo(decoder.ptr.as_ptr(), &raw mut info) } == 0 {
            return Err("invalid WebP animation".into());
        }
        check_decode_limits(data, info.canvas_width, info.canvas_height)?;
        decoder.frame_bytes = (u64::from(info.canvas_width) * u64::from(info.canvas_height) * 4) as usize;
        Ok((decoder, info))
    }

    fn has_more_frames(&self) -> bool {
        // SAFETY: the decoder is live.
        unsafe { libwebp_sys::WebPAnimDecoderHasMoreFrames(self.ptr.as_ptr()) != 0 }
    }

    fn first_frame_blends(&self) -> Result<bool, DecodeError> {
        let mut frame = MaybeUninit::<libwebp_sys::WebPIterator>::zeroed();
        // SAFETY: the demuxer belongs to the live decoder. A successful call
        // initializes the iterator, which is released before the demuxer.
        unsafe {
            let demuxer = libwebp_sys::WebPAnimDecoderGetDemuxer(self.ptr.as_ptr());
            if libwebp_sys::WebPDemuxGetFrame(demuxer, 1, frame.as_mut_ptr()) == 0 {
                return Err("invalid WebP animation frame".into());
            }
            let mut frame = frame.assume_init();
            let blends = frame.blend_method == libwebp_sys::WebPMuxAnimBlend::WEBP_MUX_BLEND;
            libwebp_sys::WebPDemuxReleaseIterator(&raw mut frame);
            Ok(blends)
        }
    }

    fn next_frame(&mut self) -> Result<(&[u8], i32), DecodeError> {
        let mut pixels = std::ptr::null_mut();
        let mut timestamp = 0;
        // SAFETY: the decoder is live and both output pointers are writable.
        if unsafe { libwebp_sys::WebPAnimDecoderGetNext(self.ptr.as_ptr(), &raw mut pixels, &raw mut timestamp) } == 0 || pixels.is_null() {
            return Err("invalid WebP animation frame".into());
        }
        // SAFETY: success provides a complete RGBA canvas until the next decode or drop.
        Ok((unsafe { std::slice::from_raw_parts(pixels, self.frame_bytes) }, timestamp))
    }
}

impl Drop for AnimDecoder<'_> {
    fn drop(&mut self) {
        // SAFETY: this wrapper owns the live decoder.
        unsafe { libwebp_sys::WebPAnimDecoderDelete(self.ptr.as_ptr()) };
    }
}

struct AnimEncoder(*mut libwebp_sys::WebPAnimEncoder);

impl AnimEncoder {
    fn error(&self, fallback: &str) -> PyErr {
        // SAFETY: the encoder is live; libwebp returns null or a NUL-terminated message it owns.
        let message = unsafe {
            let message = libwebp_sys::WebPAnimEncoderGetError(self.0);
            (!message.is_null()).then(|| std::ffi::CStr::from_ptr(message).to_string_lossy().into_owned())
        };
        PyValueError::new_err(message.filter(|message| !message.is_empty()).unwrap_or_else(|| fallback.into()))
    }
}

impl Drop for AnimEncoder {
    fn drop(&mut self) {
        // SAFETY: the pointer came from WebPAnimEncoderNewInternal and is deleted once.
        unsafe { libwebp_sys::WebPAnimEncoderDelete(self.0) };
    }
}

struct Picture(libwebp_sys::WebPPicture);

impl Picture {
    fn new(width: u32, height: u32) -> PyResult<Self> {
        if width == 0 || height == 0 || width > MAX_WEBP_DIMENSION || height > MAX_WEBP_DIMENSION {
            return Err(PyValueError::new_err("invalid WebP dimensions"));
        }
        let mut picture = MaybeUninit::<libwebp_sys::WebPPicture>::zeroed();
        // SAFETY: libwebp initializes the zeroed picture on success.
        let mut picture = unsafe {
            if libwebp_sys::WebPPictureInitInternal(picture.as_mut_ptr(), libwebp_sys::WEBP_ENCODER_ABI_VERSION as i32) == 0 {
                return Err(codec_error("failed to initialize WebP picture"));
            }
            picture.assume_init()
        };
        picture.width = width as i32;
        picture.height = height as i32;
        picture.use_argb = 1;
        Ok(Self(picture))
    }

    fn import(&mut self, pixels: &[u8], mode: PixelMode) -> PyResult<()> {
        let stride = self.0.width as usize * mode.channels();
        let length = stride * self.0.height as usize;
        let pixels = pixels.get(..length).ok_or_else(|| codec_error("WebP pixel buffer too short"))?;
        // SAFETY: the picture is initialized and the slice covers every packed row.
        let imported = unsafe {
            match mode {
                PixelMode::L => {
                    let argb = self.allocate_argb()?;
                    for (dst, &gray) in argb.iter_mut().zip(pixels) {
                        dst.write(0xff00_0000 | (u32::from(gray) * 0x0001_0101));
                    }
                    1
                }
                PixelMode::Rgb => libwebp_sys::WebPPictureImportRGB(&raw mut self.0, pixels.as_ptr(), stride as i32),
                PixelMode::Rgba if pixels.as_ptr().addr().is_multiple_of(std::mem::align_of::<u32>()) => {
                    libwebp_sys::WebPPictureImportRGBA(&raw mut self.0, pixels.as_ptr(), stride as i32)
                }
                PixelMode::Rgba => {
                    // libwebp 1.6.0 can read RGBA input as u32 words.
                    let argb = self.allocate_argb()?;
                    for (dst, &[r, g, b, a]) in argb.iter_mut().zip(pixels.as_chunks::<4>().0) {
                        dst.write(u32::from_be_bytes([a, r, g, b]));
                    }
                    1
                }
                _ => return Err(PyValueError::new_err("unsupported mode for WebP")),
            }
        };
        if imported == 0 {
            return Err(codec_error("failed to import WebP pixels"));
        }
        Ok(())
    }

    fn allocate_argb(&mut self) -> PyResult<&mut [MaybeUninit<u32>]> {
        // SAFETY: the initialized picture has use_argb set and validated dimensions.
        if unsafe { libwebp_sys::WebPPictureAlloc(&raw mut self.0) } == 0 {
            return Err(codec_error("failed to allocate WebP pixels"));
        }
        let length = self.0.width as usize * self.0.height as usize;
        // SAFETY: allocation provides packed, writable ARGB storage owned by the picture.
        Ok(unsafe { std::slice::from_raw_parts_mut(self.0.argb.cast(), length) })
    }
}

impl Drop for Picture {
    fn drop(&mut self) {
        // SAFETY: the picture was initialized by WebPPictureInitInternal.
        unsafe { libwebp_sys::WebPPictureFree(&raw mut self.0) };
    }
}

struct MemoryWriter(libwebp_sys::WebPMemoryWriter);

impl MemoryWriter {
    fn new() -> Self {
        let mut writer = MaybeUninit::<libwebp_sys::WebPMemoryWriter>::zeroed();
        // SAFETY: libwebp initializes the writer before it is read.
        unsafe {
            libwebp_sys::WebPMemoryWriterInit(writer.as_mut_ptr());
            Self(writer.assume_init())
        }
    }
}

impl Drop for MemoryWriter {
    fn drop(&mut self) {
        // SAFETY: this wrapper owns the initialized writer and its buffer.
        unsafe { libwebp_sys::WebPMemoryWriterClear(&raw mut self.0) };
    }
}

fn encoder_config(lossless: bool, quality: f32) -> PyResult<libwebp_sys::WebPConfig> {
    let mut config = MaybeUninit::<libwebp_sys::WebPConfig>::zeroed();
    // SAFETY: libwebp initializes the zeroed config on success.
    let mut config = unsafe {
        if libwebp_sys::WebPConfigInitInternal(
            config.as_mut_ptr(),
            libwebp_sys::WebPPreset::WEBP_PRESET_DEFAULT,
            quality,
            libwebp_sys::WEBP_ENCODER_ABI_VERSION as i32,
        ) == 0
        {
            return Err(PyValueError::new_err("failed to initialize WebP encoder"));
        }
        config.assume_init()
    };
    config.lossless = i32::from(lossless);
    config.thread_level = i32::from(!deterministic());
    Ok(config)
}

/// Encode RGB or RGBA frames with Pillow's animated defaults (method 0).
pub fn encode_sequence(sequence: &blanket_codec_common::Sequence<impl Borrow<Image>>, options: SaveOptions) -> PyResult<Vec<u8>> {
    let first = sequence.frames.first().ok_or_else(|| PyValueError::new_err("empty sequence"))?.image.borrow();
    let (width, height) = (first.width(), first.height());
    if width == 0 || height == 0 || width > MAX_WEBP_DIMENSION || height > MAX_WEBP_DIMENSION {
        return Err(PyValueError::new_err("invalid WebP dimensions"));
    }
    let loop_count = sequence.loop_count.unwrap_or(0);
    if loop_count > u32::from(u16::MAX) {
        return Err(PyValueError::new_err("WebP loop must be between 0 and 65535"));
    }
    let mut anim_options = MaybeUninit::<libwebp_sys::WebPAnimEncoderOptions>::zeroed();
    // SAFETY: libwebp initializes the zeroed options on success.
    let mut anim_options = unsafe {
        if libwebp_sys::WebPAnimEncoderOptionsInitInternal(anim_options.as_mut_ptr(), libwebp_sys::WEBP_MUX_ABI_VERSION as i32) == 0 {
            return Err(PyValueError::new_err("failed to initialize WebP encoder"));
        }
        anim_options.assume_init()
    };
    anim_options.anim_params.loop_count = loop_count as i32;
    let mut config = encoder_config(options.lossless, f32::from(options.quality))?;
    config.method = 0;
    // SAFETY: options are initialized; a null result is handled below.
    let encoder = AnimEncoder(unsafe {
        libwebp_sys::WebPAnimEncoderNewInternal(width as i32, height as i32, &raw const anim_options, libwebp_sys::WEBP_MUX_ABI_VERSION as i32)
    });
    if encoder.0.is_null() {
        return Err(PyValueError::new_err("failed to allocate WebP encoder"));
    }
    let mut timestamp: i32 = 0;
    for frame in &sequence.frames {
        let duration = frame.duration.unwrap_or(0.0);
        if !(0.0..f64::from(MAX_FRAME_DURATION_MS + 1)).contains(&duration) {
            return Err(PyValueError::new_err(format!("WebP frame duration must be between 0 and {MAX_FRAME_DURATION_MS} milliseconds")));
        }
        let image = frame.image.borrow();
        let channels = match image.pixel_mode() {
            PixelMode::Rgb => 3,
            PixelMode::Rgba => 4,
            _ => return Err(PyValueError::new_err("unsupported mode for WebP")),
        };
        let pixels = image.pixel_data()?;
        if image.width() != width || image.height() != height || pixels.len() < width as usize * height as usize * channels {
            return Err(PyValueError::new_err("WebP frames must share the canvas size"));
        }
        let mut picture = Picture::new(width, height)?;
        picture.import(pixels, image.pixel_mode())?;
        // SAFETY: encoder, picture, and config are live and initialized.
        if unsafe { libwebp_sys::WebPAnimEncoderAdd(encoder.0, &raw mut picture.0, timestamp, &raw const config) } == 0 {
            return Err(encoder.error("failed to add WebP frame"));
        }
        timestamp = timestamp.checked_add(duration as i32).ok_or_else(|| PyValueError::new_err("WebP duration overflow"))?;
    }
    let mut data = libwebp_sys::WebPData::default();
    // SAFETY: a null frame finalizes the encoder; assembled data is copied before being freed.
    unsafe {
        if libwebp_sys::WebPAnimEncoderAdd(encoder.0, std::ptr::null_mut(), timestamp, std::ptr::null()) == 0 {
            return Err(encoder.error("failed to finalize WebP animation"));
        }
        if libwebp_sys::WebPAnimEncoderAssemble(encoder.0, &raw mut data) == 0 || data.bytes.is_null() {
            return Err(encoder.error("failed to assemble WebP animation"));
        }
        let output = std::slice::from_raw_parts(data.bytes, data.size).to_vec();
        libwebp_sys::WebPDataClear(&mut data);
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;

    fn reference_pixels(encoded: &[u8]) -> Vec<u8> {
        let mut decoder = image_webp::WebPDecoder::new(Cursor::new(encoded)).unwrap();
        let mut pixels = vec![0; decoder.output_buffer_size().unwrap()];
        decoder.read_image(&mut pixels).unwrap();
        pixels
    }

    #[test]
    fn single_image_decode_preserves_animated_webp_first_frame() {
        use blanket_codec_common::{Frame, Sequence};

        for mode in [PixelMode::Rgb, PixelMode::Rgba] {
            let make_frame = |color: [u8; 4]| Frame {
                image: Image::from_pixels(17, 15, mode, color[..mode.channels()].repeat(17 * 15), None).unwrap(),
                duration: Some(100.0),
                disposal: 0,
                blend: 0,
            };
            let sequence = Sequence { frames: vec![make_frame([255, 0, 0, 127]), make_frame([0, 0, 255, 255])], ..Default::default() };
            let encoded = encode_sequence(&sequence, SaveOptions { lossless: true, ..Default::default() }).unwrap();
            assert!(features(&encoded).unwrap().has_animation);
            let image = decode_webp(&encoded).unwrap();
            assert_eq!(image.pixel_mode(), mode);
            assert_eq!(image.size(), (17, 15));
            assert_eq!(image.raw_data().unwrap(), reference_pixels(&encoded));
            assert!(decode_scaled(&encoded, (8, 7)).is_err());
        }
    }

    #[test]
    fn rgba_encoding_accepts_unaligned_pixels() {
        let pixels: Vec<_> = (0..17 * 15 * 4).map(|i| (i * 137 + i / 7) as u8).collect();
        let image = Image::from_pixels(17, 15, PixelMode::Rgba, pixels, None).unwrap();
        let pixels = image.pixel_data().unwrap();
        let alignment = std::mem::align_of::<u32>();
        let mut storage = vec![0; pixels.len() + alignment];
        let start = storage.as_ptr().align_offset(alignment);
        for lossless in [false, true] {
            let options = SaveOptions { lossless, ..Default::default() };
            let aligned = &mut storage[start..][..pixels.len()];
            aligned.copy_from_slice(pixels);
            let expected = encode_webp(&image, aligned, options).unwrap();
            let unaligned = &mut storage[start + 1..][..pixels.len()];
            unaligned.copy_from_slice(pixels);
            assert_eq!(encode_webp(&image, unaligned, options).unwrap(), expected);
        }
    }

    #[test]
    fn scaled_decoding_preserves_full_size_samples_and_validates_output_bounds() {
        for mode in [PixelMode::Rgb, PixelMode::Rgba] {
            let pixels: Vec<_> = (0..17 * 15 * mode.channels()).map(|i| (i * 137 + i / 7) as u8).collect();
            let image = Image::from_pixels(17, 15, mode, pixels, None).unwrap();
            for lossless in [false, true] {
                let encoded = encode_webp(&image, image.pixel_data().unwrap(), SaveOptions { lossless, ..Default::default() }).unwrap();
                let normal = decode_webp(&encoded).unwrap();
                let scaled = decode_scaled(&encoded, (17, 15)).unwrap();
                assert_eq!(normal.raw_data().unwrap(), scaled.raw_data().unwrap());
                for size in [(1, 1), (3, 5), (9, 8)] {
                    let reduced = decode_scaled(&encoded, size).unwrap();
                    assert_eq!(reduced.size(), size);
                    assert_eq!(reduced.pixel_mode(), normal.pixel_mode());
                    assert_eq!(reduced.raw_data().unwrap().len(), size.0 as usize * size.1 as usize * normal.pixel_mode().channels());
                }
                for size in [(0, 1), (1, 0), (18, 15), (17, 16)] {
                    assert!(decode_scaled(&encoded, size).is_err());
                }
                assert!(decode_scaled(&encoded[..encoded.len() / 2], (3, 5)).is_err());
            }
        }
    }

    #[test]
    fn empty_animation_returns_an_error() {
        let sequence = blanket_codec_common::Sequence::<Image>::default();
        assert!(encode_sequence(&sequence, SaveOptions::default()).is_err());
    }

    #[test]
    fn grayscale_encoding_matches_rgb_import_for_lossy_and_lossless() {
        for (width, height) in [(1, 1), (17, 15), (257, 259)] {
            let pixels: Vec<_> = (0..width * height).map(|i| (i * 137 + i / 7) as u8).collect();
            let image = Image::from_pixels(width, height, PixelMode::L, pixels, None).unwrap();
            let pixels = image.pixel_data().unwrap();
            let rgb: Vec<_> = pixels.iter().flat_map(|&v| [v; 3]).collect();
            let rgb_image = Image::from_pixels(width, height, PixelMode::Rgb, rgb, None).unwrap();
            for lossless in [false, true] {
                for quality in [25, 85] {
                    let options = SaveOptions { quality, lossless, ..Default::default() };
                    let reference = encode_webp(&rgb_image, rgb_image.pixel_data().unwrap(), options).unwrap();
                    let encoded = encode_webp(&image, pixels, options).unwrap();
                    assert_eq!(encoded, reference);
                    assert_eq!(decode_webp(&encoded).unwrap().raw_data().unwrap(), reference_pixels(&encoded));
                }
            }
        }
    }
}
