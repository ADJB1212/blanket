use std::ffi::{CStr, c_int};
use std::ptr::{NonNull, null_mut};
use std::sync::Once;

use blanket_codec_common::{CodecErrorKind, max_image_pixels};
use blanket_core::Image;
use blanket_video::{
    ChromaFormat, CodecDecoder, ColorInfo, ColorMatrix, TrackInfo, YuvFrame, borrow_plane, iter_length_prefixed_nals, yuv_to_rgb_image,
};
use de265_sys as ffi;
use pyo3::prelude::*;

static VERBOSITY_INIT: Once = Once::new();

struct Context(NonNull<ffi::de265_decoder_context>);

// SAFETY: The libde265 decoder context is uniquely owned by HevcDecoder and never accessed concurrently.
unsafe impl Send for Context {}

impl Drop for Context {
    fn drop(&mut self) {
        // SAFETY: The decoder context is live and uniquely owned.
        unsafe { ffi::de265_free_decoder(self.0.as_ptr()) };
    }
}

struct PictureGuard<'a> {
    ctx: &'a Context,
}

impl Drop for PictureGuard<'_> {
    fn drop(&mut self) {
        // SAFETY: The decoder context is live and currently holds a peeked picture.
        unsafe { ffi::de265_release_next_picture(self.ctx.0.as_ptr()) };
    }
}

pub(super) struct HevcDecoder {
    context: Context,
    nal_length_size: u8,
    has_more: bool,
    color: Option<ColorInfo>,
}

impl HevcDecoder {
    pub(super) fn open(track: &TrackInfo) -> PyResult<Box<dyn CodecDecoder>> {
        VERBOSITY_INIT.call_once(|| {
            // SAFETY: Sets libde265 global verbosity once before decoder creation.
            unsafe { ffi::de265_set_verbosity(0) };
        });
        // SAFETY: Allocates a fresh libde265 decoder context or returns null.
        let ctx = NonNull::new(unsafe { ffi::de265_new_decoder() }).ok_or_else(|| corrupt_error("could not allocate libde265 HEVC decoder"))?;
        let context = Context(ctx);
        // SAFETY: The decoder context is live.
        unsafe {
            let limits = ffi::de265_get_security_limits(context.0.as_ptr());
            if !limits.is_null() {
                (*limits).max_image_size_pixels = max_image_pixels() as u32;
            }
            ffi::de265_set_parameter_bool(context.0.as_ptr(), ffi::DE265_DECODER_PARAM_SUPPRESS_FAULTY_PICTURES, 1);
            let threads = std::thread::available_parallelism().map_or(1, |threads| threads.get().min(8)) as c_int;
            if threads > 1 {
                check_status(ffi::de265_start_worker_threads(context.0.as_ptr(), threads))?;
            }
        }
        let nal_length_size = parse_hvcc(&track.config, |nalu| push_nal(&context, nalu))?;
        Ok(Box::new(Self { context, nal_length_size, has_more: true, color: track.color }))
    }
}

impl CodecDecoder for HevcDecoder {
    fn decode_sample(&mut self, data: &[u8]) -> PyResult<()> {
        for nalu in iter_length_prefixed_nals(data, self.nal_length_size) {
            push_nal(&self.context, nalu?)?;
        }
        self.has_more = true;
        Ok(())
    }

    fn flush(&mut self) -> PyResult<()> {
        // SAFETY: The decoder context is live.
        check_status(unsafe { ffi::de265_flush_data(self.context.0.as_ptr()) })?;
        self.has_more = true;
        Ok(())
    }

    fn next_frame(&mut self) -> PyResult<Option<Image>> {
        let mut full_buffer_retries = 0_u8;
        loop {
            // SAFETY: The decoder context is live.
            let img = unsafe { ffi::de265_peek_next_picture(self.context.0.as_ptr()) };
            if !img.is_null() {
                let guard = PictureGuard { ctx: &self.context };
                // SAFETY: `img` remains valid until `de265_release_next_picture` runs in `guard`.
                let image = unsafe { convert_de265_image(&guard, img, self.color) }?;
                return Ok(Some(image));
            }
            if !self.has_more {
                return Ok(None);
            }
            let mut more: c_int = 0;
            // SAFETY: The decoder context and `more` pointer are live.
            let err = unsafe { ffi::de265_decode(self.context.0.as_ptr(), &raw mut more) };
            match err {
                ffi::DE265_OK => {
                    self.has_more = more != 0;
                    full_buffer_retries = 0;
                }
                ffi::DE265_ERROR_WAITING_FOR_INPUT_DATA => {
                    self.has_more = false;
                    return Ok(None);
                }
                ffi::DE265_ERROR_IMAGE_BUFFER_FULL => {
                    full_buffer_retries += 1;
                    if full_buffer_retries > 2 {
                        return Err(corrupt_error("libde265 decoder stalled with full output buffer"));
                    }
                    self.has_more = true;
                }
                _ => {
                    // SAFETY: `de265_isOK` inspects an error code constant.
                    if unsafe { ffi::de265_isOK(err) } != 0 {
                        self.has_more = more != 0;
                    } else {
                        return Err(status_error(err));
                    }
                }
            }
        }
    }
}

fn push_nal(context: &Context, nalu: &[u8]) -> PyResult<()> {
    let len = c_int::try_from(nalu.len()).map_err(|_| corrupt_error("HEVC NAL unit exceeds 32-bit length"))?;
    // SAFETY: The decoder context is live and `nalu` is valid for `len` bytes.
    let err = unsafe { ffi::de265_push_NAL(context.0.as_ptr(), nalu.as_ptr().cast(), len, 0, null_mut()) };
    check_status(err)
}

fn parse_hvcc(config: &[u8], mut push: impl FnMut(&[u8]) -> PyResult<()>) -> PyResult<u8> {
    if config.len() < 23 {
        return Err(corrupt_error("truncated HEVC decoder configuration record"));
    }
    let nal_length_size = (config[21] & 0x03) + 1;
    if !matches!(nal_length_size, 1 | 2 | 4) {
        return Err(corrupt_error("invalid HEVC NAL length size"));
    }
    let num_arrays = usize::from(config[22]);
    let mut pos = 23_usize;
    for _ in 0..num_arrays {
        if pos + 3 > config.len() {
            return Err(corrupt_error("truncated HEVC parameter array"));
        }
        let count = usize::from(u16::from_be_bytes([config[pos + 1], config[pos + 2]]));
        pos += 3;
        for _ in 0..count {
            let len_bytes = config.get(pos..pos + 2).ok_or_else(|| corrupt_error("truncated HEVC parameter length"))?;
            let len = usize::from(u16::from_be_bytes([len_bytes[0], len_bytes[1]]));
            pos += 2;
            let nalu = config.get(pos..pos + len).ok_or_else(|| corrupt_error("truncated HEVC parameter NAL unit"))?;
            pos += len;
            push(nalu)?;
        }
    }
    Ok(nal_length_size)
}

/// # Safety
/// The picture must be the live output held by guard.
unsafe fn convert_de265_image(guard: &PictureGuard<'_>, img: *const ffi::de265_image, container_color: Option<ColorInfo>) -> PyResult<Image> {
    // SAFETY: The caller ensures `img` is a live `de265_image` pointer.
    let (width, height, chroma, bpp, full_range_flag, mc_raw) = unsafe {
        (
            ffi::de265_get_image_width(img, 0),
            ffi::de265_get_image_height(img, 0),
            ffi::de265_get_chroma_format(img),
            ffi::de265_get_bits_per_pixel(img, 0),
            ffi::de265_get_image_full_range_flag(img),
            ffi::de265_get_image_matrix_coefficients(img),
        )
    };
    let width = u32::try_from(width).map_err(|_| corrupt_error("invalid HEVC frame width"))?;
    let height = u32::try_from(height).map_err(|_| corrupt_error("invalid HEVC frame height"))?;
    let bit_depth = u8::try_from(bpp).map_err(|_| corrupt_error("invalid HEVC bit depth"))?;
    let chroma = match chroma {
        ffi::de265_chroma_mono => ChromaFormat::Mono,
        ffi::de265_chroma_420 => ChromaFormat::Yuv420,
        ffi::de265_chroma_422 => ChromaFormat::Yuv422,
        ffi::de265_chroma_444 => ChromaFormat::Yuv444,
        _ => return Err(CodecErrorKind::Unsupported.into_pyerr("unsupported HEVC chroma format".to_owned(), Some("MP4"), "decode")),
    };
    // SAFETY: `img` is live and chroma channel indices are valid when chroma is present.
    if chroma != ChromaFormat::Mono && unsafe { ffi::de265_get_bits_per_pixel(img, 1) != bpp || ffi::de265_get_bits_per_pixel(img, 2) != bpp } {
        return Err(CodecErrorKind::Unsupported.into_pyerr("unsupported HEVC chroma bit depth".to_owned(), Some("MP4"), "decode"));
    }
    let mut y_stride: c_int = 0;
    let mut u_stride: c_int = 0;
    let mut v_stride: c_int = 0;
    // SAFETY: `img` is live and channel indices 0..=2 are valid.
    let (y_ptr, u_ptr, v_ptr) = unsafe {
        (
            ffi::de265_get_image_plane(img, 0, &raw mut y_stride),
            ffi::de265_get_image_plane(img, 1, &raw mut u_stride),
            ffi::de265_get_image_plane(img, 2, &raw mut v_stride),
        )
    };
    let y_stride = usize::try_from(y_stride).map_err(|_| corrupt_error("invalid HEVC luma stride"))?;
    let bytes = if bit_depth > 8 { 2 } else { 1 };
    // SAFETY: The picture guard holds the decoder's strided luma storage, including row padding.
    let y_plane = unsafe { borrow_plane(guard, y_ptr, y_stride, width as usize, height as usize, bytes) }?;
    let (u_plane, v_plane) = if chroma == ChromaFormat::Mono {
        Default::default()
    } else {
        // SAFETY: `img` is live and chroma planes exist when chroma != Mono.
        let ch_height = unsafe { ffi::de265_get_image_height(img, 1) };
        let ch_height = usize::try_from(ch_height).map_err(|_| corrupt_error("invalid HEVC chroma height"))?;
        let u_stride = usize::try_from(u_stride).map_err(|_| corrupt_error("invalid HEVC chroma stride"))?;
        let v_stride = usize::try_from(v_stride).map_err(|_| corrupt_error("invalid HEVC chroma stride"))?;
        // SAFETY: Both chroma channels belong to the guarded picture.
        let ch_width = unsafe { ffi::de265_get_image_width(img, 1) };
        let ch_width = usize::try_from(ch_width).map_err(|_| corrupt_error("invalid HEVC chroma width"))?;
        // SAFETY: The guard keeps the strided chroma planes and their row padding live.
        unsafe {
            (borrow_plane(guard, u_ptr, u_stride, ch_width, ch_height, bytes)?, borrow_plane(guard, v_ptr, v_stride, ch_width, ch_height, bytes)?)
        }
    };

    let mc = if mc_raw == 2 { container_color.map_or(mc_raw, |c| i32::from(c.matrix_coefficients)) } else { mc_raw };
    let full_range = if full_range_flag > 0 {
        true
    } else if mc_raw == 2 {
        container_color.is_some_and(|c| c.full_range)
    } else {
        false
    };

    yuv_to_rgb_image(&YuvFrame {
        width,
        height,
        bit_depth,
        chroma,
        full_range,
        matrix: ColorMatrix::from_cicp(mc, width, height)?,
        planes: [y_plane, u_plane, v_plane],
    })
}

fn check_status(err: ffi::de265_error) -> PyResult<()> {
    // SAFETY: `de265_isOK` inspects an error code constant.
    if unsafe { ffi::de265_isOK(err) } != 0 {
        return Ok(());
    }
    Err(status_error(err))
}

fn status_error(err: ffi::de265_error) -> PyErr {
    // SAFETY: `de265_get_error_text` returns a static null-terminated string.
    let message = unsafe { CStr::from_ptr(ffi::de265_get_error_text(err)) }.to_string_lossy();
    let kind = if matches!(err, ffi::DE265_ERROR_IMAGE_SIZE_EXCEEDS_SECURITY_LIMIT | ffi::DE265_ERROR_NAL_SIZE_EXCEEDS_SECURITY_LIMIT) {
        CodecErrorKind::ResourceLimit
    } else {
        CodecErrorKind::Corrupt
    };
    kind.into_pyerr(format!("libde265 HEVC decoder: {message}"), Some("MP4"), "decode")
}

fn corrupt_error(message: &str) -> PyErr {
    CodecErrorKind::Corrupt.into_pyerr(message.to_owned(), Some("MP4"), "decode")
}
