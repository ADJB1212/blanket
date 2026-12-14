use std::ffi::{CStr, c_int, c_uint};
use std::ptr::{null, null_mut};

use aom_sys as ffi;
use blanket_codec_common::{CodecErrorKind, max_image_pixels};
use blanket_core::Image;
use blanket_video::{ChromaFormat, CodecDecoder, ColorInfo, ColorMatrix, TrackInfo, YuvFrame, borrow_plane, yuv_to_rgb_image};
use pyo3::prelude::*;

struct Context(Box<ffi::aom_codec_ctx_t>);

// SAFETY: The libaom decoder context is uniquely owned by Av1Decoder and never accessed concurrently.
unsafe impl Send for Context {}

impl Drop for Context {
    fn drop(&mut self) {
        // SAFETY: The context is live and uniquely owned.
        unsafe { ffi::aom_codec_destroy(&raw mut *self.0) };
    }
}

pub(super) struct Av1Decoder {
    context: Context,
    iter: ffi::aom_codec_iter_t,
    pending_config: Vec<u8>,
    color: Option<ColorInfo>,
}

// SAFETY: `iter` is an opaque libaom iteration cursor only used while `Av1Decoder` is exclusively locked.
unsafe impl Send for Av1Decoder {}

impl Av1Decoder {
    pub(super) fn open(track: &TrackInfo) -> PyResult<Box<dyn CodecDecoder>> {
        if track.config.len() < 4 || (track.config[0] & 0x7f) != 1 {
            return Err(corrupt_error("invalid AV1 decoder configuration record"));
        }
        let threads = std::thread::available_parallelism().map_or(1, |threads| threads.get().min(8) as c_uint);
        let cfg = ffi::aom_codec_dec_cfg_t { threads, w: 0, h: 0, allow_lowbitdepth: 1 };
        // SAFETY: libaom requires a zero-initialized context.
        let mut context = Box::new(unsafe { std::mem::zeroed::<ffi::aom_codec_ctx_t>() });
        // SAFETY: The interface, config, and ABI version match the linked libaom library.
        unsafe {
            let iface = ffi::aom_codec_av1_dx();
            check(ffi::aom_codec_dec_init_ver(&raw mut *context, iface, &raw const cfg, 0, ffi::AOM_DECODER_ABI_VERSION as c_int))?;
        }
        let mut context = Context(context);
        // SAFETY: The decoder context is live and the control ID takes a c_uint limit.
        unsafe {
            check(ffi::aom_codec_control(
                &raw mut *context.0,
                ffi::aom_dec_control_id_AOMD_SET_FRAME_SIZE_LIMIT as c_int,
                max_image_pixels() as c_uint,
            ))?;
        }
        let mut pending_config = Vec::new();
        pending_config
            .try_reserve_exact(track.config.len() - 4)
            .map_err(|_| pyo3::exceptions::PyMemoryError::new_err("cannot allocate AV1 configuration"))?;
        pending_config.extend_from_slice(&track.config[4..]);
        Ok(Box::new(Self { context, iter: null(), pending_config, color: track.color }))
    }
}

impl CodecDecoder for Av1Decoder {
    fn decode_sample(&mut self, data: &[u8]) -> PyResult<()> {
        if data.is_empty() {
            return Err(corrupt_error("empty AV1 video sample"));
        }
        let mut config = std::mem::take(&mut self.pending_config);
        let sample = if !config.is_empty() && !contains_sequence_header(data) {
            config.try_reserve(data.len()).map_err(|_| pyo3::exceptions::PyMemoryError::new_err("cannot allocate AV1 sample"))?;
            config.extend_from_slice(data);
            &config
        } else {
            data
        };
        // SAFETY: The decoder context is live and `sample` is valid for the duration of the call.
        check(unsafe { ffi::aom_codec_decode(&raw mut *self.context.0, sample.as_ptr(), sample.len(), null_mut()) })?;
        self.iter = null();
        Ok(())
    }

    fn flush(&mut self) -> PyResult<()> {
        // SAFETY: Passing null/0 flushes delayed frames from the live libaom decoder.
        check(unsafe { ffi::aom_codec_decode(&raw mut *self.context.0, null(), 0, null_mut()) })?;
        self.iter = null();
        Ok(())
    }

    fn next_frame(&mut self) -> PyResult<Option<Image>> {
        // SAFETY: The context is live and `iter` is null or from the previous `aom_codec_get_frame` call.
        let Some(img) = (unsafe { ffi::aom_codec_get_frame(&raw mut *self.context.0, &raw mut self.iter).as_ref() }) else {
            return Ok(None);
        };
        // SAFETY: The decoder owns the returned image until the next decode call.
        unsafe { convert_aom_image(img, self.color) }.map(Some)
    }
}

/// # Safety
/// The image must be a live libaom output with readable strided planes.
unsafe fn convert_aom_image(img: &ffi::aom_image_t, container_color: Option<ColorInfo>) -> PyResult<Image> {
    let width = img.d_w;
    let height = img.d_h;
    let bit_depth = u8::try_from(img.bit_depth).map_err(|_| corrupt_error("invalid AV1 frame bit depth"))?;
    let (chroma, uv_flip) = if img.monochrome != 0 {
        (ChromaFormat::Mono, false)
    } else {
        match img.fmt {
            ffi::aom_img_fmt_AOM_IMG_FMT_I420 | ffi::aom_img_fmt_AOM_IMG_FMT_I42016 => (ChromaFormat::Yuv420, false),
            ffi::aom_img_fmt_AOM_IMG_FMT_YV12 | ffi::aom_img_fmt_AOM_IMG_FMT_YV1216 => (ChromaFormat::Yuv420, true),
            ffi::aom_img_fmt_AOM_IMG_FMT_I422 | ffi::aom_img_fmt_AOM_IMG_FMT_I42216 => (ChromaFormat::Yuv422, false),
            ffi::aom_img_fmt_AOM_IMG_FMT_I444 | ffi::aom_img_fmt_AOM_IMG_FMT_I44416 => (ChromaFormat::Yuv444, false),
            _ => {
                return Err(CodecErrorKind::Unsupported.into_pyerr("unsupported AV1 pixel format".to_owned(), Some("MP4"), "decode"));
            }
        }
    };

    let (u_idx, v_idx) = if uv_flip { (2, 1) } else { (1, 2) };
    let y_stride = usize::try_from(img.stride[0]).map_err(|_| corrupt_error("invalid AV1 luma stride"))?;
    let u_stride = usize::try_from(img.stride[u_idx]).map_err(|_| corrupt_error("invalid AV1 chroma stride"))?;
    let v_stride = usize::try_from(img.stride[v_idx]).map_err(|_| corrupt_error("invalid AV1 chroma stride"))?;
    let c_height = match chroma {
        ChromaFormat::Mono => 0,
        ChromaFormat::Yuv420 => (height as usize).div_ceil(2),
        ChromaFormat::Yuv422 | ChromaFormat::Yuv444 => height as usize,
    };
    let c_width = if chroma == ChromaFormat::Yuv444 { width as usize } else { (width as usize).div_ceil(2) };
    let bytes = if bit_depth > 8 { 2 } else { 1 };
    // SAFETY: libaom owns the strided planes, including row padding, while img is borrowed.
    let y_plane = unsafe { borrow_plane(img, img.planes[0], y_stride, width as usize, height as usize, bytes) }?;
    let (u_plane, v_plane) = if chroma == ChromaFormat::Mono {
        (&[][..], &[][..])
    } else {
        // SAFETY: Both chroma planes have the subsampled extent for this format.
        unsafe {
            (
                borrow_plane(img, img.planes[u_idx], u_stride, c_width, c_height, bytes)?,
                borrow_plane(img, img.planes[v_idx], v_stride, c_width, c_height, bytes)?,
            )
        }
    };

    let mc = if img.mc == ffi::aom_matrix_coefficients_AOM_CICP_MC_UNSPECIFIED {
        container_color.map_or(img.mc as i32, |c| i32::from(c.matrix_coefficients))
    } else {
        img.mc as i32
    };
    let full_range = if img.range == ffi::aom_color_range_AOM_CR_FULL_RANGE {
        true
    } else if img.mc == ffi::aom_matrix_coefficients_AOM_CICP_MC_UNSPECIFIED {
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
        matrix: ColorMatrix::from_cicp(mc, width, height),
        planes: [y_plane, u_plane, v_plane],
        strides: [y_stride, u_stride, v_stride],
    })
}

fn check(status: ffi::aom_codec_err_t) -> PyResult<()> {
    if status == ffi::aom_codec_err_t_AOM_CODEC_OK {
        return Ok(());
    }
    // SAFETY: libaom returns a static, null-terminated error string.
    let message = unsafe { CStr::from_ptr(ffi::aom_codec_err_to_string(status)) };
    Err(corrupt_error(&format!("libaom AV1 decoder: {}", message.to_string_lossy())))
}

fn contains_sequence_header(mut data: &[u8]) -> bool {
    while let Some(&header) = data.first() {
        let obu_type = (header >> 3) & 0x0f;
        if obu_type == 1 {
            return true;
        }
        if (header & 2) == 0 {
            return false;
        }
        let header_len = 1 + usize::from((header >> 2) & 1);
        let Some(rest) = data.get(header_len..) else {
            return false;
        };
        let mut payload_len = 0_u64;
        let mut size_bytes = 0_usize;
        for (i, &byte) in rest.iter().take(8).enumerate() {
            payload_len |= u64::from(byte & 0x7f) << (i * 7);
            if (byte & 0x80) == 0 {
                size_bytes = i + 1;
                break;
            }
        }
        if size_bytes == 0 {
            return false;
        }
        let Ok(payload_len) = usize::try_from(payload_len) else {
            return false;
        };
        let Some(next) = rest.get(size_bytes..).and_then(|s| s.get(payload_len..)) else {
            return false;
        };
        data = next;
    }
    false
}

fn corrupt_error(message: &str) -> PyErr {
    CodecErrorKind::Corrupt.into_pyerr(message.to_owned(), Some("MP4"), "decode")
}
