use std::ffi::{CStr, c_int, c_uint};
use std::mem::MaybeUninit;
use std::path::PathBuf;
use std::ptr::{null, null_mut};
use std::slice;

use aom_sys as ffi;
use blanket_video::{DecoderConfig, EncodedVideo, FrameEncoder, FrameFormat, FramePixels, FrameRate, Mp4Writer, Progress, VideoSample, Yuv420};
use pyo3::exceptions::{PyOSError, PyValueError};
use pyo3::prelude::*;

use crate::obu::{decoder_config, strip_temporal_delimiter};

// Encoder control IDs from aom/aomcx.h.
const AOME_SET_CPUUSED: c_int = 13;
const AOME_SET_CQ_LEVEL: c_int = 25;
const AV1E_SET_ROW_MT: c_int = 32;
const AV1E_SET_MATRIX_COEFFICIENTS: c_int = 47;
const AV1E_SET_COLOR_RANGE: c_int = 52;
const AV1E_SET_TIMING_INFO_TYPE: c_int = 111;

struct Context(Box<ffi::aom_codec_ctx_t>);

impl Drop for Context {
    fn drop(&mut self) {
        // SAFETY: The context is live and uniquely owned.
        unsafe { ffi::aom_codec_destroy(&raw mut *self.0) };
    }
}

pub(super) struct Encoder {
    context: Context,
    width: u16,
    height: u16,
    rate: FrameRate,
    path: Option<PathBuf>,
    writer: Option<Mp4Writer>,
}

impl Encoder {
    pub(super) fn new(width: u32, height: u32, rate: FrameRate, crf: u32, path: Option<PathBuf>) -> PyResult<Self> {
        let too_large = || PyValueError::new_err(format!("AV1 video dimensions are too large: {width}x{height}"));
        let width = u16::try_from(width).map_err(|_| too_large())?;
        let height = u16::try_from(height).map_err(|_| too_large())?;
        // libaom limits both timebase terms to 1e9.
        let timebase_term = |term| {
            i32::try_from(term).ok().filter(|&term| term <= 1_000_000_000).ok_or_else(|| PyValueError::new_err("fps terms are too large for AV1"))
        };
        let timebase = ffi::aom_rational { num: timebase_term(rate.denominator.get())?, den: timebase_term(rate.numerator.get())? };
        if width == 0 || height == 0 || !width.is_multiple_of(2) || !height.is_multiple_of(2) {
            return Err(PyValueError::new_err("4:2:0 frames require positive even dimensions"));
        }

        let mut config = MaybeUninit::uninit();
        // SAFETY: The interface is static and config points to writable storage.
        let (iface, mut config) = unsafe {
            let iface = ffi::aom_codec_av1_cx();
            check(ffi::aom_codec_enc_config_default(iface, config.as_mut_ptr(), ffi::AOM_USAGE_GOOD_QUALITY))?;
            (iface, config.assume_init())
        };
        config.g_w = u32::from(width);
        config.g_h = u32::from(height);
        config.g_timebase = timebase;
        config.g_threads = std::thread::available_parallelism().map_or(1, |threads| threads.get().min(8) as u32);
        config.rc_end_usage = ffi::aom_rc_mode_AOM_Q;
        config.rc_dropframe_thresh = 0;
        config.rc_min_quantizer = 0;
        config.rc_max_quantizer = 63;
        config.save_as_annexb = 0;

        // SAFETY: libaom requires a zero-initialized context. All fields accept zero.
        let mut context = Box::new(unsafe { std::mem::zeroed::<ffi::aom_codec_ctx_t>() });
        // SAFETY: The context and initialized config match the supplied libaom ABI.
        unsafe {
            check(ffi::aom_codec_enc_init_ver(&raw mut *context, iface, &raw const config, 0, ffi::AOM_ENCODER_ABI_VERSION as c_int))?;
        }
        let mut context = Context(context);
        let ctx = &raw mut *context.0;
        // SAFETY: The context is live and each variadic argument has its declared C type.
        unsafe {
            check(ffi::aom_codec_control(ctx, AOME_SET_CPUUSED, 6 as c_int))?;
            check(ffi::aom_codec_control(ctx, AOME_SET_CQ_LEVEL, crf as c_uint))?;
            check(ffi::aom_codec_control(ctx, AV1E_SET_ROW_MT, 1 as c_uint))?;
            check(ffi::aom_codec_control(ctx, AV1E_SET_MATRIX_COEFFICIENTS, ffi::aom_matrix_coefficients_AOM_CICP_MC_BT_601 as c_int))?;
            check(ffi::aom_codec_control(ctx, AV1E_SET_COLOR_RANGE, ffi::aom_color_range_AOM_CR_FULL_RANGE as c_int))?;
            check(ffi::aom_codec_control(ctx, AV1E_SET_TIMING_INFO_TYPE, ffi::aom_timing_info_type_t_AOM_TIMING_UNSPECIFIED as c_int))?;
        }
        Ok(Self { context, width, height, rate, path, writer: None })
    }

    fn collect_packets(&mut self) -> PyResult<bool> {
        let mut output = false;
        let mut iter = null();
        loop {
            // SAFETY: The context is live and iter is null or from the previous call.
            let Some(packet) = (unsafe { ffi::aom_codec_get_cx_data(&raw mut *self.context.0, &raw mut iter).as_ref() }) else {
                return Ok(output);
            };
            output = true;
            if packet.kind != ffi::aom_codec_cx_pkt_kind_AOM_CODEC_CX_FRAME_PKT {
                continue;
            }
            // SAFETY: The packet kind selects the frame union member. Its nonempty
            // payload remains valid through the MP4 write, before the next codec call.
            let frame = unsafe { packet.data.frame };
            if frame.sz == 0 || frame.buf.is_null() {
                return Err(PyOSError::new_err("libaom returned an empty AV1 frame"));
            }
            let sample = strip_temporal_delimiter(unsafe { slice::from_raw_parts(frame.buf.cast(), frame.sz) })?;
            let writer = match &mut self.writer {
                Some(writer) => writer,
                writer => {
                    writer.insert(Mp4Writer::new(self.width, self.height, self.rate, DecoderConfig::Av1(decoder_config(sample)?), self.path.take())?)
                }
            };
            writer.push(VideoSample { data: sample, pts: frame.pts, is_sync: frame.flags & ffi::AOM_FRAME_IS_KEY != 0 })?;
        }
    }
}

impl FrameEncoder for Encoder {
    type FrameBuffer = Yuv420;

    fn alloc_buffer(width: u16, height: u16, _format: FrameFormat) -> PyResult<Self::FrameBuffer> {
        Yuv420::new(width, height)
    }

    fn pack(frame: FramePixels<'_>, buffer: &mut Self::FrameBuffer, _format: FrameFormat) -> PyResult<()> {
        buffer.pack_frame(frame)
    }

    fn push_packed(&mut self, buffer: &mut Self::FrameBuffer, pts: i64) -> PyResult<()> {
        let mut image = MaybeUninit::uninit();
        // SAFETY: The even dimensions and alignment of 1 match the writable I420
        // buffer. The codec consumes the borrowed image during the call.
        unsafe {
            let image = ffi::aom_img_wrap(
                image.as_mut_ptr(),
                ffi::aom_img_fmt_AOM_IMG_FMT_I420,
                u32::from(self.width),
                u32::from(self.height),
                1,
                buffer.as_mut_bytes().as_mut_ptr(),
            );
            if image.is_null() {
                return Err(PyOSError::new_err("libaom could not wrap the AV1 frame"));
            }
            let status = ffi::aom_codec_encode(&raw mut *self.context.0, image, pts, 1, 0);
            ffi::aom_img_free(image);
            check(status)?;
        }
        self.collect_packets()?;
        Ok(())
    }

    fn finish(mut self, progress: &Progress) -> PyResult<EncodedVideo> {
        loop {
            // SAFETY: A null image flushes delayed frames from the live context.
            check(unsafe { ffi::aom_codec_encode(&raw mut *self.context.0, null_mut(), 0, 0, 0) })?;
            if !self.collect_packets()? {
                break;
            }
            progress.checkpoint()?;
        }
        self.writer.ok_or_else(|| PyOSError::new_err("libaom returned no AV1 frames"))?.finish()
    }
}

fn check(status: ffi::aom_codec_err_t) -> PyResult<()> {
    if status == ffi::aom_codec_err_t_AOM_CODEC_OK {
        return Ok(());
    }
    // SAFETY: libaom returns a static, null-terminated error string.
    let message = unsafe { CStr::from_ptr(ffi::aom_codec_err_to_string(status)) };
    Err(PyOSError::new_err(format!("libaom AV1 encoder: {}", message.to_string_lossy())))
}
