use std::ffi::{CStr, c_int, c_uint};
use std::mem::MaybeUninit;
use std::ptr::{NonNull, null, null_mut};
use std::slice;

use aom_sys as ffi;
use blanket_codec_common::{SaveOptions, codec_error, validate_dimensions};
use blanket_core::parallel::deterministic;
use blanket_core::{Image, PixelMode};
use blanket_kernels::color::luminance;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

// Encoder control IDs from aom/aomcx.h.
const AOME_SET_CPUUSED: c_int = 13;
const AOME_SET_CQ_LEVEL: c_int = 25;
const AV1E_SET_ROW_MT: c_int = 32;
const AV1E_SET_COLOR_PRIMARIES: c_int = 45;
const AV1E_SET_TRANSFER_CHARACTERISTICS: c_int = 46;
const AV1E_SET_MATRIX_COEFFICIENTS: c_int = 47;
const AV1E_SET_COLOR_RANGE: c_int = 52;

pub fn encode_avif(image: &Image, pixels: &[u8], options: SaveOptions) -> PyResult<Vec<u8>> {
    if !(1..=10).contains(&options.effort) {
        return Err(PyValueError::new_err("AVIF effort must be between 1 and 10"));
    }
    if !(1..=100).contains(&options.quality) {
        return Err(PyValueError::new_err("AVIF quality must be between 1 and 100"));
    }
    let (width, height) = (image.width(), image.height());
    validate_dimensions(width, height).map_err(codec_error)?;
    let channels = match image.pixel_mode() {
        PixelMode::One | PixelMode::L | PixelMode::La | PixelMode::Rgb | PixelMode::Rgba => image.pixel_mode().channels(),
        mode => return Err(codec_error(format!("cannot write mode {}", mode.as_str()))),
    };
    if width == 0 || height == 0 || pixels.len() != width as usize * height as usize * channels {
        return Err(codec_error("invalid AVIF pixel buffer"));
    }
    let settings = Settings {
        width,
        height,
        speed: c_int::from(10 - options.effort),
        quantizer: (u32::from(100 - options.quality) * 63 + 49) / 99,
        threads: if deterministic() { 1 } else { rayon::current_num_threads().min(8) as u32 },
    };
    let color = settings.encode(pixels, channels, false)?;
    let alpha = if matches!(channels, 2 | 4) && pixels.chunks_exact(channels).any(|p| p[channels - 1] != 255) {
        Some(settings.encode(pixels, channels, true)?)
    } else {
        None
    };
    let mut output = Vec::new();
    avif_serialize::serialize(&mut output, &color, alpha.as_deref(), width, height, 8).map_err(codec_error)?;
    Ok(output)
}

struct Settings {
    width: u32,
    height: u32,
    speed: c_int,
    quantizer: c_uint,
    threads: u32,
}

struct Context(Box<ffi::aom_codec_ctx_t>);

impl Drop for Context {
    fn drop(&mut self) {
        // SAFETY: The initialized context is uniquely owned.
        unsafe { ffi::aom_codec_destroy(&raw mut *self.0) };
    }
}

struct Frame(NonNull<ffi::aom_image_t>);

impl Drop for Frame {
    fn drop(&mut self) {
        // SAFETY: aom_img_alloc allocated both the descriptor and its planes.
        unsafe { ffi::aom_img_free(self.0.as_ptr()) };
    }
}

impl Settings {
    fn encode(&self, pixels: &[u8], channels: usize, alpha: bool) -> PyResult<Vec<u8>> {
        let mut config = MaybeUninit::uninit();
        // SAFETY: The static interface initializes config on success.
        let (iface, mut config) = unsafe {
            let iface = ffi::aom_codec_av1_cx();
            check(ffi::aom_codec_enc_config_default(iface, config.as_mut_ptr(), ffi::AOM_USAGE_ALL_INTRA))?;
            (iface, config.assume_init())
        };
        config.g_w = self.width;
        config.g_h = self.height;
        config.g_threads = self.threads;
        config.g_limit = 1;
        config.g_lag_in_frames = 0;
        config.g_profile = u32::from(!alpha);
        config.monochrome = u32::from(alpha);
        config.rc_end_usage = ffi::aom_rc_mode_AOM_Q;
        config.rc_min_quantizer = 0;
        config.rc_max_quantizer = 63;

        // SAFETY: The C context accepts zero initialization and remains at a stable address.
        let mut context = Box::new(unsafe { std::mem::zeroed::<ffi::aom_codec_ctx_t>() });
        // SAFETY: The config and ABI version match this encoder interface.
        unsafe {
            check(ffi::aom_codec_enc_init_ver(&raw mut *context, iface, &raw const config, 0, ffi::AOM_ENCODER_ABI_VERSION as c_int))?;
        }
        let mut context = Context(context);
        let ctx = &raw mut *context.0;
        // SAFETY: The context is live and each variadic argument has its declared C type.
        unsafe {
            check(ffi::aom_codec_control(ctx, AOME_SET_CPUUSED, self.speed))?;
            check(ffi::aom_codec_control(ctx, AOME_SET_CQ_LEVEL, self.quantizer))?;
            check(ffi::aom_codec_control(ctx, AV1E_SET_ROW_MT, 1 as c_uint))?;
            check(ffi::aom_codec_control(ctx, AV1E_SET_COLOR_RANGE, ffi::aom_color_range_AOM_CR_FULL_RANGE as c_int))?;
            if !alpha {
                check(ffi::aom_codec_control(ctx, AV1E_SET_COLOR_PRIMARIES, ffi::aom_color_primaries_AOM_CICP_CP_BT_709 as c_int))?;
                check(ffi::aom_codec_control(ctx, AV1E_SET_TRANSFER_CHARACTERISTICS, ffi::aom_transfer_characteristics_AOM_CICP_TC_SRGB as c_int))?;
                check(ffi::aom_codec_control(ctx, AV1E_SET_MATRIX_COEFFICIENTS, ffi::aom_matrix_coefficients_AOM_CICP_MC_BT_601 as c_int))?;
            }
        }
        let frame = self.frame(pixels, channels, alpha)?;
        // SAFETY: The frame remains live through the synchronous, zero-lag encode.
        check(unsafe { ffi::aom_codec_encode(ctx, frame.0.as_ptr(), 0, 1, 0) })?;
        let mut iter = null();
        // SAFETY: iter is initially null and only updated by this encoder.
        while let Some(packet) = unsafe { ffi::aom_codec_get_cx_data(ctx, &raw mut iter).as_ref() } {
            if packet.kind == ffi::aom_codec_cx_pkt_kind_AOM_CODEC_CX_FRAME_PKT {
                // SAFETY: The packet kind selects the frame union member.
                let frame = unsafe { packet.data.frame };
                if frame.buf.is_null() || frame.sz == 0 {
                    break;
                }
                // SAFETY: Copy the packet before the next codec call or context destruction.
                let data = unsafe { slice::from_raw_parts(frame.buf.cast::<u8>(), frame.sz) };
                // Omit libaom's empty temporal delimiter from the AVIF item.
                return Ok(data.strip_prefix(&[0x12, 0]).unwrap_or(data).to_vec());
            }
        }
        Err(codec_error("libaom returned no AVIF frame"))
    }

    fn frame(&self, pixels: &[u8], channels: usize, alpha: bool) -> PyResult<Frame> {
        let format = if alpha { ffi::aom_img_fmt_AOM_IMG_FMT_I420 } else { ffi::aom_img_fmt_AOM_IMG_FMT_I444 };
        // SAFETY: A null descriptor requests a new owned allocation with byte alignment.
        let ptr = unsafe { ffi::aom_img_alloc(null_mut(), format, self.width, self.height, 1) };
        let mut frame = Frame(NonNull::new(ptr).ok_or_else(|| codec_error("could not allocate AVIF frame"))?);
        // SAFETY: The descriptor is uniquely owned until the encode call.
        let image = unsafe { frame.0.as_mut() };
        image.monochrome = c_int::from(alpha);
        image.range = ffi::aom_color_range_AOM_CR_FULL_RANGE;
        let width = self.width as usize;
        for (row, input) in pixels.chunks_exact(width * channels).enumerate() {
            // SAFETY: Y and the I444 chroma planes have full resolution and disjoint rows.
            let plane = |index: usize| unsafe {
                let start = image.planes[index].add(row * image.stride[index] as usize);
                slice::from_raw_parts_mut(start.cast::<MaybeUninit<u8>>(), width)
            };
            let y = plane(0);
            if alpha {
                for (out, pixel) in y.iter_mut().zip(input.chunks_exact(channels)) {
                    out.write(pixel[channels - 1]);
                }
                continue;
            }
            let (u, v) = (plane(1), plane(2));
            for (i, pixel) in input.chunks_exact(channels).enumerate() {
                let [luma, cb, cr] = if channels < 3 { [pixel[0], 128, 128] } else { ycbcr(pixel) };
                y[i].write(luma);
                u[i].write(cb);
                v[i].write(cr);
            }
        }
        Ok(frame)
    }
}

// Full-range BT.601, matching avif-serialize's default color box.
fn ycbcr(pixel: &[u8]) -> [u8; 3] {
    let (r, g, b) = (i32::from(pixel[0]), i32::from(pixel[1]), i32::from(pixel[2]));
    let y = luminance(u16::from(pixel[0]), u16::from(pixel[1]), u16::from(pixel[2]));
    let cb = (-11059 * r - 21709 * g + 32768 * b + 32767) >> 16;
    let cr = (32768 * r - 27439 * g - 5329 * b + 32767) >> 16;
    [y as u8, (128 + cb) as u8, (128 + cr) as u8]
}

fn check(status: ffi::aom_codec_err_t) -> PyResult<()> {
    if status == ffi::aom_codec_err_t_AOM_CODEC_OK {
        return Ok(());
    }
    // SAFETY: libaom returns a static, null-terminated error string.
    let message = unsafe { CStr::from_ptr(ffi::aom_codec_err_to_string(status)) };
    Err(codec_error(format!("libaom AVIF encoder: {}", message.to_string_lossy())))
}
