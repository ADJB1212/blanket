use std::ffi::{CStr, c_int};
use std::ptr::{NonNull, null_mut};
use std::slice;

use blanket_codec_common::CodecErrorKind;
use blanket_core::Image;
use blanket_video::{ChromaFormat, CodecDecoder, ColorInfo, ColorMatrix, TrackInfo, YuvFrame, iter_length_prefixed_nals, yuv_to_rgb_image};
use pyo3::prelude::*;
use vvdec_sys as ffi;

struct Handle(NonNull<ffi::vvdecDecoder>);

// SAFETY: The vvdec decoder handle is uniquely owned by VvcDecoder and never accessed concurrently.
unsafe impl Send for Handle {}

impl Drop for Handle {
    fn drop(&mut self) {
        // SAFETY: The handle is live and uniquely owned.
        unsafe { ffi::vvdec_decoder_close(self.0.as_ptr()) };
    }
}

struct FrameGuard<'a> {
    handle: &'a Handle,
    frame: *mut ffi::vvdecFrame,
}

impl Drop for FrameGuard<'_> {
    fn drop(&mut self) {
        // SAFETY: `frame` was returned by this live decoder handle and has not yet been unreferenced.
        unsafe { ffi::vvdec_frame_unref(self.handle.0.as_ptr(), self.frame) };
    }
}

pub(super) struct VvcDecoder {
    handle: Handle,
    nal_length_size: u8,
    pending_headers: Vec<u8>,
    au_buf: Vec<u8>,
    ready: Option<Image>,
    flushing: bool,
    color: Option<ColorInfo>,
}

impl VvcDecoder {
    pub(super) fn open(track: &TrackInfo) -> PyResult<Box<dyn CodecDecoder>> {
        let (nal_length_size, pending_headers) = parse_vvcc(&track.config)?;
        // SAFETY: vvdecParams accepts zeroed initialization before vvdec_params_default.
        let mut params: ffi::vvdecParams = unsafe { std::mem::zeroed() };
        // SAFETY: Initializes default vvdec decoder parameters in writable storage.
        unsafe { ffi::vvdec_params_default(&raw mut params) };
        params.logLevel = ffi::VVDEC_SILENT;
        params.threads = std::thread::available_parallelism().map_or(1, |threads| threads.get().min(8) as c_int);
        params.errHandlingFlags = ffi::VVDEC_ERR_HANDLING_OFF;

        // SAFETY: `params` is initialized and valid for `vvdec_decoder_open`.
        let handle =
            NonNull::new(unsafe { ffi::vvdec_decoder_open(&raw mut params) }).ok_or_else(|| corrupt_error("could not open the VVdeC decoder"))?;
        Ok(Box::new(Self {
            handle: Handle(handle),
            nal_length_size,
            pending_headers,
            au_buf: Vec::new(),
            ready: None,
            flushing: false,
            color: track.color,
        }))
    }
}

impl CodecDecoder for VvcDecoder {
    fn decode_sample(&mut self, data: &[u8]) -> PyResult<()> {
        self.au_buf.clear();
        if !self.pending_headers.is_empty() {
            self.au_buf.extend_from_slice(&self.pending_headers);
            self.pending_headers.clear();
        }
        for nalu in iter_length_prefixed_nals(data, self.nal_length_size) {
            let nalu = nalu?;
            self.au_buf.extend_from_slice(&[0, 0, 0, 1]);
            self.au_buf.extend_from_slice(nalu);
        }
        if self.au_buf.is_empty() {
            return Err(corrupt_error("empty VVC video sample"));
        }
        let len = c_int::try_from(self.au_buf.len()).map_err(|_| corrupt_error("VVC access unit exceeds 32-bit length"))?;
        // SAFETY: vvdecAccessUnit accepts zeroed initialization before vvdec_accessUnit_default.
        let mut au: ffi::vvdecAccessUnit = unsafe { std::mem::zeroed() };
        // SAFETY: Initializes `au` fields to defaults.
        unsafe { ffi::vvdec_accessUnit_default(&raw mut au) };
        au.payload = self.au_buf.as_mut_ptr();
        au.payloadSize = len;
        au.payloadUsedSize = len;

        let mut frame: *mut ffi::vvdecFrame = null_mut();
        // SAFETY: The decoder handle, access unit, and output frame pointer are live.
        let ret = unsafe { ffi::vvdec_decode(self.handle.0.as_ptr(), &raw mut au, &raw mut frame) };
        match ret {
            ffi::VVDEC_OK => {
                if !frame.is_null() {
                    let _guard = FrameGuard { handle: &self.handle, frame };
                    // SAFETY: `frame` is live until `_guard` drops.
                    self.ready = Some(unsafe { convert_vvdec_frame(&*frame, self.color) }?);
                }
                Ok(())
            }
            ffi::VVDEC_TRY_AGAIN => Ok(()),
            _ => Err(decoder_error(&self.handle, ret)),
        }
    }

    fn flush(&mut self) -> PyResult<()> {
        self.flushing = true;
        Ok(())
    }

    fn next_frame(&mut self) -> PyResult<Option<Image>> {
        if let Some(image) = self.ready.take() {
            return Ok(Some(image));
        }
        if !self.flushing {
            return Ok(None);
        }
        let mut frame: *mut ffi::vvdecFrame = null_mut();
        // SAFETY: The decoder handle and output frame pointer are live.
        let ret = unsafe { ffi::vvdec_flush(self.handle.0.as_ptr(), &raw mut frame) };
        match ret {
            ffi::VVDEC_EOF => {
                self.flushing = false;
                Ok(None)
            }
            ffi::VVDEC_OK => {
                if frame.is_null() {
                    self.flushing = false;
                    return Ok(None);
                }
                let _guard = FrameGuard { handle: &self.handle, frame };
                // SAFETY: `frame` is live until `_guard` drops.
                unsafe { convert_vvdec_frame(&*frame, self.color) }.map(Some)
            }
            _ => Err(decoder_error(&self.handle, ret)),
        }
    }
}

fn parse_vvcc(config: &[u8]) -> PyResult<(u8, Vec<u8>)> {
    if config.len() < 6 {
        return Err(corrupt_error("truncated VVC decoder configuration record"));
    }
    let flags = config[4];
    let nal_length_size = ((flags >> 1) & 0x03) + 1;
    if !matches!(nal_length_size, 1 | 2 | 4) {
        return Err(corrupt_error("invalid VVC NAL length size"));
    }
    let mut pos = 5_usize;
    if (flags & 1) != 0 {
        let header = config.get(pos..pos + 3).ok_or_else(|| corrupt_error("truncated VVC PTL header"))?;
        let num_sublayers = (header[1] >> 4) & 0x07;
        pos += 3;
        let constraint_byte = *config.get(pos).ok_or_else(|| corrupt_error("truncated VVC PTL record"))?;
        let constraint_len = usize::from(constraint_byte & 0x3f);
        pos += 3 + constraint_len;
        if num_sublayers > 1 {
            let sublayer_flags = *config.get(pos).ok_or_else(|| corrupt_error("truncated VVC sublayer levels"))?;
            pos += 1 + sublayer_flags.count_ones() as usize;
        }
        let num_sub_profiles = usize::from(*config.get(pos).ok_or_else(|| corrupt_error("truncated VVC sub-profiles"))?);
        pos += 1 + num_sub_profiles * 4 + 6;
    }
    let num_arrays = usize::from(*config.get(pos).ok_or_else(|| corrupt_error("truncated VVC parameter array count"))?);
    pos += 1;
    let mut annexb = Vec::new();
    for _ in 0..num_arrays {
        let array_header = *config.get(pos).ok_or_else(|| corrupt_error("truncated VVC parameter array header"))?;
        pos += 1;
        let nal_type = array_header & 0x1f;
        let num_nalus = if matches!(nal_type, 12 | 13) {
            1
        } else {
            let count_bytes = config.get(pos..pos + 2).ok_or_else(|| corrupt_error("truncated VVC parameter count"))?;
            pos += 2;
            usize::from(u16::from_be_bytes([count_bytes[0], count_bytes[1]]))
        };
        for _ in 0..num_nalus {
            let len_bytes = config.get(pos..pos + 2).ok_or_else(|| corrupt_error("truncated VVC parameter length"))?;
            pos += 2;
            let len = usize::from(u16::from_be_bytes([len_bytes[0], len_bytes[1]]));
            let nalu = config.get(pos..pos + len).ok_or_else(|| corrupt_error("truncated VVC parameter NAL unit"))?;
            pos += len;
            annexb.extend_from_slice(&[0, 0, 0, 1]);
            annexb.extend_from_slice(nalu);
        }
    }
    Ok((nal_length_size, annexb))
}

unsafe fn convert_vvdec_frame(frame: &ffi::vvdecFrame, container_color: Option<ColorInfo>) -> PyResult<Image> {
    let width = frame.width;
    let height = frame.height;
    let bit_depth = u8::try_from(frame.bitDepth).map_err(|_| corrupt_error("invalid VVC bit depth"))?;
    let chroma = match frame.colorFormat {
        ffi::VVDEC_CF_YUV400_PLANAR => ChromaFormat::Mono,
        ffi::VVDEC_CF_YUV420_PLANAR => ChromaFormat::Yuv420,
        ffi::VVDEC_CF_YUV422_PLANAR => ChromaFormat::Yuv422,
        ffi::VVDEC_CF_YUV444_PLANAR => ChromaFormat::Yuv444,
        _ => return Err(CodecErrorKind::Unsupported.into_pyerr("unsupported VVC chroma format".to_owned(), Some("MP4"), "decode")),
    };
    let y_stride = frame.planes[0].stride as usize;
    let y_plane = plane_slice(&frame.planes[0])?;
    let (u_plane, v_plane, u_stride, v_stride) = if chroma == ChromaFormat::Mono {
        (&[][..], &[][..], 0, 0)
    } else {
        (plane_slice(&frame.planes[1])?, plane_slice(&frame.planes[2])?, frame.planes[1].stride as usize, frame.planes[2].stride as usize)
    };

    // SAFETY: If `picAttributes` and `vui` are non-null, they remain valid for the lifetime of `frame`.
    let vui = unsafe { frame.picAttributes.as_ref().and_then(|attr| attr.vui.as_ref()) };
    let (mc, full_range) = match vui {
        Some(vui) => {
            let mc = if vui.colourDescriptionPresentFlag {
                vui.matrixCoefficients
            } else {
                container_color.map_or(2, |c| i32::from(c.matrix_coefficients))
            };
            let full_range = vui.videoFullRangeFlag || (!vui.videoSignalTypePresentFlag && container_color.is_some_and(|c| c.full_range));
            (mc, full_range)
        }
        None => (container_color.map_or(2, |c| i32::from(c.matrix_coefficients)), container_color.is_some_and(|c| c.full_range)),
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

fn plane_slice<'a>(plane: &ffi::vvdecPlane) -> PyResult<&'a [u8]> {
    if plane.ptr.is_null() {
        return Err(corrupt_error("VVdeC returned a null image plane"));
    }
    let len = (plane.stride as usize).checked_mul(plane.height as usize).ok_or_else(|| corrupt_error("VVC plane size overflow"))?;
    // SAFETY: The plane pointer is valid for `len` bytes until `vvdec_frame_unref` is called.
    Ok(unsafe { slice::from_raw_parts(plane.ptr, len) })
}

fn decoder_error(handle: &Handle, ret: c_int) -> PyErr {
    // SAFETY: `handle` is live and `vvdec_get_last_error` / `vvdec_get_error_msg` return C strings.
    let detail = unsafe {
        let last = ffi::vvdec_get_last_error(handle.0.as_ptr());
        if !last.is_null() && *last != 0 {
            CStr::from_ptr(last)
        } else {
            let msg = ffi::vvdec_get_error_msg(ret);
            if msg.is_null() { c"unknown error" } else { CStr::from_ptr(msg) }
        }
    };
    corrupt_error(&format!("VVdeC VVC decoder ({ret}): {}", detail.to_string_lossy()))
}

fn corrupt_error(message: &str) -> PyErr {
    CodecErrorKind::Corrupt.into_pyerr(message.to_owned(), Some("MP4"), "decode")
}
