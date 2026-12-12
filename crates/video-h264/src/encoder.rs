use std::mem::MaybeUninit;
use std::path::PathBuf;
use std::ptr::{NonNull, null_mut};
use std::slice;

use blanket_video::{
    DecoderConfig, EncodedVideo, FrameEncoder, FrameFormat, FramePixels, FrameRate, Mp4Writer, Progress, VideoSample, Yuv420,
    iter_length_prefixed_nals,
};
use pyo3::exceptions::{PyOSError, PyValueError};
use pyo3::prelude::*;
use x264_sys as ffi;

struct Handle(NonNull<ffi::x264_t>);

impl Drop for Handle {
    fn drop(&mut self) {
        // SAFETY: This handle uniquely owns the open encoder.
        unsafe { ffi::x264_encoder_close(self.0.as_ptr()) };
    }
}

pub(super) struct Encoder {
    handle: Handle,
    width: i32,
    writer: Mp4Writer,
}

impl Encoder {
    pub(super) fn new(width: u32, height: u32, rate: FrameRate, crf: u8, path: Option<PathBuf>) -> PyResult<Self> {
        if width == 0 || height == 0 || !width.is_multiple_of(2) || !height.is_multiple_of(2) {
            return Err(PyValueError::new_err("4:2:0 frames require positive even dimensions"));
        }
        let too_large = || PyValueError::new_err(format!("video dimensions are too large: {width}x{height}"));
        let width = u16::try_from(width).map_err(|_| too_large())?;
        let height = u16::try_from(height).map_err(|_| too_large())?;
        i32::from(width).checked_mul(i32::from(height)).ok_or_else(too_large)?;

        // SAFETY: x264 initializes the entire parameter structure.
        let mut params = unsafe {
            let mut params = MaybeUninit::uninit();
            ffi::x264_param_default(params.as_mut_ptr());
            params.assume_init()
        };
        params.i_width = i32::from(width);
        params.i_height = i32::from(height);
        params.i_csp = ffi::X264_CSP_I420 as i32;
        params.i_bitdepth = 8;
        params.i_log_level = ffi::X264_LOG_NONE;
        params.i_fps_num = rate.numerator.get();
        params.i_fps_den = rate.denominator.get();
        params.b_vfr_input = 0;
        params.b_annexb = 0;
        params.b_repeat_headers = 0;
        params.rc.i_rc_method = ffi::X264_RC_CRF as i32;
        params.rc.f_rf_constant = f32::from(crf);
        // Blanket packs full-range BT.601 with centered chroma.
        params.vui.b_fullrange = 1;
        params.vui.i_colmatrix = 6;
        params.vui.i_chroma_loc = 1;
        // SAFETY: The build-165 API copies the initialized parameters.
        let ptr = unsafe { ffi::x264_encoder_open_165(&raw mut params) };
        let handle = Handle(NonNull::new(ptr).ok_or_else(|| PyOSError::new_err("could not open the x264 encoder"))?);
        let mut nals = null_mut();
        let mut count = 0;
        // SAFETY: The encoder is live and both output pointers are writable.
        let size = unsafe { ffi::x264_encoder_headers(ptr, &raw mut nals, &raw mut count) };
        // SAFETY: The headers remain valid until the next encoder call.
        let headers = unsafe { payload(&handle, nals, count, size) }?;
        let writer = Mp4Writer::new(width, height, rate, DecoderConfig::H264(avcc(headers)?), path)?;
        Ok(Self { handle, width: i32::from(width), writer })
    }

    fn encode(&mut self, picture: *mut ffi::x264_picture_t) -> PyResult<()> {
        let mut nals = null_mut();
        let mut count = 0;
        let mut output = MaybeUninit::zeroed();
        // SAFETY: Input planes stay live until x264 copies them, or input is null to drain.
        let size = unsafe { ffi::x264_encoder_encode(self.handle.0.as_ptr(), &raw mut nals, &raw mut count, picture, output.as_mut_ptr()) };
        if size == 0 {
            return Ok(());
        }
        // SAFETY: The output is consumed before any subsequent encoder call.
        let data = unsafe { payload(&self.handle, nals, count, size) }?;
        // SAFETY: A positive byte count means x264 populated the output picture.
        let output = unsafe { output.assume_init() };
        self.writer.push(VideoSample { data, pts: output.i_pts, is_sync: output.b_keyframe != 0 })
    }
}

// Caller must pass the results of one x264 call and consume them before the next.
unsafe fn payload(_handle: &Handle, nals: *const ffi::x264_nal_t, count: i32, size: i32) -> PyResult<&[u8]> {
    if size <= 0 || count <= 0 || nals.is_null() {
        return Err(PyOSError::new_err("x264 failed to produce video data"));
    }
    // SAFETY: x264 stores all NAL payloads contiguously starting at the first one.
    Ok(unsafe { slice::from_raw_parts((*nals).p_payload, size as usize) })
}

fn avcc(headers: &[u8]) -> PyResult<Vec<u8>> {
    let invalid = || PyOSError::new_err("invalid x264 parameter sets");
    let mut nals = iter_length_prefixed_nals(headers, 4);
    let sps = nals.next().ok_or_else(invalid)??;
    let pps = nals.next().ok_or_else(invalid)??;
    if sps.len() < 4 || sps[0] & 31 != 7 || pps.is_empty() || pps[0] & 31 != 8 {
        return Err(invalid());
    }
    // Four-byte sample lengths, one SPS and one PPS.
    let mut config = vec![1, sps[1], sps[2], sps[3], 0xff];
    for (count, nal) in [(0xe1, sps), (1, pps)] {
        config.push(count);
        let len = u16::try_from(nal.len()).map_err(|_| invalid())?;
        config.extend_from_slice(&len.to_be_bytes());
        config.extend_from_slice(nal);
    }
    if matches!(sps[1], 100 | 110 | 122 | 244) {
        config.extend_from_slice(&[0xfd, 0xf8, 0xf8, 0]);
    }
    Ok(config)
}

impl FrameEncoder for Encoder {
    type FrameBuffer = Yuv420;

    fn alloc_buffer(width: u16, height: u16, _: FrameFormat) -> PyResult<Yuv420> {
        Yuv420::new(width, height)
    }

    fn pack(frame: FramePixels<'_>, buffer: &mut Yuv420, _: FrameFormat) -> PyResult<()> {
        buffer.pack_frame(frame)
    }

    fn push_packed(&mut self, buffer: &mut Yuv420, pts: i64) -> PyResult<()> {
        // SAFETY: x264_picture_init initializes a picture without allocating planes.
        let mut picture = unsafe {
            let mut picture = MaybeUninit::uninit();
            ffi::x264_picture_init(picture.as_mut_ptr());
            picture.assume_init()
        };
        let [y, u, v] = buffer.planes_mut().map(<[u8]>::as_mut_ptr);
        picture.img.i_csp = ffi::X264_CSP_I420 as i32;
        picture.img.i_plane = 3;
        picture.img.plane = [y, u, v, null_mut()];
        picture.img.i_stride = [self.width, self.width / 2, self.width / 2, 0];
        picture.i_pts = pts;
        self.encode(&raw mut picture)
    }

    fn finish(mut self, progress: &Progress) -> PyResult<EncodedVideo> {
        // SAFETY: The encoder remains open throughout draining.
        while unsafe { ffi::x264_encoder_delayed_frames(self.handle.0.as_ptr()) } > 0 {
            self.encode(null_mut())?;
            progress.checkpoint()?;
        }
        self.writer.finish()
    }
}
