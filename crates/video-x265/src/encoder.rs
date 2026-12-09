use std::ffi::CString;
use std::num::NonZeroU32;
use std::ptr::{NonNull, null, null_mut};
use std::slice;

use blanket_video::{DecoderConfig, Mp4Writer, Video, VideoSample};
use pyo3::exceptions::{PyOSError, PyValueError};
use pyo3::prelude::*;
use x265_sys as ffi;

struct Parameters(NonNull<ffi::x265_param>);

impl Drop for Parameters {
    fn drop(&mut self) {
        // SAFETY: This allocation came from x265_param_alloc and is uniquely owned.
        unsafe { ffi::x265_param_free(self.0.as_ptr()) };
    }
}

struct Picture(NonNull<ffi::x265_picture>);

impl Drop for Picture {
    fn drop(&mut self) {
        // SAFETY: This allocation came from x265_picture_alloc and is uniquely owned.
        unsafe { ffi::x265_picture_free(self.0.as_ptr()) };
    }
}

pub(super) struct Encoder {
    handle: Handle,
    picture: Picture,
    reconstructed: Picture,
    width: usize,
    planes: [Vec<u8>; 3],
    writer: Mp4Writer,
    sample: Vec<u8>,
}

impl Encoder {
    pub(super) fn new(width: u32, height: u32, fps: NonZeroU32, crf: u8) -> PyResult<Self> {
        if width < 64 || height < 64 || !width.is_multiple_of(2) || !height.is_multiple_of(2) {
            return Err(PyValueError::new_err(format!(
                "video frames must have even dimensions of at least 64 pixels per side, got {width}x{height}"
            )));
        }
        let too_large = || PyValueError::new_err(format!("video dimensions are too large: {width}x{height}"));
        let width = u16::try_from(width).map_err(|_| too_large())?;
        let height = u16::try_from(height).map_err(|_| too_large())?;
        let samples = i32::from(width).checked_mul(i32::from(height)).ok_or_else(too_large)? as usize;

        // SAFETY: The versioned API reports the depth of the linked build.
        unsafe {
            let api = ffi::x265_api_get_217(0);
            if api.is_null() || (*api).bit_depth != 8 {
                return Err(PyOSError::new_err("incompatible x265 library; expected the build-217 8-bit API"));
            }
        }

        // SAFETY: The allocator takes no arguments and returns an owned pointer or null.
        let parameters =
            Parameters(NonNull::new(unsafe { ffi::x265_param_alloc() }).ok_or_else(|| PyOSError::new_err("could not allocate x265 parameters"))?);
        let params = parameters.0.as_ptr();
        let dimensions = CString::new(format!("{width}x{height}")).expect("dimension text has no null bytes");
        let fps_option = CString::new(format!("{fps}/1")).expect("frame rate text has no null bytes");
        let crf = CString::new(crf.to_string()).expect("integer text has no null bytes");
        // SAFETY: params is live and uniquely owned. The option strings are null terminated.
        unsafe {
            if ffi::x265_param_default_preset(params, c"medium".as_ptr(), null()) < 0 {
                return Err(PyOSError::new_err("could not initialize x265 parameters"));
            }
            // The x265 4.3 builds can differ in layout, so keep params opaque.
            for (name, value) in [
                (c"input-res", dimensions.as_c_str()),
                (c"fps", fps_option.as_c_str()),
                (c"crf", crf.as_c_str()),
                (c"input-csp", c"i420"),
                (c"annexb", c"0"),
                (c"repeat-headers", c"0"),
                (c"open-gop", c"0"),
                (c"vui-timing-info", c"1"),
                (c"copy-pic", c"1"),
                (c"info", c"0"),
                (c"log-level", c"-1"),
                // Match Blanket's full-range BT.601 conversion and centered chroma.
                (c"range", c"full"),
                (c"colormatrix", c"smpte170m"),
                (c"chromaloc", c"1"),
            ] {
                if ffi::x265_param_parse(params, name.as_ptr(), value.as_ptr()) < 0 {
                    return Err(PyOSError::new_err(format!("could not set x265 option {}", name.to_string_lossy())));
                }
            }
        }

        // SAFETY: The allocator takes no arguments and returns an owned pointer or null.
        let picture = Picture::new()?;
        let reconstructed = Picture::new()?;
        // SAFETY: Both allocations are live and params is initialized. Access only
        // the picture prefix shared by the build-217 headers.
        unsafe {
            ffi::x265_picture_init(params, picture.0.as_ptr());
            ffi::x265_picture_init(params, reconstructed.0.as_ptr());
            let stride = i32::from(width);
            (*picture.0.as_ptr()).stride = [stride, stride / 2, stride / 2, 0];
        }
        // SAFETY: x265 copies the initialized parameters into the returned encoder.
        let handle =
            NonNull::new(unsafe { ffi::x265_encoder_open_217(params) }).ok_or_else(|| PyOSError::new_err("could not open the x265 encoder"))?;
        let handle = Handle(handle);
        let mut nals = null_mut();
        let mut count = 0;
        // SAFETY: The encoder is live and both output pointers are writable.
        let status = unsafe { ffi::x265_encoder_headers(handle.0.as_ptr(), &raw mut nals, &raw mut count) };
        if status <= 0 || count == 0 {
            return Err(PyOSError::new_err("could not write x265 stream headers"));
        }
        // SAFETY: The successful call returned count NALs owned by the live encoder.
        let headers = unsafe { decoder_config(slice::from_raw_parts(nals, count as usize)) }?;
        let writer = Mp4Writer::new(width, height, fps, DecoderConfig::Hevc(headers));
        Ok(Self {
            handle,
            picture,
            reconstructed,
            width: usize::from(width),
            planes: [vec![0; samples], vec![0; samples / 4], vec![0; samples / 4]],
            writer,
            sample: Vec::new(),
        })
    }

    pub(super) fn push(&mut self, pixels: &[u8], pts: i64) -> PyResult<()> {
        pack_planes(pixels, self.width, &mut self.planes);
        let [y, cb, cr] = &mut self.planes;
        let picture = self.picture.0.as_ptr();
        // SAFETY: The picture is initialized and all planes are live with the configured strides.
        unsafe {
            (*picture).planes = [y.as_mut_ptr().cast(), cb.as_mut_ptr().cast(), cr.as_mut_ptr().cast(), null_mut()];
            (*picture).pts = pts;
        }
        self.encode(picture)?;
        Ok(())
    }

    pub(super) fn finish(mut self) -> PyResult<Video> {
        while self.encode(null_mut())? {}
        self.writer.finish()
    }

    fn encode(&mut self, picture: *mut ffi::x265_picture) -> PyResult<bool> {
        let mut nals = null_mut();
        let mut count = 0;
        let reconstructed = self.reconstructed.0.as_ptr();
        // SAFETY: The encoder and output pointers are live. Input is either our initialized
        // picture with live planes, which x265 copies, or null to drain the encoder.
        let status = unsafe { ffi::x265_encoder_encode(self.handle.0.as_ptr(), &raw mut nals, &raw mut count, picture, reconstructed) };
        if status < 0 {
            return Err(PyOSError::new_err("x265 failed to encode a video frame"));
        }
        if status == 0 {
            return Ok(false);
        }
        if count == 0 {
            return Err(PyOSError::new_err("x265 returned an empty video frame"));
        }

        self.sample.clear();
        let mut is_sync = false;
        // SAFETY: The successfully encoded picture contains a PTS. Its NALs are
        // valid until the next call or encoder close.
        let pts = unsafe {
            for nal in slice::from_raw_parts(nals, count as usize) {
                is_sync |= matches!(nal.type_, 16..=21);
                self.sample.extend_from_slice(slice::from_raw_parts(nal.payload, nal.sizeBytes as usize));
            }
            (*reconstructed).pts
        };
        self.writer.push(VideoSample { data: &self.sample, pts, is_sync })?;
        Ok(true)
    }
}

struct Handle(NonNull<ffi::x265_encoder>);

impl Drop for Handle {
    fn drop(&mut self) {
        // SAFETY: The live encoder is uniquely owned.
        unsafe { ffi::x265_encoder_close(self.0.as_ptr()) };
    }
}

impl Picture {
    fn new() -> PyResult<Self> {
        // SAFETY: The allocator takes no arguments and returns an owned pointer or null.
        NonNull::new(unsafe { ffi::x265_picture_alloc() }).map(Self).ok_or_else(|| PyOSError::new_err("could not allocate an x265 picture"))
    }
}

unsafe fn decoder_config(nals: &[ffi::x265_nal]) -> PyResult<Vec<u8>> {
    let mut parameters = [None; 3];
    for nal in nals.iter().filter(|nal| matches!(nal.type_, 32..=34)) {
        // SAFETY: The caller guarantees that all payload pointers are live.
        let payload = unsafe { slice::from_raw_parts(nal.payload, nal.sizeBytes as usize) };
        parameters[(nal.type_ - 32) as usize] = payload.get(4..);
    }
    let [Some(vps), Some(sps), Some(pps)] = parameters else {
        return Err(PyOSError::new_err("x265 did not return all HEVC parameter sets"));
    };

    // The SPS starts with a one-byte layer description and 12 bytes of general
    // profile_tier_level, after the NAL header and emulation-prevention removal.
    let mut prefix = Vec::with_capacity(13);
    let mut zeroes = 0;
    for &byte in sps.iter().skip(2) {
        if zeroes == 2 && byte == 3 {
            zeroes = 0;
            continue;
        }
        prefix.push(byte);
        if prefix.len() == 13 {
            break;
        }
        zeroes = if byte == 0 { zeroes + 1 } else { 0 };
    }
    let [layers, profile @ ..] = <[u8; 13]>::try_from(prefix).map_err(|_| PyOSError::new_err("x265 returned a truncated HEVC SPS"))?;
    let temporal_layers = ((layers >> 1) & 7) + 1;
    let mut config = vec![1];
    config.extend_from_slice(&profile);
    // Unspecified segmentation, parallelism and average rate, 4:2:0, 8-bit.
    config.extend_from_slice(&[0xf0, 0, 0xfc, 0xfd, 0xf8, 0xf8, 0, 0]);
    config.extend_from_slice(&[0x40 | (temporal_layers << 3) | ((layers & 1) << 2) | 3, 3]);
    for (nal_type, parameter) in [(32, vps), (33, sps), (34, pps)] {
        let size = u16::try_from(parameter.len()).map_err(|_| PyOSError::new_err("HEVC parameter set is too large"))?;
        config.extend_from_slice(&[0x80 | nal_type, 0, 1]);
        config.extend_from_slice(&size.to_be_bytes());
        config.extend_from_slice(parameter);
    }
    Ok(config)
}

fn pack_planes(pixels: &[u8], width: usize, planes: &mut [Vec<u8>; 3]) {
    let [y, cb, cr] = planes;
    for (row_pair, (source, luma)) in pixels.chunks_exact(width * 6).zip(y.chunks_exact_mut(width * 2)).enumerate() {
        let (top, bottom) = source.split_at(width * 3);
        let (y_top, y_bottom) = luma.split_at_mut(width);
        for x in (0..width).step_by(2) {
            let offset = x * 3;
            y_top[x] = top[offset];
            y_top[x + 1] = top[offset + 3];
            y_bottom[x] = bottom[offset];
            y_bottom[x + 1] = bottom[offset + 3];
            let chroma = row_pair * (width / 2) + x / 2;
            for (channel, plane) in [(1, &mut *cb), (2, &mut *cr)] {
                let offset = offset + channel;
                let sum = u16::from(top[offset]) + u16::from(top[offset + 3]) + u16::from(bottom[offset]) + u16::from(bottom[offset + 3]);
                plane[chroma] = ((sum + 2) / 4) as u8;
            }
        }
    }
}
