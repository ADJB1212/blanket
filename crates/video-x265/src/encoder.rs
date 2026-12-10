use std::ffi::{CString, c_int, c_void};
use std::path::PathBuf;
use std::ptr::{NonNull, null, null_mut};
use std::slice;
use std::sync::Mutex;

use blanket_video::{DecoderConfig, EncodedVideo, FrameEncoder, FrameFormat, FramePixels, FrameRate, Mp4Writer, Progress, VideoSample, Yuv420};
use pyo3::exceptions::{PyOSError, PyValueError};
use pyo3::prelude::*;
use x265_sys as ffi;

// x265 uses a global recursion guard when looking up external depth variants.
static API_LOOKUP: Mutex<()> = Mutex::new(());

struct Parameters(NonNull<ffi::x265_param>, unsafe extern "C" fn(*mut ffi::x265_param));

impl Drop for Parameters {
    fn drop(&mut self) {
        // SAFETY: This allocation is uniquely owned and is freed by the API that allocated it.
        unsafe { (self.1)(self.0.as_ptr()) };
    }
}

struct Picture(NonNull<ffi::x265_picture>, unsafe extern "C" fn(*mut ffi::x265_picture));

impl Drop for Picture {
    fn drop(&mut self) {
        // SAFETY: This allocation is uniquely owned and is freed by the API that allocated it.
        unsafe { (self.1)(self.0.as_ptr()) };
    }
}

pub(super) enum Planes {
    Eight(Yuv420),
    Wide { storage: Yuv420<u16>, depth: u8 },
}

impl Planes {
    fn new(width: u16, height: u16, format: FrameFormat) -> PyResult<Self> {
        match format {
            FrameFormat::Ycbcr8 => Ok(Self::Eight(Yuv420::new(width, height)?)),
            FrameFormat::Rgb16(depth) => Ok(Self::Wide { storage: Yuv420::new(width, height)?, depth }),
        }
    }

    fn pack(&mut self, frame: FramePixels<'_>) -> PyResult<()> {
        match self {
            Self::Eight(storage) => storage.pack_frame(frame),
            Self::Wide { storage, depth } => storage.pack_frame(frame, *depth),
        }
    }

    fn plane_ptrs(&mut self) -> [*mut c_void; 4] {
        let [y, cb, cr] = match self {
            Self::Eight(storage) => storage.planes_mut().map(|plane| plane.as_mut_ptr().cast()),
            Self::Wide { storage, .. } => storage.planes_mut().map(|plane| plane.as_mut_ptr().cast()),
        };
        [y, cb, cr, null_mut()]
    }
}

type Encode =
    unsafe extern "C" fn(*mut ffi::x265_encoder, *mut *mut ffi::x265_nal, *mut u32, *mut ffi::x265_picture, *mut ffi::x265_picture) -> c_int;

pub(super) struct Encoder {
    handle: Handle,
    picture: Picture,
    reconstructed: Picture,
    encode_frame: Encode,
    writer: Mp4Writer,
    sample: Vec<u8>,
}

impl Encoder {
    pub(super) fn new(width: u32, height: u32, rate: FrameRate, crf: u8, depth: u8, path: Option<PathBuf>) -> PyResult<Self> {
        if width < 64 || height < 64 || !width.is_multiple_of(2) || !height.is_multiple_of(2) {
            return Err(PyValueError::new_err(format!(
                "video frames must have even dimensions of at least 64 pixels per side, got {width}x{height}"
            )));
        }
        let too_large = || PyValueError::new_err(format!("video dimensions are too large: {width}x{height}"));
        let width = u16::try_from(width).map_err(|_| too_large())?;
        let height = u16::try_from(height).map_err(|_| too_large())?;
        i32::from(width).checked_mul(i32::from(height)).ok_or_else(too_large)?;

        let api = {
            let _guard = API_LOOKUP.lock().expect("x265 API lookup does not unwind");
            // SAFETY: The lookup takes a bit depth and returns a stable function table or null.
            unsafe { ffi::x265_api_get_217(i32::from(depth)) }
        };
        // SAFETY: Read only the prefix shared by the build-217 API tables.
        unsafe {
            if api.is_null() || (*api).bit_depth != i32::from(depth) {
                return Err(PyOSError::new_err(format!("the linked x265 library does not support {depth}-bit encoding")));
            }
            if (*api).api_major_version != ffi::X265_MAJOR_VERSION as i32 || (*api).api_build_number != ffi::X265_BUILD as i32 {
                return Err(PyOSError::new_err("incompatible x265 library; expected the build-217 API"));
            }
        }

        // SAFETY: The validated table supplies the matching allocator and destructor.
        let parameters = unsafe {
            let ptr = (*api).param_alloc.expect("x265 param_alloc")();
            let ptr = NonNull::new(ptr).ok_or_else(|| PyOSError::new_err("could not allocate x265 parameters"))?;
            Parameters(ptr, (*api).param_free.expect("x265 param_free"))
        };
        let params = parameters.0.as_ptr();
        let dimensions = CString::new(format!("{width}x{height}")).expect("dimension text has no null bytes");
        let fps_option = CString::new(format!("{}/{}", rate.numerator, rate.denominator)).expect("frame rate text has no null bytes");
        let crf = CString::new(crf.to_string()).expect("integer text has no null bytes");
        // SAFETY: params is live and uniquely owned. The option strings are null terminated.
        unsafe {
            if (*api).param_default_preset.expect("x265 param_default_preset")(params, c"medium".as_ptr(), null()) < 0 {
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
                if (*api).param_parse.expect("x265 param_parse")(params, name.as_ptr(), value.as_ptr()) < 0 {
                    return Err(PyOSError::new_err(format!("could not set x265 option {}", name.to_string_lossy())));
                }
            }
        }

        // SAFETY: The table is validated and params is initialized by the same API.
        let (picture, reconstructed, handle, encode_frame) = unsafe {
            let alloc = (*api).picture_alloc.expect("x265 picture_alloc");
            let free = (*api).picture_free.expect("x265 picture_free");
            let picture = Picture::new(alloc, free)?;
            let reconstructed = Picture::new(alloc, free)?;
            let init = (*api).picture_init.expect("x265 picture_init");
            init(params, picture.0.as_ptr());
            init(params, reconstructed.0.as_ptr());
            // Access only the picture prefix shared by the build-217 headers.
            let stride = i32::from(width) * i32::from(depth.div_ceil(8));
            (*picture.0.as_ptr()).stride = [stride, stride / 2, stride / 2, 0];
            let handle = NonNull::new((*api).encoder_open.expect("x265 encoder_open")(params))
                .ok_or_else(|| PyOSError::new_err("could not open the x265 encoder"))?;
            let handle = Handle(handle, (*api).encoder_close.expect("x265 encoder_close"));
            (picture, reconstructed, handle, (*api).encoder_encode.expect("x265 encoder_encode"))
        };
        let mut nals = null_mut();
        let mut count = 0;
        // SAFETY: The encoder is live and both output pointers are writable.
        let status = unsafe { (*api).encoder_headers.expect("x265 encoder_headers")(handle.0.as_ptr(), &raw mut nals, &raw mut count) };
        if status <= 0 || count == 0 {
            return Err(PyOSError::new_err("could not write x265 stream headers"));
        }
        // SAFETY: The successful call returned count NALs owned by the live encoder.
        let headers = unsafe { decoder_config(slice::from_raw_parts(nals, count as usize), depth) }?;
        let writer = Mp4Writer::new(width, height, rate, DecoderConfig::Hevc(headers), path)?;
        Ok(Self { handle, picture, reconstructed, encode_frame, writer, sample: Vec::new() })
    }
}

impl FrameEncoder for Encoder {
    type FrameBuffer = Planes;

    fn alloc_buffer(width: u16, height: u16, format: FrameFormat) -> PyResult<Self::FrameBuffer> {
        Planes::new(width, height, format)
    }

    fn pack(frame: FramePixels<'_>, buffer: &mut Self::FrameBuffer, _format: FrameFormat) -> PyResult<()> {
        buffer.pack(frame)
    }

    fn push_packed(&mut self, buffer: &mut Self::FrameBuffer, pts: i64) -> PyResult<()> {
        let planes = buffer.plane_ptrs();
        let picture = self.picture.0.as_ptr();
        // SAFETY: The picture is initialized and all planes are live with the configured strides.
        unsafe {
            (*picture).planes = planes;
            (*picture).pts = pts;
        }
        self.encode(picture)?;
        Ok(())
    }

    fn finish(mut self, progress: &Progress) -> PyResult<EncodedVideo> {
        while self.encode(null_mut())? {
            progress.checkpoint()?;
        }
        self.writer.finish()
    }
}

impl Encoder {
    fn encode(&mut self, picture: *mut ffi::x265_picture) -> PyResult<bool> {
        let mut nals = null_mut();
        let mut count = 0;
        let reconstructed = self.reconstructed.0.as_ptr();
        // SAFETY: The encoder and output pointers are live. Input is either our initialized
        // picture with live planes, which x265 copies, or null to drain the encoder.
        let status = unsafe { (self.encode_frame)(self.handle.0.as_ptr(), &raw mut nals, &raw mut count, picture, reconstructed) };
        if status < 0 {
            return Err(PyOSError::new_err("x265 failed to encode a video frame"));
        }
        if status == 0 {
            return Ok(false);
        }
        if count == 0 {
            return Err(PyOSError::new_err("x265 returned an empty video frame"));
        }

        // SAFETY: The successfully encoded picture contains a PTS. Its NALs are
        // valid until the next call or encoder close.
        let nals = unsafe { slice::from_raw_parts(nals, count as usize) };
        let pts = unsafe { (*reconstructed).pts };
        if let [single] = nals {
            let is_sync = matches!(single.type_, 16..=21);
            // SAFETY: The single NAL payload is live until the next encoder call.
            let data = unsafe { slice::from_raw_parts(single.payload, single.sizeBytes as usize) };
            self.writer.push(VideoSample { data, pts, is_sync })?;
        } else {
            self.sample.clear();
            let mut is_sync = false;
            for nal in nals {
                is_sync |= matches!(nal.type_, 16..=21);
                // SAFETY: Each NAL payload is live until the next encoder call.
                self.sample.extend_from_slice(unsafe { slice::from_raw_parts(nal.payload, nal.sizeBytes as usize) });
            }
            self.writer.push(VideoSample { data: &self.sample, pts, is_sync })?;
        }
        Ok(true)
    }
}

struct Handle(NonNull<ffi::x265_encoder>, unsafe extern "C" fn(*mut ffi::x265_encoder));

impl Drop for Handle {
    fn drop(&mut self) {
        // SAFETY: The live encoder is uniquely owned and is closed by the API that opened it.
        unsafe { (self.1)(self.0.as_ptr()) };
    }
}

impl Picture {
    /// # Safety
    /// The allocator and destructor must come from the same x265 API table.
    unsafe fn new(alloc: unsafe extern "C" fn() -> *mut ffi::x265_picture, free: unsafe extern "C" fn(*mut ffi::x265_picture)) -> PyResult<Self> {
        // SAFETY: The allocator returns a uniquely owned picture or null.
        NonNull::new(unsafe { alloc() }).map(|ptr| Self(ptr, free)).ok_or_else(|| PyOSError::new_err("could not allocate an x265 picture"))
    }
}

/// # Safety
/// Every NAL payload must be live and readable for its stated size.
unsafe fn decoder_config(nals: &[ffi::x265_nal], depth: u8) -> PyResult<Vec<u8>> {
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
    // Unspecified segmentation, parallelism and average rate, and 4:2:0 chroma.
    let depth_field = 0xf8 | (depth - 8);
    config.extend_from_slice(&[0xf0, 0, 0xfc, 0xfd, depth_field, depth_field, 0, 0]);
    config.extend_from_slice(&[0x40 | (temporal_layers << 3) | ((layers & 1) << 2) | 3, 3]);
    for (nal_type, parameter) in [(32, vps), (33, sps), (34, pps)] {
        let size = u16::try_from(parameter.len()).map_err(|_| PyOSError::new_err("HEVC parameter set is too large"))?;
        config.extend_from_slice(&[0x80 | nal_type, 0, 1]);
        config.extend_from_slice(&size.to_be_bytes());
        config.extend_from_slice(parameter);
    }
    Ok(config)
}
