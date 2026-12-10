use std::ffi::CStr;
use std::path::PathBuf;
use std::ptr::{NonNull, null_mut};
use std::simd::Simd;
use std::simd::num::SimdUint;

use blanket_video::{DecoderConfig, EncodedVideo, FrameEncoder, FrameFormat, FramePixels, FrameRate, Mp4Writer, Progress, VideoSample, Yuv420};
use pyo3::exceptions::{PyMemoryError, PyOSError, PyValueError};
use pyo3::prelude::*;
use vvenc_sys as ffi;

use crate::nal::{decoder_config, pack_sample};

struct Handle(NonNull<ffi::vvencEncoder>);

impl Handle {
    fn check(&self, status: i32, operation: &str) -> PyResult<()> {
        if status == 0 {
            return Ok(());
        }
        // SAFETY: VVenC returns a null-terminated error string owned by the live encoder.
        let message = unsafe {
            let error = ffi::vvenc_get_last_error(self.0.as_ptr());
            if error.is_null() { c"unknown error" } else { CStr::from_ptr(error) }
        };
        Err(PyOSError::new_err(format!("VVenC {operation} failed ({status}): {}", message.to_string_lossy())))
    }
}

impl Drop for Handle {
    fn drop(&mut self) {
        // SAFETY: The handle is uniquely owned and has not been closed.
        unsafe { ffi::vvenc_encoder_close(self.0.as_ptr()) };
    }
}

pub(super) struct FrameBuffer {
    planes: Yuv420,
    samples: Vec<i16>,
}

pub(super) struct Encoder {
    handle: Handle,
    width: u16,
    height: u16,
    payload: Vec<u8>,
    sample: Vec<u8>,
    writer: Mp4Writer,
}

impl Encoder {
    pub(super) fn new(width: u32, height: u32, rate: FrameRate, qp: i32, path: Option<PathBuf>) -> PyResult<Self> {
        if width == 0 || height == 0 || !width.is_multiple_of(2) || !height.is_multiple_of(2) {
            return Err(PyValueError::new_err(format!("VVC frames must have positive even dimensions, got {width}x{height}")));
        }
        let too_large = || PyValueError::new_err(format!("VVC video dimensions are too large: {width}x{height}"));
        let width = u16::try_from(width).map_err(|_| too_large())?;
        let height = u16::try_from(height).map_err(|_| too_large())?;
        let fps_term = |term| i32::try_from(term).map_err(|_| PyValueError::new_err("fps terms are too large for VVC"));
        let numerator = fps_term(rate.numerator.get())?;
        let denominator = fps_term(rate.denominator.get())?;
        // VVenC rounds the default intra period in frame units using signed ints.
        (numerator / denominator).checked_add(64).ok_or_else(|| PyValueError::new_err("fps is too large for VVC"))?;

        // VVenC 1.14 consumes an access unit even when the output buffer is too
        // small. Allow room for low-QP output and Annex B overhead up front.
        let pixels = i32::from(width).checked_mul(i32::from(height)).ok_or_else(too_large)?;
        let capacity = pixels.checked_mul(6).and_then(|size| size.checked_add(4096)).ok_or_else(too_large)?;

        // SAFETY: This creates a fresh, owned encoder or returns null.
        let handle =
            Handle(NonNull::new(unsafe { ffi::vvenc_encoder_create() }).ok_or_else(|| PyOSError::new_err("could not create the VVenC encoder"))?);
        // SAFETY: The C config uses integer, float, bool, nullable pointer and
        // nullable function-pointer fields. Zero is valid for all of them.
        let mut config: ffi::vvenc_config = unsafe { std::mem::zeroed() };
        // SAFETY: The config points to writable storage matching libvvenc 1.14.0.
        let status = unsafe {
            ffi::vvenc_init_default(&raw mut config, i32::from(width), i32::from(height), numerator, 0, qp, ffi::vvencPresetMode_VVENC_MEDIUM)
        };
        handle.check(status, "configuration")?;
        // The initializer substitutes NTSC rates for some integer values.
        config.m_FrameRate = numerator;
        config.m_FrameScale = denominator;
        config.m_TicksPerSecond = -1;
        if numerator < denominator {
            config.m_IntraPeriod = 1;
        }
        config.m_inputBitDepth = [10; 2];
        config.m_internalBitDepth = [10; 2];
        config.m_internChromaFormat = ffi::vvencChromaFormat_VVENC_CHROMA_420;
        config.m_numThreads = std::thread::available_parallelism().map_or(1, |threads| threads.get().min(8) as i32);
        config.m_verbosity = ffi::vvencMsgLevel_VVENC_SILENT;
        config.m_DecodingRefreshType = ffi::vvencDecodingRefreshType_VVENC_DRT_IDR_NO_RADL;
        config.m_poc0idr = true;
        config.m_rewriteParamSets = false;
        // Match Blanket's full-range BT.601 conversion and centered chroma.
        config.m_vuiParametersPresent = 1;
        config.m_colourDescriptionPresent = true;
        config.m_matrixCoefficients = 6;
        config.m_videoFullRangeFlag = true;
        config.m_chromaLocInfoPresent = 1;
        config.m_chromaSampleLocType = 1;
        // SAFETY: The handle and initialized config are live. VVenC copies the config.
        handle.check(unsafe { ffi::vvenc_encoder_open(handle.0.as_ptr(), &raw mut config) }, "initialization")?;
        // SAFETY: The opened encoder writes its resolved configuration to a live buffer.
        handle.check(unsafe { ffi::vvenc_get_config(handle.0.as_ptr(), &raw mut config) }, "configuration query")?;
        let coded_width = u16::try_from(config.m_PadSourceWidth).map_err(|_| too_large())?;
        let coded_height = u16::try_from(config.m_PadSourceHeight).map_err(|_| too_large())?;

        let mut payload = Vec::new();
        payload.try_reserve_exact(capacity as usize).map_err(|_| PyMemoryError::new_err("could not allocate the VVenC output buffer"))?;
        payload.resize(capacity as usize, 0);
        let mut unit = access_unit(&mut payload, capacity);
        // SAFETY: The live encoder writes at most capacity bytes into payload via unit.
        handle.check(unsafe { ffi::vvenc_get_headers(handle.0.as_ptr(), &raw mut unit) }, "header encoding")?;
        let headers = decoder_config(used_payload(&payload, &unit)?, coded_width, coded_height)?;
        let writer = Mp4Writer::new(width, height, rate, DecoderConfig::Vvc(headers), path)?;
        Ok(Self { handle, width, height, payload, sample: Vec::new(), writer })
    }

    fn encode(&mut self, picture: *mut ffi::vvencYUVBuffer) -> PyResult<bool> {
        let capacity = i32::try_from(self.payload.len()).expect("capacity was sized as i32");
        let mut unit = access_unit(&mut self.payload, capacity);
        let mut done = false;
        // SAFETY: The encoder, output and done flag are live. The caller supplies
        // either a picture with live planes or null to flush delayed frames.
        let status = unsafe { ffi::vvenc_encode(self.handle.0.as_ptr(), picture, &raw mut unit, &raw mut done) };
        self.handle.check(status, "frame encoding")?;
        let payload = used_payload(&self.payload, &unit)?;
        if !payload.is_empty() {
            if !unit.ctsValid {
                return Err(PyOSError::new_err("VVenC returned a frame without a presentation timestamp"));
            }
            pack_sample(payload, &mut self.sample)?;
            self.writer.push(VideoSample { data: &self.sample, pts: unit.cts, is_sync: unit.rap })?;
        }
        Ok(done)
    }
}

impl FrameEncoder for Encoder {
    type FrameBuffer = FrameBuffer;

    fn alloc_buffer(width: u16, height: u16, _format: FrameFormat) -> PyResult<Self::FrameBuffer> {
        let planes = Yuv420::new(width, height)?;
        let samples = vec![0; usize::from(width) * usize::from(height) * 3 / 2];
        Ok(FrameBuffer { planes, samples })
    }

    fn pack(frame: FramePixels<'_>, buffer: &mut Self::FrameBuffer, _format: FrameFormat) -> PyResult<()> {
        buffer.planes.pack_frame(frame)?;
        let (src_chunks, src_tail) = buffer.planes.as_mut_bytes().as_chunks::<64>();
        let (dst_chunks, dst_tail) = buffer.samples.as_chunks_mut::<64>();
        let shift = Simd::<i16, 64>::splat(2);
        for (dst, src) in dst_chunks.iter_mut().zip(src_chunks.iter()) {
            *dst = (Simd::<u8, 64>::from_array(*src).cast::<i16>() << shift).to_array();
        }
        for (dst, src) in dst_tail.iter_mut().zip(src_tail.iter()) {
            *dst = i16::from(*src) << 2;
        }
        Ok(())
    }

    fn push_packed(&mut self, buffer: &mut Self::FrameBuffer, pts: i64) -> PyResult<()> {
        let width = i32::from(self.width);
        let height = i32::from(self.height);
        let (y, chroma) = buffer.samples.split_at_mut((width * height) as usize);
        let (cb, cr) = chroma.split_at_mut(chroma.len() / 2);
        let plane = |samples: &mut [i16], width, height| ffi::vvencYUVPlane { ptr: samples.as_mut_ptr(), width, height, stride: width };
        let mut picture = ffi::vvencYUVBuffer {
            planes: [plane(y, width, height), plane(cb, width / 2, height / 2), plane(cr, width / 2, height / 2)],
            sequenceNumber: pts as u64,
            cts: pts,
            ctsValid: true,
        };
        self.encode(&raw mut picture)?;
        Ok(())
    }

    fn finish(mut self, progress: &Progress) -> PyResult<EncodedVideo> {
        while !self.encode(null_mut())? {
            progress.checkpoint()?;
        }
        self.writer.finish()
    }
}

fn access_unit(payload: &mut [u8], capacity: i32) -> ffi::vvencAccessUnit {
    // SAFETY: All access-unit fields accept zero. The payload points to writable
    // Rust storage that stays live throughout the call that uses the unit.
    let mut unit: ffi::vvencAccessUnit = unsafe { std::mem::zeroed() };
    unit.payload = payload.as_mut_ptr();
    unit.payloadSize = capacity;
    unit
}

fn used_payload<'a>(payload: &'a [u8], unit: &ffi::vvencAccessUnit) -> PyResult<&'a [u8]> {
    payload.get(..unit.payloadUsedSize as usize).ok_or_else(|| PyOSError::new_err("VVenC returned an invalid payload size"))
}
