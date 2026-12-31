use std::ptr::{NonNull, null_mut};

use blanket_codec_common::CodecErrorKind;
use blanket_core::Image;
use blanket_video::{
    ChromaFormat, CodecDecoder, ColorInfo, ColorMatrix, Plane, TrackInfo, YuvFrame, borrow_plane, iter_length_prefixed_nals, yuv_to_rgb_image,
};
use openh264_sys2 as ffi;
use openh264_sys2::source::APILoader;
use pyo3::prelude::*;

pub(super) struct H264Decoder {
    decoder: Decoder,
    length_size: u8,
    packet: Vec<u8>,
    container_color: Option<ColorInfo>,
    color: Option<ColorInfo>,
    frame: Option<Image>,
    draining: bool,
}

impl H264Decoder {
    pub(super) fn open(track: &TrackInfo) -> PyResult<Box<dyn CodecDecoder>> {
        let invalid = || corrupt("invalid MP4 avcC configuration");
        let [1, _, _, _, lengths, count, rest @ ..] = track.config.as_slice() else {
            return Err(invalid());
        };
        let mut rest = rest;
        let length_size = (lengths & 3) + 1;
        if length_size == 3 {
            return Err(invalid());
        }
        let mut state = Self {
            decoder: Decoder::new()?,
            length_size,
            packet: Vec::new(),
            container_color: track.color,
            color: track.color,
            frame: None,
            draining: false,
        };
        // Prepend out-of-band SPS and PPS to the first access unit.
        for kind in [7, 8] {
            let n = if kind == 7 {
                count & 31
            } else {
                let (&n, tail) = rest.split_first().ok_or_else(invalid)?;
                rest = tail;
                n
            };
            for _ in 0..n {
                let (len, tail) = rest.split_first_chunk::<2>().ok_or_else(invalid)?;
                let (nal, tail) = tail.split_at_checked(usize::from(u16::from_be_bytes(*len))).ok_or_else(invalid)?;
                if nal.first().is_none_or(|byte| byte & 31 != kind) {
                    return Err(invalid());
                }
                state.append(nal)?;
                rest = tail;
            }
        }
        Ok(Box::new(state))
    }

    fn append(&mut self, nal: &[u8]) -> PyResult<()> {
        let Some(&header) = nal.first() else { return Err(corrupt("empty H.264 NAL unit")) };
        if header & 31 == 7 {
            if let Some(mut color) = crate::sps::parse(nal)? {
                if color.matrix_coefficients == 2
                    && let Some(container) = self.container_color
                {
                    color.matrix_coefficients = container.matrix_coefficients;
                }
                self.color = Some(color);
            }
        }
        self.packet.try_reserve(nal.len().saturating_add(4)).map_err(|_| pyo3::exceptions::PyMemoryError::new_err("cannot allocate H.264 sample"))?;
        self.packet.extend_from_slice(&[0, 0, 0, 1]);
        self.packet.extend_from_slice(nal);
        Ok(())
    }
}

impl CodecDecoder for H264Decoder {
    fn decode_sample(&mut self, data: &[u8]) -> PyResult<()> {
        for nal in iter_length_prefixed_nals(data, self.length_size) {
            self.append(nal?)?;
        }
        self.frame = self.decoder.decode(Some(&self.packet), self.color)?;
        self.packet.clear();
        Ok(())
    }

    fn flush(&mut self) -> PyResult<()> {
        self.draining = true;
        Ok(())
    }

    fn next_frame(&mut self) -> PyResult<Option<Image>> {
        if self.draining {
            return self.decoder.decode(None, self.color);
        }
        Ok(self.frame.take())
    }
}

struct Decoder(NonNull<ffi::ISVCDecoder>);

// SAFETY: Each decoder is exclusively owned and all calls are serialized.
unsafe impl Send for Decoder {}

impl Drop for Decoder {
    fn drop(&mut self) {
        let ptr = self.0.as_ptr();
        // SAFETY: The decoder is initialized and no borrowed planes escape decode.
        unsafe {
            (**ptr).Uninitialize.expect("OpenH264 Uninitialize")(ptr);
            APILoader::WelsDestroyDecoder(ptr);
        }
    }
}

impl Decoder {
    fn new() -> PyResult<Self> {
        let mut ptr = null_mut();
        // SAFETY: OpenH264 writes a decoder with a valid method table on success.
        unsafe {
            if APILoader::WelsCreateDecoder(&raw mut ptr) != 0 || ptr.is_null() {
                return Err(corrupt("could not create OpenH264 decoder"));
            }
            let params = ffi::SDecodingParam::default();
            if (**ptr).Initialize.expect("OpenH264 Initialize")(ptr, &raw const params) != 0 {
                APILoader::WelsDestroyDecoder(ptr);
                return Err(corrupt("could not initialize OpenH264 decoder"));
            }
            let mut level = ffi::WELS_LOG_QUIET;
            (**ptr).SetOption.expect("OpenH264 SetOption")(ptr, ffi::DECODER_OPTION_TRACE_LEVEL, (&raw mut level).cast());
        }
        Ok(Self(NonNull::new(ptr).expect("checked decoder pointer")))
    }

    fn decode(&self, packet: Option<&[u8]>, color: Option<ColorInfo>) -> PyResult<Option<Image>> {
        let ptr = self.0.as_ptr();
        let mut planes = [null_mut(); 3];
        let mut info = ffi::SBufferInfo::default();
        // SAFETY: The live decoder reads the input synchronously and writes three plane pointers and metadata.
        let status = unsafe {
            if let Some(data) = packet {
                let len = i32::try_from(data.len()).map_err(|_| corrupt("H.264 sample is too large"))?;
                (**ptr).DecodeFrameNoDelay.expect("OpenH264 DecodeFrameNoDelay")(ptr, data.as_ptr(), len, planes.as_mut_ptr(), &raw mut info)
            } else {
                (**ptr).FlushFrame.expect("OpenH264 FlushFrame")(ptr, planes.as_mut_ptr(), &raw mut info)
            }
        };
        if status != 0 {
            return Err(corrupt(&format!("OpenH264 decoding failed ({status})")));
        }
        if info.iBufferStatus == 0 {
            return Ok(None);
        }
        // SAFETY: OpenH264 returns system memory for a decoded I420 picture.
        let image = unsafe { info.UsrData.sSystemBuffer };
        let [y, uv] = image.iStride;
        let (w, h) = (image.iWidth, image.iHeight);
        if image.iFormat != ffi::videoFormatI420 || w <= 0 || h <= 0 || y < w || uv < w / 2 || w % 2 != 0 || h % 2 != 0 {
            return Err(corrupt("invalid OpenH264 output layout"));
        }
        let (width, height) = (w as u32, h as u32);
        let strides = [y as usize, uv as usize, uv as usize];
        let mut slices = [Plane::default(); 3];
        for (i, plane) in planes.into_iter().enumerate() {
            let shift = usize::from(i != 0);
            let rows = (height as usize) >> shift;
            let cols = (width as usize) >> shift;
            // SAFETY: The decoder owns each visible I420 plane until the next call.
            slices[i] = unsafe { borrow_plane(self, plane, strides[i], cols, rows, 1) }?;
        }
        let matrix = color.map_or(2, |info| i32::from(info.matrix_coefficients));
        yuv_to_rgb_image(&YuvFrame {
            width,
            height,
            bit_depth: 8,
            chroma: ChromaFormat::Yuv420,
            full_range: color.is_some_and(|info| info.full_range),
            matrix: ColorMatrix::from_cicp(matrix, width, height)?,
            planes: slices,
        })
        .map(Some)
    }
}

pub(super) fn corrupt(message: &str) -> PyErr {
    CodecErrorKind::Corrupt.into_pyerr(message.to_owned(), Some("MP4"), "decode")
}
