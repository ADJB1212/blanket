use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock};

use blanket_codec_common::CodecErrorKind;
use blanket_core::Image;
use pyo3::exceptions::{PyMemoryError, PyOSError, PyRuntimeError};
use pyo3::marker::Ungil;
use pyo3::prelude::*;

use crate::VideoData;
use crate::demux::{Mp4Demuxer, TrackInfo, VideoCodec};

/// Native codec decoder for samples from an MP4 video track.
pub trait CodecDecoder: Send + Ungil {
    fn decode_sample(&mut self, data: &[u8]) -> PyResult<()>;
    fn flush(&mut self) -> PyResult<()>;
    fn next_frame(&mut self) -> PyResult<Option<Image>>;
}

pub type DecoderFactory = fn(&TrackInfo) -> PyResult<Box<dyn CodecDecoder>>;

static AV1_DECODER: OnceLock<DecoderFactory> = OnceLock::new();
static H264_DECODER: OnceLock<DecoderFactory> = OnceLock::new();
static HEVC_DECODER: OnceLock<DecoderFactory> = OnceLock::new();
static VVC_DECODER: OnceLock<DecoderFactory> = OnceLock::new();

/// Register a native codec decoder backend for the given video codec.
pub fn register_decoder(codec: VideoCodec, factory: DecoderFactory) -> PyResult<()> {
    let slot = match codec {
        VideoCodec::H264 => &H264_DECODER,
        VideoCodec::Av1 => &AV1_DECODER,
        VideoCodec::Hevc => &HEVC_DECODER,
        VideoCodec::Vvc => &VVC_DECODER,
    };
    let registered = *slot.get_or_init(|| factory);
    if !std::ptr::fn_addr_eq(registered, factory) {
        return Err(PyRuntimeError::new_err(format!("conflicting {} video decoder registration", codec.name())));
    }
    Ok(())
}

fn create_codec_decoder(track: &TrackInfo) -> PyResult<Box<dyn CodecDecoder>> {
    let slot = match track.codec {
        VideoCodec::H264 => &H264_DECODER,
        VideoCodec::Av1 => &AV1_DECODER,
        VideoCodec::Hevc => &HEVC_DECODER,
        VideoCodec::Vvc => &VVC_DECODER,
    };
    let factory = slot
        .get()
        .ok_or_else(|| CodecErrorKind::MissingBackend.into_pyerr("video decoder backend is unavailable".to_owned(), Some("MP4"), "decode"))?;
    factory(track)
}

/// Stream the first visual track of an MP4 as RGB images in display order.
#[derive(Debug)]
#[pyclass(name = "_VideoDecoder", module = "blanket.Video", frozen)]
pub struct VideoDecoder {
    decoder: Mutex<Option<Decoder>>,
}

#[pymethods]
impl VideoDecoder {
    #[new]
    fn new(py: Python<'_>, path: PathBuf) -> PyResult<Self> {
        let decoder = py.detach(|| Decoder::new(Mp4Demuxer::new(Arc::new(VideoData::open(&path)?))?))?;
        Ok(Self { decoder: Mutex::new(Some(decoder)) })
    }

    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__(&self, py: Python<'_>) -> PyResult<Option<Image>> {
        py.detach(|| {
            let mut decoder = self.decoder.lock().map_err(|_| PyOSError::new_err("video decoder state is invalid"))?;
            let Some(open) = decoder.as_mut() else { return Ok(None) };
            let frame = open.next_frame();
            if !matches!(&frame, Ok(Some(_))) {
                *decoder = None;
            }
            frame
        })
    }

    fn close(&self, py: Python<'_>) {
        py.detach(|| {
            let decoder = self.decoder.lock().unwrap_or_else(std::sync::PoisonError::into_inner).take();
            drop(decoder);
        });
    }
}

pub(crate) struct Decoder {
    demuxer: Mp4Demuxer,
    codec: Box<dyn CodecDecoder>,
    sample: Vec<u8>,
    flushed: bool,
}

impl std::fmt::Debug for Decoder {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.debug_struct("Decoder").field("track", self.demuxer.track()).field("flushed", &self.flushed).finish_non_exhaustive()
    }
}

impl Decoder {
    pub(crate) fn new(demuxer: Mp4Demuxer) -> PyResult<Self> {
        let codec = create_codec_decoder(demuxer.track())?;
        Ok(Self { demuxer, codec, sample: Vec::new(), flushed: false })
    }

    pub(crate) fn into_frames(mut self, max_bytes: Option<usize>) -> PyResult<Vec<Image>> {
        let mut frames = Vec::new();
        let mut remaining = max_bytes.unwrap_or(usize::MAX);
        while let Some(frame) = self.next_frame()? {
            remaining = remaining.checked_sub(frame.raw_data()?.len()).ok_or_else(|| {
                CodecErrorKind::ResourceLimit.into_pyerr(
                    "decoded video exceeds MAX_DECODED_BYTES; use Video.iter_frames() to stream frames".to_owned(),
                    Some("MP4"),
                    "decode",
                )
            })?;
            frames.try_reserve(1).map_err(|_| PyMemoryError::new_err("cannot allocate video frames"))?;
            frames.push(frame);
        }
        if frames.is_empty() {
            return Err(PyOSError::new_err("video contains no frames"));
        }
        Ok(frames)
    }

    pub(crate) fn next_frame(&mut self) -> PyResult<Option<Image>> {
        loop {
            if let Some(frame) = self.codec.next_frame()? {
                return Ok(Some(frame));
            }
            if self.flushed {
                return Ok(None);
            }
            match self.demuxer.next_sample(&mut self.sample)? {
                Some(sample) => self.codec.decode_sample(sample)?,
                None => {
                    self.codec.flush()?;
                    self.flushed = true;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registration_is_idempotent_but_rejects_conflicts() {
        fn first(_: &TrackInfo) -> PyResult<Box<dyn CodecDecoder>> {
            Err(PyOSError::new_err("first"))
        }
        fn second(_: &TrackInfo) -> PyResult<Box<dyn CodecDecoder>> {
            Err(PyOSError::new_err("second"))
        }
        register_decoder(VideoCodec::Av1, first).unwrap();
        register_decoder(VideoCodec::Av1, first).unwrap();
        assert!(register_decoder(VideoCodec::Av1, second).is_err());
        register_decoder(VideoCodec::Av1, first).unwrap();
    }
}
