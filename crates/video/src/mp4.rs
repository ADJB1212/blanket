use mp4io::{Codec, FourCC, InputSample, TrackId, TrackParams, Writer, WriterConfig};
use pyo3::exceptions::{PyOSError, PyValueError};
use pyo3::prelude::*;

use crate::{FrameRate, Video};

/// Initialization data for the MP4 video sample entry.
#[derive(Debug)]
pub enum DecoderConfig {
    /// AV1 decoder configuration record (`av1C`).
    Av1(Vec<u8>),
    /// HEVC decoder configuration record (`hvcC`).
    Hevc(Vec<u8>),
}

/// One encoded frame, ready for the corresponding MP4 sample entry.
#[derive(Debug)]
pub struct VideoSample<'a> {
    pub data: &'a [u8],
    pub pts: i64,
    pub is_sync: bool,
}

/// Mux a single constant-rate video track into an in-memory MP4.
#[derive(Debug)]
pub struct Mp4Writer {
    writer: Writer,
    track: TrackId,
    width: u16,
    height: u16,
    rate: FrameRate,
    codec: &'static str,
    frame_count: u32,
}

impl Mp4Writer {
    /// Start an MP4 track with its dimensions, frame rate, and decoder configuration.
    #[must_use]
    pub fn new(width: u16, height: u16, rate: FrameRate, config: DecoderConfig) -> Self {
        let mut container = WriterConfig { timescale: rate.numerator.get(), ..WriterConfig::default() };
        let (params, codec) = match config {
            DecoderConfig::Av1(headers) => {
                container.compatible_brands.extend([FourCC(*b"iso6"), FourCC(*b"av01")]);
                (TrackParams::video(Codec::Av1, width, height).av1_config(headers), "av1")
            }
            DecoderConfig::Hevc(headers) => (TrackParams::video(Codec::H265, width, height).hevc_config(headers), "hevc"),
        };
        let mut writer = Writer::new(container);
        let track = writer.add_track(params.timescale(rate.numerator.get()));
        Self { writer, track, width, height, rate, codec, frame_count: 0 }
    }

    /// Append a sample in decode order using its presentation time in frame ticks.
    pub fn push(&mut self, sample: VideoSample<'_>) -> PyResult<()> {
        let VideoSample { data, pts, is_sync } = sample;
        let duration = self.rate.denominator.get();
        let composition_offset = pts
            .checked_sub(i64::from(self.frame_count))
            .and_then(|offset| offset.checked_mul(i64::from(duration)))
            .and_then(|offset| i32::try_from(offset).ok())
            .ok_or_else(|| PyOSError::new_err("encoder returned an invalid presentation timestamp"))?;
        let next_count = self.frame_count.checked_add(1).ok_or_else(|| PyValueError::new_err("too many video frames"))?;
        self.writer.write_sample(self.track, InputSample { data, duration, composition_offset, is_sync }).map_err(mp4_error)?;
        self.frame_count = next_count;
        Ok(())
    }

    /// Complete the container and return the video.
    pub fn finish(self) -> PyResult<Video> {
        Ok(Video {
            mp4: self.writer.finalize().map_err(mp4_error)?,
            width: u32::from(self.width),
            height: u32::from(self.height),
            rate: self.rate,
            codec: self.codec,
            frame_count: self.frame_count,
        })
    }
}

fn mp4_error(error: mp4io::Error) -> PyErr {
    PyOSError::new_err(format!("could not mux video into MP4: {error}"))
}
