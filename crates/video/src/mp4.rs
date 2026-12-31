use std::io::{Cursor, Seek, SeekFrom, Write};
use std::path::PathBuf;
use std::sync::Arc;

use mp4io::{Codec, FourCC, InputSample, TrackId, TrackParams, Writer, WriterConfig};
use pyo3::exceptions::{PyOSError, PyValueError};
use pyo3::prelude::*;
use tempfile::NamedTempFile;

use crate::{FrameRate, Progress, VideoData, VideoSource, persist_file, stage_file};

const MDAT_HEADER_LEN: usize = 16;

trait Mp4Sink: Write + Seek {}

impl<T: Write + Seek> Mp4Sink for T {}

#[derive(Debug)]
enum Output {
    Memory(Cursor<Vec<u8>>),
    File { file: NamedTempFile, path: PathBuf },
}

impl Output {
    fn sink(&mut self) -> &mut dyn Mp4Sink {
        match self {
            Self::Memory(buffer) => buffer,
            Self::File { file, .. } => file.as_file_mut(),
        }
    }
}

/// Initialization data for the MP4 video sample entry.
#[derive(Debug)]
pub enum DecoderConfig {
    /// AV1 decoder configuration record (`av1C`).
    Av1(Vec<u8>),
    /// AVC decoder configuration record (`avcC`).
    H264(Vec<u8>),
    /// HEVC decoder configuration record (`hvcC`).
    Hevc(Vec<u8>),
    /// VVC decoder configuration box payload (`vvcC`), including the full-box header.
    Vvc(Vec<u8>),
}

/// One encoded frame, ready for the corresponding MP4 sample entry.
#[derive(Debug)]
pub struct VideoSample<'a> {
    pub data: &'a [u8],
    pub pts: i64,
    pub is_sync: bool,
}

/// Mux a single constant-rate video track into a seekable MP4.
#[derive(Debug)]
pub struct Mp4Writer {
    writer: Writer,
    track: TrackId,
    width: u16,
    height: u16,
    rate: FrameRate,
    codec: &'static str,
    output: Output,
    header_len: usize,
    sizes: Vec<u32>,
}

impl Mp4Writer {
    /// Start an MP4 track with its dimensions, frame rate, and decoder configuration.
    pub fn new(width: u16, height: u16, rate: FrameRate, config: DecoderConfig, path: Option<PathBuf>) -> PyResult<Self> {
        let mut container = WriterConfig { timescale: rate.numerator.get(), ..WriterConfig::default() };
        let (params, codec) = match config {
            DecoderConfig::Av1(headers) => {
                container.compatible_brands.extend([FourCC(*b"iso6"), FourCC(*b"av01")]);
                (TrackParams::video(Codec::Av1, width, height).av1_config(headers), "av1")
            }
            DecoderConfig::H264(headers) => (TrackParams::video(Codec::H264, width, height).avc_config(headers), "h264"),
            DecoderConfig::Hevc(headers) => (TrackParams::video(Codec::H265, width, height).hevc_config(headers), "hevc"),
            DecoderConfig::Vvc(headers) => {
                let tag = FourCC(*b"vvc1");
                container.compatible_brands.extend([FourCC(*b"iso6"), tag]);
                (TrackParams::video(Codec::Other(tag), width, height).hevc_config(headers), "vvc")
            }
        };
        let header = Writer::new(container.clone()).finalize().map_err(mp4_error)?;
        let ftyp_len = u32::from_be_bytes(*header.first_chunk().ok_or_else(layout_error)?) as usize;
        let header_len = ftyp_len.checked_add(MDAT_HEADER_LEN).ok_or_else(layout_error)?;
        let prefix = header.get(..header_len).ok_or_else(layout_error)?;
        let mut output = match path {
            Some(path) => {
                let (file, path) = stage_file(&std::path::absolute(path)?)?;
                Output::File { file, path }
            }
            None => Output::Memory(Cursor::default()),
        };
        output.sink().write_all(prefix)?;
        let mut writer = Writer::new(container);
        let track = writer.add_track(params.timescale(rate.numerator.get()));
        Ok(Self { writer, track, width, height, rate, codec, output, header_len, sizes: Vec::new() })
    }

    /// Append a sample in decode order using its presentation time in frame ticks.
    pub fn push(&mut self, sample: VideoSample<'_>) -> PyResult<()> {
        let VideoSample { data, pts, is_sync } = sample;
        self.push_with(pts, is_sync, |sink| {
            sink.write_all(data)?;
            Ok(data.len())
        })
    }

    /// Write a multipart sample directly to the container and report its byte count.
    pub fn push_with(&mut self, pts: i64, is_sync: bool, write: impl FnOnce(&mut dyn Write) -> PyResult<usize>) -> PyResult<()> {
        let duration = self.rate.denominator.get();
        let frame_count =
            u32::try_from(self.sizes.len()).ok().filter(|&count| count < u32::MAX).ok_or_else(|| PyValueError::new_err("too many video frames"))?;
        let composition_offset = pts
            .checked_sub(i64::from(frame_count))
            .and_then(|offset| offset.checked_mul(i64::from(duration)))
            .and_then(|offset| i32::try_from(offset).ok())
            .ok_or_else(|| PyOSError::new_err("encoder returned an invalid presentation timestamp"))?;
        let size = u32::try_from(write(self.output.sink())?).map_err(|_| PyOSError::new_err("MP4 sample size exceeds 32 bits"))?;
        // Keep the timing and chunk tables in mp4io. A single contiguous track
        // has one chunk, so empty samples give it the same starting offset.
        self.writer.write_sample(self.track, InputSample { data: &[], duration, composition_offset, is_sync }).map_err(mp4_error)?;
        self.sizes.push(size);
        Ok(())
    }

    /// Complete the container and return the video.
    pub fn finish(mut self) -> PyResult<EncodedVideo> {
        let mut mp4 = self.writer.finalize().map_err(mp4_error)?;
        let moov = mp4.get_mut(self.header_len..).ok_or_else(layout_error)?;
        let table = sample_table(moov).ok_or_else(layout_error)?;
        let sizes = find_box(table, *b"stsz").and_then(|payload| payload.get_mut(12..)).ok_or_else(layout_error)?;
        let entries = sizes.as_chunks_mut::<4>();
        if !entries.1.is_empty() || entries.0.len() != self.sizes.len() {
            return Err(layout_error());
        }
        for (entry, size) in entries.0.iter_mut().zip(&self.sizes) {
            *entry = size.to_be_bytes();
        }
        if self.codec == "vvc" {
            set_vvc_config_tag(table).ok_or_else(|| PyOSError::new_err("could not locate the VVC configuration box"))?;
        }
        let sink = self.output.sink();
        let end = sink.stream_position()?;
        let mdat_len = end - (self.header_len - MDAT_HEADER_LEN) as u64;
        sink.seek(SeekFrom::Start((self.header_len - 8) as u64))?;
        sink.write_all(&mdat_len.to_be_bytes())?;
        sink.seek(SeekFrom::Start(end))?;
        sink.write_all(moov)?;
        let len = usize::try_from(sink.stream_position()?).map_err(|_| PyOSError::new_err("MP4 is too large for this platform"))?;
        Ok(EncodedVideo {
            output: self.output,
            len,
            width: u32::from(self.width),
            height: u32::from(self.height),
            rate: self.rate,
            codec: self.codec,
            frame_count: self.sizes.len() as u32,
        })
    }
}

/// A complete MP4 awaiting the final progress checkpoint and publication.
#[derive(Debug)]
pub struct EncodedVideo {
    output: Output,
    len: usize,
    width: u32,
    height: u32,
    rate: FrameRate,
    codec: &'static str,
    frame_count: u32,
}

/// MP4 source, codec, timing, dimensions, and frame count for the Python wrapper.
pub type EncodedVideoParts = (VideoSource, &'static str, (u32, u64), (u32, u32), u32);

impl EncodedVideo {
    pub(crate) fn publish(self, py: Python<'_>, progress: &Progress) -> PyResult<EncodedVideoParts> {
        progress.checkpoint()?;
        let mp4 = match self.output {
            Output::Memory(buffer) => VideoData::Memory(crate::Mp4Bytes::Native(buffer.into_inner())),
            Output::File { file, path } => {
                progress.checkpoint()?;
                let file = py.detach(|| persist_file(file, &path).map_err(PyErr::from))?;
                VideoData::from_file(file, self.len)
            }
        };
        let timing = (self.rate.numerator.get(), u64::from(self.frame_count) * u64::from(self.rate.denominator.get()));
        Ok((VideoSource(Arc::new(mp4).into()), self.codec, timing, (self.width, self.height), self.frame_count))
    }
}

fn sample_table(mut boxes: &mut [u8]) -> Option<&mut [u8]> {
    for tag in [*b"moov", *b"trak", *b"mdia", *b"minf", *b"stbl"] {
        boxes = find_box(boxes, tag)?;
    }
    Some(boxes)
}

// mp4io accepts a custom sample entry tag but has no generic configuration
// box yet. Change the placeholder's FourCC in place so sample offsets stay valid.
fn set_vvc_config_tag(table: &mut [u8]) -> Option<()> {
    let boxes = find_box(table, *b"stsd")?;
    let entry = find_box(boxes.get_mut(8..)?, *b"vvc1")?;
    let config = entry.get_mut(78..)?;
    if config.get(4..8)? != b"hvcC" {
        return None;
    }
    config[4..8].copy_from_slice(b"vvcC");
    Some(())
}

fn layout_error() -> PyErr {
    PyOSError::new_err("unexpected MP4 box layout from the muxer")
}

fn find_box(mut boxes: &mut [u8], tag: [u8; 4]) -> Option<&mut [u8]> {
    while let Some(header) = boxes.first_chunk::<8>() {
        let size = u32::from_be_bytes(header[..4].try_into().ok()?);
        let (size, header_len) = match size {
            0 => (boxes.len(), 8),
            1 => (usize::try_from(u64::from_be_bytes(boxes.get(8..16)?.try_into().ok()?)).ok()?, 16),
            size => (size as usize, 8),
        };
        let matches = header[4..] == tag;
        let (current, remaining) = boxes.split_at_mut_checked(size)?;
        let payload = current.get_mut(header_len..)?;
        if matches {
            return Some(payload);
        }
        boxes = remaining;
    }
    None
}

fn mp4_error(error: mp4io::Error) -> PyErr {
    PyOSError::new_err(format!("could not mux video into MP4: {error}"))
}
