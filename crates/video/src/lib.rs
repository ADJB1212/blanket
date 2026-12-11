#![feature(portable_simd)]

mod decode;
mod demux;
mod frames;
mod mp4;
mod pack;
mod unpack;

use std::fmt;
use std::fs::File;
use std::io::{Cursor, Read, Seek, SeekFrom, Write};
use std::num::NonZeroU32;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use blanket_core::Image;
pub use blanket_core::progress::Progress;
use pyo3::exceptions::PyOSError;
use pyo3::gc::{PyTraverseError, PyVisit};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyTuple};
use tempfile::NamedTempFile;

use self::decode::Decoder;
pub use self::decode::{CodecDecoder, DecoderFactory, VideoDecoder, register_decoder};
use self::demux::Mp4Demuxer;
pub use self::demux::{ColorInfo, TrackInfo, VideoCodec, iter_length_prefixed_nals};
pub use self::frames::{FrameEncoder, FrameFormat, FramePixels, Yuv420, encode_frames};
pub use self::mp4::{DecoderConfig, EncodedVideo, Mp4Writer, VideoSample};
pub use self::unpack::{ChromaFormat, ColorMatrix, YuvFrame, yuv_to_rgb_image};

const WRITE_CHUNK_SIZE: usize = 1024 * 1024;

/// A positive, exact number of frames per second.
#[derive(Debug, Clone, Copy)]
pub struct FrameRate {
    pub numerator: NonZeroU32,
    pub denominator: NonZeroU32,
}

#[derive(Debug, Clone, Copy)]
struct VideoTiming {
    timescale: u32,
    ticks: u64,
}

/// An MP4 video returned by `blanket.Video.decode`, `encode`, or `write`.
///
/// Use `frames` to access Blanket images in display order. The video retains
/// its MP4 data separately for `tobytes()` and `write()`.
///
/// Attributes:
///     frames: Tuple of RGB images in display order.
///     size: Width and height in pixels.
///     width: Frame width in pixels.
///     height: Frame height in pixels.
///     frame_count: Number of video frames.
///     codec: `"hevc"`, `"av1"`, or `"vvc"`.
///     format: MP4 container name (`"MP4"`).
///     fps: Average frame rate as an integer or `fractions.Fraction`, or None.
///     duration: Video track duration in seconds, or None.
///     nbytes: Size of the MP4 in bytes.
#[pyclass(module = "blanket.Video", frozen)]
pub struct Video {
    mp4: Arc<VideoData>,
    frames: OnceLock<Py<PyTuple>>,
    /// Frame width in pixels. For decoded video, use the first frame's width.
    #[pyo3(get)]
    width: u32,
    /// Frame height in pixels. For decoded video, use the first frame's height.
    #[pyo3(get)]
    height: u32,
    timing: Option<VideoTiming>,
    codec: &'static str,
    /// Number of video frames.
    #[pyo3(get)]
    frame_count: u32,
}

#[derive(Debug)]
enum VideoData {
    Memory(Vec<u8>),
    File { file: Mutex<File>, len: usize },
}

impl VideoData {
    fn open(path: &Path) -> PyResult<Self> {
        let file = File::open(path)?;
        let metadata = file.metadata()?;
        if !metadata.is_file() {
            return Err(PyOSError::new_err("video input must be a regular file"));
        }
        let len = usize::try_from(metadata.len()).map_err(|_| PyOSError::new_err("MP4 is too large for this platform"))?;
        Ok(Self::File { file: Mutex::new(file), len })
    }

    fn len(&self) -> usize {
        match self {
            Self::Memory(data) => data.len(),
            Self::File { len, .. } => *len,
        }
    }

    fn read_exact_at(&self, offset: u64, data: &mut [u8]) -> std::io::Result<()> {
        match self {
            Self::Memory(bytes) => {
                let mut input = Cursor::new(bytes);
                input.set_position(offset);
                input.read_exact(data)
            }
            Self::File { file, .. } => {
                let mut file = file.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                file.seek(SeekFrom::Start(offset))?;
                file.read_exact(data)
            }
        }
    }
}

fn stage_file(path: &Path) -> std::io::Result<NamedTempFile> {
    let parent = path.parent().filter(|parent| !parent.as_os_str().is_empty()).unwrap_or_else(|| Path::new("."));
    NamedTempFile::new_in(parent)
}

fn persist_file(file: NamedTempFile, path: &Path) -> std::io::Result<File> {
    file.persist(path).map_err(|error| error.error)
}

impl fmt::Debug for Video {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Video")
            .field("size", &self.size())
            .field("timing", &self.timing)
            .field("codec", &self.codec)
            .field("frame_count", &self.frame_count)
            .finish_non_exhaustive()
    }
}

#[pymethods]
impl Video {
    /// Load the first visual track of an MP4 from a filesystem path.
    ///
    /// Return a video with all its RGB frames in memory in display order.
    /// See the module-level `blanket.Video.decode` for supported inputs and errors.
    #[staticmethod]
    fn decode(py: Python<'_>, path: PathBuf) -> PyResult<Self> {
        let (mp4, codec, timing, frames) = py.detach(|| {
            let mp4 = Arc::new(VideoData::open(&path)?);
            let demuxer = Mp4Demuxer::new(Arc::clone(&mp4))?;
            let codec = demuxer.track().codec.name();
            let timing = demuxer.timing();
            let frames = Decoder::new(demuxer)?.into_frames()?;
            Ok::<_, PyErr>((mp4, codec, timing, frames))
        })?;
        let frame_count = u32::try_from(frames.len()).map_err(|_| PyOSError::new_err("too many video frames"))?;
        let (width, height) = frames[0].size();
        let frames = OnceLock::from(wrap_frames(py, frames)?);
        Ok(Self { mp4, frames, width, height, timing, codec, frame_count })
    }

    /// Tuple of Blanket RGB images in display order.
    ///
    /// Videos from `encode()` or `write()` decode all frames on first access.
    /// The tuple is cached, so subsequent accesses return the same images.
    /// Pixel edits affect the cached images. MP4 output uses the original data.
    #[getter]
    fn frames<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        if let Some(frames) = self.frames.get() {
            return Ok(frames.bind(py).clone());
        }
        let frames = py.detach(|| Decoder::new(Mp4Demuxer::new(Arc::clone(&self.mp4))?)?.into_frames())?;
        let frames = wrap_frames(py, frames)?;
        Ok(self.frames.get_or_init(|| frames).bind(py).clone())
    }

    fn __traverse__(&self, visit: PyVisit<'_>) -> Result<(), PyTraverseError> {
        if let Some(frames) = self.frames.get() {
            visit.call(frames)?;
        }
        Ok(())
    }

    /// The encoded video codec, `hevc`, `av1`, or `vvc`.
    #[getter]
    fn codec(&self) -> &'static str {
        self.codec
    }

    /// The container format, `"MP4"`.
    #[getter]
    fn format(&self) -> &'static str {
        "MP4"
    }

    /// Frame dimensions as `(width, height)` in pixels.
    ///
    /// For decoded video, these are the first frame's dimensions.
    #[getter]
    fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// Average frame rate as an integer or `fractions.Fraction`.
    ///
    /// Returns None when track timing is unavailable.
    #[getter]
    fn fps<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyAny>>> {
        let Some(timing) = self.timing else { return Ok(None) };
        let numerator = u64::from(self.frame_count) * u64::from(timing.timescale);
        if numerator.is_multiple_of(timing.ticks) {
            return Ok(Some((numerator / timing.ticks).into_pyobject(py)?.into_any()));
        }
        py.import("fractions")?.getattr("Fraction")?.call1((numerator, timing.ticks)).map(Some)
    }

    /// Video track duration in seconds, or None when track timing is unavailable.
    #[getter]
    fn duration(&self) -> Option<f64> {
        self.timing.map(|timing| timing.ticks as f64 / f64::from(timing.timescale))
    }

    /// The size of the complete MP4 in bytes.
    #[getter]
    fn nbytes(&self) -> usize {
        self.mp4.len()
    }

    /// Return the complete MP4 file as bytes.
    ///
    /// A file-backed video reads from the file and can raise OSError if the
    /// contents cannot be read. `bytes(video)` is equivalent to `video.tobytes()`.
    fn tobytes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        match self.mp4.as_ref() {
            VideoData::Memory(data) => Ok(PyBytes::new(py, data)),
            VideoData::File { len, .. } => {
                let data = py.detach(|| {
                    let mut data = vec![0; *len];
                    self.mp4.read_exact_at(0, &mut data)?;
                    Ok::<_, PyErr>(data)
                })?;
                Ok(PyBytes::new(py, &data))
            }
        }
    }

    /// Return the MP4 data, as in `tobytes()`.
    fn __bytes__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        self.tobytes(py)
    }

    /// Write the MP4 data to a filesystem path or an open binary stream.
    ///
    /// Args:
    ///     path: Output path or caller-owned binary stream. The stream stays open.
    ///     progress: Callback receiving consecutive checkpoint numbers, starting
    ///         at zero before any output and continuing between chunks.
    ///         Return False to cancel the write.
    ///     show_progress: Show write checkpoints when tqdm is installed.
    ///
    /// Raises:
    ///     OSError: Reading or writing the MP4 failed.
    ///     OperationCancelledError: The progress callback returned False.
    ///         Cancellation after writing begins can leave partial output.
    #[pyo3(signature = (path, *, progress=None, show_progress=false))]
    fn write(slf: Bound<'_, Self>, py: Python<'_>, path: &Bound<'_, PyAny>, progress: Option<Py<PyAny>>, show_progress: bool) -> PyResult<()> {
        if show_progress {
            py.import("blanket.Video")?.call_method1("_write_with_progress", (&slf, path, progress))?;
            return Ok(());
        }
        let video = slf.try_borrow()?;
        let progress = Progress::new(py, progress)?;
        progress.checkpoint()?;
        if path.hasattr("write")? {
            let write_all = py.import("blanket._io")?.getattr("write_all")?;
            video.write_chunks(&progress, |chunk| {
                write_all.call1((path, PyBytes::new(py, chunk)))?;
                Ok(())
            })?;
            return Ok(());
        }
        let path = path.extract::<PathBuf>()?;
        let video = &*video;
        py.detach(|| {
            if matches!(video.mp4.as_ref(), VideoData::File { .. }) {
                // The destination may be the file backing this video.
                let mut file = stage_file(&path)?;
                video.write_chunks(&progress, |chunk| file.write_all(chunk).map_err(PyErr::from))?;
                persist_file(file, &path)?;
            } else {
                let mut file = File::create(path)?;
                video.write_chunks(&progress, |chunk| file.write_all(chunk).map_err(PyErr::from))?;
            }
            Ok(())
        })
    }
}

impl Video {
    fn write_chunks(&self, progress: &Progress, mut write: impl FnMut(&[u8]) -> PyResult<()>) -> PyResult<()> {
        match self.mp4.as_ref() {
            VideoData::Memory(data) => {
                let chunk_size = if progress.enabled() { WRITE_CHUNK_SIZE } else { data.len().max(1) };
                for (index, chunk) in data.chunks(chunk_size).enumerate() {
                    if index > 0 {
                        progress.checkpoint()?;
                    }
                    write(chunk)?;
                }
            }
            VideoData::File { len, .. } => {
                let mut buffer = vec![0; (*len).min(WRITE_CHUNK_SIZE)];
                for offset in (0..*len).step_by(WRITE_CHUNK_SIZE) {
                    if offset > 0 {
                        progress.checkpoint()?;
                    }
                    let chunk = &mut buffer[..(*len - offset).min(WRITE_CHUNK_SIZE)];
                    self.mp4.read_exact_at(offset as u64, chunk)?;
                    write(chunk)?;
                }
            }
        }
        Ok(())
    }
}

fn wrap_frames(py: Python<'_>, frames: Vec<Image>) -> PyResult<Py<PyTuple>> {
    let image_type = py.import("blanket.Image")?.getattr("Image")?;
    let frames = frames.into_iter().map(|frame| image_type.call1((frame,))).collect::<PyResult<Vec<_>>>()?;
    PyTuple::new(py, frames).map(Bound::unbind)
}
