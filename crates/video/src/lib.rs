#![feature(portable_simd)]

mod decode;
mod demux;
mod frames;
mod mp4;
mod pack;
mod unpack;

use std::borrow::Cow;
use std::fs::File;
use std::io::{self, Write};
#[cfg(not(unix))]
use std::io::{Read, Seek, SeekFrom};
use std::num::NonZeroU32;
#[cfg(unix)]
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use blanket_core::Image;
pub use blanket_core::progress::Progress;
use pyo3::exceptions::PyOSError;
use pyo3::prelude::*;
use pyo3::pybacked::PyBackedBytes;
use pyo3::types::PyBytes;
use tempfile::NamedTempFile;

use self::decode::Decoder;
pub use self::decode::{CodecDecoder, DecoderFactory, VideoDecoder, register_decoder};
use self::demux::Mp4Demuxer;
pub use self::demux::{ColorInfo, TrackInfo, VideoCodec, iter_length_prefixed_nals};
pub use self::frames::{FrameEncoder, FrameFormat, FramePixels, Yuv420, encode_frames};
pub use self::mp4::{DecoderConfig, EncodedVideo, EncodedVideoParts, Mp4Writer, VideoSample};
pub use self::unpack::{ChromaFormat, ColorMatrix, Plane, YuvFrame, borrow_plane, yuv_to_rgb_image};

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

/// Retain the MP4 bytes or open file used by the Python video wrapper.
#[derive(Debug)]
#[pyclass(name = "_VideoSource", module = "blanket.Video", frozen)]
pub struct VideoSource(Mutex<Arc<VideoData>>);

type DecodedVideoParts = (VideoSource, &'static str, Option<(u32, u64)>, Vec<Image>);

#[derive(Debug)]
enum Mp4Bytes {
    Native(Vec<u8>),
    Python(PyBackedBytes),
}

impl AsRef<[u8]> for Mp4Bytes {
    fn as_ref(&self) -> &[u8] {
        match self {
            Self::Native(data) => data,
            Self::Python(data) => data,
        }
    }
}

#[derive(Debug)]
enum VideoData {
    Memory(Mp4Bytes),
    File {
        #[cfg(unix)]
        file: File,
        #[cfg(not(unix))]
        file: Mutex<File>,
        len: usize,
    },
}

fn zeroed_bytes(len: usize) -> PyResult<Vec<u8>> {
    let mut data = Vec::new();
    data.try_reserve_exact(len).map_err(|_| pyo3::exceptions::PyMemoryError::new_err("cannot allocate MP4 buffer"))?;
    data.resize(len, 0);
    Ok(data)
}

impl VideoData {
    fn open(path: &Path) -> PyResult<Self> {
        let file = File::open(path)?;
        let metadata = file.metadata()?;
        if !metadata.is_file() {
            return Err(PyOSError::new_err("video input must be a regular file"));
        }
        let len = usize::try_from(metadata.len()).map_err(|_| PyOSError::new_err("MP4 is too large for this platform"))?;
        Ok(Self::from_file(file, len))
    }

    fn from_file(file: File, len: usize) -> Self {
        #[cfg(not(unix))]
        let file = Mutex::new(file);
        Self::File { file, len }
    }

    fn len(&self) -> usize {
        match self {
            Self::Memory(data) => data.as_ref().len(),
            Self::File { len, .. } => *len,
        }
    }

    fn slice(bytes: &[u8], offset: u64, len: usize) -> io::Result<&[u8]> {
        usize::try_from(offset).ok().and_then(|start| bytes.get(start..)?.get(..len)).ok_or_else(|| io::Error::from(io::ErrorKind::UnexpectedEof))
    }

    fn read_range(&self, offset: u64, len: usize) -> PyResult<Cow<'_, [u8]>> {
        match self {
            Self::Memory(bytes) => Ok(Cow::Borrowed(Self::slice(bytes.as_ref(), offset, len)?)),
            Self::File { .. } => {
                let mut data = zeroed_bytes(len)?;
                self.read_exact_at(offset, &mut data)?;
                Ok(Cow::Owned(data))
            }
        }
    }

    fn read_exact_at(&self, offset: u64, data: &mut [u8]) -> io::Result<()> {
        match self {
            Self::Memory(bytes) => {
                data.copy_from_slice(Self::slice(bytes.as_ref(), offset, data.len())?);
                Ok(())
            }
            #[cfg(unix)]
            Self::File { file, .. } => file.read_exact_at(data, offset),
            #[cfg(not(unix))]
            Self::File { file, .. } => {
                let mut file = file.lock().map_err(|_| io::Error::other("video file state is invalid"))?;
                file.seek(SeekFrom::Start(offset))?;
                file.read_exact(data)
            }
        }
    }
}

impl VideoSource {
    fn lock_source(&self) -> PyResult<std::sync::MutexGuard<'_, Arc<VideoData>>> {
        self.0.lock().map_err(|_| PyOSError::new_err("video source state is invalid"))
    }

    fn snapshot(&self) -> PyResult<Arc<VideoData>> {
        Ok(Arc::clone(&*self.lock_source()?))
    }

    fn decoder(&self) -> PyResult<Decoder> {
        Decoder::new(Mp4Demuxer::new(self.snapshot()?)?)
    }
}

/// Create a temporary file beside the final destination and return both.
///
/// Symlinks resolve to their target. The file takes the permissions of an
/// existing destination, or the umask defaults for a new one.
fn stage_file(path: &Path) -> std::io::Result<(NamedTempFile, PathBuf)> {
    const MAX_LINKS: usize = 40;
    let mut path = path.to_path_buf();
    let mut links = 0;
    while let Ok(target) = std::fs::read_link(&path) {
        links += 1;
        if links > MAX_LINKS {
            return Err(io::Error::other("too many levels of symbolic links"));
        }
        path.pop();
        path.push(target);
    }
    let parent = path.parent().filter(|parent| !parent.as_os_str().is_empty()).unwrap_or_else(|| Path::new("."));
    let mut builder = tempfile::Builder::new();
    #[cfg(unix)]
    builder.permissions(std::os::unix::fs::PermissionsExt::from_mode(0o666));
    let file = builder.tempfile_in(parent)?;
    #[cfg(unix)]
    if let Ok(existing) = std::fs::metadata(&path) {
        file.as_file().set_permissions(existing.permissions())?;
    }
    Ok((file, path))
}

fn persist_file(file: NamedTempFile, path: &Path) -> std::io::Result<File> {
    file.persist(path).map_err(|error| error.error)
}

#[pymethods]
impl VideoSource {
    #[staticmethod]
    fn open(py: Python<'_>, path: PathBuf, max_bytes: Option<usize>) -> PyResult<DecodedVideoParts> {
        py.detach(|| {
            let mp4 = Arc::new(VideoData::open(&path)?);
            let demuxer = Mp4Demuxer::new(Arc::clone(&mp4))?;
            let codec = demuxer.track().codec.name();
            let timing = demuxer.timing().map(|timing| (timing.timescale, timing.ticks));
            let frames = Decoder::new(demuxer)?.into_frames(max_bytes)?;
            u32::try_from(frames.len()).map_err(|_| PyOSError::new_err("too many video frames"))?;
            Ok((Self(Mutex::new(mp4)), codec, timing, frames))
        })
    }

    fn decode_frames(&self, py: Python<'_>, max_bytes: Option<usize>) -> PyResult<Vec<Image>> {
        py.detach(|| self.decoder()?.into_frames(max_bytes))
    }

    /// The size of the complete MP4 in bytes.
    #[getter]
    fn nbytes(&self) -> PyResult<usize> {
        Ok(self.snapshot()?.len())
    }

    /// Return the complete MP4 file as bytes.
    ///
    /// A file-backed video reads from the file and can raise OSError if the
    /// contents cannot be read. `bytes(video)` is equivalent to `video.tobytes()`.
    fn tobytes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let source = self.snapshot()?;
        match source.as_ref() {
            VideoData::Memory(Mp4Bytes::Python(bytes)) => Ok(bytes.into_pyobject(py)?),
            VideoData::Memory(Mp4Bytes::Native(data)) => {
                // Replace the native allocation on first export. Active readers
                // keep their snapshot until they finish.
                let bytes = PyBytes::new(py, data);
                let promoted = Arc::new(VideoData::Memory(Mp4Bytes::Python(bytes.clone().into())));
                let mut current = self.lock_source()?;
                if Arc::ptr_eq(&current, &source) {
                    *current = promoted;
                }
                drop(current);
                Ok(bytes)
            }
            VideoData::File { len, .. } => PyBytes::new_with(py, *len, |data| py.detach(|| source.read_exact_at(0, data).map_err(PyErr::from))),
        }
    }

    #[pyo3(signature = (path, progress=None))]
    fn write(&self, py: Python<'_>, path: &Bound<'_, PyAny>, progress: Option<Py<PyAny>>) -> PyResult<()> {
        let progress = Progress::new(py, progress)?;
        progress.checkpoint()?;
        let source = self.snapshot()?;
        if path.hasattr("write")? {
            let write_all = py.import("blanket._io")?.getattr("write_all")?;
            match source.as_ref() {
                VideoData::Memory(_) if !progress.enabled() || source.len() <= WRITE_CHUNK_SIZE => {
                    drop(source);
                    write_all.call1((path, self.tobytes(py)?))?;
                }
                VideoData::Memory(_) => source.write_chunks(&progress, |chunk| {
                    write_all.call1((path, PyBytes::new(py, chunk)))?;
                    Ok(())
                })?,
                VideoData::File { len, .. } => {
                    for offset in (0..*len).step_by(WRITE_CHUNK_SIZE) {
                        if offset > 0 {
                            progress.checkpoint()?;
                        }
                        let chunk = PyBytes::new_with(py, (*len - offset).min(WRITE_CHUNK_SIZE), |chunk| {
                            py.detach(|| source.read_exact_at(offset as u64, chunk).map_err(PyErr::from))
                        })?;
                        write_all.call1((path, chunk))?;
                    }
                }
            }
            return Ok(());
        }
        let path = path.extract::<PathBuf>()?;
        py.detach(|| {
            if matches!(source.as_ref(), VideoData::File { .. }) {
                // The destination may be the file backing this video.
                let (mut file, path) = stage_file(&path)?;
                source.write_chunks(&progress, |chunk| file.write_all(chunk).map_err(PyErr::from))?;
                persist_file(file, &path)?;
            } else {
                let mut file = File::create(path)?;
                source.write_chunks(&progress, |chunk| file.write_all(chunk).map_err(PyErr::from))?;
            }
            Ok(())
        })
    }
}

impl VideoData {
    fn write_chunks(&self, progress: &Progress, mut write: impl FnMut(&[u8]) -> PyResult<()>) -> PyResult<()> {
        match self {
            VideoData::Memory(data) => {
                let data = data.as_ref();
                let chunk_size = if progress.enabled() { WRITE_CHUNK_SIZE } else { data.len().max(1) };
                for (index, chunk) in data.chunks(chunk_size).enumerate() {
                    if index > 0 {
                        progress.checkpoint()?;
                    }
                    write(chunk)?;
                }
            }
            VideoData::File { len, .. } => {
                let mut buffer = zeroed_bytes((*len).min(WRITE_CHUNK_SIZE))?;
                for offset in (0..*len).step_by(WRITE_CHUNK_SIZE) {
                    if offset > 0 {
                        progress.checkpoint()?;
                    }
                    let chunk = &mut buffer[..(*len - offset).min(WRITE_CHUNK_SIZE)];
                    self.read_exact_at(offset as u64, chunk)?;
                    write(chunk)?;
                }
            }
        }
        Ok(())
    }
}
