#![feature(portable_simd)]

mod frames;
mod mp4;
mod pack;

use std::fmt;
use std::fs::File;
use std::io::Write;
use std::num::NonZeroU32;
use std::path::PathBuf;

pub use blanket_core::progress::Progress;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

pub use self::frames::{FrameEncoder, FrameFormat, FramePixels, Yuv420, encode_frames};
pub use self::mp4::{DecoderConfig, Mp4Writer, VideoSample};

const WRITE_CHUNK_SIZE: usize = 1024 * 1024;

/// A positive, exact number of frames per second.
#[derive(Debug, Clone, Copy)]
pub struct FrameRate {
    pub numerator: NonZeroU32,
    pub denominator: NonZeroU32,
}

/// An encoded video with an MP4 container.
#[pyclass(module = "blanket.Video", frozen)]
pub struct Video {
    mp4: Vec<u8>,
    #[pyo3(get)]
    width: u32,
    #[pyo3(get)]
    height: u32,
    rate: FrameRate,
    codec: &'static str,
    #[pyo3(get)]
    frame_count: u32,
}

impl fmt::Debug for Video {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Video")
            .field("size", &self.size())
            .field("rate", &self.rate)
            .field("codec", &self.codec)
            .field("frame_count", &self.frame_count)
            .finish_non_exhaustive()
    }
}

#[pymethods]
impl Video {
    /// The encoded video codec, `hevc`, `av1`, or `vvc`.
    #[getter]
    fn codec(&self) -> &'static str {
        self.codec
    }

    /// The output container format.
    #[getter]
    fn format(&self) -> &'static str {
        "MP4"
    }

    /// The frame dimensions as (width, height).
    #[getter]
    fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// The exact frame rate as an integer or a fractions.Fraction.
    #[getter]
    fn fps<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let numerator = self.rate.numerator.get();
        let denominator = self.rate.denominator.get();
        if denominator == 1 {
            return Ok(numerator.into_pyobject(py)?.into_any());
        }
        py.import("fractions")?.getattr("Fraction")?.call1((numerator, denominator))
    }

    /// The playback duration in seconds.
    #[getter]
    fn duration(&self) -> f64 {
        f64::from(self.frame_count) * f64::from(self.rate.denominator.get()) / f64::from(self.rate.numerator.get())
    }

    /// The size of the complete MP4 in bytes.
    #[getter]
    fn nbytes(&self) -> usize {
        self.mp4.len()
    }

    /// Return the complete MP4 file as bytes.
    fn tobytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.mp4)
    }

    fn __bytes__<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        self.tobytes(py)
    }

    /// Write the playable MP4 to a filesystem path or an open binary stream.
    ///
    /// The optional callback receives checkpoints starting at zero before any
    /// output, then between chunks. Returning False raises
    /// OperationCancelledError. Cancellation between writes can leave a partial MP4.
    /// Set show_progress=True to display checkpoints when tqdm is installed.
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
            let mut file = File::create(path)?;
            video.write_chunks(&progress, |chunk| file.write_all(chunk).map_err(PyErr::from))
        })
    }
}

impl Video {
    fn write_chunks(&self, progress: &Progress, mut write: impl FnMut(&[u8]) -> PyResult<()>) -> PyResult<()> {
        let chunk_size = if progress.enabled() { WRITE_CHUNK_SIZE } else { self.mp4.len().max(1) };
        for (index, chunk) in self.mp4.chunks(chunk_size).enumerate() {
            if index > 0 {
                progress.checkpoint()?;
            }
            write(chunk)?;
        }
        Ok(())
    }
}
