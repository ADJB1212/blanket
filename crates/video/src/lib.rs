mod frames;
mod mp4;

use std::fmt;
use std::path::PathBuf;

use pyo3::prelude::*;

pub use self::frames::{FrameEncoder, Yuv420, encode_frames};
pub use self::mp4::{DecoderConfig, Mp4Writer, VideoSample};

/// An encoded video with an MP4 container.
#[pyclass(module = "blanket.Video", frozen)]
pub struct Video {
    mp4: Vec<u8>,
    #[pyo3(get)]
    width: u32,
    #[pyo3(get)]
    height: u32,
    #[pyo3(get)]
    fps: u32,
    #[pyo3(get)]
    frame_count: u32,
}

impl fmt::Debug for Video {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Video")
            .field("size", &self.size())
            .field("fps", &self.fps)
            .field("frame_count", &self.frame_count)
            .finish_non_exhaustive()
    }
}

#[pymethods]
impl Video {
    /// The frame dimensions as (width, height).
    #[getter]
    fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// The playback duration in seconds.
    #[getter]
    fn duration(&self) -> f64 {
        f64::from(self.frame_count) / f64::from(self.fps)
    }

    /// Write the playable MP4 to a filesystem path.
    fn write(&self, py: Python<'_>, path: PathBuf) -> PyResult<()> {
        py.detach(|| std::fs::write(path, &self.mp4).map_err(PyErr::from))
    }
}
