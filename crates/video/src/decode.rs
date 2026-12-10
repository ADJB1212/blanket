use std::fs::File;
use std::io::{self, BufRead, BufReader, Read, Seek};
use std::path::PathBuf;
use std::process::{Child, ChildStdout, Command, Stdio};
use std::sync::Mutex;

use blanket_codec_common::{CodecErrorKind, MAX_IMAGE_PIXELS, validate_dimensions};
use blanket_core::{Image, PixelMode};
use pyo3::exceptions::PyOSError;
use pyo3::prelude::*;

/// Stream the first video track as RGB images through FFmpeg.
#[derive(Debug)]
#[pyclass(name = "_VideoDecoder", module = "blanket.Video", frozen)]
pub struct VideoDecoder {
    decoder: Mutex<Option<Decoder>>,
}

#[pymethods]
impl VideoDecoder {
    #[new]
    fn new(py: Python<'_>, path: PathBuf) -> PyResult<Self> {
        let decoder = py.detach(|| Decoder::open(path))?;
        Ok(Self { decoder: Mutex::new(Some(decoder)) })
    }

    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__(&self, py: Python<'_>) -> PyResult<Option<Image>> {
        py.detach(|| {
            let mut decoder = self.decoder.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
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

#[derive(Debug)]
struct Decoder {
    child: Child,
    output: BufReader<ChildStdout>,
    diagnostics: File,
}

impl Decoder {
    fn open(path: PathBuf) -> PyResult<Self> {
        let path = std::path::absolute(path)?;
        if !path.metadata()?.is_file() {
            return Err(PyOSError::new_err("video input must be a regular file"));
        }
        let diagnostics = tempfile::tempfile()?;
        let mut child = Command::new("ffmpeg")
            .args(["-hide_banner", "-nostdin", "-loglevel", "error", "-xerror"])
            .args(["-protocol_whitelist", "file", "-f", "mov", "-enable_drefs", "0", "-max_pixels"])
            .arg(MAX_IMAGE_PIXELS.to_string())
            .arg("-i")
            .arg(path)
            .args(["-map", "0:V:0", "-fps_mode", "passthrough", "-noautoscale", "-c:v", "ppm", "-f", "image2pipe", "pipe:1"])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(diagnostics.try_clone()?)
            .spawn()
            .map_err(|error| {
                if error.kind() == io::ErrorKind::NotFound {
                    codec_error(CodecErrorKind::MissingBackend, "video decoding requires ffmpeg on PATH".into())
                } else {
                    error.into()
                }
            })?;
        let output = BufReader::new(child.stdout.take().expect("FFmpeg stdout is piped"));
        Ok(Self { child, output, diagnostics })
    }

    fn next_frame(&mut self) -> PyResult<Option<Image>> {
        if self.output.fill_buf()?.is_empty() {
            self.finish()?;
            return Ok(None);
        }
        // FFmpeg's PPM encoder writes three header lines followed by packed RGB.
        let mut header = [0; 3];
        self.output.read_exact(&mut header)?;
        if &header != b"P6\n" {
            return Err(invalid_frame());
        }
        let mut width_and_height = String::new();
        self.output.by_ref().take(32).read_line(&mut width_and_height)?;
        let (width, height) = width_and_height
            .strip_suffix('\n')
            .and_then(|line| line.split_once(' '))
            .and_then(|(width, height)| Some((width.parse::<u32>().ok()?, height.parse::<u32>().ok()?)))
            .filter(|&(width, height)| width > 0 && height > 0)
            .ok_or_else(invalid_frame)?;
        validate_dimensions(width, height).map_err(|message| codec_error(CodecErrorKind::ResourceLimit, message))?;

        let mut max_sample = String::new();
        self.output.by_ref().take(6).read_line(&mut max_sample)?;
        let sample_bytes = match max_sample.as_str() {
            "255\n" => 1,
            "65535\n" => 2,
            _ => return Err(invalid_frame()),
        };
        let mut pixels = blanket_core::buffers::buffer((width, height), 3 * sample_bytes)?;
        self.output.read_exact(&mut pixels)?;
        let format = Some("MP4".into());
        let image = if sample_bytes == 1 {
            Image::from_pixels(width, height, PixelMode::Rgb, pixels, format)?
        } else {
            for sample in pixels.as_chunks_mut::<2>().0 {
                sample.swap(0, 1);
            }
            Image::from_sample_bytes(width, height, PixelMode::Rgb, pixels, 16, format)?
        };
        Ok(Some(image))
    }

    fn finish(&mut self) -> PyResult<()> {
        let status = self.child.wait()?;
        if status.success() {
            return Ok(());
        }
        self.diagnostics.rewind()?;
        let mut diagnostic = Vec::new();
        (&self.diagnostics).take(8 * 1024).read_to_end(&mut diagnostic)?;
        let diagnostic = String::from_utf8_lossy(&diagnostic);
        let kind = if diagnostic.contains("matches no streams") {
            CodecErrorKind::Unsupported
        } else if diagnostic.contains("Decoder not found") || diagnostic.contains("not found for input stream") {
            CodecErrorKind::MissingBackend
        } else if diagnostic.contains("exceeds max pixel count") {
            CodecErrorKind::ResourceLimit
        } else {
            CodecErrorKind::Corrupt
        };
        Err(codec_error(kind, format!("could not decode MP4 with FFmpeg ({status}): {}", diagnostic.trim())))
    }
}

impl Drop for Decoder {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn invalid_frame() -> PyErr {
    PyOSError::new_err("invalid frame from FFmpeg")
}

fn codec_error(kind: CodecErrorKind, message: String) -> PyErr {
    kind.into_pyerr(message, Some("MP4"), "decode")
}
