use std::sync::Mutex;
use std::time::Instant;

use blanket_codecs::codecs::{ImageFormat, SaveOptions};
use blanket_core::progress::Progress;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<CompressionReport>()?;
    module.add_class::<CompressionCandidate>()
}

/// One candidate considered by the compressor, in search order.
#[pyclass(module = "blanket.Compressor", frozen, eq)]
#[derive(Clone, Debug, PartialEq)]
pub struct CompressionCandidate {
    #[pyo3(get)]
    pub strategy: &'static str,
    #[pyo3(get)]
    pub size: Option<usize> = None,
    #[pyo3(get)]
    pub eligible: Option<bool> = None,
    #[pyo3(get)]
    pub rmse: Option<f64> = None,
    #[pyo3(get)]
    pub score: Option<f64> = None,
    #[pyo3(get)]
    pub quality: Option<u8> = None,
    #[pyo3(get)]
    pub compress_level: Option<u8> = None,
    #[pyo3(get)]
    pub encoder_effort: Option<u8> = None,
    #[pyo3(get)]
    pub lossless: Option<bool> = None,
    #[pyo3(get)]
    pub jpeg_optimize: Option<bool> = None,
    #[pyo3(get)]
    pub jpeg_progressive: Option<bool> = None,
    #[pyo3(get)]
    pub webp_method: Option<u8> = None,
    #[pyo3(get)]
    pub png_filter: Option<String> = None,
    #[pyo3(get)]
    pub png_color: Option<String> = None,
    #[pyo3(get)]
    pub png_bit_depth: Option<u8> = None,
    #[pyo3(get)]
    pub png_representation: Option<usize> = None,
    #[pyo3(get)]
    pub png_quantization: Option<&'static str> = None,
    #[pyo3(get)]
    pub png_bin_width: Option<usize> = None,
}

impl CompressionCandidate {
    pub fn new(strategy: &'static str, format: ImageFormat, options: SaveOptions<'_>) -> Self {
        Self {
            strategy,
            quality: match format {
                ImageFormat::Webp if options.lossless => Some(75),
                ImageFormat::Jpeg | ImageFormat::Webp | ImageFormat::Jxl | ImageFormat::Avif | ImageFormat::Heif => Some(options.quality),
                _ => None,
            },
            compress_level: (format == ImageFormat::Png).then_some(options.compress_level),
            encoder_effort: matches!(format, ImageFormat::Avif | ImageFormat::Jxl).then_some(options.effort),
            lossless: matches!(format, ImageFormat::Webp | ImageFormat::Jxl | ImageFormat::Heif).then_some(options.lossless),
            jpeg_optimize: (format == ImageFormat::Jpeg).then_some(options.jpeg_optimize),
            jpeg_progressive: (format == ImageFormat::Jpeg).then_some(options.jpeg_progressive),
            webp_method: (format == ImageFormat::Webp).then_some(4),
            ..
        }
    }
}

/// Settings, candidate results, and elapsed time for a single compressor run.
#[pyclass(module = "blanket.Compressor", frozen)]
#[derive(Debug)]
pub struct CompressionReport {
    #[pyo3(get)]
    pub format: &'static str,
    #[pyo3(get)]
    pub baseline_size: usize,
    #[pyo3(get)]
    pub output_size: usize,
    #[pyo3(get)]
    pub target_size: Option<u64>,
    #[pyo3(get)]
    pub elapsed_seconds: f64,
    #[pyo3(get)]
    pub metric: Option<String>,
    #[pyo3(get)]
    selected_index: usize,
    candidates: Vec<CompressionCandidate>,
}

#[pymethods]
impl CompressionReport {
    #[getter]
    fn candidates(&self) -> Vec<CompressionCandidate> {
        self.candidates.clone()
    }

    #[getter]
    pub(crate) fn selected(&self) -> CompressionCandidate {
        self.candidates[self.selected_index].clone()
    }
}

#[derive(Debug)]
pub struct Recorder {
    started: Instant,
    candidates: Mutex<Vec<CompressionCandidate>>,
}

impl Default for Recorder {
    fn default() -> Self {
        Self { started: Instant::now(), candidates: Mutex::default() }
    }
}

impl Recorder {
    /// Finalize the recorded search.
    ///
    /// # Errors
    /// Returns an error for poisoned records, a missing baseline size, or an invalid selection.
    pub fn finish(
        self, format: ImageFormat, selected_index: usize, output_size: usize, target_size: Option<u64>, metric: Option<String>,
    ) -> PyResult<CompressionReport> {
        let candidates = self.candidates.into_inner().map_err(|_| PyRuntimeError::new_err("compression records are poisoned"))?;
        let baseline_size =
            candidates.first().and_then(|candidate| candidate.size).ok_or_else(|| PyValueError::new_err("missing compression baseline"))?;
        if selected_index >= candidates.len() {
            return Err(PyValueError::new_err("invalid selected candidate"));
        }
        Ok(CompressionReport {
            format: format.as_str(),
            baseline_size,
            output_size,
            target_size,
            elapsed_seconds: self.started.elapsed().as_secs_f64(),
            metric,
            selected_index,
            candidates,
        })
    }
}

#[test]
fn finish_rejects_missing_baselines_and_invalid_selections() {
    let format = ImageFormat::Png;
    assert!(Recorder::default().finish(format, 0, 10, None, None).is_err());
    let recorder = Recorder::default();
    Search::new(&Progress::default(), Some(&recorder)).baseline(format, SaveOptions { .. }, 10);
    assert!(recorder.finish(format, 1, 10, None, None).is_err());
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Measurement {
    pub rmse: Option<f64>,
    pub score: Option<f64>,
}

impl Measurement {
    const EXACT: Self = Self { rmse: Some(0.0), score: None };
}

#[derive(Debug)]
pub struct Search<'run> {
    pub progress: &'run Progress,
    recorder: Option<&'run Recorder>,
    pub selected: Option<usize>,
    measurement: Measurement,
    quantization: Option<(&'static str, usize)>,
}

impl<'run> Search<'run> {
    pub fn new(progress: &'run Progress, recorder: Option<&'run Recorder>) -> Self {
        Self { progress, recorder, selected: None, measurement: Measurement::EXACT, quantization: None }
    }

    pub(crate) fn child(&self, measurement: Measurement, quantization: Option<(&'static str, usize)>) -> Self {
        Self { measurement, quantization, ..Self::new(self.progress, self.recorder) }
    }

    pub(crate) fn enabled(&self) -> bool {
        self.recorder.is_some()
    }

    pub(crate) fn reserve(&self, candidates: impl IntoIterator<Item = CompressionCandidate>) -> Option<usize> {
        let mut records = self.recorder?.candidates.lock().expect("candidate records");
        let start = records.len();
        records.extend(candidates.into_iter().map(|mut candidate| {
            if let Some((method, width)) = self.quantization {
                candidate.png_quantization = Some(method);
                candidate.png_bin_width = Some(width);
            }
            candidate
        }));
        drop(records);
        Some(start)
    }

    pub(crate) fn record(&self, candidate: impl FnOnce() -> CompressionCandidate) -> Option<usize> {
        self.reserve(std::iter::once_with(candidate))
    }

    pub(crate) fn trial(
        &self, candidate: impl FnOnce() -> CompressionCandidate, size: usize, eligible: Option<bool>, measurement: Option<Measurement>,
    ) -> Option<usize> {
        let index = self.record(candidate);
        self.complete(index, Some(size), eligible, measurement);
        index
    }

    pub(crate) fn complete(&self, index: Option<usize>, size: Option<usize>, eligible: Option<bool>, measurement: Option<Measurement>) {
        if let (Some(recorder), Some(index)) = (self.recorder, index) {
            let measurement = measurement.or_else(|| (eligible == Some(true)).then_some(self.measurement));
            let mut records = recorder.candidates.lock().expect("candidate records");
            let candidate = &mut records[index];
            candidate.size = size;
            candidate.eligible = eligible;
            if let Some(measurement) = measurement {
                candidate.rmse = measurement.rmse;
                candidate.score = measurement.score;
            }
            drop(records);
        }
    }

    pub(crate) fn set_measurement(&self, index: Option<usize>, measurement: Measurement) {
        if let (Some(recorder), Some(index)) = (self.recorder, index) {
            let mut records = recorder.candidates.lock().expect("candidate records");
            records[index].rmse = measurement.rmse;
            records[index].score = measurement.score;
        }
    }

    pub fn baseline(&mut self, format: ImageFormat, options: SaveOptions<'_>, size: usize) {
        self.selected = self.record(|| CompressionCandidate::new("baseline", format, options));
        self.complete(self.selected, Some(size), Some(true), None);
    }
}
