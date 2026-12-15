#![feature(default_field_values)]

use std::sync::atomic::{AtomicUsize, Ordering};

use blanket_core::Image;
use blanket_core::progress::Progress;
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::PyOSError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyMemoryView};
use zerocopy::IntoBytes;

/// Borrow immutable stream bytes or snapshot a buffer before native processing.
pub fn with_stream_bytes<T>(data: &Bound<'_, PyAny>, read: impl FnOnce(&[u8]) -> PyResult<T>) -> PyResult<T> {
    if let Ok(bytes) = data.cast::<PyBytes>() {
        return read(bytes.as_bytes());
    }
    let converted;
    let view = match data.cast::<PyMemoryView>() {
        Ok(view) => view,
        Err(_) => {
            converted = PyMemoryView::from(data)?;
            &converted
        }
    };
    if let Ok(owner) = view.getattr("obj")?.cast_into_exact::<PyBytes>()
        && let Ok(buffer) = PyBuffer::<u8>::get(view.as_any())
        && buffer.readonly()
        && buffer.is_c_contiguous()
        && buffer.suboffsets().is_none()
    {
        // Reborrow from the immutable owner after checking the view's bounds.
        let bytes = owner.as_bytes();
        if let Some(start) = buffer.buf_ptr().addr().checked_sub(bytes.as_ptr().addr())
            && let Some(slice) = bytes.get(start..).and_then(|tail| tail.get(..buffer.len_bytes()))
        {
            return read(slice);
        }
    }
    let snapshot = view.call_method0("tobytes")?.cast_into::<PyBytes>()?;
    read(snapshot.as_bytes())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CodecErrorKind {
    Unsupported,
    Corrupt,
    MissingBackend,
    ResourceLimit,
    Other,
}

impl CodecErrorKind {
    pub fn into_pyerr(self, message: String, format: Option<&str>, operation: &str) -> PyErr {
        Python::attach(|py| {
            let result = (|| -> PyResult<PyErr> {
                let name = match self {
                    Self::Unsupported => "UnsupportedCodecError",
                    Self::Corrupt => "CorruptImageError",
                    Self::MissingBackend => "MissingBackendError",
                    Self::ResourceLimit => "CodecResourceLimitError",
                    Self::Other => "CodecError",
                };
                let kwargs = pyo3::types::PyDict::new(py);
                kwargs.set_item("format", format)?;
                kwargs.set_item("operation", operation)?;
                let exception = py.import("blanket.errors")?.getattr(name)?.call((message,), Some(&kwargs))?;
                Ok(PyErr::from_value(exception))
            })();
            result.unwrap_or_else(|error| error)
        })
    }
}

// Adapt diagnostic strings from backends that do not expose typed errors.
pub fn decode_error(message: String, format: Option<&str>, operation: &str) -> PyErr {
    diagnostic_kind(&message, CodecErrorKind::Corrupt).into_pyerr(message, format, operation)
}

pub fn encode_error(error: PyErr, format: &str) -> PyErr {
    Python::attach(|py| {
        if let Ok(class) = py.import("blanket.errors").and_then(|module| module.getattr("CodecError"))
            && error.value(py).is_instance(&class).unwrap_or(false)
        {
            return error;
        }
        if !error.is_instance_of::<PyOSError>(py) && !error.is_instance_of::<pyo3::exceptions::PyValueError>(py) {
            return error;
        }
        let message = error.value(py).str().map(|s| s.to_string()).unwrap_or_else(|_| error.to_string());
        let kind = diagnostic_kind(&message, CodecErrorKind::Other);
        if kind == CodecErrorKind::Other && error.is_instance_of::<pyo3::exceptions::PyValueError>(py) {
            return error;
        }
        let structured = kind.into_pyerr(message, Some(format), "encode");
        structured.set_cause(py, Some(error));
        structured
    })
}

/// A decoding failure with a machine-readable category and optional native cause.
#[derive(Debug)]
#[must_use]
pub struct DecodeError {
    kind: CodecErrorKind,
    message: String,
    source: Option<Box<dyn std::error::Error + Send + Sync + pyo3::marker::Ungil>>,
    callback_error: Option<PyErr>,
}

/// Poll a decode boundary while preserving the original callback exception.
pub fn decode_checkpoint(progress: &Progress) -> Result<(), DecodeError> {
    progress.checkpoint().map_err(DecodeError::from_callback)
}

impl DecodeError {
    /// Preserve the Python exception from a decode callback.
    pub fn from_callback(error: PyErr) -> Self {
        Self { kind: CodecErrorKind::Other, message: "decode interrupted by callback".into(), source: None, callback_error: Some(error) }
    }

    /// Preserve a diagnostic chain when the native error cannot cross detached calls.
    pub fn with_diagnostic_source(error: impl std::error::Error) -> Self {
        fn snapshot(error: &dyn std::error::Error) -> DecodeError {
            let mut result = DecodeError::from(error.to_string());
            result.source = error.source().map(|source| Box::new(snapshot(source)) as _);
            result
        }
        let mut result = Self::from(error.to_string());
        result.source = Some(Box::new(snapshot(&error)));
        result
    }
    /// Category used when translating this error to a Python codec exception.
    #[must_use]
    pub fn kind(&self) -> CodecErrorKind {
        self.kind
    }

    /// Set an explicit category when the native error carries no codec classification.
    pub fn with_kind(mut self, kind: CodecErrorKind) -> Self {
        self.kind = kind;
        self
    }

    /// Add decode context while retaining the category and native cause.
    pub fn with_context(mut self, context: impl std::fmt::Display) -> Self {
        self.message = format!("{context}: {}", self.message);
        self
    }

    /// Retain a native cause that can safely cross a detached Python call.
    pub fn with_source(error: impl std::error::Error + Send + Sync + pyo3::marker::Ungil + 'static) -> Self {
        let mut result = Self::from(error.to_string());
        result.source = Some(Box::new(error));
        result
    }

    /// Convert the diagnostic to the matching Python exception category.
    pub fn into_pyerr(self, format: Option<&str>) -> PyErr {
        fn cause(py: Python<'_>, source: &dyn std::error::Error) -> PyErr {
            let error = PyOSError::new_err(source.to_string());
            if let Some(source) = source.source() {
                error.set_cause(py, Some(cause(py, source)));
            }
            error
        }
        if let Some(error) = self.callback_error {
            return error;
        }
        let error = self.kind.into_pyerr(self.message, format, "decode");
        if let Some(source) = self.source {
            Python::attach(|py| error.set_cause(py, Some(cause(py, source.as_ref()))));
        }
        error
    }
}

impl From<String> for DecodeError {
    fn from(message: String) -> Self {
        Self { kind: diagnostic_kind(&message, CodecErrorKind::Corrupt), message, source: None, callback_error: None }
    }
}

impl From<&str> for DecodeError {
    fn from(message: &str) -> Self {
        Self::from(message.to_owned())
    }
}

impl From<DecodeError> for String {
    fn from(error: DecodeError) -> Self {
        error.to_string()
    }
}

impl std::fmt::Display for DecodeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for DecodeError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        self.source.as_deref().map(|error| error as _)
    }
}

#[cfg(test)]
mod decode_error_tests {
    use std::error::Error;

    use super::*;

    #[test]
    fn decoding_errors_preserve_category_and_source() {
        let cause = "invalid".parse::<u32>().unwrap_err();
        let message = cause.to_string();
        let error = DecodeError::with_source(cause);
        assert_eq!(error.source().unwrap().to_string(), message);
        assert_eq!(DecodeError::from("unsupported channel layout").kind(), CodecErrorKind::Unsupported);
        assert_eq!(DecodeError::from("image exceeds Blanket limit").kind(), CodecErrorKind::ResourceLimit);
    }

    #[test]
    fn python_conversion_preserves_native_source_chain() {
        Python::initialize();
        for snapshot in [false, true] {
            let original = "invalid".parse::<u32>().unwrap_err();
            let message = original.to_string();
            let mut native = DecodeError::with_source(original);
            native.message = "unsupported JPEG XL profile".into();
            let error = if snapshot { DecodeError::with_diagnostic_source(native) } else { DecodeError::with_source(native) };
            let error = error.into_pyerr(Some("JXL"));
            Python::attach(|py| {
                let cause = error.cause(py).expect("native cause");
                assert!(cause.is_instance_of::<PyOSError>(py));
                assert_eq!(cause.value(py).str().unwrap().to_str().unwrap(), "unsupported JPEG XL profile");
                let source = cause.cause(py).expect("nested native cause");
                assert_eq!(source.value(py).str().unwrap().to_str().unwrap(), message);
                assert!(source.cause(py).is_none());
            });
            let plain = DecodeError::from("invalid JPEG XL stream").into_pyerr(Some("JXL"));
            Python::attach(|py| assert!(plain.cause(py).is_none()));
        }
    }
}

fn diagnostic_kind(message: &str, fallback: CodecErrorKind) -> CodecErrorKind {
    let message = message.to_ascii_lowercase();
    if message.starts_with("eps reading requires ghostscript (gs):") {
        return CodecErrorKind::MissingBackend;
    }
    if message.contains("exceeds blanket limit")
        || message.contains("overflow addressable memory")
        || message.contains("frame pixel count overflow")
        || message.contains("memory limit")
        || message.contains("limits are exceeded")
        || message.contains("limit exceeded")
        || message.contains("exceeds streaming buffer limit")
    {
        CodecErrorKind::ResourceLimit
    } else if message.contains("unsupported")
        || message.contains("not supported")
        || message.contains("does not support")
        || message.contains("cannot write mode")
        || message.contains("read-only format")
        || message.contains("write-only format")
        || message.contains("high-bit-depth saving supports")
        || message.contains("encoding supports")
    {
        CodecErrorKind::Unsupported
    } else {
        fallback
    }
}

/// Maximum decoded pixels per image or sequence, matching Pillow's hard limit.
static MAX_IMAGE_PIXELS: AtomicUsize = AtomicUsize::new(178_956_970);

pub fn max_image_pixels() -> usize {
    MAX_IMAGE_PIXELS.load(Ordering::Relaxed)
}

pub fn set_max_image_pixels(limit: std::num::NonZeroU32) {
    MAX_IMAGE_PIXELS.store(limit.get() as usize, Ordering::Relaxed);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ImageHeader {
    pub width: u32,
    pub height: u32,
    pub mode: &'static str,
    pub bit_depth: u8,
}

impl ImageHeader {
    pub fn new(width: u32, height: u32, mode: &'static str, bit_depth: u8) -> Result<Self, String> {
        if width == 0 || height == 0 {
            return Err("empty image header".into());
        }
        Ok(Self { width, height, mode, bit_depth })
    }
}

#[expect(unevaluated_default_field_value)]
#[derive(Clone)]
pub struct Frame<I = Image> {
    pub image: I,
    pub duration: Option<f64> = None,
    pub disposal: u8 = 0,
    pub blend: u8 = 0,
}

impl<I> std::fmt::Debug for Frame<I> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Frame")
            .field("duration", &self.duration)
            .field("disposal", &self.disposal)
            .field("blend", &self.blend)
            .finish_non_exhaustive()
    }
}

#[expect(unevaluated_default_field_value)]
#[derive(Clone)]
pub struct Sequence<I = Image> {
    pub frames: Vec<Frame<I>> = Vec::new(),
    pub loop_count: Option<u32> = None,
    pub default_image: bool = false,
}

impl<I> std::fmt::Debug for Sequence<I> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Sequence")
            .field("frame_count", &self.frames.len())
            .field("loop_count", &self.loop_count)
            .field("default_image", &self.default_image)
            .finish_non_exhaustive()
    }
}

impl<I> Default for Sequence<I> {
    fn default() -> Self {
        Self { .. }
    }
}

impl Sequence {
    #[must_use]
    pub fn single(image: Image) -> Self {
        Self { frames: vec![Frame { image, .. }], .. }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SequenceInfo {
    pub count: usize,
    pub loop_count: Option<u32>,
    pub default_image: bool,
}

pub fn validate_frame_budget(total: &mut usize, width: u32, height: u32) -> Result<(), String> {
    validate_dimensions(width, height)?;
    *total = total.checked_add((width as usize) * (height as usize)).ok_or("frame pixel count overflow")?;
    let limit = max_image_pixels();
    if *total > limit {
        return Err(format!("sequence exceeds Blanket limit of {limit} decoded pixels"));
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, Default)]
pub struct SaveOptions<'a> {
    pub quality: u8 = 90,
    pub compress_level: u8 = 6,
    pub lossless: bool = false,
    pub effort: u8 = 7,
    pub tiff_compression: u8 = 0,
    pub tiff_big: bool = false,
    pub tiff_tile_size: Option<(u32, u32)> = None,
    pub tiff_predictor: u16 = 1,
    pub exr_sample_type: &'a str = "float",
    pub jpeg_subsampling: i8 = -1,
    pub jpeg_optimize: bool = false,
    pub jpeg_progressive: bool = false,
    pub jpeg_keep_rgb: bool = false,
    pub jpeg_smooth: i32 = 0,
    pub jpeg_qtables: &'a [[u16; 64]] = &[],
    pub jpeg_qtable_quality: i16 = -1,
    pub jpeg_restart_marker_blocks: u32 = 0,
    pub jpeg_restart_marker_rows: u32 = 0,
    pub jpeg_streamtype: i32 = 0,
    pub pdf_dpi: f64 = 72.0,
    pub svg_mode: &'a str = "spline",
    pub svg_color_precision: u8 = 6,
    pub svg_filter_speckle: u32 = 4,
    pub svg_layer_difference: u32 = 16,
    pub svg_corner_threshold: f64 = 60.0,
    pub svg_length_threshold: f64 = 4.0,
    pub svg_splice_threshold: f64 = 45.0,
    pub svg_path_precision: u8 = 2,
    pub svg_alpha_threshold: u8 = 128,
    pub icc_profile: &'a [u8] = &[],
    pub exif: &'a [u8] = &[],
    pub xmp: &'a [u8] = &[],
}

pub fn validate_dimensions(width: u32, height: u32) -> Result<(), String> {
    let pixels = (width as usize).checked_mul(height as usize).ok_or_else(|| "image dimensions overflow addressable memory".to_owned())?;
    let limit = max_image_pixels();
    if pixels > limit {
        return Err(format!("image size ({pixels} pixels) exceeds Blanket limit of {limit} pixels"));
    }
    Ok(())
}

pub fn codec_error(error: impl std::fmt::Display) -> PyErr {
    PyOSError::new_err(error.to_string())
}

/// Borrow native-endian sample bytes without copying the sample buffer.
#[must_use]
pub fn u16_bytes(samples: &[u16]) -> &[u8] {
    samples.as_bytes()
}

/// Expand packed gray-alpha samples directly into little-endian RGBA storage.
pub fn expand_gray_alpha<const WIDE: bool, const BIG_ENDIAN: bool>(source: &[u8]) -> Result<Vec<u8>, DecodeError> {
    const CHUNK: usize = 128 << 10;
    let len = source.len().checked_mul(2).ok_or("image dimensions overflow addressable memory")?;
    let mut rgba = blanket_core::raster::alloc_pixels(len).map_err(DecodeError::with_source)?;
    blanket_core::parallel::chunks_mut_above(&mut rgba, CHUNK, 1 << 20, |chunk, dst| {
        let src = &source[chunk * (CHUNK / 2)..][..dst.len() / 2];
        blanket_core::pixels::expand_luma_alpha::<WIDE, BIG_ENDIAN>(src, dst);
    });
    Ok(rgba)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gray_alpha_expansion_preserves_partial_chunks_and_byte_order() {
        let n = (1 << 18) + 17;
        let source: Vec<u8> = (0..n * 4 + 1).map(|i| (i * 79 + i / 7) as u8).collect();
        let src = &source[1..];
        let rgba = expand_gray_alpha::<true, true>(src).unwrap();
        for (&[h, l, a, b], &dst) in src.as_chunks::<4>().0.iter().zip(rgba.as_chunks::<8>().0) {
            assert_eq!(dst, [l, h, l, h, l, h, b, a]);
        }
        let rgba = expand_gray_alpha::<false, false>(src).unwrap();
        for (&[gray, alpha], &dst) in src.as_chunks::<2>().0.iter().zip(rgba.as_chunks::<4>().0) {
            assert_eq!(dst, [gray, gray, gray, alpha]);
        }
    }

    #[test]
    fn backend_diagnostics_have_stable_categories() {
        assert_eq!(diagnostic_kind("image size exceeds Blanket limit of pixels", CodecErrorKind::Corrupt), CodecErrorKind::ResourceLimit);
        assert_eq!(diagnostic_kind("unsupported HEIF bit depth: 9", CodecErrorKind::Corrupt), CodecErrorKind::Unsupported);
        assert_eq!(diagnostic_kind("truncated PNG data", CodecErrorKind::Corrupt), CodecErrorKind::Corrupt);
        assert_eq!(diagnostic_kind("invalid chunk offset overflow", CodecErrorKind::Corrupt), CodecErrorKind::Corrupt);
        assert_eq!(diagnostic_kind("encoder failed", CodecErrorKind::Other), CodecErrorKind::Other);
    }

    #[test]
    fn frame_and_sequence_defaults_do_not_require_default_images() {
        struct Raster;

        let frame = Frame { image: Raster, .. };
        assert_eq!(frame.duration, None);
        assert_eq!(frame.disposal, 0);
        assert_eq!(frame.blend, 0);

        for sequence in [Sequence::<Raster> { .. }, Sequence::<Raster>::default()] {
            assert!(sequence.frames.is_empty());
            assert_eq!(sequence.loop_count, None);
            assert!(!sequence.default_image);
        }
        let sequence = Sequence { frames: vec![frame], loop_count: Some(3), default_image: true };
        assert_eq!(sequence.frames.len(), 1);
        assert_eq!(sequence.loop_count, Some(3));
        assert!(sequence.default_image);
    }

    #[test]
    fn frame_budget_checks_cumulative_pixels_and_overflow() {
        let mut total = max_image_pixels() - 2;
        assert!(validate_frame_budget(&mut total, 2, 1).is_ok());
        assert!(validate_frame_budget(&mut total, 1, 1).is_err());
        let mut overflowing = usize::MAX;
        assert!(validate_frame_budget(&mut overflowing, 1, 1).is_err());
        assert!(validate_frame_budget(&mut 0, u32::MAX, u32::MAX).is_err());
    }
}
