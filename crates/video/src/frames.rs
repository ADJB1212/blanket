use std::num::NonZeroU32;
use std::slice;
use std::sync::mpsc;

use blanket_core::{Image, PixelMode};
use blanket_image_ops::convert::convert;
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::{PyAttributeError, PyTypeError, PyValueError};
use pyo3::marker::Ungil;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::sync::critical_section::with_critical_section;
use pyo3::types::{PyIterator, PyType};

use crate::{EncodedVideo, EncodedVideoParts, FrameRate, Progress, pack};

static IMAGE_TYPE: PyOnceLock<Py<PyType>> = PyOnceLock::new();
static FROMARRAY_FN: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
static NDARRAY_TYPE: PyOnceLock<Option<Py<PyType>>> = PyOnceLock::new();

/// Borrowed frame raster in a layout that can be packed directly into 4:2:0 planes.
#[derive(Clone, Copy, Debug)]
pub enum FramePixels<'a> {
    Ycbcr8(&'a [u8]),
    Rgb8(&'a [u8]),
    Rgba8(&'a [u8]),
    Gray8(&'a [u8]),
    La8(&'a [u8]),
    Integer16(&'a [u8]),
    Gray16 { pixels: &'a [u8], depth: u8 },
    La16 { pixels: &'a [u8], depth: u8 },
    Rgb16 { pixels: &'a [u8], depth: u8 },
    Rgba16 { pixels: &'a [u8], depth: u8 },
}

/// Encode frames with a fixed size, pixel format, and frame rate.
pub trait FrameEncoder {
    type FrameBuffer: Send + Ungil;

    fn alloc_buffer(width: u16, height: u16, format: FrameFormat) -> PyResult<Self::FrameBuffer>;
    fn pack(frame: FramePixels<'_>, buffer: &mut Self::FrameBuffer, format: FrameFormat) -> PyResult<()>;
    fn push_packed(&mut self, buffer: &mut Self::FrameBuffer, pts: i64) -> PyResult<()>;
    fn finish(self, progress: &Progress) -> PyResult<EncodedVideo>;
}

/// Pixel format supplied to an encoder by the frame iterator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameFormat {
    Ycbcr8,
    Rgb16(u8),
}

enum BufferLease {
    U8(#[expect(dead_code, reason = "keeps the PyBuffer export alive for the borrowed slice")] PyBuffer<u8>),
    U16(#[expect(dead_code, reason = "keeps the PyBuffer export alive for the borrowed slice")] PyBuffer<u16>),
    Stacked,
}

enum ResolvedFrame {
    Image(Image),
    ReadonlyBuffer { _lease: BufferLease, ptr: usize, len: usize, width: u32, height: u32, mode: PixelMode, depth: u8 },
    Scratch { len: usize, width: u32, height: u32, mode: PixelMode, depth: u8 },
}

impl ResolvedFrame {
    fn size(&self) -> (u32, u32) {
        match self {
            Self::Image(image) => (image.width(), image.height()),
            Self::ReadonlyBuffer { width, height, .. } | Self::Scratch { width, height, .. } => (*width, *height),
        }
    }
}

enum FrameSource<'py> {
    StackedU8 {
        owner: Bound<'py, PyAny>,
        buffer: PyBuffer<u8>,
        count: usize,
        index: usize,
        width: u32,
        height: u32,
        mode: PixelMode,
        frame_bytes: usize,
    },
    StackedU16 {
        owner: Bound<'py, PyAny>,
        buffer: PyBuffer<u16>,
        count: usize,
        index: usize,
        width: u32,
        height: u32,
        mode: PixelMode,
        frame_bytes: usize,
    },
    Iter {
        iter: Bound<'py, PyIterator>,
        image_type: Py<PyType>,
        fromarray_fn: Py<PyAny>,
    },
}

impl<'py> FrameSource<'py> {
    fn new(py: Python<'py>, frames: &Bound<'py, PyAny>) -> PyResult<Self> {
        let ndarray_type = NDARRAY_TYPE.get_or_init(py, || {
            py.import("numpy").ok().and_then(|np| np.getattr("ndarray").ok()).and_then(|t| t.cast_into::<PyType>().ok()).map(Bound::unbind)
        });
        if ndarray_type.as_ref().is_some_and(|ty| frames.get_type().is(ty.bind(py))) {
            if let Ok(buffer) = PyBuffer::<u8>::get(frames)
                && let Some((count, height, width, mode, frame_bytes)) =
                    stacked_layout(buffer.shape(), buffer.is_c_contiguous(), buffer.suboffsets().is_some(), true, 1)
            {
                return Ok(Self::StackedU8 { owner: frames.clone(), buffer, count, index: 0, width, height, mode, frame_bytes });
            }
            if cfg!(target_endian = "little")
                && let Ok(buffer) = PyBuffer::<u16>::get(frames)
                && matches!(buffer.format().to_str(), Ok("H" | "<H" | "=H"))
                && let Some((count, height, width, mode, frame_bytes)) =
                    stacked_layout(buffer.shape(), buffer.is_c_contiguous(), buffer.suboffsets().is_some(), false, 2)
            {
                return Ok(Self::StackedU16 { owner: frames.clone(), buffer, count, index: 0, width, height, mode, frame_bytes });
            }
        }
        let image_type = IMAGE_TYPE
            .get_or_try_init(py, || Ok::<_, PyErr>(py.import("blanket.Image")?.getattr("Image")?.cast_into::<PyType>()?.unbind()))?
            .clone_ref(py);
        let fromarray_fn =
            FROMARRAY_FN.get_or_try_init(py, || Ok::<_, PyErr>(py.import("blanket.Image")?.getattr("fromarray")?.unbind()))?.clone_ref(py);
        Ok(Self::Iter { iter: frames.try_iter()?, image_type, fromarray_fn })
    }

    fn next_frame(&mut self, py: Python<'py>, scratch: &mut Vec<u8>) -> PyResult<Option<ResolvedFrame>> {
        match self {
            Self::StackedU8 { owner, buffer, count, index, width, height, mode, frame_bytes } => {
                if *index >= *count {
                    return Ok(None);
                }
                let offset = *index * *frame_bytes;
                *index += 1;
                let resolved = if buffer.readonly() {
                    ResolvedFrame::ReadonlyBuffer {
                        _lease: BufferLease::Stacked,
                        ptr: buffer.buf_ptr() as usize + offset,
                        len: *frame_bytes,
                        width: *width,
                        height: *height,
                        mode: *mode,
                        depth: 8,
                    }
                } else {
                    copy_strided_slice(owner, buffer.buf_ptr() as usize + offset, *frame_bytes, scratch);
                    ResolvedFrame::Scratch { len: *frame_bytes, width: *width, height: *height, mode: *mode, depth: 8 }
                };
                Ok(Some(resolved))
            }
            Self::StackedU16 { owner, buffer, count, index, width, height, mode, frame_bytes } => {
                if *index >= *count {
                    return Ok(None);
                }
                let offset = *index * *frame_bytes;
                *index += 1;
                let resolved = if buffer.readonly() {
                    ResolvedFrame::ReadonlyBuffer {
                        _lease: BufferLease::Stacked,
                        ptr: buffer.buf_ptr() as usize + offset,
                        len: *frame_bytes,
                        width: *width,
                        height: *height,
                        mode: *mode,
                        depth: 16,
                    }
                } else {
                    copy_strided_slice(owner, buffer.buf_ptr() as usize + offset, *frame_bytes, scratch);
                    ResolvedFrame::Scratch { len: *frame_bytes, width: *width, height: *height, mode: *mode, depth: 16 }
                };
                Ok(Some(resolved))
            }
            Self::Iter { iter, image_type, fromarray_fn } => {
                let Some(item) = iter.next() else { return Ok(None) };
                let item = item?;
                resolve_item(py, &item, image_type.bind(py), fromarray_fn.bind(py), scratch).map(Some)
            }
        }
    }
}

fn copy_strided_slice(owner: &Bound<'_, PyAny>, src_addr: usize, len: usize, scratch: &mut Vec<u8>) {
    scratch.resize(len, 0);
    with_critical_section(owner, || {
        // SAFETY: The caller holds a valid C-contiguous PyBuffer for at least `len` bytes
        // starting at `src_addr` and `scratch` is uniquely owned with `len` bytes.
        unsafe { std::ptr::copy_nonoverlapping(src_addr as *const u8, scratch.as_mut_ptr(), len) };
    });
}

fn stacked_layout(
    shape: &[usize], c_contiguous: bool, has_suboffsets: bool, is_u8: bool, itemsize: usize,
) -> Option<(usize, u32, u32, PixelMode, usize)> {
    if !c_contiguous || has_suboffsets {
        return None;
    }
    let (count, height, width, mode, channels) = match *shape {
        [n, h, w] => (n, h, w, if is_u8 { PixelMode::L } else { PixelMode::I16 }, 1_usize),
        [n, h, w, 2] if is_u8 => (n, h, w, PixelMode::La, 2),
        [n, h, w, 3] => (n, h, w, PixelMode::Rgb, 3),
        [n, h, w, 4] => (n, h, w, PixelMode::Rgba, 4),
        _ => return None,
    };
    if count > 0 && (height == 0 || width == 0) {
        return None;
    }
    let width32 = u32::try_from(width).ok()?;
    let height32 = u32::try_from(height).ok()?;
    let frame_bytes = height.checked_mul(width)?.checked_mul(channels)?.checked_mul(itemsize)?;
    Some((count, height32, width32, mode, frame_bytes))
}

fn frame_layout(shape: &[usize], c_contiguous: bool, has_suboffsets: bool, is_u8: bool, itemsize: usize) -> Option<(u32, u32, PixelMode, usize)> {
    if !c_contiguous || has_suboffsets {
        return None;
    }
    let (height, width, mode, channels) = match *shape {
        [h, w] => (h, w, if is_u8 { PixelMode::L } else { PixelMode::I16 }, 1_usize),
        [h, w, 2] if is_u8 => (h, w, PixelMode::La, 2),
        [h, w, 3] => (h, w, PixelMode::Rgb, 3),
        [h, w, 4] => (h, w, PixelMode::Rgba, 4),
        _ => return None,
    };
    if height == 0 || width == 0 {
        return None;
    }
    let width32 = u32::try_from(width).ok()?;
    let height32 = u32::try_from(height).ok()?;
    let frame_bytes = height.checked_mul(width)?.checked_mul(channels)?.checked_mul(itemsize)?;
    Some((height32, width32, mode, frame_bytes))
}

fn resolve_item(
    py: Python<'_>, item: &Bound<'_, PyAny>, image_type: &Bound<'_, PyType>, fromarray_fn: &Bound<'_, PyAny>, scratch: &mut Vec<u8>,
) -> PyResult<ResolvedFrame> {
    if let Ok(image) = item.cast::<Image>() {
        return Ok(ResolvedFrame::Image(image.borrow().clone()));
    }
    if item.is_instance(image_type)? {
        if let Ok(mapping) = item.getattr("_mapping")
            && !mapping.is_none()
        {
            if item.getattr("palette")?.is_none()
                && let Ok(orientation) = mapping.getattr("orientation")?.extract::<i8>()
                && orientation == 1
                && let Ok(mode_str) = mapping.getattr("mode")?.extract::<String>()
                && let Ok(mode) = PixelMode::parse(&mode_str)
                && matches!(mode, PixelMode::L | PixelMode::La | PixelMode::Rgb | PixelMode::Rgba | PixelMode::Rgbx | PixelMode::YCbCr)
                && let Ok((width, height)) = mapping.getattr("size")?.extract::<(u32, u32)>()
                && width > 0
                && height > 0
                && let Ok(stride) = mapping.getattr("stride")?.extract::<usize>()
                && let Ok(depth) = mapping.getattr("bit_depth")?.extract::<u8>()
                && matches!(depth, 8 | 16)
                && let Some(expected_len) = usize::try_from(width)
                    .ok()
                    .and_then(|w| w.checked_mul(mode.channels()))
                    .and_then(|s| s.checked_mul(if depth == 8 { 1 } else { 2 }))
                    .filter(|&row| stride == row)
                    .and_then(|row| row.checked_mul(usize::try_from(height).ok()?))
                && let Ok(data) = mapping.getattr("data")
                && let Ok(buffer) = PyBuffer::<u8>::get(&data)
                && buffer.is_c_contiguous()
                && buffer.suboffsets().is_none()
                && buffer.len_bytes() >= expected_len
            {
                if buffer.readonly() {
                    return Ok(ResolvedFrame::ReadonlyBuffer {
                        ptr: buffer.buf_ptr() as usize,
                        _lease: BufferLease::U8(buffer),
                        len: expected_len,
                        width,
                        height,
                        mode,
                        depth,
                    });
                }
                copy_strided_slice(&data, buffer.buf_ptr() as usize, expected_len, scratch);
                return Ok(ResolvedFrame::Scratch { len: expected_len, width, height, mode, depth });
            }
            let native = item.getattr("_native")?.cast_into::<Image>()?;
            return Ok(ResolvedFrame::Image(native.borrow().clone()));
        }
        if let Ok(decoded) = item.getattr("_decoded")
            && !decoded.is_none()
            && let Ok(image) = decoded.cast_into::<Image>()
        {
            return Ok(ResolvedFrame::Image(image.borrow().clone()));
        }
        let native = item.getattr("_native")?.cast_into::<Image>()?;
        return Ok(ResolvedFrame::Image(native.borrow().clone()));
    }

    if let Ok(buffer) = PyBuffer::<u8>::get(item)
        && let Some((height, width, mode, frame_bytes)) =
            frame_layout(buffer.shape(), buffer.is_c_contiguous(), buffer.suboffsets().is_some(), true, 1)
    {
        if buffer.readonly() {
            return Ok(ResolvedFrame::ReadonlyBuffer {
                ptr: buffer.buf_ptr() as usize,
                _lease: BufferLease::U8(buffer),
                len: frame_bytes,
                width,
                height,
                mode,
                depth: 8,
            });
        }
        copy_strided_slice(item, buffer.buf_ptr() as usize, frame_bytes, scratch);
        return Ok(ResolvedFrame::Scratch { len: frame_bytes, width, height, mode, depth: 8 });
    }

    if cfg!(target_endian = "little")
        && let Ok(buffer) = PyBuffer::<u16>::get(item)
        && matches!(buffer.format().to_str(), Ok("H" | "<H" | "=H"))
        && let Some((height, width, mode, frame_bytes)) =
            frame_layout(buffer.shape(), buffer.is_c_contiguous(), buffer.suboffsets().is_some(), false, 2)
    {
        if buffer.readonly() {
            return Ok(ResolvedFrame::ReadonlyBuffer {
                ptr: buffer.buf_ptr() as usize,
                _lease: BufferLease::U16(buffer),
                len: frame_bytes,
                width,
                height,
                mode,
                depth: 16,
            });
        }
        copy_strided_slice(item, buffer.buf_ptr() as usize, frame_bytes, scratch);
        return Ok(ResolvedFrame::Scratch { len: frame_bytes, width, height, mode, depth: 16 });
    }

    let image = match fromarray_fn.call1((item,)) {
        Ok(image) => image,
        Err(error) => {
            if error.is_instance_of::<PyAttributeError>(py) {
                let value = error.value(py);
                let is_missing_interface =
                    value.getattr("name").ok().and_then(|n| n.extract::<String>().ok()).is_some_and(|n| n == "__array_interface__")
                        && value.getattr("obj").ok().is_some_and(|o| o.is(item));
                if is_missing_interface {
                    return Err(PyTypeError::new_err("frame must be a Blanket Image or pixel array"));
                }
            }
            return Err(error);
        }
    };
    let native = image.getattr("_native")?.cast_into::<Image>()?;
    Ok(ResolvedFrame::Image(native.borrow().clone()))
}

fn frame_type_error(index: usize, error: PyErr, py: Python<'_>) -> PyErr {
    if error.is_instance_of::<PyTypeError>(py) && error.value(py).to_string() == "frame must be a Blanket Image or pixel array" {
        return PyTypeError::new_err(format!("frame {index} must be a Blanket Image or pixel array"));
    }
    error
}

fn pack_resolved<E: FrameEncoder>(
    py: Python<'_>, resolved: &ResolvedFrame, scratch: &[u8], format: FrameFormat, buffer: &mut E::FrameBuffer,
) -> PyResult<()> {
    match resolved {
        ResolvedFrame::Image(image) => {
            let converted;
            let frame_pixels = match (format, image.pixel_mode(), image.bit_depth()) {
                (FrameFormat::Ycbcr8, PixelMode::YCbCr, 8) => FramePixels::Ycbcr8(image.raw_data()?),
                (FrameFormat::Ycbcr8, PixelMode::Rgb, 8) => FramePixels::Rgb8(image.raw_data()?),
                (FrameFormat::Ycbcr8, PixelMode::Rgba | PixelMode::Rgbx, 8) => FramePixels::Rgba8(image.raw_data()?),
                (FrameFormat::Ycbcr8, PixelMode::L, 8) => FramePixels::Gray8(image.raw_data()?),
                (FrameFormat::Ycbcr8, PixelMode::La, 8) => FramePixels::La8(image.raw_data()?),
                (FrameFormat::Ycbcr8, PixelMode::I16 | PixelMode::I16L | PixelMode::I16N, 16) if cfg!(target_endian = "little") => {
                    FramePixels::Integer16(image.raw_data()?)
                }
                (FrameFormat::Ycbcr8, PixelMode::L, depth @ (10 | 12 | 16)) => FramePixels::Gray16 { pixels: image.raw_data()?, depth },
                (FrameFormat::Ycbcr8, PixelMode::La, depth @ (10 | 12 | 16)) => FramePixels::La16 { pixels: image.raw_data()?, depth },
                (FrameFormat::Ycbcr8, PixelMode::Rgb, depth @ (10 | 12 | 16)) => FramePixels::Rgb16 { pixels: image.raw_data()?, depth },
                (FrameFormat::Ycbcr8, PixelMode::Rgba | PixelMode::Rgbx, depth @ (10 | 12 | 16)) => {
                    FramePixels::Rgba16 { pixels: image.raw_data()?, depth }
                }
                (FrameFormat::Ycbcr8, _, _) => {
                    converted = convert(py, image, "YCbCr", Some(8))?;
                    FramePixels::Ycbcr8(converted.raw_data()?)
                }
                (FrameFormat::Rgb16(_), PixelMode::Rgb, d @ (10 | 12 | 16)) => FramePixels::Rgb16 { pixels: image.raw_data()?, depth: d },
                (FrameFormat::Rgb16(_), PixelMode::Rgba | PixelMode::Rgbx, d @ (10 | 12 | 16)) => {
                    FramePixels::Rgba16 { pixels: image.raw_data()?, depth: d }
                }
                (FrameFormat::Rgb16(_), PixelMode::L, d @ (10 | 12 | 16)) => FramePixels::Gray16 { pixels: image.raw_data()?, depth: d },
                (FrameFormat::Rgb16(_), PixelMode::La, d @ (10 | 12 | 16)) => FramePixels::La16 { pixels: image.raw_data()?, depth: d },
                (FrameFormat::Rgb16(_), PixelMode::I16 | PixelMode::I16L | PixelMode::I16N, 16) if cfg!(target_endian = "little") => {
                    FramePixels::Gray16 { pixels: image.raw_data()?, depth: 16 }
                }
                (FrameFormat::Rgb16(_), PixelMode::Rgb, 8) => FramePixels::Rgb8(image.raw_data()?),
                (FrameFormat::Rgb16(_), PixelMode::Rgba | PixelMode::Rgbx, 8) => FramePixels::Rgba8(image.raw_data()?),
                (FrameFormat::Rgb16(_), PixelMode::L, 8) => FramePixels::Gray8(image.raw_data()?),
                (FrameFormat::Rgb16(_), PixelMode::La, 8) => FramePixels::La8(image.raw_data()?),
                (FrameFormat::Rgb16(depth), _, _) => {
                    converted = convert_rgb16(py, image, depth)?;
                    FramePixels::Rgb16 { pixels: converted.raw_data()?, depth }
                }
            };
            py.detach(|| E::pack(frame_pixels, buffer, format))
        }
        ResolvedFrame::ReadonlyBuffer { _lease: _, ptr, len, mode, depth, .. } => {
            // SAFETY: The readonly PyBuffer owner stays alive in `resolved` across `py.detach`.
            let pixels = unsafe { slice::from_raw_parts(*ptr as *const u8, *len) };
            let frame_pixels = buffer_frame_pixels(pixels, *mode, *depth, format);
            py.detach(|| E::pack(frame_pixels, buffer, format))
        }
        ResolvedFrame::Scratch { len, mode, depth, .. } => {
            let pixels = &scratch[..*len];
            let frame_pixels = buffer_frame_pixels(pixels, *mode, *depth, format);
            py.detach(|| E::pack(frame_pixels, buffer, format))
        }
    }
}

fn buffer_frame_pixels<'a>(pixels: &'a [u8], mode: PixelMode, depth: u8, format: FrameFormat) -> FramePixels<'a> {
    match (format, mode, depth) {
        (_, PixelMode::YCbCr, 8) => FramePixels::Ycbcr8(pixels),
        (_, PixelMode::Rgb, 8) => FramePixels::Rgb8(pixels),
        (_, PixelMode::Rgba | PixelMode::Rgbx, 8) => FramePixels::Rgba8(pixels),
        (_, PixelMode::L, 8) => FramePixels::Gray8(pixels),
        (_, PixelMode::La, 8) => FramePixels::La8(pixels),
        (FrameFormat::Ycbcr8, PixelMode::I16, 16) => FramePixels::Integer16(pixels),
        (FrameFormat::Rgb16(_), PixelMode::I16, 16) => FramePixels::Gray16 { pixels, depth: 16 },
        (_, PixelMode::L, d) => FramePixels::Gray16 { pixels, depth: d },
        (_, PixelMode::La, d) => FramePixels::La16 { pixels, depth: d },
        (_, PixelMode::Rgb, d) => FramePixels::Rgb16 { pixels, depth: d },
        (_, PixelMode::Rgba | PixelMode::Rgbx, d) => FramePixels::Rgba16 { pixels, depth: d },
        _ => unreachable!("validated buffer mode"),
    }
}

/// Consume a Python frame iterable and feed one packed raster at a time to the encoder.
pub fn encode_frames<E: FrameEncoder>(
    py: Python<'_>, frames: &Bound<'_, PyAny>, rate: (i64, i64), progress: Option<Py<PyAny>>, format: FrameFormat,
    init: impl FnOnce(u32, u32, FrameRate) -> PyResult<E> + Send,
) -> PyResult<EncodedVideoParts> {
    let positive_term = |term| {
        u32::try_from(term)
            .ok()
            .and_then(NonZeroU32::new)
            .ok_or_else(|| PyValueError::new_err("fps must have a positive 32-bit numerator and denominator"))
    };
    let rate = FrameRate { numerator: positive_term(rate.0)?, denominator: positive_term(rate.1)? };
    let progress = Progress::new(py, progress)?;
    progress.checkpoint()?;

    let mut scratch = Vec::new();
    let mut source = FrameSource::new(py, frames)?;
    let first = source
        .next_frame(py, &mut scratch)
        .map_err(|err| frame_type_error(0, err, py))?
        .ok_or_else(|| PyValueError::new_err("at least one video frame is required"))?;
    let (width, height) = first.size();

    let result = std::thread::scope(|scope| -> PyResult<EncodedVideo> {
        let (tx_init, rx_init) = mpsc::sync_channel::<PyResult<()>>(1);
        let (tx_work, rx_work) = mpsc::sync_channel::<Option<(E::FrameBuffer, i64)>>(1);
        let (tx_done, rx_done) = mpsc::sync_channel::<(PyResult<()>, E::FrameBuffer)>(1);
        let (tx_video, rx_video) = mpsc::sync_channel::<PyResult<Option<EncodedVideo>>>(1);
        let progress_ref = &progress;

        scope.spawn(move || {
            let mut encoder = match init(width, height, rate) {
                Ok(encoder) => {
                    let _ = tx_init.send(Ok(()));
                    encoder
                }
                Err(error) => {
                    let _ = tx_init.send(Err(error));
                    let _ = tx_video.send(Ok(None));
                    return;
                }
            };
            let mut should_finish = false;
            while let Ok(message) = rx_work.recv() {
                let Some((mut buf, pts)) = message else {
                    should_finish = true;
                    break;
                };
                let res = encoder.push_packed(&mut buf, pts);
                let failed = res.is_err();
                if tx_done.send((res, buf)).is_err() || failed {
                    break;
                }
            }
            let out = if should_finish { encoder.finish(progress_ref).map(Some) } else { Ok(None) };
            let _ = tx_video.send(out);
        });

        let valid_dims =
            u16::try_from(width).ok().zip(u16::try_from(height).ok()).filter(|&(w, h)| w > 0 && h > 0 && w.is_multiple_of(2) && h.is_multiple_of(2));
        let (active_buf, mut free_buf) = if let Some((w, h)) = valid_dims {
            let mut buf_a = E::alloc_buffer(w, h, format)?;
            let buf_b = E::alloc_buffer(w, h, format)?;
            let pack_res = pack_resolved::<E>(py, &first, &scratch, format, &mut buf_a);
            py.detach(|| rx_init.recv()).map_err(|_| PyValueError::new_err("encoder thread exited"))??;
            pack_res?;
            (buf_a, buf_b)
        } else {
            py.detach(|| rx_init.recv()).map_err(|_| PyValueError::new_err("encoder thread exited"))??;
            let w = u16::try_from(width).map_err(|_| PyValueError::new_err(format!("video dimensions are too large: {width}x{height}")))?;
            let h = u16::try_from(height).map_err(|_| PyValueError::new_err(format!("video dimensions are too large: {width}x{height}")))?;
            return Err(E::alloc_buffer(w, h, format)
                .err()
                .unwrap_or_else(|| PyValueError::new_err("4:2:0 frames require positive even dimensions")));
        };
        drop(first);

        tx_work.send(Some((active_buf, 0))).map_err(|_| PyValueError::new_err("encoder thread exited"))?;
        progress.checkpoint()?;

        let mut index = 1_usize;
        while let Some(frame) = source.next_frame(py, &mut scratch).map_err(|err| frame_type_error(index, err, py))? {
            if frame.size() != (width, height) {
                return Err(PyValueError::new_err(format!(
                    "frame {index} has size {}x{}; expected {width}x{height}",
                    frame.size().0,
                    frame.size().1
                )));
            }
            pack_resolved::<E>(py, &frame, &scratch, format, &mut free_buf)?;
            drop(frame);
            let (res, returned) = py.detach(|| rx_done.recv()).map_err(|_| PyValueError::new_err("encoder thread exited"))?;
            res?;
            let to_send = std::mem::replace(&mut free_buf, returned);
            tx_work.send(Some((to_send, index as i64))).map_err(|_| PyValueError::new_err("encoder thread exited"))?;
            progress.checkpoint()?;
            index += 1;
        }

        let (last_res, _) = py.detach(|| rx_done.recv()).map_err(|_| PyValueError::new_err("encoder thread exited"))?;
        last_res?;
        tx_work.send(None).map_err(|_| PyValueError::new_err("encoder thread exited"))?;
        py.detach(|| rx_video.recv())
            .map_err(|_| PyValueError::new_err("encoder thread panicked"))??
            .ok_or_else(|| PyValueError::new_err("encoder did not finish"))
    })?;

    result.publish(py, &progress)
}

fn convert_rgb16(py: Python<'_>, image: &Image, depth: u8) -> PyResult<Image> {
    let intermediate;
    let source = match image.pixel_mode() {
        PixelMode::L | PixelMode::Rgb | PixelMode::Rgba | PixelMode::RgbF | PixelMode::RgbaF => image,
        mode if mode.is_integer() && image.bit_depth() == 16 => {
            intermediate = convert(py, image, "L", Some(16))?;
            &intermediate
        }
        _ => {
            intermediate = convert(py, image, "RGB", Some(8))?;
            &intermediate
        }
    };
    convert(py, source, "RGB", Some(depth))
}

/// Reusable planar 4:2:0 storage with tightly packed Y, Cb, and Cr planes.
#[derive(Debug)]
pub struct Yuv420<T = u8> {
    width: usize,
    luma_len: usize,
    data: Vec<T>,
}

impl<T: Copy + Default> Yuv420<T> {
    pub fn new(width: u16, height: u16) -> PyResult<Self> {
        if width == 0 || height == 0 || !width.is_multiple_of(2) || !height.is_multiple_of(2) {
            return Err(PyValueError::new_err("4:2:0 frames require positive even dimensions"));
        }
        let luma_len = i32::from(width)
            .checked_mul(i32::from(height))
            .ok_or_else(|| PyValueError::new_err(format!("video dimensions are too large: {width}x{height}")))? as usize;
        Ok(Self { width: usize::from(width), luma_len, data: vec![T::default(); luma_len + luma_len / 2] })
    }

    pub fn planes_mut(&mut self) -> [&mut [T]; 3] {
        let (y, chroma) = self.data.split_at_mut(self.luma_len);
        let (cb, cr) = chroma.split_at_mut(self.luma_len / 4);
        [y, cb, cr]
    }
}

impl Yuv420<u8> {
    pub fn as_mut_bytes(&mut self) -> &mut [u8] {
        &mut self.data
    }

    /// Pack a supported raster directly into 8-bit planar 4:2:0 storage.
    pub fn pack_frame(&mut self, frame: FramePixels<'_>) -> PyResult<()> {
        match frame {
            FramePixels::Ycbcr8(pixels) => self.pack(pixels),
            FramePixels::Rgb8(pixels) => self.pack_rgb8::<3>(pixels),
            FramePixels::Rgba8(pixels) => self.pack_rgb8::<4>(pixels),
            FramePixels::Gray8(pixels) => self.pack_gray8(pixels),
            FramePixels::La8(pixels) => self.pack_la8(pixels),
            FramePixels::Integer16(pixels) => self.pack_integer16(pixels),
            FramePixels::Gray16 { pixels, depth } => self.pack_gray16(pixels, depth),
            FramePixels::La16 { pixels, depth } => self.pack_la16(pixels, depth),
            FramePixels::Rgb16 { pixels, depth } => self.pack_rgb16::<3>(pixels, depth),
            FramePixels::Rgba16 { pixels, depth } => self.pack_rgb16::<4>(pixels, depth),
        }
    }

    /// Copy luma and average chroma over each 2x2 block.
    pub fn pack(&mut self, pixels: &[u8]) -> PyResult<()> {
        if pixels.len() != self.luma_len * 3 {
            return Err(PyValueError::new_err("wrong number of pixels for video frame"));
        }
        let width = self.width;
        let [y, cb, cr] = self.planes_mut();
        pack::pack_ycbcr8(pixels, width, y, cb, cr);
        Ok(())
    }

    fn pack_gray8(&mut self, pixels: &[u8]) -> PyResult<()> {
        if pixels.len() != self.luma_len {
            return Err(PyValueError::new_err("wrong number of pixels for video frame"));
        }
        let [y, cb, cr] = self.planes_mut();
        pack::pack_gray8(pixels, y, cb, cr);
        Ok(())
    }

    fn pack_la8(&mut self, pixels: &[u8]) -> PyResult<()> {
        if pixels.len() != self.luma_len * 2 {
            return Err(PyValueError::new_err("wrong number of pixels for video frame"));
        }
        let [y, cb, cr] = self.planes_mut();
        pack::pack_la8(pixels, y, cb, cr);
        Ok(())
    }

    fn pack_integer16(&mut self, pixels: &[u8]) -> PyResult<()> {
        if pixels.len() != self.luma_len * 2 {
            return Err(PyValueError::new_err("wrong number of pixels for video frame"));
        }
        let [y, cb, cr] = self.planes_mut();
        pack::pack_integer16_to_8(pixels, y, cb, cr);
        Ok(())
    }

    fn pack_gray16(&mut self, pixels: &[u8], source_depth: u8) -> PyResult<()> {
        if pixels.len() != self.luma_len * 2 {
            return Err(PyValueError::new_err("wrong number of pixels for video frame"));
        }
        let [y, cb, cr] = self.planes_mut();
        pack::pack_gray16_to_8(pixels, source_depth, y, cb, cr);
        Ok(())
    }

    fn pack_la16(&mut self, pixels: &[u8], source_depth: u8) -> PyResult<()> {
        if pixels.len() != self.luma_len * 4 {
            return Err(PyValueError::new_err("wrong number of pixels for video frame"));
        }
        let [y, cb, cr] = self.planes_mut();
        pack::pack_la16_to_8(pixels, source_depth, y, cb, cr);
        Ok(())
    }

    fn pack_rgb8<const CHANNELS: usize>(&mut self, pixels: &[u8]) -> PyResult<()> {
        if pixels.len() != self.luma_len * CHANNELS {
            return Err(PyValueError::new_err("wrong number of pixels for video frame"));
        }
        let width = self.width;
        let [y, cb, cr] = self.planes_mut();
        pack::pack_rgb8::<CHANNELS>(pixels, width, y, cb, cr);
        Ok(())
    }

    fn pack_rgb16<const CHANNELS: usize>(&mut self, pixels: &[u8], source_depth: u8) -> PyResult<()> {
        if pixels.len() != self.luma_len * CHANNELS * 2 {
            return Err(PyValueError::new_err("wrong number of pixels for video frame"));
        }
        let width = self.width;
        let [y, cb, cr] = self.planes_mut();
        pack::pack_rgb16_to_8::<CHANNELS>(pixels, width, source_depth, y, cb, cr);
        Ok(())
    }
}

impl Yuv420<u16> {
    /// Pack a supported raster directly into `depth`-bit planar 4:2:0 storage.
    pub fn pack_frame(&mut self, frame: FramePixels<'_>, depth: u8) -> PyResult<()> {
        match frame {
            FramePixels::Rgb16 { pixels, depth: source_depth } => self.pack_rgb_channels::<3>(pixels, source_depth, depth),
            FramePixels::Rgba16 { pixels, depth: source_depth } => self.pack_rgb_channels::<4>(pixels, source_depth, depth),
            FramePixels::Gray16 { pixels, depth: source_depth } => self.pack_gray16(pixels, source_depth, depth),
            FramePixels::La16 { pixels, depth: source_depth } => self.pack_la16(pixels, source_depth, depth),
            FramePixels::Rgb8(pixels) => self.pack_rgb8::<3>(pixels, depth),
            FramePixels::Rgba8(pixels) => self.pack_rgb8::<4>(pixels, depth),
            FramePixels::Gray8(pixels) => self.pack_gray8(pixels, depth),
            FramePixels::La8(pixels) => self.pack_la8(pixels, depth),
            FramePixels::Ycbcr8(_) | FramePixels::Integer16(_) => {
                Err(PyValueError::new_err("frame format is not supported directly by wide-depth packing"))
            }
        }
    }

    /// Convert packed little-endian RGB or RGBA samples to full-range BT.601 4:2:0.
    pub fn pack_rgb(&mut self, pixels: &[u8], source_depth: u8, depth: u8) -> PyResult<()> {
        self.pack_rgb_channels::<3>(pixels, source_depth, depth)
    }

    fn pack_rgb_channels<const CHANNELS: usize>(&mut self, pixels: &[u8], source_depth: u8, depth: u8) -> PyResult<()> {
        if pixels.len() != self.luma_len * CHANNELS * 2 {
            return Err(PyValueError::new_err("wrong number of pixels for video frame"));
        }
        let width = self.width;
        let [y, cb, cr] = self.planes_mut();
        pack::pack_rgb16::<CHANNELS>(pixels, width, source_depth, depth, y, cb, cr);
        Ok(())
    }

    fn pack_gray16(&mut self, pixels: &[u8], source_depth: u8, depth: u8) -> PyResult<()> {
        if pixels.len() != self.luma_len * 2 {
            return Err(PyValueError::new_err("wrong number of pixels for video frame"));
        }
        let [y, cb, cr] = self.planes_mut();
        pack::pack_gray16_to_wide(pixels, source_depth, depth, y, cb, cr);
        Ok(())
    }

    fn pack_la16(&mut self, pixels: &[u8], source_depth: u8, depth: u8) -> PyResult<()> {
        if pixels.len() != self.luma_len * 4 {
            return Err(PyValueError::new_err("wrong number of pixels for video frame"));
        }
        let [y, cb, cr] = self.planes_mut();
        pack::pack_la16_to_wide(pixels, source_depth, depth, y, cb, cr);
        Ok(())
    }

    fn pack_gray8(&mut self, pixels: &[u8], depth: u8) -> PyResult<()> {
        if pixels.len() != self.luma_len {
            return Err(PyValueError::new_err("wrong number of pixels for video frame"));
        }
        let [y, cb, cr] = self.planes_mut();
        pack::pack_gray8_to_wide(pixels, depth, y, cb, cr);
        Ok(())
    }

    fn pack_la8(&mut self, pixels: &[u8], depth: u8) -> PyResult<()> {
        if pixels.len() != self.luma_len * 2 {
            return Err(PyValueError::new_err("wrong number of pixels for video frame"));
        }
        let [y, cb, cr] = self.planes_mut();
        pack::pack_la8_to_wide(pixels, depth, y, cb, cr);
        Ok(())
    }

    fn pack_rgb8<const CHANNELS: usize>(&mut self, pixels: &[u8], depth: u8) -> PyResult<()> {
        if pixels.len() != self.luma_len * CHANNELS {
            return Err(PyValueError::new_err("wrong number of pixels for video frame"));
        }
        let width = self.width;
        let [y, cb, cr] = self.planes_mut();
        pack::pack_rgb8_to_wide::<CHANNELS>(pixels, width, depth, y, cb, cr);
        Ok(())
    }
}
