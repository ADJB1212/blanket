use std::num::NonZeroU32;
use std::slice;
use std::sync::mpsc;

use blanket_core::{Image, PixelMode};
use blanket_image_ops::convert::convert;
use pyo3::buffer::PyUntypedBuffer;
use pyo3::exceptions::{PyAttributeError, PyMemoryError, PyOSError, PyTypeError, PyValueError};
use pyo3::marker::Ungil;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::sync::critical_section::with_critical_section;
use pyo3::types::{PyBytes, PyIterator, PyMemoryView, PyType};

use crate::{Decoder, EncodedVideo, EncodedVideoParts, FrameRate, Progress, VideoSource, pack};

static IMAGE_TYPE: PyOnceLock<Py<PyType>> = PyOnceLock::new();
static VIDEO_TYPE: PyOnceLock<Py<PyType>> = PyOnceLock::new();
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

impl FramePixels<'_> {
    fn validate_depth(self) -> PyResult<()> {
        match self {
            Self::Gray16 { depth, .. } | Self::La16 { depth, .. } | Self::Rgb16 { depth, .. } | Self::Rgba16 { depth, .. }
                if !matches!(depth, 10 | 12 | 16) =>
            {
                Err(PyValueError::new_err("unsupported video source bit depth"))
            }
            _ => Ok(()),
        }
    }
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

#[derive(Clone, Copy)]
struct FrameLayout {
    width: u32,
    height: u32,
    mode: PixelMode,
    depth: u8,
    len: usize,
    row_stride: isize,
    pixel_stride: isize,
}

impl FrameLayout {
    fn array(buffer: &PyUntypedBuffer, leading: usize) -> Option<Self> {
        if buffer.suboffsets().is_some() {
            return None;
        }
        let depth = match (buffer.item_size(), buffer.format().to_bytes()) {
            (1, b"B" | b"@B" | b"=B" | b"<B" | b">B") => 8,
            (2, b"<H") => 16,
            (2, b"H" | b"=H" | b"@H") if cfg!(target_endian = "little") => 16,
            _ => return None,
        };
        let shape = buffer.shape().get(leading..)?;
        let strides = buffer.strides().get(leading..)?;
        let mode = match shape {
            [_, _] if depth == 8 => PixelMode::L,
            [_, _] => PixelMode::I16,
            [_, _, 2] if depth == 8 => PixelMode::La,
            [_, _, 3] => PixelMode::Rgb,
            [_, _, 4] => PixelMode::Rgba,
            _ => return None,
        };
        if shape.len() == 3 && strides[2] != buffer.item_size() as isize {
            return None;
        }
        let height = u32::try_from(shape[0]).ok()?;
        let width = u32::try_from(shape[1]).ok()?;
        let len = shape[0].checked_mul(shape[1])?.checked_mul(mode.channels())?.checked_mul(buffer.item_size())?;
        let count = if leading == 0 { 1 } else { buffer.shape()[0] };
        if len == 0 || len.checked_mul(count)? != buffer.len_bytes() {
            return None;
        }
        Some(Self { width, height, mode, depth, len, row_stride: strides[0], pixel_stride: strides[1] })
    }

    fn contiguous(self) -> bool {
        self.pixel_stride == (self.mode.channels() * usize::from(self.depth / 8)) as isize
            && self.row_stride == (self.len / self.height as usize) as isize
    }

    fn snapshot(self, owner: &Bound<'_, PyAny>, buffer: &PyUntypedBuffer, index: usize, scratch: &mut Vec<u8>) -> PyResult<ResolvedFrame> {
        let len = self.len;
        scratch.try_reserve(len.saturating_sub(scratch.len())).map_err(|_| PyMemoryError::new_err("cannot allocate video frame"))?;
        with_critical_section(owner, || {
            let offset = if index == 0 { 0 } else { (index as isize).wrapping_mul(buffer.strides()[0]) };
            let src = buffer.buf_ptr().cast::<u8>().wrapping_offset(offset);
            let dst = scratch.as_mut_ptr();
            // SAFETY: The live export covers every indexed pixel, including negative
            // strides. Channels are contiguous and scratch has len disjoint bytes.
            unsafe {
                if self.contiguous() {
                    std::ptr::copy_nonoverlapping(src, dst, len);
                } else {
                    let row_bytes = len / self.height as usize;
                    let pixel_bytes = row_bytes / self.width as usize;
                    for y in 0..self.height as usize {
                        let row = src.wrapping_offset((y as isize).wrapping_mul(self.row_stride));
                        let out = dst.add(y * row_bytes);
                        if self.pixel_stride == pixel_bytes as isize {
                            std::ptr::copy_nonoverlapping(row, out, row_bytes);
                        } else {
                            for x in 0..self.width as usize {
                                let pixel = row.wrapping_offset((x as isize).wrapping_mul(self.pixel_stride));
                                std::ptr::copy_nonoverlapping(pixel, out.add(x * pixel_bytes), pixel_bytes);
                            }
                        }
                    }
                }
                scratch.set_len(len);
            }
        });
        Ok(ResolvedFrame::Scratch(self))
    }

    fn resolve(self, owner: &Bound<'_, PyAny>, buffer: PyUntypedBuffer, scratch: &mut Vec<u8>) -> PyResult<ResolvedFrame> {
        let exporter = if owner.cast_exact::<PyMemoryView>().is_ok() { owner.getattr("obj")? } else { owner.clone() };
        if self.contiguous() && buffer.readonly() && exporter.cast_exact::<PyBytes>().is_ok() {
            return Ok(ResolvedFrame::ImmutableBuffer(buffer, self));
        }
        self.snapshot(&exporter, &buffer, 0, scratch)
    }
}

enum ResolvedFrame {
    Image(Image),
    ImmutableBuffer(PyUntypedBuffer, FrameLayout),
    Scratch(FrameLayout),
}

impl ResolvedFrame {
    fn size(&self) -> (u32, u32) {
        match self {
            Self::Image(image) => (image.width(), image.height()),
            Self::ImmutableBuffer(_, layout) | Self::Scratch(layout) => (layout.width, layout.height),
        }
    }
}

enum FrameSource<'py> {
    Video(Decoder),
    Stacked { owner: Bound<'py, PyAny>, buffer: PyUntypedBuffer, layout: FrameLayout, index: usize },
    Iter { iter: Bound<'py, PyIterator>, image_type: Py<PyType>, fromarray_fn: Py<PyAny> },
}

impl<'py> FrameSource<'py> {
    fn new(py: Python<'py>, frames: &Bound<'py, PyAny>) -> PyResult<Self> {
        if let Ok(source) = frames.cast::<VideoSource>() {
            let source = source.get();
            return py.detach(|| source.decoder()).map(Self::Video);
        }
        if frames.get_type().fully_qualified_name().is_ok_and(|name| name.to_str().is_ok_and(|name| name == "numpy.ndarray"))
            && NDARRAY_TYPE
                .get_or_init(py, || {
                    py.import("numpy").ok().and_then(|np| np.getattr("ndarray").ok()).and_then(|t| t.cast_into::<PyType>().ok()).map(Bound::unbind)
                })
                .as_ref()
                .is_some_and(|ty| frames.get_type().is(ty.bind(py)))
            && let Ok(buffer) = PyUntypedBuffer::get(frames)
            && let Some(layout) = FrameLayout::array(&buffer, 1)
        {
            return Ok(Self::Stacked { owner: frames.clone(), buffer, layout, index: 0 });
        }
        let image_type = IMAGE_TYPE
            .get_or_try_init(py, || Ok::<_, PyErr>(py.import("blanket.Image")?.getattr("Image")?.cast_into::<PyType>()?.unbind()))?
            .clone_ref(py);
        let fromarray_fn =
            FROMARRAY_FN.get_or_try_init(py, || Ok::<_, PyErr>(py.import("blanket.Image")?.getattr("fromarray")?.unbind()))?.clone_ref(py);
        Ok(Self::Iter { iter: frames.try_iter()?, image_type, fromarray_fn })
    }

    fn next_frame(&mut self, py: Python<'py>, format: FrameFormat, scratch: &mut Vec<u8>) -> PyResult<Option<ResolvedFrame>> {
        match self {
            Self::Video(decoder) => py.detach(|| decoder.next_frame()).map(|frame| frame.map(ResolvedFrame::Image)),
            Self::Stacked { owner, buffer, layout, index } => {
                if *index >= buffer.shape()[0] {
                    return Ok(None);
                }
                let frame = layout.snapshot(owner, buffer, *index, scratch)?;
                *index += 1;
                Ok(Some(frame))
            }
            Self::Iter { iter, image_type, fromarray_fn } => {
                let Some(item) = iter.next() else { return Ok(None) };
                let item = item?;
                resolve_item(py, &item, image_type.bind(py), fromarray_fn.bind(py), format, scratch).map(Some)
            }
        }
    }
}

fn resolve_item(
    py: Python<'_>, item: &Bound<'_, PyAny>, image_type: &Bound<'_, PyType>, fromarray_fn: &Bound<'_, PyAny>, format: FrameFormat,
    scratch: &mut Vec<u8>,
) -> PyResult<ResolvedFrame> {
    if let Ok(image) = item.cast::<Image>() {
        return Ok(ResolvedFrame::Image(image.try_borrow()?.clone()));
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
                && let Ok((width, height)) = mapping.getattr("size")?.extract::<(u32, u32)>()
                && width > 0
                && height > 0
                && let Ok(stride) = mapping.getattr("stride")?.extract::<usize>()
                && let Ok(depth) = mapping.getattr("bit_depth")?.extract::<u8>()
                && matches!(depth, 8 | 16)
                && direct_pixels(&[], mode, depth, format).is_some()
                && let Some(row) = (width as usize).checked_mul(mode.channels() * usize::from(depth / 8))
                && stride >= row
                && let Some(len) = row.checked_mul(height as usize)
                && let Ok(data) = mapping.getattr("data")
                && let Ok(buffer) = PyUntypedBuffer::get(&data)
                && buffer.item_size() == 1
                && buffer.is_c_contiguous()
                && buffer.suboffsets().is_none()
                && stride.checked_mul(height as usize).is_some_and(|size| size <= buffer.len_bytes())
            {
                let layout =
                    FrameLayout { width, height, mode, depth, len, row_stride: stride as isize, pixel_stride: (row / width as usize) as isize };
                return layout.resolve(&data, buffer, scratch);
            }
            let native = item.getattr("_native")?.cast_into::<Image>()?;
            return Ok(ResolvedFrame::Image(native.try_borrow()?.clone()));
        }
        if let Ok(decoded) = item.getattr("_decoded")
            && !decoded.is_none()
            && let Ok(image) = decoded.cast_into::<Image>()
        {
            return Ok(ResolvedFrame::Image(image.try_borrow()?.clone()));
        }
        let native = item.getattr("_native")?.cast_into::<Image>()?;
        return Ok(ResolvedFrame::Image(native.try_borrow()?.clone()));
    }

    if let Ok(buffer) = PyUntypedBuffer::get(item)
        && let Some(layout) = FrameLayout::array(&buffer, 0)
    {
        return layout.resolve(item, buffer, scratch);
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
    Ok(ResolvedFrame::Image(native.try_borrow()?.clone()))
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
            let normalized;
            let image = if image.palette().is_some() {
                normalized = convert(py, image, "RGB", Some(8))?;
                &normalized
            } else if image.pixel_mode() == PixelMode::PremulLa {
                normalized = convert(py, image, "LA", Some(8))?;
                &normalized
            } else {
                image
            };
            let frame_pixels = match direct_pixels(image.raw_data()?, image.pixel_mode(), image.bit_depth(), format) {
                Some(pixels) => pixels,
                None => match format {
                    FrameFormat::Ycbcr8 => {
                        converted = convert(py, image, "YCbCr", Some(8))?;
                        FramePixels::Ycbcr8(converted.raw_data()?)
                    }
                    FrameFormat::Rgb16(depth) if matches!(image.pixel_mode(), PixelMode::RgbF | PixelMode::RgbaF) => {
                        converted = convert(py, image, "RGB", Some(depth))?;
                        FramePixels::Rgb16 { pixels: converted.raw_data()?, depth }
                    }
                    FrameFormat::Rgb16(_) if image.pixel_mode().is_integer() && image.bit_depth() == 16 => {
                        converted = convert(py, image, "L", Some(16))?;
                        FramePixels::Gray16 { pixels: converted.raw_data()?, depth: 16 }
                    }
                    FrameFormat::Rgb16(_) => {
                        converted = convert(py, image, "RGB", Some(8))?;
                        FramePixels::Rgb8(converted.raw_data()?)
                    }
                },
            };
            py.detach(|| E::pack(frame_pixels, buffer, format))
        }
        ResolvedFrame::ImmutableBuffer(_, layout) | ResolvedFrame::Scratch(layout) => {
            let pixels = if let ResolvedFrame::ImmutableBuffer(lease, _) = resolved {
                // SAFETY: The lease keeps an immutable bytes export alive across py.detach.
                unsafe { slice::from_raw_parts(lease.buf_ptr().cast::<u8>(), layout.len) }
            } else {
                scratch
            };
            let frame = direct_pixels(pixels, layout.mode, layout.depth, format).expect("validated buffer layout");
            py.detach(|| E::pack(frame, buffer, format))
        }
    }
}

fn direct_pixels(pixels: &[u8], mode: PixelMode, depth: u8, format: FrameFormat) -> Option<FramePixels<'_>> {
    Some(match (mode, depth) {
        (PixelMode::YCbCr, 8) if format == FrameFormat::Ycbcr8 => FramePixels::Ycbcr8(pixels),
        (PixelMode::Rgb, 8) => FramePixels::Rgb8(pixels),
        (PixelMode::Rgba | PixelMode::Rgbx, 8) => FramePixels::Rgba8(pixels),
        (PixelMode::L, 8) => FramePixels::Gray8(pixels),
        (PixelMode::La, 8) => FramePixels::La8(pixels),
        (PixelMode::I16 | PixelMode::I16L | PixelMode::I16N, 16) if !mode.is_big_endian() => match format {
            FrameFormat::Ycbcr8 => FramePixels::Integer16(pixels),
            FrameFormat::Rgb16(_) => FramePixels::Gray16 { pixels, depth },
        },
        (PixelMode::L, 10 | 12 | 16) => FramePixels::Gray16 { pixels, depth },
        (PixelMode::La, 10 | 12 | 16) => FramePixels::La16 { pixels, depth },
        (PixelMode::Rgb, 10 | 12 | 16) => FramePixels::Rgb16 { pixels, depth },
        (PixelMode::Rgba | PixelMode::Rgbx, 10 | 12 | 16) => FramePixels::Rgba16 { pixels, depth },
        _ => return None,
    })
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

    let video_type =
        VIDEO_TYPE.get_or_try_init(py, || Ok::<_, PyErr>(py.import("blanket.Video")?.getattr("Video")?.cast_into::<PyType>()?.unbind()))?;
    let video_frames;
    let frames = if frames.is_instance(video_type.bind(py))? {
        video_frames = frames.call_method0("_encoding_source")?;
        &video_frames
    } else {
        frames
    };
    let mut scratch = Vec::new();
    let mut source = FrameSource::new(py, frames)?;
    let first = source.next_frame(py, format, &mut scratch).map_err(|err| frame_type_error(0, err, py))?.ok_or_else(|| {
        if matches!(source, FrameSource::Video(_)) {
            PyOSError::new_err("video contains no frames")
        } else {
            PyValueError::new_err("at least one video frame is required")
        }
    })?;
    let (width, height) = first.size();

    let result = std::thread::scope(|scope| -> PyResult<EncodedVideo> {
        let (tx_init, rx_init) = mpsc::sync_channel::<PyResult<()>>(1);
        let (tx_work, rx_work) = mpsc::sync_channel::<Option<(E::FrameBuffer, i64)>>(1);
        let (tx_done, rx_done) = mpsc::sync_channel::<(PyResult<()>, E::FrameBuffer)>(1);
        let (tx_video, rx_video) = mpsc::sync_channel::<PyResult<Option<EncodedVideo>>>(1);
        let progress_ref = &progress;

        std::thread::Builder::new().spawn_scoped(scope, move || {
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
        })?;

        let valid_dims =
            u16::try_from(width).ok().zip(u16::try_from(height).ok()).filter(|&(w, h)| w > 0 && h > 0 && w.is_multiple_of(2) && h.is_multiple_of(2));
        let (active_buf, w, h) = if let Some((w, h)) = valid_dims {
            let mut buf_a = E::alloc_buffer(w, h, format)?;
            let pack_res = pack_resolved::<E>(py, &first, &scratch, format, &mut buf_a);
            py.detach(|| rx_init.recv()).map_err(|_| PyValueError::new_err("encoder thread exited"))??;
            pack_res?;
            (buf_a, w, h)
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
        let mut free_buf = None;
        while let Some(frame) = source.next_frame(py, format, &mut scratch).map_err(|err| frame_type_error(index, err, py))? {
            if frame.size() != (width, height) {
                return Err(PyValueError::new_err(format!(
                    "frame {index} has size {}x{}; expected {width}x{height}",
                    frame.size().0,
                    frame.size().1
                )));
            }
            let mut buffer = match free_buf.take() {
                Some(buffer) => buffer,
                None => E::alloc_buffer(w, h, format)?,
            };
            pack_resolved::<E>(py, &frame, &scratch, format, &mut buffer)?;
            drop(frame);
            let (res, returned) = py.detach(|| rx_done.recv()).map_err(|_| PyValueError::new_err("encoder thread exited"))?;
            res?;
            free_buf = Some(returned);
            tx_work.send(Some((buffer, index as i64))).map_err(|_| PyValueError::new_err("encoder thread exited"))?;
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
        let len = luma_len + luma_len / 2;
        let mut data = Vec::new();
        data.try_reserve_exact(len).map_err(|_| PyMemoryError::new_err("cannot allocate video planes"))?;
        data.resize(len, T::default());
        Ok(Self { width: usize::from(width), luma_len, data })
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
        self.pack_8bit_frame(frame)
    }

    /// Copy luma and average chroma over each 2x2 block.
    pub fn pack(&mut self, pixels: &[u8]) -> PyResult<()> {
        self.pack_8bit_frame(FramePixels::Ycbcr8(pixels))
    }
}

impl Yuv420<i16> {
    /// Pack 8-bit 4:2:0 values in the upper eight bits of 10-bit samples.
    pub fn pack_shifted_8bit_frame(&mut self, frame: FramePixels<'_>) -> PyResult<()> {
        self.pack_8bit_frame(frame)
    }
}

impl<T: Copy + Default> Yuv420<T> {
    fn pack_8bit_frame(&mut self, frame: FramePixels<'_>) -> PyResult<()>
    where T: pack::Packed8 {
        fn validate(pixels: &[u8], expected: usize) -> PyResult<&[u8]> {
            if pixels.len() == expected { Ok(pixels) } else { Err(PyValueError::new_err("wrong number of pixels for video frame")) }
        }

        frame.validate_depth()?;
        let width = self.width;
        let len = self.luma_len;
        let [y, cb, cr] = self.planes_mut();
        match frame {
            FramePixels::Ycbcr8(pixels) => pack::pack_ycbcr8(validate(pixels, len * 3)?, width, y, cb, cr),
            FramePixels::Rgb8(pixels) => pack::pack_rgb8::<3, T>(validate(pixels, len * 3)?, width, y, cb, cr),
            FramePixels::Rgba8(pixels) => pack::pack_rgb8::<4, T>(validate(pixels, len * 4)?, width, y, cb, cr),
            FramePixels::Gray8(pixels) => pack::pack_gray8(validate(pixels, len)?, y, cb, cr),
            FramePixels::La8(pixels) => pack::pack_la8(validate(pixels, len * 2)?, y, cb, cr),
            FramePixels::Integer16(pixels) => pack::pack_integer16_to_8(validate(pixels, len * 2)?, y, cb, cr),
            FramePixels::Gray16 { pixels, depth } => pack::pack_gray16_to_8(validate(pixels, len * 2)?, depth, y, cb, cr),
            FramePixels::La16 { pixels, depth } => pack::pack_la16_to_8(validate(pixels, len * 4)?, depth, y, cb, cr),
            FramePixels::Rgb16 { pixels, depth } => pack::pack_rgb16_to_8::<3, T>(validate(pixels, len * 6)?, width, depth, y, cb, cr),
            FramePixels::Rgba16 { pixels, depth } => pack::pack_rgb16_to_8::<4, T>(validate(pixels, len * 8)?, width, depth, y, cb, cr),
        }
        Ok(())
    }
}

impl Yuv420<u16> {
    /// Pack a supported raster directly into `depth`-bit planar 4:2:0 storage.
    pub fn pack_frame(&mut self, frame: FramePixels<'_>, depth: u8) -> PyResult<()> {
        frame.validate_depth()?;
        let supports_16 = matches!(
            frame,
            FramePixels::Rgb16 { .. }
                | FramePixels::Rgba16 { .. }
                | FramePixels::Gray8(_)
                | FramePixels::La8(_)
                | FramePixels::Gray16 { depth: 16, .. }
                | FramePixels::La16 { depth: 16, .. }
        );
        if !matches!(depth, 10 | 12) && !(depth == 16 && supports_16) {
            return Err(PyValueError::new_err("unsupported video output bit depth"));
        }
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
        self.pack_frame(FramePixels::Rgb16 { pixels, depth: source_depth }, depth)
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_snapshot_reports_conflicting_writer() {
        Python::initialize();
        Python::attach(|py| {
            let image = Py::new(py, Image::from_pixels(2, 2, PixelMode::L, vec![0; 4], None).unwrap()).unwrap();
            let item = image.bind(py).as_any();
            let _writer = image.borrow_mut(py);
            let result = resolve_item(py, item, &item.get_type(), item, FrameFormat::Ycbcr8, &mut Vec::new());
            assert!(matches!(result, Err(error) if error.is_instance_of::<pyo3::exceptions::PyRuntimeError>(py)));
        });
    }

    #[test]
    fn packing_checks_depths_before_dispatch() {
        let mut narrow = Yuv420::<u8>::new(2, 2).unwrap();
        let mut shifted = Yuv420::<i16>::new(2, 2).unwrap();
        let mut wide = Yuv420::<u16>::new(2, 2).unwrap();
        for depth in [0, 9, 17, 32, 255] {
            let gray = FramePixels::Gray16 { pixels: &[0; 8], depth };
            assert!(narrow.pack_frame(gray).is_err());
            assert!(shifted.pack_shifted_8bit_frame(gray).is_err());
            assert!(wide.pack_frame(gray, 10).is_err());
            assert!(wide.pack_rgb(&[0; 24], depth, 12).is_err());
            assert!(wide.pack_frame(FramePixels::Gray8(&[0; 4]), depth).is_err());
        }
        wide.pack_rgb(&[255; 24], 16, 16).unwrap();
        assert_eq!(wide.planes_mut()[0], &[65535; 4]);
    }
}
