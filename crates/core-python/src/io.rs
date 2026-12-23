use blanket_core::raster::{alloc_pixels, integer_value, lab_raw_bytes_into, lab_raw_bytes_mut, pack_bilevel, pack_bilevel_into, unpack_bilevel};
use blanket_core::{Image, PixelMode};
use pyo3::buffer::{PyBuffer, PyUntypedBuffer};
use pyo3::exceptions::{PyIndexError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::sync::critical_section::with_critical_section;
use pyo3::types::{PyByteArray, PyBytes, PyMemoryView, PyTuple};
use zerocopy::FromBytes;

#[pyfunction(name = "image_tobytes", signature = (source_image, rawmode=None, stride=0, orientation=1))]
pub(crate) fn tobytes(py: Python<'_>, source_image: &Image, rawmode: Option<&str>, stride: usize, orientation: i8) -> PyResult<Py<PyBytes>> {
    let pixels = source_image.raw_data()?;
    if stride == 0
        && orientation == 1
        && rawmode.is_none_or(|mode| mode == source_image.pixel_mode().as_str() || source_image.pixel_mode() == PixelMode::L && mode == "P")
    {
        if source_image.pixel_mode() == PixelMode::One {
            let width = source_image.width() as usize;
            return PyBytes::new_with(py, width.div_ceil(8) * source_image.height() as usize, |output| {
                py.detach(|| pack_bilevel_into(pixels, width, output));
                Ok(())
            })
            .map(Bound::unbind);
        }
        if source_image.pixel_mode() == PixelMode::Lab {
            return PyBytes::new_with(py, pixels.len(), |output| {
                py.detach(|| lab_raw_bytes_into(pixels, output));
                Ok(())
            })
            .map(Bound::unbind);
        }
        return Ok(PyBytes::new(py, pixels).unbind());
    }
    let packed;
    let source = if source_image.pixel_mode() == PixelMode::One {
        packed = py.detach(|| pack_bilevel(pixels, source_image.width() as usize, source_image.height() as usize));
        packed.as_slice()
    } else {
        pixels
    };
    crate::raw::encode(py, source, source_image.pixel_mode(), source_image.size(), source_image.bit_depth(), rawmode, stride, orientation)
        .map(Bound::unbind)
}
#[pyfunction(signature = (mode, size, data, bit_depth=8, rawmode=None, stride=0, orientation=1, decoder="raw"))]
pub(crate) fn frombytes(
    py: Python<'_>, mode: &str, size: (u32, u32), data: &[u8], bit_depth: u8, rawmode: Option<&str>, stride: usize, orientation: i8, decoder: &str,
) -> PyResult<Image> {
    let mode = PixelMode::parse(mode)?;
    py.detach(|| {
        let input = crate::raw::decode(data, decoder)?;
        from_raw_input(mode, size, input, bit_depth, rawmode, stride, orientation)
    })
}

#[pyfunction(signature = (mode, size, data, bit_depth=8, rawmode=None, stride=0, orientation=1))]
pub(crate) fn frombuffer_copy(
    py: Python<'_>, mode: &str, size: (u32, u32), data: &Bound<'_, PyAny>, bit_depth: u8, rawmode: Option<&str>, stride: usize, orientation: i8,
) -> PyResult<Image> {
    let mode = PixelMode::parse(mode)?;
    if (stride != 0 || orientation != 1)
        && let Ok(view) = data.cast_exact::<PyMemoryView>()
        && let Ok(buffer) = PyBuffer::<u8>::get(view)
        && buffer.dimensions() == 1
        && buffer.is_c_contiguous()
        && let Some((width, stride)) = crate::raw::packed_input_rows(mode, size, bit_depth, rawmode, stride, orientation, buffer.len_bytes())?
    {
        let height = size.1 as usize;
        let exporter = view.getattr("obj")?;
        let pixels = with_critical_section(&exporter, || {
            copy_buffer_rows(py, &buffer, height, width, |y| {
                let row = if orientation == -1 { height - 1 - y } else { y };
                row * stride
            })
        })?;
        return py.detach(|| from_raw_input(mode, size, std::borrow::Cow::Owned(pixels), bit_depth, None, 0, 1));
    }
    let input = std::borrow::Cow::Owned(array_bytes(data)?);
    py.detach(|| from_raw_input(mode, size, input, bit_depth, rawmode, stride, orientation))
}

fn from_raw_input(
    mode: PixelMode, size: (u32, u32), input: std::borrow::Cow<'_, [u8]>, bit_depth: u8, rawmode: Option<&str>, stride: usize, orientation: i8,
) -> PyResult<Image> {
    let decoded = crate::raw::transform(&input, mode, size, bit_depth, rawmode, stride, orientation, false)?;
    if mode == PixelMode::One {
        if bit_depth != 8 {
            return Err(PyValueError::new_err("mode 1 requires 8-bit pixels"));
        }
        let row_bytes = (size.0 as usize).div_ceil(8);
        if decoded.len() != row_bytes * size.1 as usize {
            return Err(PyValueError::new_err("wrong amount of image data"));
        }
        let pixels = unpack_bilevel(&decoded, size.0 as usize, size.1 as usize);
        return Image::from_pixels(size.0, size.1, mode, pixels, None);
    }
    let mut data = match decoded {
        std::borrow::Cow::Owned(data) => {
            drop(input);
            data
        }
        std::borrow::Cow::Borrowed(_) => match input {
            std::borrow::Cow::Borrowed(input) => blanket_core::buffers::copy(input)?,
            std::borrow::Cow::Owned(input) => input,
        },
    };
    if mode.is_float() {
        if bit_depth != 8 && bit_depth != 32 {
            return Err(PyValueError::new_err("bit_depth does not match float mode"));
        }
        return Image::from_color_float_bytes(size.0, size.1, mode, data);
    }
    if mode.is_integer() {
        if bit_depth != 8 && bit_depth != (mode.sample_bytes() << 3) as u8 {
            return Err(PyValueError::new_err("bit_depth does not match integer mode"));
        }
        return Image::from_integer_bytes(size.0, size.1, mode, data);
    }
    if matches!(mode, PixelMode::La | PixelMode::PremulLa | PixelMode::Pa | PixelMode::Hsv | PixelMode::Cmyk | PixelMode::YCbCr | PixelMode::Lab)
        && bit_depth != 8
    {
        return Err(PyValueError::new_err("this mode requires 8-bit pixels"));
    }
    if bit_depth != 8 {
        if !data.len().is_multiple_of(2) {
            return Err(PyValueError::new_err("16-bit storage requires an even byte count"));
        }
        return Image::from_sample_bytes(size.0, size.1, mode, data, bit_depth, None);
    }
    if mode == PixelMode::Lab {
        lab_raw_bytes_mut(&mut data);
    }
    Image::from_pixels(size.0, size.1, mode, data, None)
}

#[pyfunction(signature = (data, rows=None))]
pub(crate) fn _mapped_bytes<'py>(data: &Bound<'py, PyMemoryView>, rows: Option<(usize, usize, bool)>) -> PyResult<Bound<'py, PyAny>> {
    let exporter = data.getattr("obj")?;
    let Some((width, stride, reverse)) = rows else {
        return with_critical_section(&exporter, || data.call_method0("tobytes"));
    };
    let buffer = PyBuffer::<u8>::get(data)?;
    if !buffer.is_c_contiguous() || buffer.dimensions() != 1 || width > stride || stride == 0 || !buffer.len_bytes().is_multiple_of(stride) {
        return Err(PyValueError::new_err("invalid mapped row layout"));
    }
    let height = buffer.len_bytes() / stride;
    let py = data.py();
    PyBytes::new_with(py, height * width, |output| {
        with_critical_section(&exporter, || {
            for (y, row) in output.chunks_mut(width.max(1)).enumerate() {
                let source = if reverse { height - 1 - y } else { y };
                // SAFETY: Each complete stride in the live export covers width bytes.
                unsafe { copy_contiguous(py, buffer.get_ptr(&[source * stride]), row.as_mut_ptr(), width)? };
            }
            Ok(())
        })
    })
    .map(Bound::into_any)
}

#[pyfunction(signature = (data, mode, size, stride, orientation, xy, bit_depth=8))]
pub(crate) fn mapped_getpixel(
    py: Python<'_>, data: &Bound<'_, PyAny>, mode: &str, size: (u32, u32), stride: usize, orientation: i8, xy: (i64, i64), bit_depth: u8,
) -> PyResult<Py<PyAny>> {
    let mode = PixelMode::parse(if mode == "P" { "L" } else { mode })?;
    if !matches!(
        mode,
        PixelMode::L
            | PixelMode::La
            | PixelMode::Rgb
            | PixelMode::Rgbx
            | PixelMode::Rgba
            | PixelMode::Cmyk
            | PixelMode::I
            | PixelMode::I16
            | PixelMode::I16L
            | PixelMode::I16B
            | PixelMode::I16N
            | PixelMode::F
            | PixelMode::RgbF
            | PixelMode::RgbaF
    ) || !matches!(orientation, -1 | 1)
        || !matches!(bit_depth, 8 | 10 | 12 | 16 | 32)
    {
        return Err(PyValueError::new_err("invalid mapped pixel layout"));
    }
    let (x, y) = (if xy.0 < 0 { xy.0 + i64::from(size.0) } else { xy.0 }, if xy.1 < 0 { xy.1 + i64::from(size.1) } else { xy.1 });
    if x < 0 || y < 0 || x >= i64::from(size.0) || y >= i64::from(size.1) {
        return Err(PyIndexError::new_err("image index out of range"));
    }
    let sample_bytes = if mode.is_wide_scalar() { mode.sample_bytes() } else { usize::from(bit_depth.div_ceil(8)) };
    let pixel_bytes = mode.channels() * sample_bytes;
    if pixel_bytes > 16 || !mode.is_wide_scalar() && bit_depth == 32 {
        return Err(PyValueError::new_err("invalid mapped pixel layout"));
    }
    let required = stride.checked_mul(size.1 as usize).ok_or_else(|| PyValueError::new_err("image dimensions are too large"))?;
    if (size.0 as usize).checked_mul(pixel_bytes).is_none_or(|row_bytes| stride < row_bytes) {
        return Err(PyValueError::new_err("invalid mapped pixel stride"));
    }
    data.cast::<PyMemoryView>()?;
    let buffer = PyBuffer::<u8>::get(data)?;
    if !buffer.is_c_contiguous() || buffer.dimensions() != 1 {
        return Err(PyValueError::new_err("mapped buffer must be contiguous and one-dimensional"));
    }
    if buffer.len_bytes() < required {
        return Err(PyValueError::new_err("buffer is not large enough"));
    }
    let row = if orientation == 1 { y as usize } else { size.1 as usize - 1 - y as usize };
    let offset = row * stride + x as usize * pixel_bytes;
    let mut pixel = [0; 16];
    let exporter = data.getattr("obj")?;
    with_critical_section(&exporter, || {
        // SAFETY: The checked coordinates and stride place this entire pixel
        // inside the live contiguous export. The local array holds up to 16 bytes.
        unsafe { copy_contiguous(py, buffer.get_ptr(&[offset]), pixel.as_mut_ptr(), pixel_bytes) }
    })?;
    if mode.is_float() {
        let values = pixel[..pixel_bytes].as_chunks::<4>().0.iter().map(|bytes| f32::from_le_bytes(*bytes));
        return if mode.channels() == 1 {
            Ok(values.into_iter().next().unwrap().into_pyobject(py)?.into_any().unbind())
        } else {
            Ok(PyTuple::new(py, values)?.into_any().unbind())
        };
    }
    if mode.is_integer() {
        return Ok(integer_value(mode, &pixel[..pixel_bytes]).into_pyobject(py)?.into_any().unbind());
    }
    if sample_bytes == 2 {
        let mut values = [0_u16; 4];
        let values = &mut values[..mode.channels()];
        for (dst, bytes) in values.iter_mut().zip(pixel.as_chunks::<2>().0) {
            *dst = u16::from_le_bytes(*bytes);
            if u32::from(*dst) >= 1_u32 << bit_depth {
                return Err(PyValueError::new_err("sample outside bit_depth range"));
            }
        }
        return if mode.channels() == 1 {
            Ok(values[0].into_pyobject(py)?.into_any().unbind())
        } else {
            Ok(PyTuple::new(py, values.iter().copied())?.into_any().unbind())
        };
    }
    if mode == PixelMode::L {
        return Ok(pixel[0].into_pyobject(py)?.into_any().unbind());
    }
    Ok(PyTuple::new(py, &pixel[..pixel_bytes])?.into_any().unbind())
}

fn array_bytes(obj: &Bound<'_, PyAny>) -> PyResult<Vec<u8>> {
    if let Ok(bytes) = obj.cast::<PyBytes>() {
        return blanket_core::buffers::copy(bytes.as_bytes());
    }
    if let Ok(bytes) = obj.cast::<PyByteArray>() {
        return Ok(bytes.to_vec());
    }
    let exporter = if obj.cast_exact::<PyMemoryView>().is_ok() { obj.getattr("obj")? } else { obj.clone() };
    if let Ok(view) = PyMemoryView::from(obj) {
        let buffer = PyUntypedBuffer::get(&view)?;
        if buffer.is_c_contiguous() {
            return with_critical_section(&exporter, || copy_buffer_rows(obj.py(), &buffer, 1, buffer.len_bytes(), |_| 0));
        }
        if let Some((rows, row_bytes)) = contiguous_inner_rows(&buffer) {
            return with_critical_section(&exporter, || copy_buffer_rows(obj.py(), &buffer, rows, row_bytes, |y| y));
        }
        if let Ok(bytes) = buffer.as_typed::<u8>() {
            return with_critical_section(&exporter, || bytes.to_vec(obj.py()));
        }
        macro_rules! copy_typed {
            ($($sample:ty),+ $(,)?) => {
                $(if let Ok(buffer) = buffer.as_typed::<$sample>() {
                    let mut pixels = alloc_pixels(buffer.len_bytes())?;
                    if let Ok(values) = <[$sample]>::mut_from_bytes(&mut pixels) {
                        with_critical_section(&exporter, || buffer.copy_to_slice(obj.py(), values))?;
                        return Ok(pixels);
                    }
                })+
            };
        }
        copy_typed!(u16, i32, f32, f64);
        let bytes = with_critical_section(&exporter, || view.call_method0("tobytes"))?;
        return blanket_core::buffers::copy(bytes.cast::<PyBytes>()?.as_bytes());
    }
    let bytes = obj.call_method0("tobytes")?;
    blanket_core::buffers::copy(bytes.cast::<PyBytes>()?.as_bytes())
}

fn contiguous_inner_rows(buffer: &PyUntypedBuffer) -> Option<(usize, usize)> {
    let (&rows, order) = buffer.shape().split_first()?;
    if rows == 0 || order.is_empty() || buffer.suboffsets().is_some() {
        return None;
    }
    let row_bytes = order.iter().zip(&buffer.strides()[1..]).rev().try_fold(buffer.item_size(), |bytes, (&extent, &stride)| {
        if extent > 1 && usize::try_from(stride).ok()? != bytes {
            return None;
        }
        bytes.checked_mul(extent)
    })?;
    (row_bytes >= 128 && rows.checked_mul(row_bytes)? == buffer.len_bytes()).then_some((rows, row_bytes))
}

/// # Safety
/// The live buffer at source and disjoint writable destination must both
/// cover length bytes, with length representable as a Python buffer size.
unsafe fn copy_contiguous(py: Python<'_>, source: *mut std::ffi::c_void, destination: *mut u8, length: usize) -> PyResult<()> {
    let mut extent = length as isize;
    let mut stride = 1;
    let row = pyo3::ffi::Py_buffer {
        buf: source,
        len: extent,
        itemsize: 1,
        ndim: 1,
        shape: &raw mut extent,
        strides: &raw mut stride,
        format: c"B".as_ptr().cast_mut(),
        ..pyo3::ffi::Py_buffer::new()
    };
    // SAFETY: The caller guarantees both byte ranges and the descriptor is valid for this call.
    let status = unsafe { pyo3::ffi::PyBuffer_ToContiguous(destination.cast(), &raw const row, row.len, b'C' as std::ffi::c_char) };
    if status != 0 {
        return Err(PyErr::fetch(py));
    }
    Ok(())
}

fn copy_buffer_rows(
    py: Python<'_>, buffer: &PyUntypedBuffer, rows: usize, row_bytes: usize, row_index: impl Fn(usize) -> usize,
) -> PyResult<Vec<u8>> {
    let len = rows.checked_mul(row_bytes).ok_or_else(|| PyValueError::new_err("raw buffer size overflow"))?;
    if len == 0 {
        return Ok(Vec::new());
    }
    let mut pixels = blanket_core::buffers::reserved::<u8>(len)?;
    let mut indices = vec![0; buffer.dimensions()];
    for i in 0..rows {
        if let Some(first) = indices.first_mut() {
            *first = row_index(i);
        }
        // SAFETY: The caller validated contiguous storage for each row in the live export.
        // The destination is disjoint and within the checked allocation.
        unsafe { copy_contiguous(py, buffer.get_ptr(&indices), pixels.as_mut_ptr().add(i * row_bytes), row_bytes)? };
    }
    // SAFETY: Each row copy initialized all of its destination bytes.
    unsafe { pixels.set_len(len) };
    Ok(pixels)
}

fn expand_half_array(raw: &[u8], decode: impl Fn([u8; 2]) -> f16 + Sync) -> PyResult<Vec<u8>> {
    let (samples, tail) = raw.as_chunks::<2>();
    if !tail.is_empty() {
        return Err(PyValueError::new_err("float16 array requires an even byte count"));
    }
    let len = samples.len().checked_mul(4).ok_or_else(|| PyValueError::new_err("image dimensions are too large"))?;
    let mut pixels = alloc_pixels(len)?;
    const CHUNK: usize = 128 << 10;
    blanket_core::parallel::chunks_mut(&mut pixels, CHUNK, |i, dst| {
        let start = i * (CHUNK / 4);
        let input = &samples[start..start + dst.len() / 4];
        for (&sample, out) in input.iter().zip(dst.as_chunks_mut::<4>().0) {
            *out = (decode(sample) as f32).to_le_bytes();
        }
    });
    Ok(pixels)
}

fn swap_u16_bytes(raw: &mut [u8]) {
    blanket_core::parallel::chunks_mut_above(raw, 128 << 10, 4 << 20, |_, chunk| {
        for bytes in chunk.as_chunks_mut::<2>().0 {
            bytes.swap(0, 1);
        }
    });
}

#[pyfunction(signature = (obj, mode = None, bit_depth = None, interface = None))]
pub(crate) fn fromarray(
    py: Python<'_>, obj: &Bound<'_, PyAny>, mode: Option<&str>, bit_depth: Option<u8>, interface: Option<Bound<'_, PyAny>>,
) -> PyResult<Image> {
    let interface = interface.map_or_else(|| obj.getattr("__array_interface__"), Ok)?;
    let shape: Vec<usize> = interface.get_item("shape")?.extract()?;
    let type_item = interface.get_item("typestr")?;
    let typestr = type_item.extract::<&str>()?;
    let wide = matches!(typestr, "<u2" | ">u2" | "=u2");
    let inferred_mode = array_mode(&shape, if wide && bit_depth.is_some() { "|u1" } else { typestr })?;
    let mode = mode.map_or(Ok(inferred_mode), PixelMode::parse)?;

    let maximum_dimensions = match mode {
        PixelMode::One | PixelMode::L | PixelMode::I | PixelMode::F | PixelMode::I16 | PixelMode::I16L | PixelMode::I16B | PixelMode::I16N => 2,
        PixelMode::La | PixelMode::PremulLa | PixelMode::Pa => 3,
        PixelMode::Rgb | PixelMode::RgbF | PixelMode::Hsv | PixelMode::YCbCr | PixelMode::Lab => 3,
        PixelMode::Rgba | PixelMode::PremulRgba | PixelMode::Rgbx | PixelMode::RgbaF | PixelMode::Cmyk => 4,
    };
    if shape.len() > maximum_dimensions {
        return Err(PyValueError::new_err(format!("too many dimensions: {} > {maximum_dimensions}", shape.len())));
    }
    if inferred_mode.channels() != mode.channels() {
        return Err(PyValueError::new_err("mode does not match the array channel count"));
    }

    let (width, height) = match shape.as_slice() {
        [] => {
            return Err(PyValueError::new_err("array must have at least one dimension"));
        }
        [height] => (1, *height),
        [height, width, ..] => (*width, *height),
    };
    let width = u32::try_from(width).map_err(|_| PyValueError::new_err("image dimensions are too large"))?;
    let height = u32::try_from(height).map_err(|_| PyValueError::new_err("image dimensions are too large"))?;

    if mode.is_float() {
        if bit_depth.is_some_and(|depth| depth != 32) {
            return Err(PyValueError::new_err("bit_depth does not match float mode"));
        }
        let mut raw = array_bytes(obj)?;
        return py.detach(|| {
            let pixels = match typestr {
                "<f2" => expand_half_array(&raw, f16::from_le_bytes)?,
                "=f2" => expand_half_array(&raw, f16::from_ne_bytes)?,
                ">f2" => expand_half_array(&raw, f16::from_be_bytes)?,
                "<f4" | "=f4" => raw,
                ">f4" => {
                    blanket_core::parallel::chunks_mut(&mut raw, 128 << 10, |_, dst| {
                        for bytes in dst.as_chunks_mut::<4>().0 {
                            bytes.reverse();
                        }
                    });
                    raw
                }
                "<f8" | "=f8" | ">f8" if !raw.len().is_multiple_of(8) => {
                    return Err(PyValueError::new_err("float64 array requires a multiple of 8 bytes"));
                }
                "<f8" | "=f8" => {
                    raw.as_chunks::<8>().0.iter().map(|bytes| (f64::from_le_bytes(*bytes) as f32).to_le_bytes()).collect::<Vec<_>>().into_flattened()
                }
                ">f8" => {
                    raw.as_chunks::<8>().0.iter().map(|bytes| (f64::from_be_bytes(*bytes) as f32).to_le_bytes()).collect::<Vec<_>>().into_flattened()
                }
                _ => return Err(PyTypeError::new_err("float mode requires float16, float32, or float64 array")),
            };
            Image::from_color_float_bytes(width, height, mode, pixels)
        });
    }
    if mode.is_integer() {
        let source = match typestr {
            "<i4" | "=i4" => PixelMode::I,
            "<u2" => PixelMode::I16L,
            "=u2" => PixelMode::I16N,
            ">u2" => PixelMode::I16B,
            _ => return Err(PyTypeError::new_err("integer mode requires int32 or uint16 array")),
        };
        if let Some(depth) = bit_depth
            && depth != (mode.sample_bytes() * 8) as u8
        {
            return Err(PyValueError::new_err("bit_depth does not match integer mode"));
        }
        let raw = array_bytes(obj)?;
        if source != PixelMode::I && mode != PixelMode::I {
            let mut raw = raw;
            if source.is_big_endian() != mode.is_big_endian() {
                py.detach(|| swap_u16_bytes(&mut raw));
            }
            return Image::from_integer_bytes(width, height, mode, raw);
        }
        let input = Image::from_integer_bytes(width, height, source, raw)?;
        return if source == mode { Ok(input) } else { blanket_image_ops::convert::convert(py, &input, mode.as_str(), None) };
    }

    if !wide && typestr != "|u1" {
        return Err(PyValueError::new_err("mode requires uint8 or uint16 samples"));
    }
    let depth = bit_depth.unwrap_or(if wide { 16 } else { 8 });
    if wide {
        let mut raw = array_bytes(obj)?;
        return py.detach(|| {
            if typestr == ">u2" {
                swap_u16_bytes(&mut raw);
            }
            Image::from_sample_bytes(width, height, mode, raw, depth, None)
        });
    }
    if depth != 8 {
        return Err(PyValueError::new_err("high-bit-depth arrays must use uint16 samples"));
    }
    let mut pixels = array_bytes(obj)?;
    if mode == PixelMode::Lab {
        py.detach(|| lab_raw_bytes_mut(&mut pixels));
    }
    Image::from_pixels(width, height, mode, pixels, None)
}

fn array_mode(shape: &[usize], typestr: &str) -> PyResult<PixelMode> {
    if matches!(typestr, "<f2" | "=f2" | ">f2" | "<f4" | "=f4" | ">f4" | "<f8" | "=f8" | ">f8") {
        match shape {
            [_, _, 3] => return Ok(PixelMode::RgbF),
            [_, _, 4] => return Ok(PixelMode::RgbaF),
            _ => {}
        }
    }
    if matches!(shape, [_] | [_, _]) {
        match typestr {
            "<i4" | "=i4" => return Ok(PixelMode::I),
            "<f2" | "=f2" | ">f2" | "<f4" | "=f4" | ">f4" | "<f8" | "=f8" | ">f8" => return Ok(PixelMode::F),
            "<u2" => return Ok(PixelMode::I16),
            "=u2" => return Ok(PixelMode::I16N),
            ">u2" => return Ok(PixelMode::I16B),
            _ => {}
        }
    }
    if matches!(typestr, "|u1" | "<u2" | ">u2" | "=u2") {
        match shape {
            [_] | [_, _] => return Ok(PixelMode::L),
            [_, _, 2] if typestr == "|u1" => return Ok(PixelMode::La),
            [_, _, 3] => return Ok(PixelMode::Rgb),
            [_, _, 4] => return Ok(PixelMode::Rgba),
            _ => {}
        }
    }

    let type_shape = match shape {
        [] | [_] | [_, _] => vec![1, 1],
        [_, _, channels, ..] => vec![1, 1, *channels],
    };
    Err(PyTypeError::new_err(format!("cannot handle this data type: {type_shape:?}, {typestr}")))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn infers_supported_array_modes() {
        assert_eq!(array_mode(&[3, 5], "|u1").unwrap(), PixelMode::L);
        assert_eq!(array_mode(&[3, 5, 2], "|u1").unwrap(), PixelMode::La);
        assert_eq!(array_mode(&[3, 5, 3], "|u1").unwrap(), PixelMode::Rgb);
        assert_eq!(array_mode(&[3, 5, 4], "|u1").unwrap(), PixelMode::Rgba);
        assert_eq!(array_mode(&[3, 5], "<f4").unwrap(), PixelMode::F);
        for typestr in ["<u2", ">u2", "<f4", "<f8"] {
            assert!(array_mode(&[3, 5, 2], typestr).is_err());
        }
    }
}
