use std::borrow::Cow;
use std::simd::Simd;
use std::simd::num::SimdUint;

use blanket_core::PixelMode;
use blanket_core::pixels::{Bytes, load, store};
use pyo3::exceptions::{PyMemoryError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;

fn decode_hex(data: &[u8]) -> PyResult<Vec<u8>> {
    use std::simd::Select;
    use std::simd::cmp::SimdPartialOrd;

    let mut data = data.trim_ascii();
    let mut output = blanket_core::buffers::reserved(data.len() / 2)?;
    while !data.is_empty() {
        while let Some(block) = data.first_chunk::<32>() {
            let ascii = Simd::from_array(*block);
            let digits = ascii - Simd::splat(b'0');
            let letters = (ascii | Simd::splat(0x20)) - Simd::splat(b'a');
            let decimal = digits.simd_le(Simd::splat(9));
            if !(decimal | letters.simd_le(Simd::splat(5))).all() {
                break;
            }
            let nibbles = decimal.select(digits, letters + Simd::splat(10)).to_array();
            let (high, low) = Bytes::from_slice(&nibbles).deinterleave(Bytes::from_slice(&nibbles[16..]));
            output.extend_from_slice(&((high << 4) | low).to_array());
            data = &data[32..];
        }
        if data.first().is_some_and(u8::is_ascii_whitespace) {
            data = data.trim_ascii_start();
            continue;
        }
        // Consume one mixed block, finishing any byte split by whitespace.
        let (mixed, rest) = data.split_at(data.len().min(32));
        data = rest;
        let mut digits = mixed.iter().copied().filter(|byte| !byte.is_ascii_whitespace());
        while let Some(byte) = digits.next() {
            let high = hex_digit(byte)?;
            let low = if let Some(byte) = digits.next() {
                byte
            } else {
                let (&byte, rest) = data.trim_ascii_start().split_first().ok_or_else(|| PyValueError::new_err("not enough image data"))?;
                data = rest;
                byte
            };
            output.push(high * 16 + hex_digit(low)?);
        }
        data = data.trim_ascii_start();
    }
    if output.len() < output.capacity() / 2 {
        output.shrink_to_fit();
    }
    Ok(output)
}

fn hex_digit(byte: u8) -> PyResult<u8> {
    const DIGITS: [u8; 256] = {
        let mut table = [u8::MAX; 256];
        let mut i = 0;
        while i < 16 {
            table[b"0123456789abcdef"[i] as usize] = i as u8;
            table[b"0123456789ABCDEF"[i] as usize] = i as u8;
            i += 1;
        }
        table
    };
    match DIGITS[byte as usize] {
        u8::MAX => Err(PyValueError::new_err("invalid hex image data")),
        digit => Ok(digit),
    }
}

pub(crate) fn decode<'a>(data: &'a [u8], decoder: &str) -> PyResult<Cow<'a, [u8]>> {
    if decoder == "raw" {
        return Ok(Cow::Borrowed(data));
    }
    let mut output = Vec::new();
    match decoder {
        "hex" => return decode_hex(data).map(Cow::Owned),
        "packbits" => {
            let mut position = 0;
            while position < data.len() {
                let count = data[position] as i8;
                position += 1;
                if count >= 0 {
                    let end = position + count as usize + 1;
                    let literal = data.get(position..end).ok_or_else(|| PyValueError::new_err("not enough image data"))?;
                    output.try_reserve(literal.len()).map_err(|error| PyMemoryError::new_err(error.to_string()))?;
                    output.extend_from_slice(literal);
                    position = end;
                } else if count != -128 {
                    let byte = *data.get(position).ok_or_else(|| PyValueError::new_err("not enough image data"))?;
                    position += 1;
                    let count = (1 - i16::from(count)) as usize;
                    output.try_reserve(count).map_err(|error| PyMemoryError::new_err(error.to_string()))?;
                    output.resize(output.len() + count, byte);
                }
            }
        }
        _ => return Err(PyValueError::new_err("unsupported raw decoder")),
    }
    Ok(Cow::Owned(output))
}

enum RowLayout<'a> {
    Packed,
    Planar,
    Bgr(usize),
    Rgb(usize),
    Extended(RawKind, &'a str),
}

struct Layout<'a> {
    image_row: usize,
    raw_row: usize,
    stride: usize,
    kind: RowLayout<'a>,
}

impl<'a> Layout<'a> {
    fn new(mode: PixelMode, width: usize, depth: u8, rawmode: Option<&'a str>, stride: usize, orientation: i8, encode: bool) -> PyResult<Self> {
        if !matches!(orientation, -1 | 1) {
            return Err(PyValueError::new_err("orientation must be 1 or -1"));
        }
        let rawmode = rawmode.unwrap_or(mode.as_str());
        let kind = match (mode, rawmode, depth) {
            (PixelMode::Rgb, "BGR", 8) => RowLayout::Bgr(3),
            (PixelMode::Rgb, "BGRX", 8) | (PixelMode::Rgba, "BGRA", 8) => RowLayout::Bgr(4),
            (PixelMode::Rgb | PixelMode::Rgba, "RGBX", 8) => RowLayout::Rgb(4),
            (PixelMode::Rgba | PixelMode::Rgbx, "RGB", 8) => RowLayout::Rgb(3),
            _ if depth == 8
                && matches!(
                    mode,
                    PixelMode::La
                        | PixelMode::PremulLa
                        | PixelMode::Pa
                        | PixelMode::Rgb
                        | PixelMode::Rgba
                        | PixelMode::PremulRgba
                        | PixelMode::Rgbx
                        | PixelMode::Cmyk
                        | PixelMode::YCbCr
                        | PixelMode::Hsv
                )
                && rawmode.strip_suffix(";L") == Some(mode.as_str()) =>
            {
                RowLayout::Planar
            }
            _ if rawmode == mode.as_str() || mode == PixelMode::L && rawmode == "P" => RowLayout::Packed,
            _ => {
                let kind = (depth <= 8 || mode.is_wide_scalar())
                    .then(|| raw_kind(mode, rawmode, encode))
                    .flatten()
                    .ok_or_else(|| PyValueError::new_err(format!("unsupported raw mode {rawmode} for {} at {depth} bits", mode.as_str())))?;
                if encode && matches!(kind, RawKind::Packed12 | RawKind::Bits { planes: true, .. }) {
                    return Err(PyValueError::new_err("unsupported packed raw encoder"));
                }
                RowLayout::Extended(kind, rawmode)
            }
        };
        let sample_bytes = if mode.is_float() {
            4
        } else if mode.is_integer() {
            mode.sample_bytes()
        } else if depth > 8 {
            2
        } else {
            1
        };
        let image_row = if mode == PixelMode::One {
            width.div_ceil(8)
        } else {
            width.checked_mul(mode.channels() * sample_bytes).ok_or_else(|| PyValueError::new_err("raw row size overflow"))?
        };
        let raw_row = match kind {
            RowLayout::Rgb(channels) | RowLayout::Bgr(channels) => {
                width.checked_mul(channels).ok_or_else(|| PyValueError::new_err("raw row size overflow"))?
            }
            RowLayout::Packed | RowLayout::Planar => image_row,
            RowLayout::Extended(ref format, _) => format.row_bytes(width)?,
        };
        let stride = if stride == 0 { raw_row } else { stride };
        if stride < raw_row {
            return Err(PyValueError::new_err("stride must be at least the packed row size"));
        }
        Ok(Self { image_row, raw_row, stride, kind })
    }

    fn is_identity(&self, orientation: i8) -> bool {
        matches!(self.kind, RowLayout::Packed) && self.stride == self.image_row && orientation == 1
    }
}

type ConvertRow = fn(&[u8], &mut [u8]);

fn planar_row<const C: usize, const ENCODE: bool>(source: &[u8], target: &mut [u8]) {
    let width = source.len() / C;
    let end = width / 16 * 16;
    for x in (0..end).step_by(16) {
        if ENCODE {
            for (c, values) in load::<C>(&source[x * C..]).into_iter().enumerate() {
                values.copy_to_slice(&mut target[c * width + x..]);
            }
        } else {
            store::<C>(&mut target[x * C..], std::array::from_fn(|c| Bytes::from_slice(&source[c * width + x..])));
        }
    }
    for x in end..width {
        for c in 0..C {
            if ENCODE {
                target[c * width + x] = source[x * C + c];
            } else {
                target[x * C + c] = source[c * width + x];
            }
        }
    }
}

fn opaque_row<const C: usize>(source: &[u8], target: &mut [u8]) {
    for (pixel, out) in source.as_chunks::<C>().0.iter().zip(target.as_chunks_mut::<4>().0) {
        *out = [pixel[0], pixel[1], pixel[2], 255];
    }
}

enum RowOperation<'a> {
    Copy,
    Convert(ConvertRow),
    Extended { kind: RawKind, mode: PixelMode, rawmode: &'a str, width: usize, encode: bool },
}

struct Rows<'a> {
    input_row: usize,
    input_stride: usize,
    output_row: usize,
    output_stride: usize,
    height: usize,
    length: usize,
    reverse: bool,
    operation: RowOperation<'a>,
}

impl<'a> Rows<'a> {
    fn new(layout: Layout<'a>, mode: PixelMode, size: (u32, u32), orientation: i8, encode: bool, input_len: usize) -> PyResult<Self> {
        let (width, height) = (size.0 as usize, size.1 as usize);
        let (input_row, input_stride, output_row, output_stride) = if encode {
            (layout.image_row, layout.image_row, layout.raw_row, layout.stride)
        } else {
            (layout.raw_row, layout.stride, layout.image_row, layout.image_row)
        };
        let required = if height == 0 { Some(0) } else { (height - 1).checked_mul(input_stride).and_then(|v| v.checked_add(input_row)) }
            .ok_or_else(|| PyValueError::new_err("raw buffer size overflow"))?;
        if input_len < required {
            return Err(PyValueError::new_err("not enough image data"));
        }
        let length = output_stride.checked_mul(height).ok_or_else(|| PyValueError::new_err("raw buffer size overflow"))?;
        use blanket_kernels::pixels::{rgba_channels, swap_red_blue};
        let channels = |c| if encode { (mode.channels(), c) } else { (c, mode.channels()) };
        let operation = match layout.kind {
            RowLayout::Packed => RowOperation::Copy,
            RowLayout::Extended(kind, rawmode) => {
                if encode && height > 0 {
                    kind.check_encoder()?;
                }
                RowOperation::Extended { kind, mode, rawmode, width, encode }
            }
            RowLayout::Planar => RowOperation::Convert(match (mode.channels(), encode) {
                (2, true) => planar_row::<2, true>,
                (2, false) => planar_row::<2, false>,
                (3, true) => planar_row::<3, true>,
                (3, false) => planar_row::<3, false>,
                (4, true) => planar_row::<4, true>,
                (4, false) => planar_row::<4, false>,
                _ => unreachable!(),
            }),
            RowLayout::Bgr(c) => RowOperation::Convert(match channels(c) {
                (3, 3) => swap_red_blue::<3, 3>,
                (3, 4) => swap_red_blue::<3, 4>,
                (4, 3) => swap_red_blue::<4, 3>,
                (4, 4) => swap_red_blue::<4, 4>,
                _ => unreachable!(),
            }),
            RowLayout::Rgb(c) => RowOperation::Convert(match channels(c) {
                (4, 3) => |src, dst| rgba_channels::<3>(src, dst, 0),
                (3, 4) => opaque_row::<3>,
                (4, 4) => opaque_row::<4>,
                _ => unreachable!(),
            }),
        };
        Ok(Self { input_row, input_stride, output_row, output_stride, height, length, reverse: orientation == -1, operation })
    }

    fn source_row<'data>(&self, data: &'data [u8], row: usize) -> &'data [u8] {
        let row = if self.reverse { self.height - row - 1 } else { row };
        let offset = row * self.input_stride;
        &data[offset..offset + self.input_row]
    }

    fn write(&self, data: &[u8], output: &mut [u8]) {
        if output.is_empty() {
            return;
        }
        let minimum =
            if matches!(self.operation, RowOperation::Extended { .. }) { blanket_kernels::parallel::MIN_PARALLEL_BYTES } else { 4 * 1024 * 1024 };
        blanket_kernels::parallel::chunks_mut_above(output, self.output_stride.saturating_mul(32), minimum, |band, rows| {
            for (i, target) in rows.chunks_exact_mut(self.output_stride).enumerate() {
                let source = self.source_row(data, band * 32 + i);
                let target = &mut target[..self.output_row];
                match &self.operation {
                    RowOperation::Convert(convert) => convert(source, target),
                    RowOperation::Copy => target.copy_from_slice(source),
                    RowOperation::Extended { kind, mode, rawmode, width, encode } => kind.write_row(*mode, rawmode, *width, *encode, source, target),
                }
            }
        });
    }
}

pub(crate) fn packed_input_rows(
    mode: PixelMode, size: (u32, u32), depth: u8, rawmode: Option<&str>, stride: usize, orientation: i8, len: usize,
) -> PyResult<Option<(usize, usize)>> {
    let layout = Layout::new(mode, size.0 as usize, depth, rawmode, stride, orientation, false)?;
    if !matches!(layout.kind, RowLayout::Packed) || layout.is_identity(orientation) {
        return Ok(None);
    }
    let rows = Rows::new(layout, mode, size, orientation, false, len)?;
    Ok(Some((rows.input_row, rows.input_stride)))
}

pub(crate) fn transform<'a>(
    data: &'a [u8], mode: PixelMode, size: (u32, u32), depth: u8, rawmode: Option<&str>, stride: usize, orientation: i8, encode: bool,
) -> PyResult<Cow<'a, [u8]>> {
    let layout = Layout::new(mode, size.0 as usize, depth, rawmode, stride, orientation, encode)?;
    if layout.is_identity(orientation) {
        return Ok(Cow::Borrowed(data));
    }
    let rows = Rows::new(layout, mode, size, orientation, encode, data.len())?;
    let mut output = blanket_core::buffers::reserved(rows.length)?;
    if matches!(rows.operation, RowOperation::Copy) && rows.output_stride == rows.output_row {
        blanket_core::buffers::copy_rows(&mut output, rows.output_stride, rows.height, |row| rows.source_row(data, row));
    } else {
        output.resize(rows.length, 0);
        rows.write(data, &mut output);
    }
    Ok(Cow::Owned(output))
}

pub(crate) fn encode<'py>(
    py: Python<'py>, data: &[u8], mode: PixelMode, size: (u32, u32), depth: u8, rawmode: Option<&str>, stride: usize, orientation: i8,
) -> PyResult<Bound<'py, PyBytes>> {
    let layout = Layout::new(mode, size.0 as usize, depth, rawmode, stride, orientation, true)?;
    if layout.is_identity(orientation) && mode != PixelMode::Lab {
        return Ok(PyBytes::new(py, data));
    }
    let mut rows = Rows::new(layout, mode, size, orientation, true, data.len())?;
    let converted;
    let data = if mode != PixelMode::Lab {
        data
    } else if matches!(rows.operation, RowOperation::Copy) {
        rows.operation = RowOperation::Convert(blanket_core::raster::lab_raw_bytes_into);
        data
    } else {
        converted = py.detach(|| blanket_core::raster::lab_raw_bytes(data));
        &converted
    };
    PyBytes::new_with(py, rows.length, |output| {
        py.detach(|| rows.write(data, output));
        Ok(())
    })
}

enum RawKind {
    Band(usize),
    Reorder([usize; 4]),
    Bits { bits: usize, invert: bool, reverse: bool, planes: bool, scale: bool },
    Packed12,
    Numeric { bytes: usize, signed: bool, float: bool, big: bool },
    Channels { map: Vec<Option<usize>>, planar: bool, invert: bool, reverse: bool, bytes: usize, big: bool, premultiplied: bool },
    PackedColor { bits: usize, bgr: bool },
    LuminanceAlpha { bytes: usize, big: bool },
    PhotoYcc { alpha: bool },
    Cmyk,
}

fn bands(mode: PixelMode) -> &'static [&'static str] {
    match mode {
        PixelMode::One | PixelMode::L => &["L"],
        PixelMode::La => &["L", "A"],
        PixelMode::PremulLa => &["L", "a"],
        PixelMode::Pa => &["P", "A"],
        PixelMode::Rgb => &["R", "G", "B"],
        PixelMode::Rgba => &["R", "G", "B", "A"],
        PixelMode::PremulRgba => &["R", "G", "B", "a"],
        PixelMode::Rgbx => &["R", "G", "B", "X"],
        PixelMode::Cmyk => &["C", "M", "Y", "K"],
        PixelMode::YCbCr => &["Y", "Cb", "Cr"],
        PixelMode::Lab => &["L", "A", "B"],
        PixelMode::Hsv => &["H", "S", "V"],
        _ => &[],
    }
}

fn raw_kind(mode: PixelMode, rawmode: &str, encode: bool) -> Option<RawKind> {
    if !rawmode.is_ascii() {
        return None;
    }
    let (base, suffix) = rawmode.split_once(';').unwrap_or((rawmode, ""));
    if base.is_empty() || rawmode.ends_with(';') {
        return None;
    }
    if matches!(mode, PixelMode::Rgb | PixelMode::Rgbx | PixelMode::Rgba) && suffix == "P" && matches!(base, "YCC" | "YCCA") {
        return Some(RawKind::PhotoYcc { alpha: base == "YCCA" });
    }
    if mode == PixelMode::Rgb && rawmode == "CMYK" {
        return Some(RawKind::Cmyk);
    }
    if matches!(mode, PixelMode::Rgb | PixelMode::Rgba | PixelMode::Rgbx)
        && matches!(base, "RGB" | "RGBA" | "BGR" | "BGRA")
        && matches!(suffix, "15" | "16" | "4B")
    {
        return Some(RawKind::PackedColor { bits: if suffix == "4B" { 4 } else { suffix.parse().ok()? }, bgr: base.starts_with('B') });
    }
    if mode == PixelMode::Rgba && base == "LA" && matches!(suffix, "" | "16B" | "16L") {
        return Some(RawKind::LuminanceAlpha { bytes: if suffix.is_empty() { 1 } else { 2 }, big: suffix.ends_with('B') });
    }
    if mode.is_integer() || mode == PixelMode::F {
        if !matches!(base, "I" | "F") {
            return None;
        }
        let qualifier = suffix.trim_start_matches(|value: char| value.is_ascii_digit());
        let bits = suffix[..suffix.len() - qualifier.len()].parse::<usize>().ok()?;
        if !matches!(bits, 8 | 12 | 16 | 32 | 64) {
            return None;
        }
        if !matches!(qualifier, "" | "B" | "L" | "N" | "S" | "BS" | "LS" | "NS" | "F" | "BF" | "LF" | "NF")
            || qualifier.contains('F') && !matches!(bits, 32 | 64)
        {
            return None;
        }
        if bits == 12 {
            return (matches!(qualifier, "" | "B") || qualifier == "N" && cfg!(target_endian = "big")).then_some(RawKind::Packed12);
        }
        return Some(RawKind::Numeric {
            bytes: bits.div_ceil(8),
            signed: suffix.contains('S'),
            float: suffix.contains('F'),
            big: suffix.contains('B') || suffix.contains('N') && cfg!(target_endian = "big"),
        });
    }
    if matches!(mode, PixelMode::One | PixelMode::L) && matches!(base, "1" | "L" | "P") {
        let digits = suffix.bytes().take_while(u8::is_ascii_digit).count();
        let (depth, flags) = suffix.split_at(digits);
        let bits = match depth {
            "" if base == "1" => 1,
            "" => 8,
            _ => depth.parse::<usize>().ok()?,
        };
        let planes = base == "P" && flags == "L" && bits < 8;
        if matches!(bits, 1 | 2 | 4 | 8) && (planes || matches!(flags, "" | "I" | "R" | "IR" | "RI")) {
            return Some(RawKind::Bits { bits, invert: flags.contains('I'), reverse: flags.contains('R'), planes, scale: base == "L" });
        }
    }
    let source_bands = bands(mode);
    if source_bands.is_empty() || mode == PixelMode::One {
        return None;
    }
    if encode
        && source_bands.len() >= 2
        && mode != PixelMode::Lab
        && let Some(channel) = source_bands.iter().position(|&band| band == rawmode)
    {
        return Some(RawKind::Band(channel));
    }
    let mut rest = base;
    let mut map = Vec::new();
    while !rest.is_empty() {
        let token = if rest.starts_with("Cb") || rest.starts_with("Cr") { &rest[..2] } else { &rest[..1] };
        let mut channel = source_bands.iter().position(|&band| band == token || band == "A" && token == "a");
        if token == "X" && (map.contains(&channel) || matches!(rawmode, "BGRX" | "XRGB" | "XBGR")) {
            channel = None;
        }
        if channel.is_none() && !matches!(token, "X" | "K") {
            return None;
        }
        map.push(channel);
        rest = &rest[token.len()..];
    }
    let bytes = if matches!(suffix, "16" | "16B" | "16L" | "16N") {
        2
    } else if matches!(suffix, "" | "L" | "I" | "R") {
        1
    } else {
        return None;
    };
    let premultiplied = base.contains('a') && matches!(mode, PixelMode::Rgba | PixelMode::La);
    if suffix.is_empty()
        && !premultiplied
        && source_bands.len() == 4
        && mode != PixelMode::Rgbx
        && let [Some(a), Some(b), Some(c), Some(d)] = map.as_slice()
    {
        let order = [*a, *b, *c, *d];
        if encode {
            return Some(RawKind::Reorder(order));
        }
        // Repeated slots leave some channels at their default values.
        let mut inverse = [usize::MAX; 4];
        for (slot, channel) in order.into_iter().enumerate() {
            inverse[channel] = slot;
        }
        if !inverse.contains(&usize::MAX) {
            return Some(RawKind::Reorder(inverse));
        }
    }
    Some(RawKind::Channels {
        map,
        planar: suffix == "L",
        invert: suffix == "I",
        reverse: suffix == "R",
        bytes,
        big: suffix.contains('B') || suffix.contains('N') && cfg!(target_endian = "big"),
        premultiplied,
    })
}

/// Converts whole 16-pixel blocks; returns the pixel count processed.
fn cmyk_to_rgb(source: &[u8], target: &mut [u8]) -> usize {
    let mut done = 0;
    for (input, output) in source.as_chunks::<64>().0.iter().zip(target.as_chunks_mut::<48>().0) {
        let [c, m, y, k] = load::<4>(input);
        let inverse = Simd::<u16, 16>::splat(255) - k.cast::<u16>();
        let channel = |value: Bytes| {
            let product = value.cast::<u16>() * inverse + Simd::splat(128);
            (Simd::splat(255) - k.cast::<u16>() - ((product + (product >> 8)) >> 8)).cast::<u8>()
        };
        store::<3>(output, [channel(c), channel(m), channel(y)]);
        done += 16;
    }
    done
}

/// Expands whole 16-pixel blocks of 8-bit LA into RGBA; returns the pixel count processed.
fn luminance_alpha_to_rgba(source: &[u8], target: &mut [u8]) -> usize {
    let mut done = 0;
    for (input, output) in source.as_chunks::<32>().0.iter().zip(target.as_chunks_mut::<64>().0) {
        let [l, a] = load::<2>(input);
        store::<4>(output, [l, l, l, a]);
        done += 16;
    }
    done
}

fn select_channels<const I: usize, const O: usize>(source: &[u8], target: &mut [u8], order: [usize; O]) {
    let end = source.len() / (16 * I) * 16;
    for x in (0..end).step_by(16) {
        let pixel = load::<I>(&source[x * I..]);
        store::<O>(&mut target[x * O..], order.map(|c| pixel[c]));
    }
    for (src, dst) in source[end * I..].as_chunks::<I>().0.iter().zip(target[end * O..].as_chunks_mut::<O>().0) {
        *dst = order.map(|c| src[c]);
    }
}

fn unpack_12<const N: usize>(source: &[u8], target: &mut [u8], sample: impl Fn(u16) -> [u8; N]) {
    let (triples, last) = source.as_chunks::<3>();
    let (pairs, tail) = target.as_chunks_mut::<N>().0.as_chunks_mut::<2>();
    for (&[a, b, c], pair) in triples.iter().zip(pairs) {
        pair[0] = sample(u16::from_be_bytes([a, b]) >> 4);
        pair[1] = sample(u16::from_be_bytes([b & 15, c]));
    }
    if let [pixel] = tail {
        *pixel = sample(u16::from_be_bytes([last[0], last[1]]) >> 4);
    }
}

impl RawKind {
    fn row_bytes(&self, width: usize) -> PyResult<usize> {
        let overflow = || PyValueError::new_err("raw row size overflow");
        let bytes = match self {
            Self::Band(_) => 1,
            Self::Reorder(_) => 4,
            Self::Bits { bits, planes: true, .. } => return width.div_ceil(8).checked_mul(*bits).ok_or_else(overflow),
            Self::Bits { bits, .. } => return Ok(width.checked_mul(*bits).ok_or_else(overflow)?.div_ceil(8)),
            Self::Packed12 => return Ok(width.checked_mul(12).ok_or_else(overflow)?.div_ceil(8)),
            Self::Numeric { bytes, .. } => *bytes,
            Self::Channels { map, bytes, .. } => map.len().checked_mul(*bytes).ok_or_else(overflow)?,
            Self::PackedColor { .. } => 2,
            Self::LuminanceAlpha { bytes, .. } => bytes * 2,
            Self::PhotoYcc { alpha } => {
                if *alpha {
                    4
                } else {
                    3
                }
            }
            Self::Cmyk => 4,
        };
        width.checked_mul(bytes).ok_or_else(overflow)
    }

    fn check_encoder(&self) -> PyResult<()> {
        let message = match self {
            Self::PhotoYcc { .. } => "unsupported PhotoYCC encoder",
            Self::Cmyk => "unsupported CMYK raw encoder",
            Self::PackedColor { .. } => "unsupported packed color encoder",
            Self::LuminanceAlpha { .. } => "unsupported luminance alpha encoder",
            _ => return Ok(()),
        };
        Err(PyValueError::new_err(message))
    }

    fn write_row(&self, mode: PixelMode, rawmode: &str, width: usize, encode: bool, source: &[u8], target: &mut [u8]) {
        let channels = mode.channels();
        let sample_bytes = if mode.is_wide_scalar() { mode.sample_bytes() } else { 1 };
        match self {
            Self::Band(channel) => match channels {
                2 => select_channels::<2, 1>(source, target, [*channel]),
                3 => select_channels::<3, 1>(source, target, [*channel]),
                4 => blanket_kernels::pixels::rgba_channels::<1>(source, target, *channel),
                _ => unreachable!(),
            },
            Self::Reorder(order) => select_channels::<4, 4>(source, target, *order),
            RawKind::PhotoYcc { alpha } => {
                for (input, pixel) in source.chunks_exact(if *alpha { 4 } else { 3 }).zip(target.chunks_exact_mut(channels)) {
                    let mut ycc = [input[0], input[1], input[2]];
                    if *alpha {
                        for v in &mut ycc {
                            *v = (u16::from(*v) * 255).checked_div(u16::from(input[3])).unwrap_or(0) as u8;
                        }
                    }
                    let l = (f64::from(ycc[0]) * 1.3584 + 0.5) as i32;
                    let cb = f64::from(ycc[1]) - 156.0;
                    let cr = f64::from(ycc[2]) - 137.0;
                    pixel[0] = (l + (cr * 1.8215 + 0.5) as i32).clamp(0, 255) as u8;
                    pixel[1] = (l + (cr * -0.9271 + 0.5) as i32 + (cb * -0.4303 + 0.5) as i32).clamp(0, 255) as u8;
                    pixel[2] = (l + (cb * 2.2179 + 0.5) as i32).clamp(0, 255) as u8;
                    if channels == 4 {
                        pixel[3] = if *alpha { input[3] } else { 255 };
                    }
                }
            }
            RawKind::Cmyk => {
                let done = cmyk_to_rgb(source, target);
                for (input, pixel) in source.as_chunks::<4>().0.iter().zip(target.as_chunks_mut::<3>().0).skip(done) {
                    for c in 0..3 {
                        let product = u32::from(input[c]) * u32::from(255 - input[3]) + 128;
                        pixel[c] = (255 - u32::from(input[3]) - ((product + (product >> 8)) >> 8)) as u8;
                    }
                }
            }
            RawKind::PackedColor { bits, bgr } => {
                for (input, pixel) in source.as_chunks::<2>().0.iter().zip(target.chunks_exact_mut(channels)) {
                    let value = u16::from_le_bytes(*input);
                    let (r, g, b, a) = if *bits == 4 {
                        ((value & 15) * 17, ((value >> 4) & 15) * 17, ((value >> 8) & 15) * 17, (value >> 12) * 17)
                    } else if *bits == 15 {
                        ((value & 31) * 255 / 31, ((value >> 5) & 31) * 255 / 31, ((value >> 10) & 31) * 255 / 31, (value >> 15) * 255)
                    } else {
                        ((value & 31) * 255 / 31, ((value >> 5) & 63) * 255 / 63, ((value >> 11) & 31) * 255 / 31, 255)
                    };
                    let rgb = if *bgr { [b as u8, g as u8, r as u8] } else { [r as u8, g as u8, b as u8] };
                    pixel[..3].copy_from_slice(&rgb);
                    if channels == 4 {
                        pixel[3] = if mode == PixelMode::Rgba && rawmode.contains('A') { a as u8 } else { 255 };
                    }
                }
            }
            RawKind::LuminanceAlpha { bytes, big } => {
                let done = if *bytes == 1 { luminance_alpha_to_rgba(source, target) } else { 0 };
                for (input, pixel) in source.chunks_exact(bytes * 2).zip(target.as_chunks_mut::<4>().0).skip(done) {
                    let offset = if *bytes == 2 && !big { 1 } else { 0 };
                    pixel[..3].fill(input[offset]);
                    pixel[3] = input[bytes + offset];
                }
            }
            RawKind::Bits { bits, invert, reverse, planes, scale } => {
                let mask = (1u16 << bits) - 1;
                for x in 0..width {
                    if encode {
                        let mut value = if mode == PixelMode::One {
                            ((source[x / 8] >> (7 - x % 8)) & 1) * mask as u8
                        } else if *scale && *bits < 8 {
                            ((u16::from(source[x]) * mask + 127) / 255) as u8
                        } else if *bits == 1 {
                            u8::from(source[x] != 0)
                        } else {
                            source[x]
                        };
                        if *invert {
                            value = !value;
                        }
                        let offset = x * bits;
                        target[offset / 8] |= ((u16::from(value) & mask) as u8) << (8 - bits - offset % 8);
                    } else {
                        let mut value = 0;
                        if *planes {
                            for plane in 0..*bits {
                                value |= ((source[plane * width.div_ceil(8) + x / 8] >> (7 - x % 8)) & 1) << plane;
                            }
                        } else {
                            let offset = x * bits;
                            let byte = if *reverse { source[offset / 8].reverse_bits() } else { source[offset / 8] };
                            value = (byte >> (8 - bits - offset % 8)) & mask as u8;
                        }
                        if *invert {
                            value ^= mask as u8;
                        }
                        if mode == PixelMode::One {
                            if value != 0 {
                                target[x / 8] |= 1 << (7 - x % 8);
                            }
                        } else {
                            target[x] = if *scale { (u16::from(value) * 255 / mask) as u8 } else { value };
                        }
                    }
                }
                if encode && *reverse {
                    for byte in target {
                        *byte = byte.reverse_bits();
                    }
                }
            }
            RawKind::Packed12 => match mode {
                PixelMode::F => unpack_12(source, target, |v| f32::from(v).to_le_bytes()),
                PixelMode::I => unpack_12(source, target, |v| i32::from(v).to_le_bytes()),
                _ if mode.is_big_endian() => unpack_12(source, target, u16::to_be_bytes),
                _ => unpack_12(source, target, u16::to_le_bytes),
            },
            RawKind::Numeric { bytes, signed, float, big } => {
                for x in 0..width {
                    if encode {
                        let pixel = &source[x * sample_bytes..(x + 1) * sample_bytes];
                        let value = if mode == PixelMode::F {
                            f32::from_le_bytes(pixel.try_into().unwrap()) as f64
                        } else {
                            blanket_core::raster::integer_value(mode, pixel) as f64
                        };
                        let value = if *float {
                            if *bytes == 4 { (value as f32).to_bits() as u64 } else { value.to_bits() }
                        } else if !signed && *bytes == 2 {
                            u64::from(value as u16)
                        } else {
                            value as i64 as u64
                        };
                        let packed = if *big { value.to_be_bytes() } else { value.to_le_bytes() };
                        target[x * bytes..(x + 1) * bytes].copy_from_slice(if *big { &packed[8 - bytes..] } else { &packed[..*bytes] });
                    } else {
                        let pixel = &source[x * bytes..(x + 1) * bytes];
                        let value = if *big {
                            pixel.iter().fold(0u64, |v, &b| (v << 8) | u64::from(b))
                        } else {
                            pixel.iter().rev().fold(0u64, |v, &b| (v << 8) | u64::from(b))
                        };
                        let pixel = &mut target[x * sample_bytes..(x + 1) * sample_bytes];
                        if !float && *bytes == 8 && mode.is_integer() {
                            pixel.copy_from_slice(&blanket_core::raster::integer_bytes(mode, value as i64)[..sample_bytes]);
                            continue;
                        }
                        let value = if *float {
                            if *bytes == 4 { f32::from_bits(value as u32) as f64 } else { f64::from_bits(value) }
                        } else if *signed {
                            ((value << (64 - bytes * 8)) as i64 >> (64 - bytes * 8)) as f64
                        } else {
                            value as f64
                        };
                        if mode == PixelMode::F {
                            pixel.copy_from_slice(&(value as f32).to_le_bytes());
                        } else {
                            pixel.copy_from_slice(&blanket_core::raster::integer_bytes(mode, value as i64)[..sample_bytes]);
                        }
                    }
                }
            }
            RawKind::Channels { map, planar, invert, reverse, bytes, big, premultiplied } => {
                if !encode && mode == PixelMode::Lab && rawmode != "LAB" {
                    for pixel in target.as_chunks_mut::<3>().0 {
                        pixel[1] = 128;
                        pixel[2] = 128;
                    }
                }
                if !encode
                    && map.len() >= channels - 1
                    && matches!(mode, PixelMode::La | PixelMode::PremulLa | PixelMode::Pa | PixelMode::Rgba | PixelMode::PremulRgba | PixelMode::Rgbx)
                    && !map.contains(&Some(channels - 1))
                {
                    for pixel in target.chunks_exact_mut(channels) {
                        pixel[channels - 1] = 255;
                    }
                }
                let high_byte = usize::from(*bytes == 2 && !big);
                for x in 0..width {
                    for (slot, &channel) in map.iter().enumerate() {
                        let sample = if *planar { slot * width + x } else { x * map.len() + slot };
                        let offset = sample * bytes + high_byte;
                        let Some(channel) = channel else {
                            if encode && slot >= 3 && (rawmode.starts_with("RGBX") || rawmode.starts_with("YCbCr")) {
                                target[offset] = 255;
                            }
                            continue;
                        };
                        let invert = *invert && !(mode == PixelMode::Rgba && channel == 3);
                        if encode {
                            let mut value = source[x * channels + channel];
                            if mode == PixelMode::Rgbx && rawmode != "RGBX;L" && rawmode != "X" && channel == 3 {
                                value = 0;
                            }
                            if mode == PixelMode::Lab && rawmode != "LAB" && channel > 0 {
                                value ^= 128;
                            }
                            if *premultiplied && channel < channels - 1 {
                                let product = u16::from(value) * u16::from(source[x * channels + channels - 1]) + 128;
                                value = ((product + (product >> 8)) >> 8) as u8;
                            }
                            if invert {
                                value = !value;
                            }
                            if *reverse {
                                value = value.reverse_bits();
                            }
                            target[offset] = value;
                        } else {
                            let mut value = source[offset];
                            if invert {
                                value = !value;
                            }
                            if *reverse {
                                value = value.reverse_bits();
                            }
                            if mode == PixelMode::Lab && rawmode != "LAB" && channel > 0 {
                                value ^= 128;
                            }
                            target[x * channels + channel] = value;
                        }
                    }
                    if !encode && *premultiplied {
                        let pixel = &mut target[x * channels..(x + 1) * channels];
                        let alpha = u16::from(pixel[channels - 1]);
                        for channel in &mut pixel[..channels - 1] {
                            *channel = (u16::from(*channel) * 255).checked_div(alpha).unwrap_or(0).min(255) as u8;
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hex_blocks_preserve_unaligned_input_case_and_tails() {
        for prefix in 0..16 {
            for length in 0..=65 {
                let pixels: Vec<_> = (0..length).map(|i| (i * 79) as u8).collect();
                let mut text = "!".repeat(prefix);
                for &pixel in &pixels {
                    text.push_str(&format!("{:X}{:x}", pixel >> 4, pixel & 15));
                }
                text.push('!');
                assert_eq!(decode_hex(&text.as_bytes()[prefix..text.len() - 1]).unwrap(), pixels);
            }
        }
    }

    #[test]
    fn padded_unaligned_bgr_rows_ignore_guards_and_final_padding() {
        let data = [99, 1, 2, 3, 4, 5, 6, 88, 88, 7, 8, 9, 10, 11, 12, 99];
        let pixels = transform(&data[1..15], PixelMode::Rgb, (2, 2), 8, Some("BGR"), 8, -1, false).unwrap();
        assert_eq!(pixels.as_ref(), &[9, 8, 7, 12, 11, 10, 3, 2, 1, 6, 5, 4]);
        let encoded = transform(&pixels, PixelMode::Rgb, (2, 2), 8, Some("BGR"), 8, -1, true).unwrap();
        assert_eq!(encoded.as_ref(), &[1, 2, 3, 4, 5, 6, 0, 0, 7, 8, 9, 10, 11, 12, 0, 0]);
        assert_eq!(data[0], 99);
        assert_eq!(data[15], 99);
    }

    #[test]
    fn vector_cmyk_and_luminance_alpha_match_scalar() {
        for width in [1usize, 15, 16, 17, 33] {
            let cmyk: Vec<u8> = (0..width * 4).map(|i| (i * 59 + 13) as u8).collect();
            let rgb = transform(&cmyk, PixelMode::Rgb, (width as u32, 1), 8, Some("CMYK"), 0, 1, false).unwrap();
            for (input, pixel) in cmyk.as_chunks::<4>().0.iter().zip(rgb.as_chunks::<3>().0) {
                for c in 0..3 {
                    let product = u32::from(input[c]) * u32::from(255 - input[3]) + 128;
                    assert_eq!(pixel[c], (255 - u32::from(input[3]) - ((product + (product >> 8)) >> 8)) as u8);
                }
            }
            let la: Vec<u8> = (0..width * 2).map(|i| (i * 41 + 5) as u8).collect();
            let rgba = transform(&la, PixelMode::Rgba, (width as u32, 1), 8, Some("LA"), 0, 1, false).unwrap();
            for (input, pixel) in la.as_chunks::<2>().0.iter().zip(rgba.as_chunks::<4>().0) {
                assert_eq!(*pixel, [input[0], input[0], input[0], input[1]]);
            }
        }
    }

    #[test]
    fn raw_layout_rejects_truncation_and_overflow_before_allocation() {
        assert!(transform(&[0; 13], PixelMode::Rgb, (2, 2), 8, Some("BGR"), 8, -1, false).is_err());
        assert!(transform(&[0; 12], PixelMode::Rgb, (2, 2), 8, None, usize::MAX, 1, true).is_err());
        assert!(transform(&[0; 12], PixelMode::Rgb, (2, 2), 8, None, 5, 1, false).is_err());
        assert!(transform(&[0; 12], PixelMode::Rgb, (2, 2), 8, None, 6, 0, false).is_err());
    }
}
