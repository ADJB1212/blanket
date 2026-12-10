use std::borrow::Cow;
use std::collections::BTreeMap;
use std::simd::cmp::SimdPartialOrd;
use std::simd::num::{SimdFloat, SimdInt, SimdUint};
use std::simd::{Select, Simd, StdFloat, ToBytes, simd_swizzle};

use blanket_codec_common::{CodecErrorKind, DecodeError, ImageHeader, validate_dimensions};
use blanket_core::{Image, PixelMode, buffers};

type Tag = (u16, u16);
const PIXELS: Tag = (0x7fe0, 0x0010);
const ITEM: Tag = (0xfffe, 0xe000);
const ITEM_END: Tag = (0xfffe, 0xe00d);
const SEQUENCE_END: Tag = (0xfffe, 0xe0dd);
const UNDEFINED: u32 = u32::MAX;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Syntax {
    ImplicitLittle,
    ExplicitLittle,
    ExplicitBig,
    JpegBaseline,
}

impl Syntax {
    fn word(self, bytes: [u8; 2]) -> u16 {
        if self == Self::ExplicitBig { u16::from_be_bytes(bytes) } else { u16::from_le_bytes(bytes) }
    }

    fn long(self, bytes: [u8; 4]) -> u32 {
        if self == Self::ExplicitBig { u32::from_be_bytes(bytes) } else { u32::from_le_bytes(bytes) }
    }
}

struct Dataset<'a> {
    rest: &'a [u8],
    syntax: Syntax,
}

struct Element<'a> {
    tag: Tag,
    vr: [u8; 2],
    value: Option<&'a [u8]>,
}

impl<'a> Dataset<'a> {
    fn take(&mut self, size: usize) -> Result<&'a [u8], DecodeError> {
        let (value, rest) = self.rest.split_at_checked(size).ok_or("truncated DICOM element")?;
        self.rest = rest;
        Ok(value)
    }

    fn word(&mut self) -> Result<u16, DecodeError> {
        Ok(self.syntax.word(*self.take(2)?.first_chunk().expect("two bytes")))
    }

    fn long(&mut self) -> Result<u32, DecodeError> {
        Ok(self.syntax.long(*self.take(4)?.first_chunk().expect("four bytes")))
    }

    fn tag(&mut self) -> Result<Tag, DecodeError> {
        Ok((self.word()?, self.word()?))
    }

    fn element(&mut self) -> Result<Element<'a>, DecodeError> {
        let tag = self.tag()?;
        if tag.0 == 0xfffe {
            return Err("unexpected DICOM item tag".into());
        }
        let (vr, length) = if self.syntax == Syntax::ImplicitLittle {
            ([0; 2], self.long()?)
        } else {
            let vr = *self.take(2)?.first_chunk().expect("two bytes");
            let length = if matches!(
                &vr,
                b"AE"
                    | b"AS"
                    | b"AT"
                    | b"CS"
                    | b"DA"
                    | b"DS"
                    | b"DT"
                    | b"FD"
                    | b"FL"
                    | b"IS"
                    | b"LO"
                    | b"LT"
                    | b"PN"
                    | b"SH"
                    | b"SL"
                    | b"SS"
                    | b"ST"
                    | b"TM"
                    | b"UI"
                    | b"UL"
                    | b"US"
            ) {
                u32::from(self.word()?)
            } else {
                if !vr.iter().all(u8::is_ascii_uppercase) || self.word()? != 0 {
                    return Err("invalid DICOM value representation".into());
                }
                self.long()?
            };
            (vr, length)
        };
        let value = if length == UNDEFINED { None } else { Some(self.take(length as usize)?) };
        Ok(Element { tag, vr, value })
    }

    fn skip_undefined(&mut self, vr: [u8; 2], depth: usize) -> Result<(), DecodeError> {
        if depth == 32 {
            return Err(DecodeError::from("DICOM sequence nesting exceeds limit").with_kind(CodecErrorKind::ResourceLimit));
        }
        if !matches!(&vr, b"SQ" | b"UN" | [0, 0]) {
            return Err("invalid undefined-length DICOM element".into());
        }
        let mut nested = Dataset { rest: self.rest, syntax: if &vr == b"UN" { Syntax::ImplicitLittle } else { self.syntax } };
        loop {
            let tag = nested.tag()?;
            let length = nested.long()?;
            match tag {
                SEQUENCE_END if length == 0 => break,
                ITEM if length == UNDEFINED => loop {
                    if nested.rest.get(..4).is_some_and(|bytes| {
                        nested.syntax.word([bytes[0], bytes[1]]) == ITEM_END.0 && nested.syntax.word([bytes[2], bytes[3]]) == ITEM_END.1
                    }) {
                        nested.tag()?;
                        if nested.long()? != 0 {
                            return Err("invalid DICOM item delimiter".into());
                        }
                        break;
                    }
                    let element = nested.element()?;
                    if element.value.is_none() {
                        nested.skip_undefined(element.vr, depth + 1)?;
                    }
                },
                ITEM => {
                    nested.take(length as usize)?;
                }
                _ => return Err("invalid DICOM sequence item".into()),
            }
        }
        self.rest = nested.rest;
        Ok(())
    }

    fn jpeg_fragments(&mut self) -> Result<Cow<'a, [u8]>, DecodeError> {
        if self.tag()? != ITEM {
            return Err("missing DICOM Basic Offset Table".into());
        }
        let length = self.long()? as usize;
        if !matches!(self.take(length)?, [] | [0, 0, 0, 0]) {
            return Err("invalid Basic Offset Table for single-frame DICOM".into());
        }
        let mut fragments = Vec::new();
        let mut size = 0usize;
        loop {
            let tag = self.tag()?;
            let length = self.long()? as usize;
            match tag {
                SEQUENCE_END if length == 0 => break,
                ITEM if length != 0 && length.is_multiple_of(2) => {
                    if fragments.len() == 65_536 || length > (512 << 20) - size {
                        return Err(DecodeError::from("DICOM JPEG fragment data exceeds limit").with_kind(CodecErrorKind::ResourceLimit));
                    }
                    size += length;
                    fragments.push(self.take(length)?);
                }
                _ => return Err("invalid encapsulated DICOM JPEG item".into()),
            }
        }
        match fragments.as_slice() {
            [] => Err("missing encapsulated DICOM JPEG data".into()),
            [fragment] => Ok(Cow::Borrowed(fragment)),
            _ => {
                let mut jpeg = buffers::reserved(size).map_err(DecodeError::with_source)?;
                for fragment in fragments {
                    jpeg.extend_from_slice(fragment);
                }
                Ok(Cow::Owned(jpeg))
            }
        }
    }
}

pub(crate) fn detect(data: &[u8]) -> bool {
    data.get(128..132) == Some(b"DICM")
}

fn unsupported(message: &'static str) -> DecodeError {
    DecodeError::from(message).with_kind(CodecErrorKind::Unsupported)
}

fn string(bytes: &[u8]) -> Result<&str, DecodeError> {
    std::str::from_utf8(bytes).map(|s| s.trim_matches([' ', '\0'])).map_err(|_| "invalid DICOM numeric or code text".into())
}

fn first_decimal(value: &[u8]) -> Result<f64, DecodeError> {
    string(value)?
        .split('\\')
        .next()
        .unwrap_or_default()
        .trim()
        .parse::<f64>()
        .ok()
        .filter(|v| v.is_finite())
        .ok_or_else(|| "invalid DICOM decimal value".into())
}

fn dataset(data: &[u8]) -> Result<Dataset<'_>, DecodeError> {
    if !detect(data) {
        return Err("invalid DICOM Part 10 signature".into());
    }
    let mut dataset = Dataset { rest: &data[132..], syntax: Syntax::ExplicitLittle };
    let mut uid = None;
    while dataset.rest.starts_with(&[2, 0]) {
        let element = dataset.element()?;
        let value = element.value.ok_or("invalid DICOM file meta element length")?;
        if element.tag == (2, 0x10) {
            if uid.is_some() {
                return Err("duplicate DICOM Transfer Syntax UID".into());
            }
            uid = Some(string(value)?);
        }
    }
    dataset.syntax = match uid.ok_or("missing DICOM Transfer Syntax UID")? {
        "1.2.840.10008.1.2" => Syntax::ImplicitLittle,
        "1.2.840.10008.1.2.1" => Syntax::ExplicitLittle,
        "1.2.840.10008.1.2.2" => Syntax::ExplicitBig,
        "1.2.840.10008.1.2.4.50" => Syntax::JpegBaseline,
        _ => return Err(unsupported("unsupported DICOM transfer syntax")),
    };
    Ok(dataset)
}

#[derive(Clone, Copy)]
enum Window {
    Linear { center: f64, width: f64 },
    Exact { center: f64, width: f64 },
    Sigmoid { center: f64, width: f64 },
    Observed { low: f64, high: f64 },
}

type Samples = Simd<f64, 8>;

impl Window {
    fn map_block(self, value: Samples) -> Samples {
        let half = Samples::splat(0.5);
        match self {
            Self::Linear { center, width: 1. } => value.simd_gt(Samples::splat(center - 0.5)).select(Samples::splat(1.), Samples::splat(0.)),
            Self::Linear { center, width } => (value - Samples::splat(center - 0.5)) / Samples::splat(width - 1.) + half,
            Self::Exact { center, width } => (value - Samples::splat(center)) / Samples::splat(width) + half,
            Self::Sigmoid { .. } => return Samples::from_array(value.to_array().map(|v| self.map(v))),
            Self::Observed { low, high } if low == high => Samples::splat(0.),
            Self::Observed { low, high } if (high - low).is_infinite() => {
                (value * half - Samples::splat(low * 0.5)) / Samples::splat(high * 0.5 - low * 0.5)
            }
            Self::Observed { low, high } => (value - Samples::splat(low)) / Samples::splat(high - low),
        }
        .simd_clamp(Samples::splat(0.), Samples::splat(1.))
    }

    fn map(self, value: f64) -> f64 {
        match self {
            Self::Linear { center, width: 1. } => f64::from(u8::from(value > center - 0.5)),
            Self::Linear { center, width } => (value - (center - 0.5)) / (width - 1.) + 0.5,
            Self::Exact { center, width } => (value - center) / width + 0.5,
            Self::Sigmoid { center, width } => 1. / (1. + (-4. * ((value - center) / width)).exp()),
            Self::Observed { low, high } if low == high => 0.,
            Self::Observed { low, high } if (high - low).is_infinite() => (value * 0.5 - low * 0.5) / (high * 0.5 - low * 0.5),
            Self::Observed { low, high } => (value - low) / (high - low),
        }
        .clamp(0., 1.)
    }
}

pub(crate) struct Document<'a> {
    dataset: Dataset<'a>,
    pixels: Element<'a>,
    pub size: (u32, u32),
    allocated: u16,
    stored: u16,
    high: u16,
    signed: bool,
    invert: bool,
    slope: f64,
    intercept: f64,
    center: Option<&'a [u8]>,
    width: Option<&'a [u8]>,
    function: Option<&'a [u8]>,
    voi_lut: bool,
}

pub(crate) fn prepare(data: &[u8]) -> Result<Document<'_>, DecodeError> {
    let mut dataset = dataset(data)?;
    let mut fields = BTreeMap::new();
    let mut modality_lut = false;
    let mut voi_lut = false;
    let pixels = loop {
        let element = dataset.element()?;
        match element.tag {
            PIXELS => break element,
            (0x0028, 0x3000) => modality_lut = element.value != Some(&[]),
            (0x0028, 0x3010) => voi_lut = element.value != Some(&[]),
            (0x0028, 0x0002 | 0x0004 | 0x0008 | 0x0010 | 0x0011 | 0x0100..=0x0103 | 0x1050..=0x1053 | 0x1056) => {
                let value = element.value.ok_or("invalid DICOM image attribute length")?;
                if fields.insert(element.tag.1, value).is_some() {
                    return Err("duplicate DICOM image attribute".into());
                }
            }
            (0x7fe0, 0x0008 | 0x0009) => return Err(unsupported("unsupported floating-point DICOM pixel data")),
            _ => {}
        }
        if element.value.is_none() {
            dataset.skip_undefined(element.vr, 0)?;
        }
    };
    let word = |tag| -> Result<u16, DecodeError> {
        let value = fields.get(&tag).ok_or("missing DICOM image attribute")?;
        let bytes = (*value).try_into().map_err(|_| "invalid DICOM image attribute")?;
        Ok(dataset.syntax.word(bytes))
    };
    let frame_count = fields
        .get(&0x0008)
        .map(|bytes| string(bytes)?.parse::<u32>().map_err(|_| DecodeError::from("invalid DICOM Number of Frames")))
        .transpose()?
        .unwrap_or(1);
    if frame_count != 1 || word(0x0002)? != 1 || modality_lut {
        return Err(unsupported("unsupported DICOM frame count, color, or modality LUT"));
    }
    let invert = match fields.get(&0x0004).map(|bytes| string(bytes)).transpose()? {
        Some("MONOCHROME1") => true,
        Some("MONOCHROME2") => false,
        _ => return Err(unsupported("unsupported DICOM photometric interpretation")),
    };
    let size = (u32::from(word(0x0011)?), u32::from(word(0x0010)?));
    if size.0 == 0 || size.1 == 0 {
        return Err("empty DICOM image".into());
    }
    validate_dimensions(size.0, size.1)?;
    let (allocated, stored, high, representation) = (word(0x0100)?, word(0x0101)?, word(0x0102)?, word(0x0103)?);
    if !matches!(allocated, 8 | 16) {
        return Err(unsupported("unsupported DICOM Bits Allocated"));
    }
    if stored == 0 || high >= allocated || stored > high + 1 || representation > 1 {
        return Err("invalid DICOM stored-bit layout".into());
    }
    match dataset.syntax {
        Syntax::JpegBaseline if (allocated, stored, high, representation) != (8, 8, 7, 0) || pixels.value.is_some() || &pixels.vr != b"OB" => {
            return Err("invalid DICOM Baseline JPEG pixel layout".into());
        }
        Syntax::ImplicitLittle | Syntax::ExplicitLittle | Syntax::ExplicitBig => {
            let length = size.0 as usize * size.1 as usize * usize::from(allocated / 8);
            if !pixels.value.is_some_and(|v| v.len() == length.next_multiple_of(2))
                || (dataset.syntax != Syntax::ImplicitLittle && !(&pixels.vr == b"OW" || (allocated == 8 && &pixels.vr == b"OB")))
            {
                return Err("invalid native DICOM pixel layout or length".into());
            }
        }
        Syntax::JpegBaseline => {}
    }
    let decimal = |tag| fields.get(&tag).map(|bytes| first_decimal(bytes)).transpose();
    let slope = decimal(0x1053)?.unwrap_or(1.);
    if slope == 0. {
        return Err("invalid zero DICOM Rescale Slope".into());
    }
    Ok(Document {
        dataset,
        pixels,
        size,
        allocated,
        stored,
        high,
        signed: representation == 1,
        invert,
        slope,
        intercept: decimal(0x1052)?.unwrap_or(0.),
        center: fields.get(&0x1050).copied(),
        width: fields.get(&0x1051).copied(),
        function: fields.get(&0x1056).copied(),
        voi_lut,
    })
}

pub(crate) fn inspect(data: &[u8]) -> Result<ImageHeader, DecodeError> {
    let document = prepare(data)?;
    document.window(None)?;
    Ok(ImageHeader::new(document.size.0, document.size.1, "L", 8)?)
}

impl Document<'_> {
    fn window(&self, fixed: Option<(f64, f64)>) -> Result<Option<Window>, DecodeError> {
        if let Some((center, width)) = fixed {
            return Ok(Some(Window::Linear { center, width }));
        }
        let (center, width) = match (self.center, self.width) {
            (Some(center), Some(width)) => (first_decimal(center)?, first_decimal(width)?),
            (None, None) if self.voi_lut => return Err(unsupported("unsupported DICOM VOI LUT")),
            (None, None) => return Ok(None),
            _ => return Err("incomplete DICOM window center and width".into()),
        };
        match self.function.map(string).transpose()?.unwrap_or("LINEAR") {
            "LINEAR" if width >= 1. => Ok(Some(Window::Linear { center, width })),
            "LINEAR_EXACT" if width > 0. => Ok(Some(Window::Exact { center, width })),
            "SIGMOID" if width > 0. => Ok(Some(Window::Sigmoid { center, width })),
            "LINEAR" | "LINEAR_EXACT" | "SIGMOID" => Err("invalid DICOM window width".into()),
            _ => Err(unsupported("unsupported DICOM VOI LUT function")),
        }
    }

    pub(crate) fn decode(mut self, fixed: Option<(f64, f64)>, depth: u8) -> Result<Image, DecodeError> {
        let window = self.window(fixed)?;
        let jpeg_image;
        let pixels = if let Some(pixels) = self.pixels.value {
            pixels
        } else {
            let jpeg = self.dataset.jpeg_fragments()?;
            let (width, height) = blanket_codec_jpeg::baseline_grayscale_size(&jpeg)?;
            if (u32::from(width), u32::from(height)) != self.size {
                return Err("DICOM Baseline JPEG dimensions do not match the dataset".into());
            }
            jpeg_image = blanket_codec_jpeg::decode_jpeg(&jpeg).map_err(|error| error.with_context("DICOM Baseline JPEG"))?;
            jpeg_image.pixel_data().map_err(DecodeError::with_source)?
        };
        let count = self.size.0 as usize * self.size.1 as usize;
        let shift = self.high + 1 - self.stored;
        let sign = 1u32 << (self.stored - 1);
        let mask = (sign << 1) - 1;
        let word_swapped = self.dataset.syntax == Syntax::ExplicitBig && &self.pixels.vr == b"OW";
        let block = |i: usize| {
            let raw = if self.allocated == 8 {
                let bytes = Simd::<u8, 8>::from_slice(&pixels[i..]);
                let bytes = if word_swapped { simd_swizzle!(bytes, [1, 0, 3, 2, 5, 4, 7, 6]) } else { bytes };
                bytes.cast::<u16>()
            } else if self.dataset.syntax == Syntax::ExplicitBig {
                Simd::<u16, 8>::from_be_bytes(Simd::from_slice(&pixels[2 * i..]))
            } else {
                Simd::<u16, 8>::from_le_bytes(Simd::from_slice(&pixels[2 * i..]))
            };
            let bits = (raw >> shift) & Simd::splat(mask as u16);
            let value = if self.signed { (bits ^ Simd::splat(sign as u16)).cast::<i32>() - Simd::splat(sign as i32) } else { bits.cast() };
            value.cast::<f64>().mul_add(Samples::splat(self.slope), Samples::splat(self.intercept))
        };
        let sample = |i: usize| {
            let raw = if self.allocated == 8 {
                u32::from(pixels[i ^ usize::from(word_swapped)])
            } else {
                u32::from(self.dataset.syntax.word([pixels[2 * i], pixels[2 * i + 1]]))
            };
            let bits = raw >> shift & mask;
            let value = if self.signed && bits & sign != 0 { bits as i32 - (mask as i32 + 1) } else { bits as i32 };
            f64::from(value).mul_add(self.slope, self.intercept)
        };
        let end = count / 8 * 8;
        let window = if let Some(window) = window {
            window
        } else {
            let mut minimum = Samples::splat(f64::INFINITY);
            let mut maximum = Samples::splat(f64::NEG_INFINITY);
            for i in (0..end).step_by(8) {
                let values = block(i);
                minimum = minimum.simd_min(values);
                maximum = maximum.simd_max(values);
            }
            let (mut low, mut high) = (minimum.reduce_min(), maximum.reduce_max());
            for value in (end..count).map(sample) {
                low = low.min(value);
                high = high.max(value);
            }
            Window::Observed { low, high }
        };
        let mut output = buffers::reserved_buffer(self.size, usize::from(depth / 8)).map_err(DecodeError::with_source)?;
        for i in (0..end).step_by(8) {
            let values = block(i);
            if !values.is_finite().all() {
                return Err("nonfinite rescaled DICOM sample".into());
            }
            let normalized = window.map_block(values);
            let normalized = if self.invert { Samples::splat(1.) - normalized } else { normalized };
            if depth == 8 {
                output.extend_from_slice((normalized * Samples::splat(255.)).round().cast::<u8>().as_array());
            } else {
                output.extend_from_slice((normalized * Samples::splat(65535.)).round().cast::<u16>().to_le_bytes().as_array());
            }
        }
        for value in (end..count).map(sample) {
            if !value.is_finite() {
                return Err("nonfinite rescaled DICOM sample".into());
            }
            let normalized = window.map(value);
            let normalized = if self.invert { 1. - normalized } else { normalized };
            if depth == 8 {
                output.push((normalized * 255.).round() as u8);
            } else {
                output.extend_from_slice(&((normalized * 65535.).round() as u16).to_le_bytes());
            }
        }
        let mode = if depth == 8 { PixelMode::L } else { PixelMode::I16 };
        let mut image = Image::from_raw_bytes(self.size.0, self.size.1, mode, output, depth).map_err(DecodeError::with_source)?;
        image.format = Some("DICOM".into());
        Ok(image)
    }
}
