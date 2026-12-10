use std::simd::cmp::SimdPartialEq;
use std::simd::num::{SimdFloat, SimdInt, SimdUint};
use std::simd::{Select, Simd, ToBytes};

use blanket_codec_common::{DecodeError, validate_dimensions};
use blanket_core::{Image, PixelMode, buffers};
use rustc_hash::FxHashMap;

const BLOCK: usize = 2880;
type Cards<'a> = FxHashMap<&'a str, &'a str>;

fn padded(size: usize) -> Result<usize, &'static str> {
    size.checked_next_multiple_of(BLOCK).ok_or("FITS block offset overflow")
}

pub(super) fn cards(data: &[u8], start: usize) -> Result<(Cards<'_>, usize), String> {
    let mut headers = Cards::default();
    let mut pos = start;
    for _ in 0..65_536 {
        let card = super::bytes(data, pos, 80)?;
        pos += 80;
        let key = std::str::from_utf8(&card[..8]).map_err(|_| "invalid FITS keyword")?.trim();
        if key == "END" {
            return Ok((headers, padded(pos)?));
        }
        if card[8] == b'='
            && (matches!(
                key,
                "SIMPLE" | "XTENSION" | "BITPIX" | "GROUPS" | "PCOUNT" | "GCOUNT" | "EXTNAME" | "EXTVER" | "BZERO" | "BSCALE" | "BLANK"
            ) || key.starts_with("NAXIS"))
        {
            let value = std::str::from_utf8(&card[10..]).map_err(|_| "invalid FITS value")?.trim();
            let value = if let Some(quoted) = value.strip_prefix('\'') {
                let mut cursor = 0;
                loop {
                    let end = quoted[cursor..].find('\'').ok_or("unterminated FITS string")? + cursor;
                    if quoted.as_bytes().get(end + 1) != Some(&b'\'') {
                        break &value[..end + 2];
                    }
                    cursor = end + 2;
                }
            } else {
                value.split_once('/').map_or(value, |(field, _)| field.trim_end())
            };
            headers.insert(key, value);
        }
    }
    Err("FITS header exceeds keyword limit".into())
}

fn parse<T: std::str::FromStr>(headers: &Cards<'_>, key: &str) -> Result<Option<T>, DecodeError> {
    headers.get(key).map(|value| value.parse().map_err(|_| format!("invalid FITS {key}").into())).transpose()
}

fn required<T: std::str::FromStr>(headers: &Cards<'_>, key: &str) -> Result<T, DecodeError> {
    parse(headers, key)?.ok_or_else(|| format!("missing FITS {key}").into())
}

fn text(value: &str) -> Result<String, DecodeError> {
    value
        .strip_prefix('\'')
        .and_then(|s| s.strip_suffix('\''))
        .map(|s| s.trim_end().replace("''", "'"))
        .ok_or_else(|| "expected a FITS string".into())
}

fn product(axes: &[usize]) -> Result<usize, DecodeError> {
    if axes.contains(&0) {
        return Ok(0);
    }
    axes.iter().try_fold(1usize, |count, &axis| count.checked_mul(axis).ok_or_else(|| "FITS image dimensions overflow".into()))
}

#[derive(Debug)]
pub struct ImageHdu {
    pub index: usize,
    pub axes: Vec<usize>,
    pub bitpix: i32,
    pub extname: Option<String>,
    pub extver: Option<i64>,
}

struct Hdu<'a> {
    header: Cards<'a>,
    axes: Vec<usize>,
    bitpix: i32,
    start: usize,
    next: usize,
    has_image: bool,
}

impl<'a> Hdu<'a> {
    fn parse(data: &'a [u8], offset: usize) -> Result<Self, DecodeError> {
        let (header, start) = cards(data, offset)?;
        let primary = offset == 0;
        let image = if primary {
            if header.get("SIMPLE") != Some(&"T") {
                return Err("invalid FITS primary HDU".into());
            }
            true
        } else {
            text(header.get("XTENSION").ok_or("missing FITS XTENSION")?)? == "IMAGE"
        };
        let bitpix: i32 = required(&header, "BITPIX")?;
        if !matches!(bitpix, 8 | 16 | 32 | 64 | -32 | -64) {
            return Err("unsupported FITS BITPIX".into());
        }
        let naxis: usize = required(&header, "NAXIS")?;
        if naxis > 999 {
            return Err("invalid FITS NAXIS".into());
        }
        let axes: Vec<usize> = (1..=naxis).map(|i| required(&header, &format!("NAXIS{i}"))).collect::<Result<_, _>>()?;
        let groups = primary && header.get("GROUPS") == Some(&"T");
        let (pcount, gcount): (usize, usize) = if primary && !groups { (0, 1) } else { (required(&header, "PCOUNT")?, required(&header, "GCOUNT")?) };
        if gcount == 0 || (groups && (axes.len() < 2 || axes[0] != 0)) || (image && !groups && (pcount != 0 || gcount != 1)) {
            return Err("invalid FITS groups or parameter count".into());
        }
        let samples = if naxis == 0 { 0 } else { product(&axes[usize::from(groups)..])? };
        let length = samples
            .checked_add(pcount)
            .and_then(|n| n.checked_mul(gcount))
            .and_then(|n| n.checked_mul(bitpix.unsigned_abs() as usize / 8))
            .ok_or("FITS data size overflow")?;
        let next = start.checked_add(padded(length)?).ok_or("FITS HDU offset overflow")?;
        if next > data.len() {
            return Err("truncated FITS HDU".into());
        }
        let has_image = image && !groups && samples != 0;
        Ok(Self { header, axes, bitpix, start, next, has_image })
    }
}

pub fn image_hdus(data: &[u8]) -> Result<Vec<ImageHdu>, DecodeError> {
    let mut offset = 0;
    let mut result = Vec::new();
    for index in 0.. {
        let hdu = Hdu::parse(data, offset)?;
        if hdu.has_image {
            let extname = hdu.header.get("EXTNAME").map(|s| text(s)).transpose()?;
            let extver = parse(&hdu.header, "EXTVER")?;
            result.push(ImageHdu { index, axes: hdu.axes, bitpix: hdu.bitpix, extname, extver });
        }
        offset = hdu.next;
        if offset == data.len() {
            return Ok(result);
        }
    }
    unreachable!("HDU offsets increase");
}

#[derive(Debug)]
pub struct Plane<'a> {
    pub size: (u32, u32),
    source: &'a [u8],
    bitpix: i32,
    scale: f64,
    zero: f64,
    blank: Option<i64>,
}

pub fn plane(data: &[u8], hdu: usize, plane: usize) -> Result<Option<Plane<'_>>, DecodeError> {
    let mut offset = 0;
    for _ in 0..hdu {
        let parsed = Hdu::parse(data, offset)?;
        offset = parsed.next;
        if offset == data.len() {
            return Ok(None);
        }
    }
    let parsed = Hdu::parse(data, offset)?;
    if !parsed.has_image || plane >= product(parsed.axes.get(2..).unwrap_or_default())? {
        return Ok(None);
    }
    let width = parsed.axes[0];
    let height = parsed.axes.get(1).copied().unwrap_or(1);
    let size = (
        u32::try_from(width).map_err(|_| "FITS width exceeds Blanket limit")?,
        u32::try_from(height).map_err(|_| "FITS height exceeds Blanket limit")?,
    );
    validate_dimensions(size.0, size.1)?;
    let bitpix = parsed.bitpix;
    let row = width * (bitpix.unsigned_abs() as usize / 8);
    let length = row * height;
    let start = parsed.start + length * plane;
    let number = |key: &str, default: f64| -> Result<f64, DecodeError> {
        let Some(value) = parsed.header.get(key) else { return Ok(default) };
        value.replace(['D', 'd'], "E").parse::<f64>().ok().filter(|value| value.is_finite()).ok_or_else(|| format!("invalid FITS {key}").into())
    };
    let scale = number("BSCALE", 1.)?;
    let zero = number("BZERO", 0.)?;
    let blank = if bitpix > 0 { parse(&parsed.header, "BLANK")? } else { None };
    Ok(Some(Plane { size, source: &data[start..start + length], bitpix, scale, zero, blank }))
}

impl Plane<'_> {
    fn mode(&self) -> PixelMode {
        let raw = match self.bitpix {
            8 => (0., 255.),
            16 => (f64::from(i16::MIN), f64::from(i16::MAX)),
            32 => (f64::from(i32::MIN), f64::from(i32::MAX)),
            _ => return PixelMode::F,
        };
        if self.blank.is_some() || self.scale.fract() != 0. || self.zero.fract() != 0. {
            return PixelMode::F;
        }
        let left = raw.0 * self.scale + self.zero;
        let right = raw.1 * self.scale + self.zero;
        let (low, high) = (left.min(right), left.max(right));
        if low >= 0. && high <= 255. {
            PixelMode::L
        } else if low >= 0. && high <= 65535. {
            PixelMode::I16
        } else if low >= f64::from(i32::MIN) && high <= f64::from(i32::MAX) {
            PixelMode::I
        } else {
            PixelMode::F
        }
    }

    fn decode_block(&self, source: &[u8]) -> Simd<f64, 8> {
        let integer = match self.bitpix {
            8 => Simd::<u8, 8>::from_slice(source).cast::<i64>(),
            16 => Simd::<i16, 8>::from_be_bytes(Simd::from_slice(source)).cast(),
            32 => Simd::<i32, 8>::from_be_bytes(Simd::from_slice(source)).cast(),
            64 => Simd::<i64, 8>::from_be_bytes(Simd::from_slice(source)),
            -32 => return Simd::<f32, 8>::from_bits(Simd::<u32, 8>::from_be_bytes(Simd::from_slice(source))).cast(),
            -64 => return Simd::<f64, 8>::from_bits(Simd::<u64, 8>::from_be_bytes(Simd::from_slice(source))),
            _ => unreachable!("validated BITPIX"),
        };
        let values = integer.cast();
        self.blank.map_or(values, |blank| integer.simd_eq(Simd::splat(blank)).select(Simd::splat(f64::NAN), values))
    }

    pub fn decode(self) -> Result<Image, DecodeError> {
        let (width, height) = self.size;
        let mode = self.mode();
        let sample_bytes = (self.bitpix.unsigned_abs() / 8) as usize;
        let mut output = buffers::reserved_buffer(self.size, mode.sample_bytes()).map_err(DecodeError::with_source)?;
        for row in self.source.chunks_exact(width as usize * sample_bytes).rev() {
            if self.bitpix == 8 && self.blank.is_none() && self.scale == 1. && self.zero == 0. {
                output.extend_from_slice(row);
                continue;
            }
            let (blocks, tail) = row.split_at(width as usize / 8 * 8 * sample_bytes);
            for block in blocks.chunks_exact(8 * sample_bytes) {
                let values = self.decode_block(block) * Simd::splat(self.scale) + Simd::splat(self.zero);
                match mode {
                    PixelMode::L => output.extend_from_slice(values.cast::<u8>().as_array()),
                    PixelMode::I16 => output.extend_from_slice(values.cast::<u16>().to_le_bytes().as_array()),
                    PixelMode::I => output.extend_from_slice(values.cast::<i32>().to_le_bytes().as_array()),
                    _ => output.extend_from_slice(values.cast::<f32>().to_le_bytes().as_array()),
                }
            }
            for source in tail.chunks_exact(sample_bytes) {
                let value = match self.bitpix {
                    -32 => f64::from(f32::from_be_bytes(source.try_into().expect("four bytes"))),
                    -64 => f64::from_be_bytes(source.try_into().expect("eight bytes")),
                    bits => {
                        let raw = match bits {
                            8 => i64::from(source[0]),
                            16 => i64::from(i16::from_be_bytes(source.try_into().expect("two bytes"))),
                            32 => i64::from(i32::from_be_bytes(source.try_into().expect("four bytes"))),
                            64 => i64::from_be_bytes(source.try_into().expect("eight bytes")),
                            _ => unreachable!("validated BITPIX"),
                        };
                        if Some(raw) == self.blank { f64::NAN } else { raw as f64 }
                    }
                };
                let value = value * self.scale + self.zero;
                match mode {
                    PixelMode::L => output.push(value as u8),
                    PixelMode::I16 => output.extend_from_slice(&(value as u16).to_le_bytes()),
                    PixelMode::I => output.extend_from_slice(&(value as i32).to_le_bytes()),
                    _ => output.extend_from_slice(&(value as f32).to_le_bytes()),
                }
            }
        }
        let mut image = Image::from_raw_bytes(width, height, mode, output, (mode.sample_bytes() * 8) as u8).map_err(DecodeError::with_source)?;
        image.format = Some("FITS".into());
        Ok(image)
    }
}
