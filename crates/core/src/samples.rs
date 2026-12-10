//! Sample access shared by processing and export kernels.

use std::borrow::Cow;
use std::simd::cmp::SimdPartialEq;
use std::simd::num::{SimdFloat, SimdInt, SimdUint};
use std::simd::{Select, Simd, ToBytes};

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use zerocopy::FromBytes;

use crate::pixels::{load, load_sample_bytes, load_word_bytes};
use crate::raster::{Image, PixelMode};

/// Borrow the packed samples of an image for random access in export units.
#[derive(Debug)]
pub struct SampleReader<'a> {
    source: &'a [u8],
    mode: PixelMode,
    bytes: usize,
}

impl<'a> SampleReader<'a> {
    pub fn new(image: &'a Image) -> PyResult<Self> {
        let mode = image.pixel_mode();
        Ok(Self { source: image.raw_data()?, mode, bytes: image.raw_bytes_per_pixel() / mode.channels() })
    }

    #[inline]
    pub fn bytes(&self) -> &'a [u8] {
        self.source
    }

    /// Read an export sample without rounding signed integer values to f32.
    #[inline]
    pub fn get_f64(&self, index: usize) -> f64 {
        if self.mode == PixelMode::I {
            let start = index * 4;
            f64::from(i32::from_le_bytes(self.source[start..start + 4].try_into().expect("four-byte sample")))
        } else {
            f64::from(self.get(index))
        }
    }

    /// Load one band from sixteen consecutive packed pixels.
    #[inline]
    pub fn band(&self, pixel: usize, channel: usize) -> Simd<f32, 16> {
        let channels = self.mode.channels();
        let source = &self.source[pixel * channels * self.bytes..];
        match self.bytes {
            1 => {
                let mut values = match channels {
                    1 => load::<1>(source)[channel],
                    2 => load::<2>(source)[channel],
                    3 => load::<3>(source)[channel],
                    4 => load::<4>(source)[channel],
                    _ => unreachable!("validated channel count"),
                };
                if self.mode == PixelMode::One {
                    values = values.simd_ne(Simd::splat(0)).select(Simd::splat(255), Simd::splat(0));
                } else if self.mode == PixelMode::Lab && channel != 0 {
                    values ^= Simd::splat(128);
                }
                values.cast()
            }
            2 => {
                let mut values = match channels {
                    1 => load_sample_bytes::<1>(source)[channel],
                    3 => load_sample_bytes::<3>(source)[channel],
                    4 => load_sample_bytes::<4>(source)[channel],
                    _ => unreachable!("validated high-depth channel count"),
                };
                if self.mode.is_big_endian() {
                    values = (values << 8) | (values >> 8);
                }
                values.cast()
            }
            _ if self.mode == PixelMode::I => self.signed_words(pixel).cast(),
            _ => {
                let words = match channels {
                    1 => Simd::from_ne_bytes(Simd::<u8, 64>::from_slice(source)),
                    3 => load_word_bytes::<3>(source)[channel],
                    4 => load_word_bytes::<4>(source)[channel],
                    _ => unreachable!("validated float channel count"),
                };
                let words = if cfg!(target_endian = "big") { swap_word_bytes(words) } else { words };
                Simd::from_bits(words)
            }
        }
    }

    /// Load a band as f64, preserving all signed integer bits.
    #[inline]
    pub fn band_f64(&self, pixel: usize, channel: usize) -> Simd<f64, 16> {
        if self.mode == PixelMode::I { self.signed_words(pixel).cast() } else { self.band(pixel, channel).cast() }
    }

    #[inline]
    fn signed_words(&self, pixel: usize) -> Simd<i32, 16> {
        Simd::from_le_bytes(Simd::<u8, 64>::from_slice(&self.source[pixel * 4..]))
    }

    #[inline]
    pub fn get(&self, index: usize) -> f32 {
        let start = index * self.bytes;
        match self.bytes {
            4 => {
                let value = self.source[start..start + 4].try_into().expect("four-byte sample");
                if self.mode.is_float() { f32::from_le_bytes(value) } else { i32::from_le_bytes(value) as f32 }
            }
            2 => {
                let value = [self.source[start], self.source[start + 1]];
                f32::from(if self.mode.is_big_endian() { u16::from_be_bytes(value) } else { u16::from_le_bytes(value) })
            }
            _ => {
                let value = self.source[start];
                match self.mode {
                    PixelMode::One => {
                        if value == 0 {
                            0.0
                        } else {
                            255.0
                        }
                    }
                    PixelMode::Lab if !index.is_multiple_of(3) => f32::from(value ^ 128),
                    _ => f32::from(value),
                }
            }
        }
    }
}

#[inline]
fn swap_word_bytes(value: Simd<u32, 16>) -> Simd<u32, 16> {
    (value << 24) | ((value & Simd::splat(0xff00)) << 8) | ((value >> 8) & Simd::splat(0xff00)) | (value >> 24)
}

/// Return the divisor for normalized unsigned export samples.
pub fn export_divisor(image: &Image) -> f32 {
    if image.pixel_mode().is_float() || image.pixel_mode() == PixelMode::I { 1.0 } else { ((1_u32 << image.bit_depth()) - 1) as f32 }
}

/// Read scalar samples in storage units without allocating a converted plane.
pub fn scalar_values(image: &Image) -> PyResult<impl ExactSizeIterator<Item = f64> + '_> {
    let read: fn(&[u8]) -> f64 = match image.pixel_mode() {
        PixelMode::L | PixelMode::One if image.bit_depth() == 8 => |p| f64::from(p[0]),
        PixelMode::L | PixelMode::I16 | PixelMode::I16L | PixelMode::I16B | PixelMode::I16N => {
            if image.pixel_mode().is_big_endian() {
                |p| f64::from(u16::from_be_bytes([p[0], p[1]]))
            } else {
                |p| f64::from(u16::from_le_bytes([p[0], p[1]]))
            }
        }
        PixelMode::I => |p| f64::from(i32::from_le_bytes(p.try_into().expect("four-byte sample"))),
        PixelMode::F => |p| f64::from(f32::from_le_bytes(p.try_into().expect("four-byte sample"))),
        _ => return Err(PyValueError::new_err("expected a scalar image")),
    };
    Ok(image.raw_data()?.chunks_exact(image.raw_bytes_per_pixel()).map(read))
}

pub fn supported(image: &Image) -> bool {
    matches!(image.bit_depth, 10 | 12 | 16)
        && matches!(
            image.mode,
            PixelMode::L | PixelMode::Rgb | PixelMode::Rgba | PixelMode::I16 | PixelMode::I16L | PixelMode::I16B | PixelMode::I16N
        )
}

pub fn maximum(image: &Image) -> u16 {
    ((1_u32 << image.bit_depth) - 1) as u16
}

pub fn read(image: &Image) -> PyResult<Vec<u16>> {
    decode(image.raw_data()?, image.mode.is_big_endian())
}

pub fn view(image: &Image) -> PyResult<Cow<'_, [u16]>> {
    view_bytes(image.raw_data()?, image.mode.is_big_endian())
}

fn view_bytes(source: &[u8], big_endian: bool) -> PyResult<Cow<'_, [u16]>> {
    if big_endian == cfg!(target_endian = "big")
        && let Ok(samples) = <[u16]>::ref_from_bytes(source)
    {
        return Ok(Cow::Borrowed(samples));
    }
    decode(source, big_endian).map(Cow::Owned)
}

fn decode(source: &[u8], big_endian: bool) -> PyResult<Vec<u16>> {
    let len = source.len() / 2;
    let mut values = crate::buffers::reserved::<u16>(len)?;
    let chunk = 128 << 10;
    crate::parallel::chunks_mut_above(&mut values.spare_capacity_mut()[..len], chunk, 4 << 20, |index, output| {
        let source = &source[index * chunk * 2..][..output.len() * 2];
        let end = output.len() / 16 * 16;
        for i in (0..end).step_by(16) {
            let block =
                if big_endian { crate::pixels::load_u16::<true>(&source[i * 2..]) } else { crate::pixels::load_u16::<false>(&source[i * 2..]) };
            output[i..i + 16].write_copy_of_slice(&block.to_array());
        }
        for (dst, &bytes) in output[end..].iter_mut().zip(source[end * 2..].as_chunks::<2>().0) {
            dst.write(if big_endian { u16::from_be_bytes(bytes) } else { u16::from_le_bytes(bytes) });
        }
    });
    // SAFETY: Every sample, including the final partial partition, was initialized above.
    unsafe { values.set_len(len) };
    Ok(values)
}

pub(crate) fn encode(values: &[u16], big_endian: bool) -> PyResult<Vec<u8>> {
    let len = values.len().checked_mul(2).ok_or_else(|| pyo3::exceptions::PyMemoryError::new_err("cannot allocate image"))?;
    let mut pixels = crate::buffers::reserved::<u8>(len)?;
    let chunk = 256 << 10;
    crate::parallel::chunks_mut_above(&mut pixels.spare_capacity_mut()[..len], chunk, 4 << 20, |index, output| {
        let source = &values[index * chunk / 2..][..output.len() / 2];
        let end = source.len() / 16 * 16;
        for i in (0..end).step_by(16) {
            let value = Simd::<u16, 16>::from_slice(&source[i..]);
            let bytes = if big_endian { value.to_be_bytes() } else { value.to_le_bytes() };
            output[i * 2..i * 2 + 32].write_copy_of_slice(&bytes.to_array());
        }
        for (dst, &value) in output[end * 2..].as_chunks_mut::<2>().0.iter_mut().zip(&source[end..]) {
            dst.write_copy_of_slice(&if big_endian { value.to_be_bytes() } else { value.to_le_bytes() });
        }
    });
    // SAFETY: Every byte, including the final partial partition, was initialized above.
    unsafe { pixels.set_len(len) };
    Ok(pixels)
}

pub fn output(image: &Image, values: &[u16]) -> PyResult<Image> {
    let pixels = encode(values, image.mode.is_big_endian())?;
    output_bytes(image, pixels)
}

pub fn output_bytes(image: &Image, pixels: Vec<u8>) -> PyResult<Image> {
    if image.mode.is_wide_scalar() {
        Image::from_integer_bytes(image.width, image.height, image.mode, pixels)
    } else {
        Image::from_sample_bytes(image.width, image.height, image.mode, pixels, image.bit_depth, None)
    }
}

pub fn with_output(image: &Image, initialize: Option<&[u16]>, process: impl FnOnce(&mut [u16])) -> PyResult<Image> {
    let len = image.raw_data()?.len();
    let mut pixels = if let Some(source) = initialize { encode(source, cfg!(target_endian = "big"))? } else { crate::raster::alloc_pixels(len)? };
    let Ok(values) = <[u16]>::mut_from_bytes(&mut pixels) else {
        let mut values = vec![0; len / 2];
        if let Some(source) = initialize {
            values.copy_from_slice(source);
        }
        process(&mut values);
        drop(pixels);
        return output(image, &values);
    };
    process(values);
    if image.mode.is_big_endian() != cfg!(target_endian = "big") {
        for value in values {
            *value = value.swap_bytes();
        }
    }
    output_bytes(image, pixels)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_bands_match_scalar_samples_at_unaligned_positions() {
        for (mode, depth) in [
            (PixelMode::One, 8),
            (PixelMode::Lab, 8),
            (PixelMode::La, 8),
            (PixelMode::Rgb, 8),
            (PixelMode::Rgba, 8),
            (PixelMode::I16B, 16),
            (PixelMode::Rgb, 10),
            (PixelMode::Rgba, 12),
            (PixelMode::I, 32),
            (PixelMode::F, 32),
            (PixelMode::RgbF, 32),
            (PixelMode::RgbaF, 32),
        ] {
            let channels = mode.channels();
            let mut raw = Vec::new();
            for i in 0..43 * channels {
                match (mode, depth) {
                    (PixelMode::One, _) => raw.push(if i % 3 == 0 { 255 } else { 0 }),
                    (_, 8) => raw.push((i * 91) as u8),
                    (PixelMode::I16B, _) => raw.extend_from_slice(&((i * 311) as u16).to_be_bytes()),
                    (PixelMode::I, _) => raw.extend_from_slice(&(1_400_000_001 - i as i32).to_le_bytes()),
                    (_, 32) => {
                        raw.extend_from_slice(&[f32::NAN, f32::NEG_INFINITY, -0.0, 37.123, f32::INFINITY, i as f32 / 7.13][i % 6].to_le_bytes())
                    }
                    (_, _) => raw.extend_from_slice(&(((i * 711) % (1 << depth)) as u16).to_le_bytes()),
                }
            }
            let image = Image::from_raw_bytes(43, 1, mode, raw, depth).unwrap();
            let samples = SampleReader::new(&image).unwrap();
            for start in [0, 1, 2, 7, 11, 16, 27] {
                for channel in 0..channels {
                    let block = samples.band(start, channel);
                    let wide = samples.band_f64(start, channel);
                    for lane in 0..16 {
                        let i = (start + lane) * channels + channel;
                        let expected = samples.get(i);
                        let expected_wide = samples.get_f64(i);
                        assert!(block[lane].to_bits() == expected.to_bits() || block[lane].is_nan() && expected.is_nan());
                        assert!(wide[lane].to_bits() == expected_wide.to_bits() || wide[lane].is_nan() && expected_wide.is_nan());
                    }
                }
            }
        }
    }

    #[test]
    fn output_storage_preserves_endianness_and_independence() {
        for mode in [PixelMode::L, PixelMode::I16L, PixelMode::I16B, PixelMode::I16N] {
            for count in [0, 1, 15, 16, 17, 131073] {
                let source: Vec<u16> = (0..count).map(|i| (i * 719) as u16).collect();
                let image = output_bytes(
                    &Image::from_raw_bytes(count as u32, 1, mode, vec![0; count * 2], 16).unwrap(),
                    encode(&source, mode.is_big_endian()).unwrap(),
                )
                .unwrap();
                for initialize in [None, Some(source.as_slice())] {
                    let actual = with_output(&image, initialize, |values| {
                        for (i, value) in values.iter_mut().enumerate() {
                            *value = value.wrapping_add(i as u16);
                        }
                    })
                    .unwrap();
                    let expected: Vec<u16> = (0..count).map(|i| initialize.map_or(0, |values| values[i]).wrapping_add(i as u16)).collect();
                    assert_eq!(read(&actual).unwrap(), expected);
                    assert_eq!(read(&image).unwrap(), source);
                }
            }
        }
    }

    #[test]
    fn views_borrow_only_aligned_native_endian_samples() {
        for count in [0, 1, 15, 16, 17, 131073, 2097169] {
            let expected: Vec<u16> = (0..count).map(|i| (i * 719 + 65503) as u16).collect();
            for big_endian in [false, true] {
                for unaligned in [false, true] {
                    let mut storage = vec![173_u8; count * 2 + 4];
                    let start = storage.as_ptr().align_offset(std::mem::align_of::<u16>()) + usize::from(unaligned);
                    for (dst, &value) in storage[start..start + count * 2].as_chunks_mut::<2>().0.iter_mut().zip(&expected) {
                        *dst = if big_endian { value.to_be_bytes() } else { value.to_le_bytes() };
                    }
                    let source = &storage[start..start + count * 2];
                    let actual = view_bytes(source, big_endian).unwrap();
                    assert_eq!(&*actual, expected);
                    if count != 0 {
                        let borrowed = !unaligned && big_endian == cfg!(target_endian = "big");
                        assert_eq!(matches!(actual, Cow::Borrowed(_)), borrowed);
                        if borrowed {
                            assert_eq!(actual.as_ptr().cast::<u8>(), source.as_ptr());
                        }
                    }
                    assert_eq!(storage[start + count * 2], 173);
                }
            }
        }
    }

    #[test]
    fn encoding_preserves_endianness_unaligned_samples_and_tails() {
        for count in [0, 1, 15, 16, 17, 31, 32, 33, 65, 1025, 131073, 2097169] {
            let source: Vec<u16> = (0..count + 1).map(|i| (i * 719 + 65503) as u16).collect();
            for big_endian in [false, true] {
                let encoded = encode(&source[1..], big_endian).unwrap();
                let expected: Vec<u8> =
                    source[1..].iter().flat_map(|value| if big_endian { value.to_be_bytes() } else { value.to_le_bytes() }).collect();
                assert_eq!(encoded, expected);
                let mode = if big_endian { PixelMode::I16B } else { PixelMode::I16L };
                let image = Image::from_integer_bytes(count as u32, 1, mode, encoded).unwrap();
                assert_eq!(read(&image).unwrap(), source[1..]);
            }
        }
    }
}
