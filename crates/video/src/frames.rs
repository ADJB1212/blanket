use std::num::NonZeroU32;

use blanket_core::{Image, PixelMode};
use blanket_image_ops::convert::convert;
use pyo3::exceptions::PyValueError;
use pyo3::marker::Ungil;
use pyo3::prelude::*;
use pyo3::types::PyIterator;

use crate::{FrameRate, Progress, Video};

/// Encode interleaved frames with a fixed size, pixel format, and frame rate.
pub trait FrameEncoder {
    fn push(&mut self, pixels: &[u8], pts: i64) -> PyResult<()>;
    fn finish(self, progress: &Progress) -> PyResult<Video>;
}

/// Pixel format supplied to an encoder by the frame iterator.
#[derive(Clone, Copy, Debug)]
pub enum FrameFormat {
    Ycbcr8,
    Rgb16(u8),
}

/// Consume a Python frame iterator and feed one converted raster at a time to the encoder.
pub fn encode_frames<E: FrameEncoder + Ungil>(
    py: Python<'_>, mut frames: Bound<'_, PyIterator>, rate: (i64, i64), progress: Option<Py<PyAny>>, format: FrameFormat,
    init: impl FnOnce(u32, u32, FrameRate) -> PyResult<E> + Ungil,
) -> PyResult<Video> {
    let positive_term = |term| {
        u32::try_from(term)
            .ok()
            .and_then(NonZeroU32::new)
            .ok_or_else(|| PyValueError::new_err("fps must have a positive 32-bit numerator and denominator"))
    };
    let rate = FrameRate { numerator: positive_term(rate.0)?, denominator: positive_term(rate.1)? };
    let progress = Progress::new(py, progress)?;
    progress.checkpoint()?;
    let first = frames.next().ok_or_else(|| PyValueError::new_err("at least one video frame is required"))??;
    let (width, height) = {
        let image = first.cast::<Image>()?.try_borrow()?;
        (image.width(), image.height())
    };
    let (mode, depth) = match format {
        FrameFormat::Ycbcr8 => (PixelMode::YCbCr, 8),
        FrameFormat::Rgb16(depth) => (PixelMode::Rgb, depth),
    };
    let mut encoder = py.detach(|| init(width, height, rate))?;
    for (index, frame) in std::iter::once(Ok(first)).chain(frames).enumerate() {
        {
            let image = frame?.cast_into::<Image>()?;
            let image = image.try_borrow()?;
            if (image.width(), image.height()) != (width, height) {
                return Err(PyValueError::new_err(format!("frame {index} has size {}x{}; expected {width}x{height}", image.width(), image.height())));
            }
            let converted;
            let image = if image.pixel_mode() == mode && image.bit_depth() == depth {
                &*image
            } else {
                converted = match format {
                    FrameFormat::Ycbcr8 => convert(py, &image, "YCbCr", Some(8))?,
                    FrameFormat::Rgb16(depth) => convert_rgb16(py, &image, depth)?,
                };
                &converted
            };
            let pixels = image.raw_data()?;
            py.detach(|| encoder.push(pixels, index as i64))?;
        }
        progress.checkpoint()?;
    }
    let video = py.detach(|| encoder.finish(&progress))?;
    progress.checkpoint()?;
    Ok(video)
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

    /// Copy luma and average chroma over each 2x2 block.
    pub fn pack(&mut self, pixels: &[u8]) -> PyResult<()> {
        if pixels.len() != self.luma_len * 3 {
            return Err(PyValueError::new_err("wrong number of pixels for video frame"));
        }
        let width = self.width;
        let [y, cb, cr] = self.planes_mut();
        for (row_pair, (source, luma)) in pixels.chunks_exact(width * 6).zip(y.chunks_exact_mut(width * 2)).enumerate() {
            let (top, bottom) = source.split_at(width * 3);
            let (y_top, y_bottom) = luma.split_at_mut(width);
            for x in (0..width).step_by(2) {
                let offset = x * 3;
                y_top[x] = top[offset];
                y_top[x + 1] = top[offset + 3];
                y_bottom[x] = bottom[offset];
                y_bottom[x + 1] = bottom[offset + 3];
                let chroma = row_pair * (width / 2) + x / 2;
                for (channel, plane) in [(1, &mut *cb), (2, &mut *cr)] {
                    let offset = offset + channel;
                    let sum = u16::from(top[offset]) + u16::from(top[offset + 3]) + u16::from(bottom[offset]) + u16::from(bottom[offset + 3]);
                    plane[chroma] = ((sum + 2) / 4) as u8;
                }
            }
        }
        Ok(())
    }
}

impl Yuv420<u16> {
    /// Convert packed little-endian RGB samples to full-range BT.601 4:2:0.
    pub fn pack_rgb(&mut self, pixels: &[u8], depth: u8) -> PyResult<()> {
        if pixels.len() != self.luma_len * 6 {
            return Err(PyValueError::new_err("wrong number of pixels for video frame"));
        }
        let width = self.width;
        let center = 1_i64 << (depth - 1);
        let [y, cb, cr] = self.planes_mut();
        // Average the four 16-bit fixed-point chroma values before rounding.
        let chroma = |value: i64| (center + ((value + (1 << 17)) >> 18)).clamp(0, 2 * center - 1) as u16;
        for ((source, luma), (cb_row, cr_row)) in
            pixels.chunks_exact(width * 12).zip(y.chunks_exact_mut(width * 2)).zip(cb.chunks_exact_mut(width / 2).zip(cr.chunks_exact_mut(width / 2)))
        {
            let (top, bottom) = source.split_at(width * 6);
            let (y_top, y_bottom) = luma.split_at_mut(width);
            for (block, (cb, cr)) in cb_row.iter_mut().zip(cr_row).enumerate() {
                let x = block * 2;
                let mut cb_sum = 0;
                let mut cr_sum = 0;
                for (row, y) in [(top, &mut y_top[x..x + 2]), (bottom, &mut y_bottom[x..x + 2])] {
                    for (&[r0, r1, g0, g1, b0, b1], luma) in row[x * 6..][..12].as_chunks::<6>().0.iter().zip(y) {
                        let r = i64::from(u16::from_le_bytes([r0, r1]));
                        let g = i64::from(u16::from_le_bytes([g0, g1]));
                        let b = i64::from(u16::from_le_bytes([b0, b1]));
                        *luma = ((19_595 * r + 38_470 * g + 7_471 * b + (1 << 15)) >> 16) as u16;
                        cb_sum += -11_058 * r - 21_710 * g + 32_768 * b;
                        cr_sum += 32_768 * r - 27_439 * g - 5_329 * b;
                    }
                }
                *cb = chroma(cb_sum);
                *cr = chroma(cr_sum);
            }
        }
        Ok(())
    }
}
