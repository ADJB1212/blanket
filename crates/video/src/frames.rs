use std::num::NonZeroU32;

use blanket_core::{Image, PixelMode};
use blanket_image_ops::convert::convert;
use pyo3::exceptions::PyValueError;
use pyo3::marker::Ungil;
use pyo3::prelude::*;
use pyo3::types::PyIterator;

use crate::{FrameRate, Progress, Video, pack};

/// Borrowed frame raster in a layout that can be packed directly into 4:2:0 planes.
#[derive(Clone, Copy, Debug)]
pub enum FramePixels<'a> {
    Ycbcr8(&'a [u8]),
    Rgb8(&'a [u8]),
    Rgba8(&'a [u8]),
    Gray8(&'a [u8]),
    Rgb16(&'a [u8]),
}

/// Encode frames with a fixed size, pixel format, and frame rate.
pub trait FrameEncoder {
    fn push(&mut self, frame: FramePixels<'_>, pts: i64) -> PyResult<()>;
    fn finish(self, progress: &Progress) -> PyResult<Video>;
}

/// Pixel format supplied to an encoder by the frame iterator.
#[derive(Clone, Copy, Debug)]
pub enum FrameFormat {
    Ycbcr8,
    Rgb16(u8),
}

/// Consume a Python frame iterator and feed one raster at a time to the encoder.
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
    let mut encoder = py.detach(|| init(width, height, rate))?;
    for (index, frame) in std::iter::once(Ok(first)).chain(frames).enumerate() {
        {
            let image = frame?.cast_into::<Image>()?;
            let image = image.try_borrow()?;
            if (image.width(), image.height()) != (width, height) {
                return Err(PyValueError::new_err(format!("frame {index} has size {}x{}; expected {width}x{height}", image.width(), image.height())));
            }
            let converted;
            let frame_pixels = match (format, image.pixel_mode(), image.bit_depth()) {
                (FrameFormat::Ycbcr8, PixelMode::YCbCr, 8) => FramePixels::Ycbcr8(image.raw_data()?),
                (FrameFormat::Ycbcr8, PixelMode::Rgb, 8) => FramePixels::Rgb8(image.raw_data()?),
                (FrameFormat::Ycbcr8, PixelMode::Rgba, 8) => FramePixels::Rgba8(image.raw_data()?),
                (FrameFormat::Ycbcr8, PixelMode::L, 8) => FramePixels::Gray8(image.raw_data()?),
                (FrameFormat::Ycbcr8, _, _) => {
                    converted = convert(py, &image, "YCbCr", Some(8))?;
                    FramePixels::Ycbcr8(converted.raw_data()?)
                }
                (FrameFormat::Rgb16(depth), PixelMode::Rgb, d) if d == depth => FramePixels::Rgb16(image.raw_data()?),
                (FrameFormat::Rgb16(_), PixelMode::Rgb, 8) => FramePixels::Rgb8(image.raw_data()?),
                (FrameFormat::Rgb16(_), PixelMode::Rgba, 8) => FramePixels::Rgba8(image.raw_data()?),
                (FrameFormat::Rgb16(_), PixelMode::L, 8) => FramePixels::Gray8(image.raw_data()?),
                (FrameFormat::Rgb16(depth), _, _) => {
                    converted = convert_rgb16(py, &image, depth)?;
                    FramePixels::Rgb16(converted.raw_data()?)
                }
            };
            py.detach(|| encoder.push(frame_pixels, index as i64))?;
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

    /// Pack a supported 8-bit raster directly into planar 4:2:0 storage.
    pub fn pack_frame(&mut self, frame: FramePixels<'_>) -> PyResult<()> {
        match frame {
            FramePixels::Ycbcr8(pixels) => self.pack(pixels),
            FramePixels::Rgb8(pixels) => self.pack_rgb8::<3>(pixels),
            FramePixels::Rgba8(pixels) => self.pack_rgb8::<4>(pixels),
            FramePixels::Gray8(pixels) => self.pack_gray8(pixels),
            FramePixels::Rgb16(_) => Err(PyValueError::new_err("16-bit RGB frames require a wide-depth encoder")),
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

    fn pack_rgb8<const CHANNELS: usize>(&mut self, pixels: &[u8]) -> PyResult<()> {
        if pixels.len() != self.luma_len * CHANNELS {
            return Err(PyValueError::new_err("wrong number of pixels for video frame"));
        }
        let width = self.width;
        let [y, cb, cr] = self.planes_mut();
        pack::pack_rgb8::<CHANNELS>(pixels, width, y, cb, cr);
        Ok(())
    }
}

impl Yuv420<u16> {
    /// Pack a supported raster directly into `depth`-bit planar 4:2:0 storage.
    pub fn pack_frame(&mut self, frame: FramePixels<'_>, depth: u8) -> PyResult<()> {
        match frame {
            FramePixels::Rgb16(pixels) => self.pack_rgb(pixels, depth),
            FramePixels::Rgb8(pixels) => self.pack_rgb8::<3>(pixels, depth),
            FramePixels::Rgba8(pixels) => self.pack_rgb8::<4>(pixels, depth),
            FramePixels::Gray8(pixels) => self.pack_gray8(pixels, depth),
            FramePixels::Ycbcr8(_) => Err(PyValueError::new_err("8-bit YCbCr frames are not supported directly by wide-depth packing")),
        }
    }

    /// Convert packed little-endian RGB samples to full-range BT.601 4:2:0.
    pub fn pack_rgb(&mut self, pixels: &[u8], depth: u8) -> PyResult<()> {
        if pixels.len() != self.luma_len * 6 {
            return Err(PyValueError::new_err("wrong number of pixels for video frame"));
        }
        let width = self.width;
        let [y, cb, cr] = self.planes_mut();
        pack::pack_rgb16(pixels, width, depth, y, cb, cr);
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
