#![feature(default_field_values, portable_simd)]

mod decode;
mod encode;
mod entropy;
mod markers;
pub mod stream;
mod stream_render;

use std::cell::RefCell;

use blanket_codec_common::{DecodeError, SaveOptions, codec_error, validate_dimensions};
use blanket_core::{Image, PixelMode};
use pyo3::exceptions::{PyOSError, PyValueError};
use pyo3::prelude::*;
use turbojpeg::{Colorspace, Compressor, Decompressor, PixelFormat, Subsamp};

thread_local! {
    static JPEG_ENCODER: RefCell<Option<Compressor>> = const { RefCell::new(None) };
}

pub fn inspect(data: &[u8]) -> Result<blanket_codec_common::ImageHeader, String> {
    decode::Decoder::new()?.header(data)
}

/// Validate a complete grayscale baseline interchange stream and its size.
pub fn baseline_grayscale_size(data: &[u8]) -> Result<(u16, u16), DecodeError> {
    markers::baseline_grayscale_size(data)
}

fn with_codec<T, R, E>(cache: &RefCell<Option<T>>, create: impl FnOnce() -> Result<T, E>, run: impl FnOnce(&mut T) -> Result<R, E>) -> Result<R, E> {
    let mut cached = cache.borrow_mut();
    if cached.is_none() {
        *cached = Some(create()?);
    }
    let result = run(cached.as_mut().expect("codec initialized above"));
    if result.is_err() {
        *cached = None;
    }
    result
}

/// Controls for a lossless coefficient transform.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TransformOptions {
    pub method: Option<u8>,
    pub crop: Option<(usize, usize, usize, usize)>,
    pub trim: bool,
    pub preserve_metadata: bool,
}

pub fn transform_jpeg(data: &[u8], options: TransformOptions) -> PyResult<Vec<u8>> {
    use turbojpeg::{Transform, TransformCrop, TransformOp, Transformer};

    let TransformOptions { method, crop, trim, preserve_metadata } = options;
    let op = match method {
        None => TransformOp::None,
        Some(0) => TransformOp::Hflip,
        Some(1) => TransformOp::Vflip,
        Some(2) => TransformOp::Rot270,
        Some(3) => TransformOp::Rot180,
        Some(4) => TransformOp::Rot90,
        Some(5) => TransformOp::Transpose,
        Some(6) => TransformOp::Transverse,
        _ => return Err(PyValueError::new_err("invalid JPEG transform method")),
    };
    let header = Decompressor::new().map_err(codec_error)?.read_header(data).map_err(codec_error)?;
    validate_dimensions(u32::try_from(header.width).map_err(codec_error)?, u32::try_from(header.height).map_err(codec_error)?)
        .map_err(codec_error)?;
    let mut transformer = Transformer::new().map_err(codec_error)?;
    let mut transform = Transform::op(op);
    transform.perfect = !trim;
    transform.trim = trim;
    transform.copy_none = !preserve_metadata;
    transform.progressive = header.is_progressive;
    transform.arithmetic = header.is_arithmetic;
    let cropped;
    let input = if let Some((left, top, right, bottom)) = crop {
        if left >= right || top >= bottom || right > header.width || bottom > header.height {
            return Err(PyValueError::new_err("crop must be a nonempty box inside the JPEG"));
        }
        let (mcu_width, mcu_height) = (header.subsamp.mcu_width(), header.subsamp.mcu_height());
        if !left.is_multiple_of(mcu_width) || !top.is_multiple_of(mcu_height) {
            return Err(PyValueError::new_err(format!("crop origin must align to JPEG MCU boundaries ({mcu_width} x {mcu_height})")));
        }
        let mut crop_transform = transform.clone();
        crop_transform.op = TransformOp::None;
        crop_transform.crop = Some(TransformCrop { x: left, y: top, width: Some(right - left), height: Some(bottom - top) });
        cropped = transformer.transform_to_vec(&crop_transform, data).map_err(codec_error)?;
        if method.is_none() {
            return Ok(cropped);
        }
        cropped.as_slice()
    } else {
        data
    };
    transformer.transform_to_vec(&transform, input).map_err(codec_error)
}

pub fn decode_jpeg(data: &[u8]) -> Result<Image, DecodeError> {
    // Abbreviated streams must not inherit another image's tables.
    decode::Decoder::new()?.decode(data).map_err(DecodeError::from)
}

pub fn decode_scaled(data: &[u8], scale: u32, mode: &str) -> Result<Image, String> {
    let data = markers::combine(data);
    let data = data.as_ref();
    if mode == "YCbCr" {
        let header = inspect(data)?;
        validate_dimensions(header.width, header.height)?;
        let factor = libjpeg_turbo_rs::ScalingFactor::try_new(1, scale).map_err(|error| error.to_string())?;
        let decoded = libjpeg_turbo_rs::Decoder::new(data)
            .map_err(|error| error.to_string())?
            .with_scale(factor)
            .with_output_colorspace(libjpeg_turbo_rs::ColorSpace::YCbCr)
            .decode_image()
            .map_err(|error| error.to_string())?;
        return Image::from_pixels(decoded.width as u32, decoded.height as u32, PixelMode::YCbCr, decoded.data, Some("JPEG".into()))
            .map_err(|error| error.to_string());
    }
    let color = if mode == "L" { decode::OutputColor::Grayscale } else { decode::OutputColor::Original };
    decode::Decoder::new()?.decode_scaled(data, scale, color)
}

#[cfg(test)]
fn decode_jpeg_with(decoder: &mut Decompressor, data: &[u8]) -> Result<Image, String> {
    let header = decoder.read_header(data).map_err(|error| error.to_string())?;
    let width = u32::try_from(header.width).map_err(|error| error.to_string())?;
    let height = u32::try_from(header.height).map_err(|error| error.to_string())?;
    validate_dimensions(width, height)?;

    let (mode, format) = match header.colorspace {
        Colorspace::Gray => (PixelMode::L, PixelFormat::GRAY),
        Colorspace::CMYK | Colorspace::YCCK => (PixelMode::Cmyk, PixelFormat::CMYK),
        Colorspace::RGB | Colorspace::YCbCr => (PixelMode::Rgb, PixelFormat::RGB),
    };
    let pitch = header.width.checked_mul(format.size()).ok_or_else(|| "image dimensions overflow addressable memory".to_owned())?;
    let length = header.height.checked_mul(pitch).ok_or_else(|| "image dimensions overflow addressable memory".to_owned())?;
    let mut pixels = vec![0; length];
    decoder
        .decompress(data, turbojpeg::Image { pixels: pixels.as_mut_slice(), width: header.width, pitch, height: header.height, format })
        .map_err(|error| error.to_string())?;
    if format == PixelFormat::CMYK {
        pixels.iter_mut().for_each(|value| *value = 255 - *value);
    }
    Image::from_pixels(width, height, mode, pixels, Some("JPEG".to_owned())).map_err(|error| error.to_string())
}

/// Entropy coding choices for one JPEG encoding of the same DCT coefficients.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct JpegCoding {
    pub optimize: bool = false,
    pub progressive: bool = false,
}

impl JpegCoding {
    pub const BASELINE: Self = Self { .. };
}

pub fn encode_jpeg(image: &Image, pixels: &[u8], quality: u8) -> PyResult<Vec<u8>> {
    encode_jpeg_coded(image, pixels, quality, JpegCoding::BASELINE)
}

pub fn encode_jpeg_options(image: &Image, pixels: &[u8], options: SaveOptions) -> PyResult<Vec<u8>> {
    let coding = JpegCoding { optimize: options.jpeg_optimize, progressive: options.jpeg_progressive };
    encode_jpeg_configured(image, pixels, options, coding)
}

/// Encode with the normal save's validation, quality, and subsampling, but
/// with the given entropy coding. Quantized coefficients do not depend on the
/// entropy coder, so this equals losslessly transforming the normal save while
/// avoiding a second entropy decode and re-encode of the whole image.
pub fn encode_jpeg_variant(image: &Image, options: SaveOptions, coding: JpegCoding) -> PyResult<Vec<u8>> {
    if image.bit_depth() > 8 {
        image.raw_data()?;
        return Err(PyValueError::new_err(
            "high-bit-depth saving supports HEIF, PNG, TIFF, or JXL; convert to bit_depth=8 explicitly for this format",
        ));
    }
    let coding = JpegCoding { optimize: coding.optimize || options.jpeg_optimize, progressive: coding.progressive || options.jpeg_progressive };
    encode_jpeg_configured(image, image.pixel_data()?, options, coding)
}

fn encode_jpeg_coded(image: &Image, pixels: &[u8], quality: u8, coding: JpegCoding) -> PyResult<Vec<u8>> {
    encode_jpeg_configured(image, pixels, SaveOptions { quality, .. }, coding)
}

fn encode_jpeg_configured(image: &Image, pixels: &[u8], options: SaveOptions, coding: JpegCoding) -> PyResult<Vec<u8>> {
    if pixels.len() != image.pixel_data()?.len() {
        return Err(PyValueError::new_err("invalid JPEG input buffer"));
    }
    let encoded = if !options.jpeg_qtables.is_empty()
        || options.jpeg_smooth != 0
        || options.jpeg_restart_marker_blocks != 0
        || options.jpeg_restart_marker_rows != 0
        || (matches!(image.pixel_mode(), PixelMode::L | PixelMode::Cmyk) && options.jpeg_subsampling > 0)
    {
        encode::configured(image, pixels, options, coding)?
    } else {
        JPEG_ENCODER.with(|cache| {
            with_codec(cache, || Compressor::new().map_err(codec_error), |encoder| encode_jpeg_with(encoder, image, pixels, options, coding))
        })?
    };
    markers::separate(encoded, options.jpeg_streamtype, coding)
}

fn encode_jpeg_with(encoder: &mut Compressor, image: &Image, pixels: &[u8], options: SaveOptions, coding: JpegCoding) -> PyResult<Vec<u8>> {
    if image.pixel_mode() == PixelMode::Rgba {
        return Err(PyOSError::new_err("cannot write mode RGBA as JPEG"));
    }

    let keep_rgb = options.jpeg_keep_rgb && image.pixel_mode() == PixelMode::Rgb;
    if keep_rgb && !matches!(options.jpeg_subsampling, -1 | 0) {
        return Err(PyOSError::new_err("RGB JPEG does not support chroma subsampling"));
    }
    let subsampling = match options.jpeg_subsampling {
        -1 if keep_rgb => Subsamp::None,
        -1 | 2 => Subsamp::Sub2x2,
        0 => Subsamp::None,
        1 => Subsamp::Sub2x1,
        _ => return Err(PyValueError::new_err("subsampling must be -1, 0, 1, or 2")),
    };
    let (format, subsampling) = match image.pixel_mode() {
        PixelMode::L => (PixelFormat::GRAY, Subsamp::Gray),
        // Match the default used by Pillow/libjpeg for RGB JPEG output.
        PixelMode::Rgb | PixelMode::YCbCr => (PixelFormat::RGB, subsampling),
        PixelMode::Cmyk => (PixelFormat::CMYK, Subsamp::None),
        PixelMode::Rgba => unreachable!("RGBA is rejected above"),
        _ => return Err(PyOSError::new_err(format!("cannot write mode {} as JPEG", image.pixel_mode().as_str()))),
    };
    encoder.set_quality(i32::from(options.quality)).map_err(codec_error)?;
    encoder.set_subsamp(subsampling).map_err(codec_error)?;
    encoder.set_optimize(coding.optimize).map_err(codec_error)?;
    encoder.set_progressive(coding.progressive).map_err(codec_error)?;
    encoder
        .set_colorspace(match image.pixel_mode() {
            PixelMode::L => Colorspace::Gray,
            PixelMode::Cmyk => Colorspace::CMYK,
            PixelMode::Rgb if keep_rgb => Colorspace::RGB,
            _ => Colorspace::YCbCr,
        })
        .map_err(codec_error)?;
    if image.pixel_mode() == PixelMode::YCbCr {
        let (width, height) = (image.width() as usize, image.height() as usize);
        let planes = match subsampling {
            Subsamp::Sub2x2 => ycbcr_planes(pixels, width, height),
            _ => ycbcr_horizontal_planes(pixels, width, height, subsampling == Subsamp::Sub2x1),
        };
        let horizontal = if subsampling == Subsamp::None { 1 } else { 2 };
        let chroma = width.div_ceil(horizontal);
        return encoder
            .compress_yuv_planes_to_vec(&turbojpeg::YuvPlanesImage {
                y_plane: &planes.0,
                u_plane: &planes.1,
                v_plane: &planes.2,
                width,
                height,
                y_stride: width.next_multiple_of(horizontal),
                u_stride: chroma,
                v_stride: chroma,
                subsamp: subsampling,
            })
            .map_err(codec_error);
    }
    let inverted;
    let pixels = if image.pixel_mode() == PixelMode::Cmyk {
        // Like Pillow, store inverted Adobe CMYK without a YCCK transform.
        encoder.set_colorspace(Colorspace::CMYK).map_err(codec_error)?;
        inverted = invert_samples(pixels);
        inverted.as_slice()
    } else {
        pixels
    };
    encoder
        .compress_to_vec(turbojpeg::Image {
            pixels,
            width: image.width() as usize,
            pitch: image.width() as usize * format.size(),
            height: image.height() as usize,
            format,
        })
        .map_err(codec_error)
}

fn invert_samples(pixels: &[u8]) -> Vec<u8> {
    use rayon::prelude::*;

    if blanket_core::parallel::should_parallel(pixels.len(), 256 * 1024, 4 * 1024 * 1024) {
        pixels.par_iter().with_min_len(256 * 1024).map(|&sample| 255 - sample).collect()
    } else {
        pixels.iter().map(|&sample| 255 - sample).collect()
    }
}

fn ycbcr_horizontal_planes(pixels: &[u8], width: usize, height: usize, subsample: bool) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let horizontal = if subsample { 2 } else { 1 };
    let y_stride = width.next_multiple_of(horizontal);
    let chroma = width.div_ceil(horizontal);
    let mut y = vec![0; y_stride * height];
    let mut cb = vec![0; chroma * height];
    let mut cr = vec![0; chroma * height];
    if width == 0 {
        return (y, cb, cr);
    }
    for row in 0..height {
        let source = &pixels[row * width * 3..(row + 1) * width * 3];
        for x in 0..y_stride {
            y[row * y_stride + x] = source[x.min(width - 1) * 3];
        }
        for x in 0..chroma {
            let left = x * horizontal * 3;
            let right = (x * horizontal + 1).min(width - 1) * 3;
            let sample = |channel| {
                if subsample {
                    ((u16::from(source[left + channel]) + u16::from(source[right + channel]) + (x as u16 & 1)) >> 1) as u8
                } else {
                    source[left + channel]
                }
            };
            cb[row * chroma + x] = sample(1);
            cr[row * chroma + x] = sample(2);
        }
    }
    (y, cb, cr)
}

/// Planar Y plus 2x2 chroma averaged like libjpeg's h2v2 downsampler, with
/// replicated right and bottom edges. Y is padded to even dimensions.
fn ycbcr_planes(pixels: &[u8], width: usize, height: usize) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    use rayon::prelude::*;
    let y_stride = width.next_multiple_of(2);
    let (cw, ch) = (width.div_ceil(2), height.div_ceil(2));
    let mut y = vec![0; y_stride * ch * 2];
    let mut cb = vec![0; cw * ch];
    let mut cr = vec![0; cw * ch];
    if width == 0 || height == 0 {
        return (y, cb, cr);
    }
    let row = |r: usize| &pixels[r.min(height - 1) * width * 3..(r.min(height - 1) + 1) * width * 3];
    let work = |cy: usize, luma: &mut [u8], cb: &mut [u8], cr: &mut [u8]| {
        let (top, bottom) = (row(cy * 2), row(cy * 2 + 1));
        let (luma0, luma1) = luma.split_at_mut(y_stride);
        let mut x = 0;
        use std::simd::num::SimdUint;
        use std::simd::{Simd, simd_swizzle};

        use blanket_core::pixels::load;
        let bias = Simd::<u16, 8>::from_array([1, 2, 1, 2, 1, 2, 1, 2]);
        while x + 16 <= width {
            let a = load::<3>(&top[x * 3..]);
            let b = load::<3>(&bottom[x * 3..]);
            a[0].copy_to_slice(&mut luma0[x..x + 16]);
            b[0].copy_to_slice(&mut luma1[x..x + 16]);
            let average = |p: Simd<u8, 16>, q: Simd<u8, 16>| {
                let even_p = simd_swizzle!(p, [0, 2, 4, 6, 8, 10, 12, 14]);
                let odd_p = simd_swizzle!(p, [1, 3, 5, 7, 9, 11, 13, 15]);
                let even_q = simd_swizzle!(q, [0, 2, 4, 6, 8, 10, 12, 14]);
                let odd_q = simd_swizzle!(q, [1, 3, 5, 7, 9, 11, 13, 15]);
                ((even_p.cast::<u16>() + odd_p.cast::<u16>() + even_q.cast::<u16>() + odd_q.cast::<u16>() + bias) >> 2).cast::<u8>()
            };
            average(a[1], b[1]).copy_to_slice(&mut cb[x / 2..x / 2 + 8]);
            average(a[2], b[2]).copy_to_slice(&mut cr[x / 2..x / 2 + 8]);
            x += 16;
        }
        for i in x..width {
            luma0[i] = top[i * 3];
            luma1[i] = bottom[i * 3];
        }
        if width < y_stride {
            luma0[width] = luma0[width - 1];
            luma1[width] = luma1[width - 1];
        }
        for cx in x / 2..cw {
            let (l, r) = (cx * 6, (cx * 2 + 1).min(width - 1) * 3);
            let bias = 1 + (cx as u16 & 1);
            let sum = |c: usize| (u16::from(top[l + c]) + u16::from(top[r + c]) + u16::from(bottom[l + c]) + u16::from(bottom[r + c]) + bias) >> 2;
            cb[cx] = sum(1) as u8;
            cr[cx] = sum(2) as u8;
        }
    };
    if blanket_core::parallel::should_parallel(pixels.len(), 64 * 1024, 1024 * 1024) {
        y.par_chunks_mut(y_stride * 2)
            .zip(cb.par_chunks_mut(cw))
            .zip(cr.par_chunks_mut(cw))
            .enumerate()
            .for_each(|(cy, ((luma, cb), cr))| work(cy, luma, cb, cr));
    } else {
        for (cy, ((luma, cb), cr)) in y.chunks_mut(y_stride * 2).zip(cb.chunks_mut(cw)).zip(cr.chunks_mut(cw)).enumerate() {
            work(cy, luma, cb, cr);
        }
    }
    (y, cb, cr)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encoders_reject_mismatched_pixel_buffers_before_processing() {
        Python::initialize();
        let tables = [[16_u16; 64]];
        let options = [
            SaveOptions::default(),
            SaveOptions { jpeg_smooth: 1, ..Default::default() },
            SaveOptions { jpeg_qtables: &tables, ..Default::default() },
            SaveOptions { jpeg_restart_marker_blocks: 1, ..Default::default() },
            SaveOptions { jpeg_restart_marker_rows: 1, ..Default::default() },
        ];
        for mode in [PixelMode::L, PixelMode::Rgb, PixelMode::YCbCr, PixelMode::Cmyk] {
            let length = 2 * mode.channels();
            let image = Image::from_pixels(2, 1, mode, vec![0; length], None).unwrap();
            for length in [0, length - 1, length + 1] {
                for options in options {
                    let error = encode_jpeg_options(&image, &vec![0; length], options).unwrap_err();
                    Python::attach(|py| assert!(error.is_instance_of::<PyValueError>(py)));
                }
            }
        }
    }

    #[test]
    fn horizontal_ycbcr_planes_preserve_samples_rounding_and_edges() {
        let pixels = [1, 2, 3, 4, 5, 6, 7, 8, 9];
        assert_eq!(ycbcr_horizontal_planes(&pixels, 3, 1, false), (vec![1, 4, 7], vec![2, 5, 8], vec![3, 6, 9]));
        assert_eq!(ycbcr_horizontal_planes(&pixels, 3, 1, true), (vec![1, 4, 7, 7], vec![3, 8], vec![4, 9]));
        assert_eq!(ycbcr_horizontal_planes(&pixels[..6], 2, 1, true), (vec![1, 4], vec![3], vec![4]));
        assert_eq!(ycbcr_horizontal_planes(&[], 0, 1, true), (vec![], vec![], vec![]));
    }

    #[test]
    fn reused_codecs_match_fresh_codecs_after_mode_quality_and_error_changes() {
        for mode in [PixelMode::Cmyk, PixelMode::Rgb, PixelMode::L, PixelMode::YCbCr, PixelMode::Rgb] {
            for size in [(1, 1), (17, 9), (257, 65)] {
                let pixels = (0..size.0 * size.1 * mode.channels() as u32).map(|i| (i * 137 + i / 7) as u8).collect();
                let image = Image::from_pixels(size.0, size.1, mode, pixels, None).unwrap();
                for quality in [25, 100, 85] {
                    for coding in [JpegCoding { progressive: true, optimize: true }, JpegCoding::BASELINE] {
                        let actual = encode_jpeg_coded(&image, image.pixel_data().unwrap(), quality, coding).unwrap();
                        let expected = encode_jpeg_with(
                            &mut Compressor::new().unwrap(),
                            &image,
                            image.pixel_data().unwrap(),
                            SaveOptions { quality, .. },
                            coding,
                        )
                        .unwrap();
                        assert_eq!(actual, expected);
                        let expected = decode_jpeg_with(&mut Decompressor::new().unwrap(), &actual).unwrap();
                        let decoded = decode_jpeg(&actual).unwrap();
                        assert_eq!(decoded.size(), expected.size());
                        assert_eq!(decoded.pixel_mode(), expected.pixel_mode());
                        assert_eq!(decoded.raw_data().unwrap(), expected.raw_data().unwrap());
                        assert!(decode_jpeg(&actual[..actual.len() / 2]).is_err());
                        assert_eq!(decode_jpeg(&actual).unwrap().raw_data().unwrap(), expected.raw_data().unwrap());
                    }
                }
                assert!(encode_jpeg(&image, image.pixel_data().unwrap(), 0).is_err());
            }
        }
    }

    #[test]
    fn inversion_preserves_length_and_matches_scalar_across_parallel_threshold() {
        for len in [0, 1, 15, 16, 17, (4 << 20) - 1, (4 << 20) + 3] {
            let source: Vec<u8> = (0..len).map(|i| (i * 73 + i / 7) as u8).collect();
            let output = invert_samples(&source);
            assert_eq!(output.len(), len);
            assert!(output.iter().zip(&source).all(|(&value, &sample)| value == 255 - sample));
        }
    }
}
