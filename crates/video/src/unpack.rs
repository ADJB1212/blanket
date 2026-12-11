use std::simd::Simd;
use std::simd::cmp::SimdOrd;
use std::simd::num::{SimdInt, SimdUint};

use blanket_codec_common::{CodecErrorKind, validate_dimensions};
use blanket_core::{Image, PixelMode};
use blanket_kernels::parallel::{MIN_PARALLEL_BYTES, should_parallel};
use pyo3::prelude::*;
use rayon::prelude::*;

/// Chroma sampling layout of a decoded YCbCr/monochrome frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChromaFormat {
    Mono,
    Yuv420,
    Yuv422,
    Yuv444,
}

/// Matrix coefficients used to convert YCbCr planes to RGB.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColorMatrix {
    Identity,
    Bt709,
    Fcc,
    Bt601,
    Smpte240,
    Bt2020,
}

impl ColorMatrix {
    /// Resolve an ISO/IEC 23091-2 (CICP) matrix coefficient code.
    #[must_use]
    pub fn from_cicp(code: i32, width: u32, height: u32) -> Self {
        match code {
            0 => Self::Identity,
            1 => Self::Bt709,
            4 => Self::Fcc,
            5 | 6 => Self::Bt601,
            7 => Self::Smpte240,
            9 | 10 => Self::Bt2020,
            _ if width >= 1280 || height >= 720 => Self::Bt709,
            _ => Self::Bt601,
        }
    }

    const fn luma_weights(self) -> (f64, f64) {
        match self {
            Self::Bt709 => (0.2126, 0.0722),
            Self::Fcc => (0.30, 0.11),
            Self::Bt601 | Self::Identity => (0.299, 0.114),
            Self::Smpte240 => (0.212, 0.087),
            Self::Bt2020 => (0.2627, 0.0593),
        }
    }
}

/// Borrowed planar frame output from a native video decoder.
#[derive(Debug)]
pub struct YuvFrame<'a> {
    pub width: u32,
    pub height: u32,
    pub bit_depth: u8,
    pub chroma: ChromaFormat,
    pub full_range: bool,
    pub matrix: ColorMatrix,
    pub planes: [&'a [u8]; 3],
    pub strides: [usize; 3],
}

/// Convert decoded YCbCr/monochrome planes into an 8-bit or 16-bit RGB Blanket image.
pub fn yuv_to_rgb_image(frame: &YuvFrame<'_>) -> PyResult<Image> {
    let width = frame.width;
    let height = frame.height;
    if width == 0 || height == 0 {
        return Err(corrupt_error("decoder returned an empty video frame"));
    }
    validate_dimensions(width, height).map_err(|msg| CodecErrorKind::ResourceLimit.into_pyerr(msg, Some("MP4"), "decode"))?;
    if !matches!(frame.bit_depth, 8 | 10 | 12 | 16) {
        return Err(CodecErrorKind::Unsupported.into_pyerr(format!("unsupported video bit depth: {}", frame.bit_depth), Some("MP4"), "decode"));
    }
    let sample_bytes = if frame.bit_depth == 8 { 1 } else { 2 };
    let w = width as usize;
    let h = height as usize;
    let (cw, ch) = match frame.chroma {
        ChromaFormat::Mono => (0, 0),
        ChromaFormat::Yuv420 => (w.div_ceil(2), h.div_ceil(2)),
        ChromaFormat::Yuv422 => (w.div_ceil(2), h),
        ChromaFormat::Yuv444 => (w, h),
    };
    validate_plane(frame.planes[0], frame.strides[0], w, h, sample_bytes)?;
    if frame.chroma != ChromaFormat::Mono {
        validate_plane(frame.planes[1], frame.strides[1], cw, ch, sample_bytes)?;
        validate_plane(frame.planes[2], frame.strides[2], cw, ch, sample_bytes)?;
    }

    let format = Some("MP4".into());
    if frame.bit_depth == 8 {
        let mut rgb = blanket_core::buffers::buffer((width, height), 3)?;
        convert_8(frame, &mut rgb);
        Image::from_pixels(width, height, PixelMode::Rgb, rgb, format)
    } else {
        let mut rgb = blanket_core::buffers::buffer((width, height), 6)?;
        convert_wide(frame, &mut rgb);
        Image::from_sample_bytes(width, height, PixelMode::Rgb, rgb, 16, format)
    }
}

fn validate_plane(plane: &[u8], stride: usize, width: usize, height: usize, sample_bytes: usize) -> PyResult<()> {
    let row_bytes = width.checked_mul(sample_bytes).ok_or_else(|| corrupt_error("plane width overflow"))?;
    if stride < row_bytes {
        return Err(corrupt_error("decoded plane stride is smaller than row width"));
    }
    let min_bytes = height
        .checked_sub(1)
        .and_then(|rows| rows.checked_mul(stride))
        .and_then(|prefix| prefix.checked_add(row_bytes))
        .ok_or_else(|| corrupt_error("decoded plane size overflow"))?;
    if plane.len() < min_bytes {
        return Err(corrupt_error("decoded plane buffer is truncated"));
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct CoeffsI32 {
    y_offset: i32,
    c_offset: i32,
    cy: i32,
    cr_r: i32,
    cb_g: i32,
    cr_g: i32,
    cb_b: i32,
}

impl CoeffsI32 {
    const SHIFT: u32 = 14;
    const HALF: i32 = 1 << (Self::SHIFT - 1);

    fn new(matrix: ColorMatrix, full_range: bool) -> Self {
        let scale = f64::from(1_i32 << Self::SHIFT);
        let (y_offset, y_scale, c_scale) = if full_range { (0, 1.0, 1.0) } else { (16, 255.0 / 219.0, 255.0 / 224.0) };
        let (kr, kb) = matrix.luma_weights();
        let kg = 1.0 - kr - kb;
        let round = |v: f64| (v * scale).round() as i32;
        Self {
            y_offset,
            c_offset: 128,
            cy: round(y_scale),
            cr_r: round(c_scale * 2.0 * (1.0 - kr)),
            cb_g: round(-c_scale * 2.0 * kb * (1.0 - kb) / kg),
            cr_g: round(-c_scale * 2.0 * kr * (1.0 - kr) / kg),
            cb_b: round(c_scale * 2.0 * (1.0 - kb)),
        }
    }

    #[inline(always)]
    fn rgb(&self, y: i32, cb: i32, cr: i32) -> [u8; 3] {
        let yy = self.cy * (y - self.y_offset) + Self::HALF;
        let cb = cb - self.c_offset;
        let cr = cr - self.c_offset;
        let r = ((yy + self.cr_r * cr) >> Self::SHIFT).clamp(0, 255) as u8;
        let g = ((yy + self.cb_g * cb + self.cr_g * cr) >> Self::SHIFT).clamp(0, 255) as u8;
        let b = ((yy + self.cb_b * cb) >> Self::SHIFT).clamp(0, 255) as u8;
        [r, g, b]
    }
}

#[derive(Clone, Copy)]
struct CoeffsI64 {
    y_offset: i64,
    c_offset: i64,
    cy: i64,
    cr_r: i64,
    cb_g: i64,
    cr_g: i64,
    cb_b: i64,
    max_in: i64,
}

impl CoeffsI64 {
    const SHIFT: u32 = 20;
    const HALF: i64 = 1 << (Self::SHIFT - 1);

    fn new(matrix: ColorMatrix, full_range: bool, depth: u8) -> Self {
        let scale = (1_u64 << Self::SHIFT) as f64;
        let max_in = (1_i64 << depth) - 1;
        let depth_shift = u32::from(depth - 8);
        let (y_offset, y_scale, c_scale) = if full_range {
            (0_i64, 65535.0 / max_in as f64, 65535.0 / max_in as f64)
        } else {
            (16_i64 << depth_shift, 65535.0 / ((219_i64 << depth_shift) as f64), 65535.0 / ((224_i64 << depth_shift) as f64))
        };
        let (kr, kb) = matrix.luma_weights();
        let kg = 1.0 - kr - kb;
        let round = |v: f64| (v * scale).round() as i64;
        Self {
            y_offset,
            c_offset: 1_i64 << (depth - 1),
            cy: round(y_scale),
            cr_r: round(c_scale * 2.0 * (1.0 - kr)),
            cb_g: round(-c_scale * 2.0 * kb * (1.0 - kb) / kg),
            cr_g: round(-c_scale * 2.0 * kr * (1.0 - kr) / kg),
            cb_b: round(c_scale * 2.0 * (1.0 - kb)),
            max_in,
        }
    }

    #[inline(always)]
    fn rgb(&self, y: u16, cb: u16, cr: u16) -> [u16; 3] {
        let yy = self.cy * (i64::from(y).min(self.max_in) - self.y_offset) + Self::HALF;
        let cb = i64::from(cb).min(self.max_in) - self.c_offset;
        let cr = i64::from(cr).min(self.max_in) - self.c_offset;
        let r = ((yy + self.cr_r * cr) >> Self::SHIFT).clamp(0, 65535) as u16;
        let g = ((yy + self.cb_g * cb + self.cr_g * cr) >> Self::SHIFT).clamp(0, 65535) as u16;
        let b = ((yy + self.cb_b * cb) >> Self::SHIFT).clamp(0, 65535) as u16;
        [r, g, b]
    }
}

fn convert_8(frame: &YuvFrame<'_>, rgb: &mut [u8]) {
    let w = frame.width as usize;
    let h = frame.height as usize;
    let row_bytes = w * 3;
    let y_plane = frame.planes[0];
    let cb_plane = frame.planes[1];
    let cr_plane = frame.planes[2];
    let [y_stride, cb_stride, cr_stride] = frame.strides;
    let coeffs = CoeffsI32::new(frame.matrix, frame.full_range);

    let process_row = |row_idx: usize, dst: &mut [u8]| {
        let y_row = &y_plane[row_idx * y_stride..row_idx * y_stride + w];
        match frame.chroma {
            ChromaFormat::Mono => {
                for (&y, out) in y_row.iter().zip(dst.as_chunks_mut::<3>().0) {
                    let v = ((coeffs.cy * (i32::from(y) - coeffs.y_offset) + CoeffsI32::HALF) >> CoeffsI32::SHIFT).clamp(0, 255) as u8;
                    *out = [v, v, v];
                }
            }
            ChromaFormat::Yuv444 if frame.matrix == ColorMatrix::Identity => {
                let b_row = &cb_plane[row_idx * cb_stride..row_idx * cb_stride + w];
                let r_row = &cr_plane[row_idx * cr_stride..row_idx * cr_stride + w];
                for (((&g, &b), &r), out) in y_row.iter().zip(b_row).zip(r_row).zip(dst.as_chunks_mut::<3>().0) {
                    let scale = |v: u8| {
                        if frame.full_range {
                            v
                        } else {
                            ((coeffs.cy * (i32::from(v) - coeffs.y_offset) + CoeffsI32::HALF) >> CoeffsI32::SHIFT).clamp(0, 255) as u8
                        }
                    };
                    *out = [scale(r), scale(g), scale(b)];
                }
            }
            ChromaFormat::Yuv420 | ChromaFormat::Yuv422 => {
                let c_row = if frame.chroma == ChromaFormat::Yuv420 { row_idx / 2 } else { row_idx };
                let cw = w.div_ceil(2);
                let cb_row = &cb_plane[c_row * cb_stride..c_row * cb_stride + cw];
                let cr_row = &cr_plane[c_row * cr_stride..c_row * cr_stride + cw];
                convert_420_row_8(&coeffs, y_row, cb_row, cr_row, dst);
            }
            ChromaFormat::Yuv444 => {
                let cb_row = &cb_plane[row_idx * cb_stride..row_idx * cb_stride + w];
                let cr_row = &cr_plane[row_idx * cr_stride..row_idx * cr_stride + w];
                convert_444_row_8(&coeffs, y_row, cb_row, cr_row, dst);
            }
        }
    };

    if should_parallel(rgb.len(), row_bytes * 16, MIN_PARALLEL_BYTES) {
        rgb.par_chunks_exact_mut(row_bytes).enumerate().for_each(|(row_idx, dst)| process_row(row_idx, dst));
    } else {
        for (row_idx, dst) in rgb.chunks_exact_mut(row_bytes).enumerate().take(h) {
            process_row(row_idx, dst);
        }
    }
}

fn convert_420_row_8(coeffs: &CoeffsI32, y_row: &[u8], cb_row: &[u8], cr_row: &[u8], dst: &mut [u8]) {
    let pairs = y_row.len() / 2;
    let simd_pairs = pairs / 8;
    let cy = Simd::<i32, 16>::splat(coeffs.cy);
    let y_off = Simd::<i32, 16>::splat(coeffs.y_offset);
    let c_off = Simd::<i32, 16>::splat(coeffs.c_offset);
    let half = Simd::<i32, 16>::splat(CoeffsI32::HALF);
    let cr_r = Simd::<i32, 16>::splat(coeffs.cr_r);
    let cb_g = Simd::<i32, 16>::splat(coeffs.cb_g);
    let cr_g = Simd::<i32, 16>::splat(coeffs.cr_g);
    let cb_b = Simd::<i32, 16>::splat(coeffs.cb_b);
    let zero = Simd::<i32, 16>::splat(0);
    let max = Simd::<i32, 16>::splat(255);
    let shift = Simd::<i32, 16>::splat(CoeffsI32::SHIFT as i32);

    let (y_chunks, _) = y_row.as_chunks::<16>();
    let (cb_chunks, _) = cb_row.as_chunks::<8>();
    let (cr_chunks, _) = cr_row.as_chunks::<8>();
    let (dst_chunks, _) = dst.as_chunks_mut::<48>();

    for (((y_chunk, cb_chunk), cr_chunk), out_chunk) in y_chunks.iter().zip(cb_chunks).zip(cr_chunks).zip(dst_chunks).take(simd_pairs) {
        let yv = Simd::<u8, 16>::from_array(*y_chunk).cast::<i32>();
        let cb8 = Simd::<u8, 8>::from_array(*cb_chunk);
        let cr8 = Simd::<u8, 8>::from_array(*cr_chunk);
        let cbv = std::simd::simd_swizzle!(cb8, [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7]).cast::<i32>() - c_off;
        let crv = std::simd::simd_swizzle!(cr8, [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7]).cast::<i32>() - c_off;

        let yy = cy * (yv - y_off) + half;
        let r = ((yy + cr_r * crv) >> shift).simd_clamp(zero, max).cast::<u8>().to_array();
        let g = ((yy + cb_g * cbv + cr_g * crv) >> shift).simd_clamp(zero, max).cast::<u8>().to_array();
        let b = ((yy + cb_b * cbv) >> shift).simd_clamp(zero, max).cast::<u8>().to_array();
        for (i, out) in out_chunk.as_chunks_mut::<3>().0.iter_mut().enumerate() {
            *out = [r[i], g[i], b[i]];
        }
    }

    let done = simd_pairs * 16;
    for (x, (&y, out)) in y_row[done..].iter().zip(dst[done * 3..].as_chunks_mut::<3>().0).enumerate() {
        let cx = (done + x) / 2;
        *out = coeffs.rgb(i32::from(y), i32::from(cb_row[cx]), i32::from(cr_row[cx]));
    }
}

fn convert_444_row_8(coeffs: &CoeffsI32, y_row: &[u8], cb_row: &[u8], cr_row: &[u8], dst: &mut [u8]) {
    let simd_chunks = y_row.len() / 16;
    let cy = Simd::<i32, 16>::splat(coeffs.cy);
    let y_off = Simd::<i32, 16>::splat(coeffs.y_offset);
    let c_off = Simd::<i32, 16>::splat(coeffs.c_offset);
    let half = Simd::<i32, 16>::splat(CoeffsI32::HALF);
    let cr_r = Simd::<i32, 16>::splat(coeffs.cr_r);
    let cb_g = Simd::<i32, 16>::splat(coeffs.cb_g);
    let cr_g = Simd::<i32, 16>::splat(coeffs.cr_g);
    let cb_b = Simd::<i32, 16>::splat(coeffs.cb_b);
    let zero = Simd::<i32, 16>::splat(0);
    let max = Simd::<i32, 16>::splat(255);
    let shift = Simd::<i32, 16>::splat(CoeffsI32::SHIFT as i32);

    for (((y_chunk, cb_chunk), cr_chunk), out_chunk) in y_row
        .as_chunks::<16>()
        .0
        .iter()
        .zip(cb_row.as_chunks::<16>().0)
        .zip(cr_row.as_chunks::<16>().0)
        .zip(dst.as_chunks_mut::<48>().0)
        .take(simd_chunks)
    {
        let yv = Simd::<u8, 16>::from_array(*y_chunk).cast::<i32>();
        let cbv = Simd::<u8, 16>::from_array(*cb_chunk).cast::<i32>() - c_off;
        let crv = Simd::<u8, 16>::from_array(*cr_chunk).cast::<i32>() - c_off;
        let yy = cy * (yv - y_off) + half;
        let r = ((yy + cr_r * crv) >> shift).simd_clamp(zero, max).cast::<u8>().to_array();
        let g = ((yy + cb_g * cbv + cr_g * crv) >> shift).simd_clamp(zero, max).cast::<u8>().to_array();
        let b = ((yy + cb_b * cbv) >> shift).simd_clamp(zero, max).cast::<u8>().to_array();
        for (i, out) in out_chunk.as_chunks_mut::<3>().0.iter_mut().enumerate() {
            *out = [r[i], g[i], b[i]];
        }
    }

    let done = simd_chunks * 16;
    for (((&y, &cb), &cr), out) in y_row[done..].iter().zip(&cb_row[done..]).zip(&cr_row[done..]).zip(dst[done * 3..].as_chunks_mut::<3>().0) {
        *out = coeffs.rgb(i32::from(y), i32::from(cb), i32::from(cr));
    }
}

fn convert_wide(frame: &YuvFrame<'_>, rgb: &mut [u8]) {
    let w = frame.width as usize;
    let h = frame.height as usize;
    let row_bytes = w * 6;
    let y_plane = frame.planes[0];
    let cb_plane = frame.planes[1];
    let cr_plane = frame.planes[2];
    let [y_stride, cb_stride, cr_stride] = frame.strides;
    let coeffs = CoeffsI64::new(frame.matrix, frame.full_range, frame.bit_depth);

    let read_u16 = |row: &[u8], idx: usize| -> u16 {
        let base = idx * 2;
        u16::from_ne_bytes([row[base], row[base + 1]])
    };

    let process_row = |row_idx: usize, dst: &mut [u8]| {
        let y_row = &y_plane[row_idx * y_stride..row_idx * y_stride + w * 2];
        match frame.chroma {
            ChromaFormat::Mono => {
                for (x, out) in dst.as_chunks_mut::<6>().0.iter_mut().enumerate() {
                    let y = i64::from(read_u16(y_row, x)).min(coeffs.max_in);
                    let v = ((coeffs.cy * (y - coeffs.y_offset) + CoeffsI64::HALF) >> CoeffsI64::SHIFT).clamp(0, 65535) as u16;
                    let bytes = v.to_le_bytes();
                    out[0..2].copy_from_slice(&bytes);
                    out[2..4].copy_from_slice(&bytes);
                    out[4..6].copy_from_slice(&bytes);
                }
            }
            ChromaFormat::Yuv444 if frame.matrix == ColorMatrix::Identity => {
                let b_row = &cb_plane[row_idx * cb_stride..row_idx * cb_stride + w * 2];
                let r_row = &cr_plane[row_idx * cr_stride..row_idx * cr_stride + w * 2];
                let scale = |sample: u16| -> [u8; 2] {
                    let v = i64::from(sample).min(coeffs.max_in);
                    let scaled = ((coeffs.cy * (v - coeffs.y_offset) + CoeffsI64::HALF) >> CoeffsI64::SHIFT).clamp(0, 65535) as u16;
                    scaled.to_le_bytes()
                };
                for (x, out) in dst.as_chunks_mut::<6>().0.iter_mut().enumerate() {
                    out[0..2].copy_from_slice(&scale(read_u16(r_row, x)));
                    out[2..4].copy_from_slice(&scale(read_u16(y_row, x)));
                    out[4..6].copy_from_slice(&scale(read_u16(b_row, x)));
                }
            }
            ChromaFormat::Yuv420 | ChromaFormat::Yuv422 => {
                let c_row = if frame.chroma == ChromaFormat::Yuv420 { row_idx / 2 } else { row_idx };
                let cw = w.div_ceil(2);
                let cb_row = &cb_plane[c_row * cb_stride..c_row * cb_stride + cw * 2];
                let cr_row = &cr_plane[c_row * cr_stride..c_row * cr_stride + cw * 2];
                for (x, out) in dst.as_chunks_mut::<6>().0.iter_mut().enumerate() {
                    let cx = x / 2;
                    let [r, g, b] = coeffs.rgb(read_u16(y_row, x), read_u16(cb_row, cx), read_u16(cr_row, cx));
                    out[0..2].copy_from_slice(&r.to_le_bytes());
                    out[2..4].copy_from_slice(&g.to_le_bytes());
                    out[4..6].copy_from_slice(&b.to_le_bytes());
                }
            }
            ChromaFormat::Yuv444 => {
                let cb_row = &cb_plane[row_idx * cb_stride..row_idx * cb_stride + w * 2];
                let cr_row = &cr_plane[row_idx * cr_stride..row_idx * cr_stride + w * 2];
                for (x, out) in dst.as_chunks_mut::<6>().0.iter_mut().enumerate() {
                    let [r, g, b] = coeffs.rgb(read_u16(y_row, x), read_u16(cb_row, x), read_u16(cr_row, x));
                    out[0..2].copy_from_slice(&r.to_le_bytes());
                    out[2..4].copy_from_slice(&g.to_le_bytes());
                    out[4..6].copy_from_slice(&b.to_le_bytes());
                }
            }
        }
    };

    if should_parallel(rgb.len(), row_bytes * 16, MIN_PARALLEL_BYTES) {
        rgb.par_chunks_exact_mut(row_bytes).enumerate().for_each(|(row_idx, dst)| process_row(row_idx, dst));
    } else {
        for (row_idx, dst) in rgb.chunks_exact_mut(row_bytes).enumerate().take(h) {
            process_row(row_idx, dst);
        }
    }
}

fn corrupt_error(message: &str) -> PyErr {
    CodecErrorKind::Corrupt.into_pyerr(message.to_owned(), Some("MP4"), "decode")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unpack_8bit_420_matches_packed_bt601_and_handles_odd_widths() {
        Python::initialize();
        for width in [2_u32, 3, 16, 17, 34, 65] {
            let height = 3_u32;
            let cw = (width as usize).div_ceil(2);
            let ch = (height as usize).div_ceil(2);
            let y = vec![76_u8; width as usize * height as usize];
            let cb = vec![84_u8; cw * ch];
            let cr = vec![255_u8; cw * ch];
            let image = yuv_to_rgb_image(&YuvFrame {
                width,
                height,
                bit_depth: 8,
                chroma: ChromaFormat::Yuv420,
                full_range: true,
                matrix: ColorMatrix::Bt601,
                planes: [&y, &cb, &cr],
                strides: [width as usize, cw, cw],
            })
            .unwrap();
            let raw = image.raw_data().unwrap();
            assert_eq!(raw.len(), width as usize * height as usize * 3);
            assert!(raw[0] >= 253 && raw[1] <= 2 && raw[2] <= 2, "width={width}: {:?}", &raw[..3]);
            let last = raw.len() - 3;
            assert_eq!(&raw[last..], &raw[..3]);
        }
    }

    #[test]
    fn unpack_wide_10bit_scales_to_full_16bit_range() {
        Python::initialize();
        let width = 4_u32;
        let height = 2_u32;
        let y: Vec<u8> = [513_u16; 8].iter().flat_map(|v| v.to_ne_bytes()).collect();
        let c: Vec<u8> = [512_u16; 2].iter().flat_map(|v| v.to_ne_bytes()).collect();
        let image = yuv_to_rgb_image(&YuvFrame {
            width,
            height,
            bit_depth: 10,
            chroma: ChromaFormat::Yuv420,
            full_range: true,
            matrix: ColorMatrix::Bt601,
            planes: [&y, &c, &c],
            strides: [8, 4, 4],
        })
        .unwrap();
        assert_eq!(image.bit_depth(), 16);
        let raw = image.raw_data().unwrap();
        let sample = u16::from_le_bytes([raw[0], raw[1]]);
        assert!((i32::from(sample) - (513 << 6)).abs() <= 64, "sample={sample}");
    }
}
