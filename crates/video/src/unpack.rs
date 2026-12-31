use std::mem::MaybeUninit;
use std::simd::cmp::SimdOrd;
use std::simd::num::{SimdInt, SimdUint};
use std::simd::{Simd, ToBytes, simd_swizzle};

use blanket_codec_common::{CodecErrorKind, validate_dimensions};
use blanket_core::{Image, PixelMode};
use blanket_kernels::parallel::{chunks_mut_above, min_parallel_bytes};
use blanket_kernels::pixels::interleave_rgb;
use pyo3::prelude::*;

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
    ///
    /// Unspecified and reserved codes select a matrix from the frame size.
    /// Known codes without an implementation return an error.
    pub fn from_cicp(code: i32, width: u32, height: u32) -> PyResult<Self> {
        Ok(match code {
            0 => Self::Identity,
            1 => Self::Bt709,
            4 => Self::Fcc,
            5 | 6 => Self::Bt601,
            7 => Self::Smpte240,
            9 | 10 => Self::Bt2020,
            8 | 11..=17 => {
                return Err(CodecErrorKind::Unsupported.into_pyerr(format!("unsupported video matrix coefficients: {code}"), Some("MP4"), "decode"));
            }
            _ if width >= 1280 || height >= 720 => Self::Bt709,
            _ => Self::Bt601,
        })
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

/// Decoder storage with initialized samples and possibly uninitialized row padding.
#[derive(Clone, Copy, Debug, Default)]
pub struct Plane<'a> {
    data: &'a [MaybeUninit<u8>],
    stride: usize,
    row_bytes: usize,
}

impl Plane<'_> {
    fn row(&self, index: usize) -> &[u8] {
        let start = index.checked_mul(self.stride).expect("validated plane row");
        let row = &self.data[start..][..self.row_bytes];
        // SAFETY: borrow_plane guarantees initialization only within each visible row.
        unsafe { row.assume_init_ref() }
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
    pub planes: [Plane<'a>; 3],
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
    validate_plane(frame.planes[0], w, h, sample_bytes)?;
    if frame.chroma != ChromaFormat::Mono {
        validate_plane(frame.planes[1], cw, ch, sample_bytes)?;
        validate_plane(frame.planes[2], cw, ch, sample_bytes)?;
    }

    let channels = sample_bytes * 3;
    let mut rgb = blanket_core::buffers::reserved_buffer((width, height), channels)?;
    let len = w * h * channels;
    let output = &mut rgb.spare_capacity_mut()[..len];
    let identity = frame.chroma == ChromaFormat::Yuv444 && frame.matrix == ColorMatrix::Identity;
    let subsampled = matches!(frame.chroma, ChromaFormat::Yuv420 | ChromaFormat::Yuv422);
    if frame.bit_depth == 8 {
        let coeffs = CoeffsI32::new(frame.matrix, frame.full_range);
        if frame.chroma == ChromaFormat::Yuv420 {
            process_420(frame, output, coeffs);
        } else {
            let convert = if subsampled { convert_8::<true> } else { convert_8::<false> };
            process_rows(frame, output, sample_bytes, |rows, dst| convert(coeffs, identity, rows, dst));
        }
    } else {
        let coeffs = CoeffsI64::new(frame.matrix, frame.full_range, frame.bit_depth);
        let convert = if subsampled { convert_wide::<true> } else { convert_wide::<false> };
        process_rows(frame, output, sample_bytes, |rows, dst| convert(coeffs, identity, rows, dst));
    }
    // SAFETY: Conversion writes all three channels of every pixel, including row tails.
    unsafe { rgb.set_len(len) };
    let format = Some("MP4".into());
    if frame.bit_depth == 8 {
        Image::from_pixels(width, height, PixelMode::Rgb, rgb, format)
    } else {
        Image::from_sample_bytes(width, height, PixelMode::Rgb, rgb, 16, format)
    }
}

/// Borrow the visible extent of a native plane, excluding final row padding.
///
/// # Safety
/// The owner must keep one allocation covering the strided plane alive and
/// immutable for the borrow. Only the visible samples must be initialized.
pub unsafe fn borrow_plane<T: ?Sized>(
    _owner: &T, ptr: *const u8, stride: usize, width: usize, height: usize, sample_bytes: usize,
) -> PyResult<Plane<'_>> {
    if ptr.is_null() || width == 0 || !matches!(sample_bytes, 1 | 2) {
        return Err(corrupt_error("invalid decoded video plane"));
    }
    let len = plane_len(stride, width, height, sample_bytes)?;
    // SAFETY: The allocation covers the final sample. Padding stays untyped.
    let data = unsafe { std::slice::from_raw_parts(ptr.cast::<MaybeUninit<u8>>(), len) };
    Ok(Plane { data, stride, row_bytes: width * sample_bytes })
}

fn plane_len(stride: usize, width: usize, height: usize, sample_bytes: usize) -> PyResult<usize> {
    let row_bytes = width.checked_mul(sample_bytes).ok_or_else(|| corrupt_error("plane width overflow"))?;
    if stride < row_bytes {
        return Err(corrupt_error("decoded plane stride is smaller than row width"));
    }
    height
        .checked_sub(1)
        .and_then(|rows| rows.checked_mul(stride))
        .and_then(|prefix| prefix.checked_add(row_bytes))
        .filter(|&len| len <= isize::MAX as usize)
        .ok_or_else(|| corrupt_error("decoded plane size overflow"))
}

fn validate_plane(plane: Plane<'_>, width: usize, height: usize, sample_bytes: usize) -> PyResult<()> {
    let min_bytes = plane_len(plane.stride, width, height, sample_bytes)?;
    if plane.row_bytes < width * sample_bytes || plane.data.len() < min_bytes {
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

const ROWS_PER_BAND: usize = 16;

fn process_rows(frame: &YuvFrame<'_>, rgb: &mut [MaybeUninit<u8>], sample_bytes: usize, convert: impl Fn([&[u8]; 3], &mut [MaybeUninit<u8>]) + Sync) {
    let width = frame.width as usize;
    let row_bytes = width * 3 * sample_bytes;
    let chroma_width = match frame.chroma {
        ChromaFormat::Mono => 0,
        ChromaFormat::Yuv420 | ChromaFormat::Yuv422 => width.div_ceil(2),
        ChromaFormat::Yuv444 => width,
    };
    let row = |plane: usize, index: usize, samples: usize| &frame.planes[plane].row(index)[..samples * sample_bytes];
    chunks_mut_above(rgb, row_bytes.saturating_mul(ROWS_PER_BAND), min_parallel_bytes(), |band, dst| {
        for (index, dst) in dst.chunks_exact_mut(row_bytes).enumerate() {
            let y = band * ROWS_PER_BAND + index;
            let c = if frame.chroma == ChromaFormat::Yuv420 { y / 2 } else { y };
            let [cb, cr] = if chroma_width == 0 { [&[][..]; 2] } else { [row(1, c, chroma_width), row(2, c, chroma_width)] };
            convert([row(0, y, width), cb, cr], dst);
        }
    });
}

type Lanes = Simd<i32, 16>;

#[inline(always)]
fn duplicate<T: std::simd::SimdElement>(values: Simd<T, 8>) -> Simd<T, 16> {
    simd_swizzle!(values, [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7])
}

fn process_420(frame: &YuvFrame<'_>, rgb: &mut [MaybeUninit<u8>], coeffs: CoeffsI32) {
    let width = frame.width as usize;
    let row_bytes = width * 3;
    let convert = if frame.full_range { convert_420_pair::<true> } else { convert_420_pair::<false> };
    chunks_mut_above(rgb, row_bytes.saturating_mul(ROWS_PER_BAND), min_parallel_bytes(), |band, dst| {
        for (index, pair) in dst.chunks_mut(row_bytes * 2).enumerate() {
            let y = band * ROWS_PER_BAND + index * 2;
            let luma = |row: usize| &frame.planes[0].row(row)[..width];
            let [cb, cr] = [1, 2].map(|p| &frame.planes[p].row(y / 2)[..width.div_ceil(2)]);
            let (top, bottom) = pair.split_at_mut(row_bytes);
            if bottom.is_empty() {
                convert_8::<true>(coeffs, false, [luma(y), cb, cr], top);
            } else {
                convert(coeffs, [luma(y), luma(y + 1)], cb, cr, [top, bottom]);
            }
        }
    });
}

#[inline(always)]
fn store_rgb(out: &mut [MaybeUninit<u8>; 48], rgb: [Simd<u8, 16>; 3]) {
    for (dst, samples) in out.as_chunks_mut::<16>().0.iter_mut().zip(interleave_rgb(rgb)) {
        dst.write_copy_of_slice(&samples.to_array());
    }
}

fn convert_420_pair<const FULL: bool>(c: CoeffsI32, [y0, y1]: [&[u8]; 2], cb: &[u8], cr: &[u8], [top, bottom]: [&mut [MaybeUninit<u8>]; 2]) {
    let (top, tail0) = top.as_chunks_mut::<48>();
    let (bottom, tail1) = bottom.as_chunks_mut::<48>();
    let done = top.len() * 16;
    for (i, (a, b)) in top.iter_mut().zip(bottom).enumerate() {
        let x = i * 16;
        let center = |p: &[u8]| Simd::<u8, 8>::from_slice(&p[x / 2..]).cast::<i32>() - Simd::splat(c.c_offset);
        let (u, v) = (center(cb), center(cr));
        let offsets = [Simd::splat(c.cr_r) * v, Simd::splat(c.cb_g) * u + Simd::splat(c.cr_g) * v, Simd::splat(c.cb_b) * u];
        // Full-range luma is integral, so round each shared chroma term just once.
        if FULL {
            let delta = offsets.map(|d| duplicate(((d + Simd::splat(CoeffsI32::HALF)) >> CoeffsI32::SHIFT as i32).cast::<i16>()));
            for (row, out) in [(y0, a), (y1, b)] {
                let y = Simd::<u8, 16>::from_slice(&row[x..]).cast::<i16>();
                store_rgb(out, delta.map(|d| (y + d).simd_clamp(Simd::splat(0), Simd::splat(255)).cast()));
            }
        } else {
            let delta = offsets.map(duplicate);
            for (row, out) in [(y0, a), (y1, b)] {
                let y = Simd::<u8, 16>::from_slice(&row[x..]).cast::<i32>();
                let yy = y * Lanes::splat(c.cy) + Lanes::splat(CoeffsI32::HALF - c.cy * c.y_offset);
                store_rgb(
                    out,
                    delta.map(|d| {
                        let value = ((yy + d) >> CoeffsI32::SHIFT as i32).cast::<i16>();
                        value.simd_clamp(Simd::splat(0), Simd::splat(255)).cast()
                    }),
                );
            }
        }
    }
    for (row, tail) in [(y0, tail0), (y1, tail1)] {
        for (i, out) in tail.as_chunks_mut::<3>().0.iter_mut().enumerate() {
            let x = done + i;
            out.write_copy_of_slice(&c.rgb(row[x].into(), cb[x / 2].into(), cr[x / 2].into()));
        }
    }
}

fn convert_8<const SUBSAMPLED: bool>(coeffs: CoeffsI32, identity: bool, [y, cb, cr]: [&[u8]; 3], dst: &mut [MaybeUninit<u8>]) {
    let scale = |v| Lanes::splat(coeffs.cy) * (v - Lanes::splat(coeffs.y_offset)) + Lanes::splat(CoeffsI32::HALF);
    let narrow = |v: Lanes| (v >> CoeffsI32::SHIFT as i32).simd_clamp(Lanes::splat(0), Lanes::splat(255)).cast::<u8>();
    let load_chroma = |plane: &[u8], x| {
        if SUBSAMPLED { duplicate(Simd::<u8, 8>::from_slice(&plane[x / 2..])).cast() } else { Simd::<u8, 16>::from_slice(&plane[x..]).cast() }
    };
    let (blocks, tail) = dst.as_chunks_mut::<48>();
    let done = blocks.len() * 16;
    for (i, out) in blocks.iter_mut().enumerate() {
        let x = i * 16;
        let yy = scale(Simd::<u8, 16>::from_slice(&y[x..]).cast());
        let rgb = if cb.is_empty() {
            [narrow(yy); 3]
        } else {
            let u = load_chroma(cb, x);
            let v = load_chroma(cr, x);
            if identity {
                [narrow(scale(v)), narrow(yy), narrow(scale(u))]
            } else {
                let u = u - Lanes::splat(coeffs.c_offset);
                let v = v - Lanes::splat(coeffs.c_offset);
                [
                    narrow(yy + Lanes::splat(coeffs.cr_r) * v),
                    narrow(yy + Lanes::splat(coeffs.cb_g) * u + Lanes::splat(coeffs.cr_g) * v),
                    narrow(yy + Lanes::splat(coeffs.cb_b) * u),
                ]
            }
        };
        store_rgb(out, rgb);
    }
    let single = |v| ((coeffs.cy * (i32::from(v) - coeffs.y_offset) + CoeffsI32::HALF) >> CoeffsI32::SHIFT).clamp(0, 255) as u8;
    for (x, (&y, out)) in y[done..].iter().zip(tail.as_chunks_mut::<3>().0).enumerate() {
        let cx = (done + x) >> usize::from(SUBSAMPLED);
        let rgb = if cb.is_empty() {
            [single(y); 3]
        } else if identity {
            [single(cr[cx]), single(y), single(cb[cx])]
        } else {
            coeffs.rgb(i32::from(y), i32::from(cb[cx]), i32::from(cr[cx]))
        };
        out.write_copy_of_slice(&rgb);
    }
}

// Split the fixed-point weights so the products fit in i32 SIMD lanes.
// Even a 16-bit luma and both centered chroma samples contribute at most
// (65535 + 32768 + 32768) * (2^14 - 1) to the low accumulator.
const WEIGHT_SPLIT: u32 = 14;

#[derive(Clone, Copy)]
struct WideWeight {
    hi: Lanes,
    lo: Lanes,
}

impl WideWeight {
    fn new(weight: i64) -> Self {
        Self { hi: Lanes::splat((weight >> WEIGHT_SPLIT) as i32), lo: Lanes::splat((weight & ((1 << WEIGHT_SPLIT) - 1)) as i32) }
    }

    #[inline(always)]
    fn mul(self, samples: Lanes) -> Self {
        Self { hi: self.hi * samples, lo: self.lo * samples }
    }

    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        Self { hi: self.hi + rhs.hi, lo: self.lo + rhs.lo }
    }

    #[inline(always)]
    fn rounded(self) -> Simd<u16, 16> {
        let hi = self.hi + (self.lo >> WEIGHT_SPLIT as i32) + Lanes::splat((CoeffsI64::HALF >> WEIGHT_SPLIT) as i32);
        (hi >> (CoeffsI64::SHIFT - WEIGHT_SPLIT) as i32).simd_clamp(Lanes::splat(0), Lanes::splat(65535)).cast()
    }
}

fn convert_wide<const SUBSAMPLED: bool>(coeffs: CoeffsI64, identity: bool, [y, cb, cr]: [&[u8]; 3], dst: &mut [MaybeUninit<u8>]) {
    let cy = WideWeight::new(coeffs.cy);
    let cr_r = WideWeight::new(coeffs.cr_r);
    let cb_g = WideWeight::new(coeffs.cb_g);
    let cr_g = WideWeight::new(coeffs.cr_g);
    let cb_b = WideWeight::new(coeffs.cb_b);
    let max = Lanes::splat(coeffs.max_in as i32);
    let scale = |v: Lanes| cy.mul(v.simd_min(max) - Lanes::splat(coeffs.y_offset as i32));
    let center = |v: Lanes| v.simd_min(max) - Lanes::splat(coeffs.c_offset as i32);
    let load = |plane: &[u8], x| Simd::<u16, 16>::from_ne_bytes(Simd::<u8, 32>::from_slice(&plane[x * 2..])).cast::<i32>();
    let load_chroma = |plane: &[u8], x| {
        if SUBSAMPLED { duplicate(Simd::<u16, 8>::from_ne_bytes(Simd::<u8, 16>::from_slice(&plane[x..]))).cast() } else { load(plane, x) }
    };
    let (blocks, tail) = dst.as_chunks_mut::<96>();
    let done = blocks.len() * 16;
    for (i, out) in blocks.iter_mut().enumerate() {
        let x = i * 16;
        let yy = scale(load(y, x));
        let rgb = if cb.is_empty() {
            [yy.rounded(); 3]
        } else {
            let u = load_chroma(cb, x);
            let v = load_chroma(cr, x);
            if identity {
                [scale(v).rounded(), yy.rounded(), scale(u).rounded()]
            } else {
                let (u, v) = (center(u), center(v));
                [yy.add(cr_r.mul(v)).rounded(), yy.add(cb_g.mul(u)).add(cr_g.mul(v)).rounded(), yy.add(cb_b.mul(u)).rounded()]
            }
        };
        for (dst, samples) in out.as_chunks_mut::<32>().0.iter_mut().zip(interleave_rgb(rgb)) {
            dst.write_copy_of_slice(&samples.to_le_bytes().to_array());
        }
    }
    let single = |v| {
        let v = i64::from(v).min(coeffs.max_in);
        ((coeffs.cy * (v - coeffs.y_offset) + CoeffsI64::HALF) >> CoeffsI64::SHIFT).clamp(0, 65535) as u16
    };
    let read = |plane: &[u8], x| u16::from_ne_bytes(plane.as_chunks::<2>().0[x]);
    for (x, out) in tail.as_chunks_mut::<6>().0.iter_mut().enumerate() {
        let x = x + done;
        let cx = x >> usize::from(SUBSAMPLED);
        let y = read(y, x);
        let rgb = if cb.is_empty() {
            [single(y); 3]
        } else if identity {
            [single(read(cr, cx)), single(y), single(read(cb, cx))]
        } else {
            coeffs.rgb(y, read(cb, cx), read(cr, cx))
        };
        for (dst, sample) in out.as_chunks_mut::<2>().0.iter_mut().zip(rgb) {
            dst.write_copy_of_slice(&sample.to_le_bytes());
        }
    }
}

fn corrupt_error(message: &str) -> PyErr {
    CodecErrorKind::Corrupt.into_pyerr(message.to_owned(), Some("MP4"), "decode")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_plane(data: &[u8], stride: usize, row_bytes: usize, height: usize) -> Plane<'_> {
        assert!(plane_len(stride, row_bytes, height, 1).unwrap() <= data.len());
        // SAFETY: The initialized slice covers all visible rows.
        unsafe { borrow_plane(data, data.as_ptr(), stride, row_bytes, height, 1) }.unwrap()
    }

    #[test]
    fn native_plane_excludes_uninitialized_padding() {
        Python::initialize();
        let mut data = [MaybeUninit::<u8>::uninit(); 14];
        data[..6].write_copy_of_slice(&[1; 6]);
        data[8..].write_copy_of_slice(&[2; 6]);
        // SAFETY: Both six-byte rows are initialized and live for the borrow.
        let plane = unsafe { borrow_plane(&data, data.as_ptr().cast(), 8, 3, 2, 2) }.unwrap();
        assert_eq!(plane.row(0), &[1; 6]);
        assert_eq!(plane.row(1), &[2; 6]);
        assert!(validate_plane(plane, 4, 1, 2).is_err());
        assert!(validate_plane(plane, 3, 3, 2).is_err());
        assert!(plane_len(5, 3, 2, 2).is_err());
        assert!(plane_len(usize::MAX, 1, 2, 1).is_err());
        assert!(plane_len(isize::MAX as usize, 1, 2, 1).is_err());
    }

    #[test]
    fn planar_simd_matches_scalar_with_padding_and_odd_sizes() {
        Python::initialize();
        for depth in [8, 10, 12, 16] {
            let bytes = if depth == 8 { 1 } else { 2 };
            let max = (1_u32 << depth) - 1;
            for width in [15_usize, 16, 17, 33, 139] {
                for (chroma, matrix) in [
                    (ChromaFormat::Mono, ColorMatrix::Bt601),
                    (ChromaFormat::Yuv420, ColorMatrix::Bt709),
                    (ChromaFormat::Yuv420, ColorMatrix::Bt601),
                    (ChromaFormat::Yuv420, ColorMatrix::Bt2020),
                    (ChromaFormat::Yuv422, ColorMatrix::Bt2020),
                    (ChromaFormat::Yuv444, ColorMatrix::Bt601),
                    (ChromaFormat::Yuv444, ColorMatrix::Identity),
                ] {
                    let height = if depth == 8 && chroma == ChromaFormat::Yuv420 { 19 } else { 5_usize };
                    let sx = if matches!(chroma, ChromaFormat::Yuv420 | ChromaFormat::Yuv422) { 2 } else { 1 };
                    let sy = if chroma == ChromaFormat::Yuv420 { 2 } else { 1 };
                    let sizes = [(width, height), (width.div_ceil(sx), height.div_ceil(sy)), (width.div_ceil(sx), height.div_ceil(sy))];
                    let strides = sizes.map(|(w, _)| w * bytes + 3);
                    let planes = std::array::from_fn::<_, 3, _>(|plane| {
                        let (w, h) = sizes[plane];
                        let mut data = vec![0xdd; 1 + (h - 1) * strides[plane] + w * bytes];
                        for y in 0..h {
                            for x in 0..w {
                                let v = match (x + y + plane) % 5 {
                                    0 => 0,
                                    1 => max,
                                    2 if bytes == 2 => u32::from(u16::MAX),
                                    _ => (x as u32 * 613 + y as u32 * 1091 + plane as u32 * 877) & max,
                                };
                                let offset = 1 + y * strides[plane] + x * bytes;
                                if bytes == 1 {
                                    data[offset] = v as u8;
                                } else {
                                    data[offset..offset + 2].copy_from_slice(&(v as u16).to_ne_bytes());
                                }
                            }
                        }
                        data
                    });
                    let sample = |plane: usize, x: usize, y: usize| {
                        let offset = 1 + y * strides[plane] + x * bytes;
                        if bytes == 1 {
                            u16::from(planes[plane][offset])
                        } else {
                            u16::from_ne_bytes([planes[plane][offset], planes[plane][offset + 1]])
                        }
                    };
                    for full_range in [false, true] {
                        let image = yuv_to_rgb_image(&YuvFrame {
                            width: width as u32,
                            height: height as u32,
                            bit_depth: depth,
                            chroma,
                            full_range,
                            matrix,
                            planes: std::array::from_fn(|i| test_plane(&planes[i][1..], strides[i], sizes[i].0 * bytes, sizes[i].1)),
                        })
                        .unwrap();
                        let data = image.raw_data().unwrap();
                        for (i, out) in data.chunks_exact(bytes * 3).enumerate() {
                            let (x, y) = (i % width, i / width);
                            let luma = sample(0, x, y);
                            let cb = sample(1, x / sx, y / sy);
                            let cr = sample(2, x / sx, y / sy);
                            let expected = if depth == 8 {
                                let c = CoeffsI32::new(matrix, full_range);
                                let gray = |v| ((c.cy * (i32::from(v) - c.y_offset) + CoeffsI32::HALF) >> CoeffsI32::SHIFT).clamp(0, 255) as u8;
                                match chroma {
                                    ChromaFormat::Mono => [gray(luma); 3],
                                    _ if matrix == ColorMatrix::Identity => [gray(cr), gray(luma), gray(cb)],
                                    _ => c.rgb(i32::from(luma), i32::from(cb), i32::from(cr)),
                                }
                                .map(u16::from)
                            } else {
                                let c = CoeffsI64::new(matrix, full_range, depth);
                                let gray = |v| {
                                    let v = i64::from(v).min(c.max_in);
                                    ((c.cy * (v - c.y_offset) + CoeffsI64::HALF) >> CoeffsI64::SHIFT).clamp(0, 65535) as u16
                                };
                                match chroma {
                                    ChromaFormat::Mono => [gray(luma); 3],
                                    _ if matrix == ColorMatrix::Identity => [gray(cr), gray(luma), gray(cb)],
                                    _ => c.rgb(luma, cb, cr),
                                }
                            };
                            for (channel, value) in out.chunks_exact(bytes).zip(expected) {
                                assert_eq!(
                                    channel,
                                    &value.to_le_bytes()[..bytes],
                                    "{depth}-bit {chroma:?} {matrix:?} full={full_range} at ({x}, {y})"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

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
                planes: [test_plane(&y, width as usize, width as usize, height as usize), test_plane(&cb, cw, cw, ch), test_plane(&cr, cw, cw, ch)],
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
            planes: [test_plane(&y, 8, 8, 2), test_plane(&c, 4, 4, 1), test_plane(&c, 4, 4, 1)],
        })
        .unwrap();
        assert_eq!(image.bit_depth(), 16);
        let raw = image.raw_data().unwrap();
        let sample = u16::from_le_bytes([raw[0], raw[1]]);
        assert!((i32::from(sample) - (513 << 6)).abs() <= 64, "sample={sample}");
    }
}
