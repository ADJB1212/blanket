use std::simd::cmp::SimdOrd;
use std::simd::num::{SimdInt, SimdUint};
use std::simd::{Simd, simd_swizzle};

use blanket_core::pixels::{load, load_sample_bytes};
use blanket_kernels::parallel::{MIN_PARALLEL_BYTES, should_parallel};
use rayon::prelude::*;

const BAND_ROW_PAIRS: usize = 16;

// VVenC accepts 10-bit samples, but uses the same rounded 8-bit conversion
// as AV1 and 8-bit HEVC. Widen only when storing the finished samples.
pub(crate) trait Packed8: Copy + Send {
    fn from_byte(value: u8) -> Self;
    fn luma(src: &[u8], dst: &mut [Self]);

    #[inline]
    fn widen<const N: usize>(values: [u8; N]) -> [Self; N] {
        values.map(Self::from_byte)
    }
}

impl Packed8 for u8 {
    #[inline]
    fn from_byte(value: u8) -> Self {
        value
    }

    fn luma(src: &[u8], dst: &mut [Self]) {
        dst.copy_from_slice(src);
    }
}

impl Packed8 for i16 {
    #[inline]
    fn from_byte(value: u8) -> Self {
        i16::from(value) << 2
    }

    fn luma(src: &[u8], dst: &mut [Self]) {
        let (src, tail) = src.as_chunks::<32>();
        let (dst, rest) = dst.as_chunks_mut::<32>();
        for (src, dst) in src.iter().zip(dst) {
            *dst = (Simd::from_array(*src).cast::<i16>() << 2).to_array();
        }
        for (&src, dst) in tail.iter().zip(rest) {
            *dst = Self::from_byte(src);
        }
    }
}

/// Copy 8-bit grayscale pixels into 4:2:0 planes with neutral chroma.
pub(crate) fn pack_gray8<T: Packed8>(pixels: &[u8], y: &mut [T], cb: &mut [T], cr: &mut [T]) {
    T::luma(pixels, y);
    cb.fill(T::from_byte(128));
    cr.fill(T::from_byte(128));
}

/// Extract 8-bit luma+alpha pixels into 4:2:0 planes with neutral chroma.
pub(crate) fn pack_la8<T: Packed8>(pixels: &[u8], y: &mut [T], cb: &mut [T], cr: &mut [T]) {
    let pack_chunk = |src: &[u8], dst: &mut [T]| {
        let (src_chunks, src_tail) = src.as_chunks::<32>();
        let (dst_chunks, dst_tail) = dst.as_chunks_mut::<16>();
        for (s, d) in src_chunks.iter().zip(dst_chunks.iter_mut()) {
            *d = T::widen(load::<2>(s)[0].to_array());
        }
        for (s, d) in src_tail.as_chunks::<2>().0.iter().zip(dst_tail.iter_mut()) {
            *d = T::from_byte(s[0]);
        }
    };
    if should_parallel(pixels.len(), 64 * 1024 * 2, MIN_PARALLEL_BYTES) {
        let chunk = 64 * 1024;
        pixels.par_chunks(chunk * 2).zip(y.par_chunks_mut(chunk)).for_each(|(s, d)| pack_chunk(s, d));
    } else {
        pack_chunk(pixels, y);
    }
    cb.fill(T::from_byte(128));
    cr.fill(T::from_byte(128));
}

/// Extract 8-bit luma+alpha pixels into `depth`-bit 4:2:0 planes with neutral chroma.
pub(crate) fn pack_la8_to_wide(pixels: &[u8], depth: u8, y: &mut [u16], cb: &mut [u16], cr: &mut [u16]) {
    let target_max = (1_u32 << depth) - 1;
    let center = 1_u16 << (depth - 1);
    let convert_slice = |src: &[u8], dst: &mut [u16]| {
        let (src_chunks, src_tail) = src.as_chunks::<64>();
        let (dst_chunks, dst_tail) = dst.as_chunks_mut::<32>();
        for (s, d) in src_chunks.iter().zip(dst_chunks.iter_mut()) {
            let a = load::<2>(&s[..32])[0];
            let b = load::<2>(&s[32..])[0];
            let wide = simd_swizzle!(
                a,
                b,
                [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31]
            );
            *d = scale_u8_to_u16_32(wide, depth).to_array();
        }
        for (s, d) in src_tail.as_chunks::<2>().0.iter().zip(dst_tail.iter_mut()) {
            *d = ((u32::from(s[0]) * target_max + 127) / 255) as u16;
        }
    };
    if should_parallel(pixels.len(), 64 * 1024 * 2, MIN_PARALLEL_BYTES) {
        let chunk = 64 * 1024;
        pixels.par_chunks(chunk * 2).zip(y.par_chunks_mut(chunk)).for_each(|(s, d)| convert_slice(s, d));
    } else {
        convert_slice(pixels, y);
    }
    cb.fill(center);
    cr.fill(center);
}

#[inline(always)]
fn scale_u8_to_u16_32(v: Simd<u8, 32>, depth: u8) -> Simd<u16, 32> {
    let v16 = v.cast::<u16>();
    match depth {
        10 => {
            // Exact (v * 1023 + 127) / 255 in u16 without division.
            let x = v16 * Simd::splat(3) + Simd::splat(127);
            (v16 << Simd::splat(2)) + ((x + Simd::splat(1) + (x >> Simd::splat(8))) >> Simd::splat(8))
        }
        12 => {
            // Exact (v * 4095 + 127) / 255 in u16 without division.
            let x = v16 * Simd::splat(15) + Simd::splat(127);
            (v16 << Simd::splat(4)) + ((x + Simd::splat(1) + (x >> Simd::splat(8))) >> Simd::splat(8))
        }
        16 => v16 * Simd::splat(257),
        _ => {
            let max_v = Simd::<u32, 32>::splat((1_u32 << depth) - 1);
            ((v.cast::<u32>() * max_v + Simd::splat(127)) / Simd::splat(255)).cast::<u16>()
        }
    }
}

#[inline(always)]
fn rescale_u16_to_u32_16<const SOURCE_MAX: u32, const TARGET_MAX: u32>(v: Simd<u16, 16>) -> Simd<u32, 16> {
    let v = v.cast::<u32>();
    if SOURCE_MAX == TARGET_MAX {
        v
    } else if SOURCE_MAX == 255 && TARGET_MAX == 65535 {
        v * Simd::splat(257)
    } else if SOURCE_MAX == 65535 {
        // Exact (v * TARGET_MAX + 32767) / 65535 without division for TARGET_MAX <= 4095.
        let x = v * Simd::splat(TARGET_MAX) + Simd::splat(32_767);
        (x + Simd::splat(1) + (x >> Simd::splat(16))) >> Simd::splat(16)
    } else {
        (v * Simd::splat(TARGET_MAX) + Simd::splat(SOURCE_MAX / 2)) / Simd::splat(SOURCE_MAX)
    }
}

#[inline(always)]
fn rescale_scalar(value: u16, source_depth: u8, target_depth: u8) -> u16 {
    if source_depth == target_depth {
        return value;
    }
    let source_max = (1_u32 << source_depth) - 1;
    let target_max = (1_u32 << target_depth) - 1;
    ((u32::from(value) * target_max + source_max / 2) / source_max) as u16
}

/// Convert 8-bit grayscale pixels to `depth`-bit 4:2:0 planes with neutral chroma.
pub(crate) fn pack_gray8_to_wide(pixels: &[u8], depth: u8, y: &mut [u16], cb: &mut [u16], cr: &mut [u16]) {
    let target_max = (1_u32 << depth) - 1;
    let center = 1_u16 << (depth - 1);
    let convert_slice = |src: &[u8], dst: &mut [u16]| {
        let (src_chunks, src_tail) = src.as_chunks::<32>();
        let (dst_chunks, dst_tail) = dst.as_chunks_mut::<32>();
        for (s, d) in src_chunks.iter().zip(dst_chunks.iter_mut()) {
            *d = scale_u8_to_u16_32(Simd::from_array(*s), depth).to_array();
        }
        for (&s, d) in src_tail.iter().zip(dst_tail.iter_mut()) {
            *d = ((u32::from(s) * target_max + 127) / 255) as u16;
        }
    };
    if should_parallel(pixels.len(), 64 * 1024, MIN_PARALLEL_BYTES) {
        let chunk = 64 * 1024;
        pixels.par_chunks(chunk).zip(y.par_chunks_mut(chunk)).for_each(|(s, d)| convert_slice(s, d));
    } else {
        convert_slice(pixels, y);
    }
    cb.fill(center);
    cr.fill(center);
}

/// Convert little-endian `source_depth`-bit grayscale pixels to `depth`-bit 4:2:0 planes.
pub(crate) fn pack_gray16_to_wide(pixels: &[u8], source_depth: u8, depth: u8, y: &mut [u16], cb: &mut [u16], cr: &mut [u16]) {
    let center = 1_u16 << (depth - 1);
    if source_depth == depth {
        let copy_slice = |src: &[u8], dst: &mut [u16]| {
            let (src_chunks, src_tail) = src.as_chunks::<32>();
            let (dst_chunks, dst_tail) = dst.as_chunks_mut::<16>();
            for (s, d) in src_chunks.iter().zip(dst_chunks.iter_mut()) {
                *d = load_sample_bytes::<1>(s)[0].to_array();
            }
            for (s, d) in src_tail.as_chunks::<2>().0.iter().zip(dst_tail.iter_mut()) {
                *d = u16::from_le_bytes(*s);
            }
        };
        if should_parallel(pixels.len(), 64 * 1024 * 2, MIN_PARALLEL_BYTES) {
            let chunk = 64 * 1024;
            pixels.par_chunks(chunk * 2).zip(y.par_chunks_mut(chunk)).for_each(|(s, d)| copy_slice(s, d));
        } else {
            copy_slice(pixels, y);
        }
    } else {
        dispatch_rescale_u16(pixels, source_depth, depth, y);
    }
    cb.fill(center);
    cr.fill(center);
}

/// Clip little-endian unsigned 16-bit integer pixels (`I;16`) to 8-bit 4:2:0 planes.
pub(crate) fn pack_integer16_to_8<T: Packed8>(pixels: &[u8], y: &mut [T], cb: &mut [T], cr: &mut [T]) {
    let convert_slice = |src: &[u8], dst: &mut [T]| {
        let (src_chunks, src_tail) = src.as_chunks::<32>();
        let (dst_chunks, dst_tail) = dst.as_chunks_mut::<16>();
        let max = Simd::splat(255_u16);
        for (s, d) in src_chunks.iter().zip(dst_chunks.iter_mut()) {
            let v = load_sample_bytes::<1>(s)[0];
            *d = T::widen(v.simd_min(max).cast::<u8>().to_array());
        }
        for (s, d) in src_tail.as_chunks::<2>().0.iter().zip(dst_tail.iter_mut()) {
            *d = T::from_byte(u16::from_le_bytes(*s).min(255) as u8);
        }
    };
    if should_parallel(pixels.len(), 64 * 1024 * 2, MIN_PARALLEL_BYTES) {
        let chunk = 64 * 1024;
        pixels.par_chunks(chunk * 2).zip(y.par_chunks_mut(chunk)).for_each(|(s, d)| convert_slice(s, d));
    } else {
        convert_slice(pixels, y);
    }
    cb.fill(T::from_byte(128));
    cr.fill(T::from_byte(128));
}

/// Convert little-endian `source_depth`-bit grayscale pixels to 8-bit 4:2:0 planes.
pub(crate) fn pack_gray16_to_8<T: Packed8>(pixels: &[u8], source_depth: u8, y: &mut [T], cb: &mut [T], cr: &mut [T]) {
    fn convert<const SOURCE_MAX: u32, T: Packed8>(pixels: &[u8], y: &mut [T]) {
        let convert_slice = |src: &[u8], dst: &mut [T]| {
            let (src_chunks, src_tail) = src.as_chunks::<32>();
            let (dst_chunks, dst_tail) = dst.as_chunks_mut::<16>();
            for (s, d) in src_chunks.iter().zip(dst_chunks.iter_mut()) {
                let v = load_sample_bytes::<1>(s)[0];
                *d = T::widen(rescale_u16_to_u32_16::<SOURCE_MAX, 255>(v).cast::<u8>().to_array());
            }
            for (s, d) in src_tail.as_chunks::<2>().0.iter().zip(dst_tail.iter_mut()) {
                *d = T::from_byte(((u32::from(u16::from_le_bytes(*s)) * 255 + SOURCE_MAX / 2) / SOURCE_MAX) as u8);
            }
        };
        if should_parallel(pixels.len(), 64 * 1024 * 2, MIN_PARALLEL_BYTES) {
            let chunk = 64 * 1024;
            pixels.par_chunks(chunk * 2).zip(y.par_chunks_mut(chunk)).for_each(|(s, d)| convert_slice(s, d));
        } else {
            convert_slice(pixels, y);
        }
    }
    match source_depth {
        10 => convert::<1023, T>(pixels, y),
        12 => convert::<4095, T>(pixels, y),
        16 => convert::<65535, T>(pixels, y),
        _ => unreachable!("validated sample depth"),
    }
    cb.fill(T::from_byte(128));
    cr.fill(T::from_byte(128));
}

/// Extract little-endian `source_depth`-bit luma+alpha pixels to `depth`-bit 4:2:0 planes.
pub(crate) fn pack_la16_to_wide(pixels: &[u8], source_depth: u8, depth: u8, y: &mut [u16], cb: &mut [u16], cr: &mut [u16]) {
    let center = 1_u16 << (depth - 1);
    let convert_slice = |src: &[u8], dst: &mut [u16]| {
        let (src_chunks, src_tail) = src.as_chunks::<64>();
        let (dst_chunks, dst_tail) = dst.as_chunks_mut::<16>();
        for (s, d) in src_chunks.iter().zip(dst_chunks.iter_mut()) {
            let luma = load_sample_bytes::<2>(s)[0];
            *d = if source_depth == depth { luma.to_array() } else { rescale_simd_depth(luma, source_depth, depth).cast::<u16>().to_array() };
        }
        for (s, d) in src_tail.as_chunks::<4>().0.iter().zip(dst_tail.iter_mut()) {
            let sample = u16::from_le_bytes([s[0], s[1]]);
            *d = rescale_scalar(sample, source_depth, depth);
        }
    };
    if should_parallel(pixels.len(), 64 * 1024 * 4, MIN_PARALLEL_BYTES) {
        let chunk = 64 * 1024;
        pixels.par_chunks(chunk * 4).zip(y.par_chunks_mut(chunk)).for_each(|(s, d)| convert_slice(s, d));
    } else {
        convert_slice(pixels, y);
    }
    cb.fill(center);
    cr.fill(center);
}

/// Extract little-endian `source_depth`-bit luma+alpha pixels to 8-bit 4:2:0 planes.
pub(crate) fn pack_la16_to_8<T: Packed8>(pixels: &[u8], source_depth: u8, y: &mut [T], cb: &mut [T], cr: &mut [T]) {
    let convert_slice = |src: &[u8], dst: &mut [T]| {
        let (src_chunks, src_tail) = src.as_chunks::<64>();
        let (dst_chunks, dst_tail) = dst.as_chunks_mut::<16>();
        for (s, d) in src_chunks.iter().zip(dst_chunks.iter_mut()) {
            let luma = load_sample_bytes::<2>(s)[0];
            *d = T::widen(rescale_simd_depth(luma, source_depth, 8).cast::<u8>().to_array());
        }
        for (s, d) in src_tail.as_chunks::<4>().0.iter().zip(dst_tail.iter_mut()) {
            let sample = u16::from_le_bytes([s[0], s[1]]);
            *d = T::from_byte(rescale_scalar(sample, source_depth, 8) as u8);
        }
    };
    if should_parallel(pixels.len(), 64 * 1024 * 4, MIN_PARALLEL_BYTES) {
        let chunk = 64 * 1024;
        pixels.par_chunks(chunk * 4).zip(y.par_chunks_mut(chunk)).for_each(|(s, d)| convert_slice(s, d));
    } else {
        convert_slice(pixels, y);
    }
    cb.fill(T::from_byte(128));
    cr.fill(T::from_byte(128));
}

fn dispatch_rescale_u16(pixels: &[u8], source_depth: u8, depth: u8, y: &mut [u16]) {
    fn convert<const SOURCE_MAX: u32, const TARGET_MAX: u32>(pixels: &[u8], y: &mut [u16]) {
        let convert_slice = |src: &[u8], dst: &mut [u16]| {
            let (src_chunks, src_tail) = src.as_chunks::<32>();
            let (dst_chunks, dst_tail) = dst.as_chunks_mut::<16>();
            for (s, d) in src_chunks.iter().zip(dst_chunks.iter_mut()) {
                let v = load_sample_bytes::<1>(s)[0];
                *d = rescale_u16_to_u32_16::<SOURCE_MAX, TARGET_MAX>(v).cast::<u16>().to_array();
            }
            for (s, d) in src_tail.as_chunks::<2>().0.iter().zip(dst_tail.iter_mut()) {
                *d = ((u32::from(u16::from_le_bytes(*s)) * TARGET_MAX + SOURCE_MAX / 2) / SOURCE_MAX) as u16;
            }
        };
        if should_parallel(pixels.len(), 64 * 1024 * 2, MIN_PARALLEL_BYTES) {
            let chunk = 64 * 1024;
            pixels.par_chunks(chunk * 2).zip(y.par_chunks_mut(chunk)).for_each(|(s, d)| convert_slice(s, d));
        } else {
            convert_slice(pixels, y);
        }
    }
    match (source_depth, depth) {
        (10, 12) => convert::<1023, 4095>(pixels, y),
        (12, 10) => convert::<4095, 1023>(pixels, y),
        (16, 10) => convert::<65535, 1023>(pixels, y),
        (16, 12) => convert::<65535, 4095>(pixels, y),
        _ => unreachable!("validated sample depths"),
    }
}

#[inline(always)]
fn rescale_simd_depth(v: Simd<u16, 16>, source_depth: u8, target_depth: u8) -> Simd<u32, 16> {
    match (source_depth, target_depth) {
        (s, t) if s == t => v.cast::<u32>(),
        (8, 10) => {
            let x = v * Simd::splat(3) + Simd::splat(127);
            ((v << Simd::splat(2)) + ((x + Simd::splat(1) + (x >> Simd::splat(8))) >> Simd::splat(8))).cast::<u32>()
        }
        (8, 12) => {
            let x = v * Simd::splat(15) + Simd::splat(127);
            ((v << Simd::splat(4)) + ((x + Simd::splat(1) + (x >> Simd::splat(8))) >> Simd::splat(8))).cast::<u32>()
        }
        (8, 16) => (v * Simd::splat(257)).cast::<u32>(),
        (10, 8) => rescale_u16_to_u32_16::<1023, 255>(v),
        (12, 8) => rescale_u16_to_u32_16::<4095, 255>(v),
        (16, 8) => rescale_u16_to_u32_16::<65535, 255>(v),
        (10, 12) => rescale_u16_to_u32_16::<1023, 4095>(v),
        (12, 10) => rescale_u16_to_u32_16::<4095, 1023>(v),
        (16, 10) => rescale_u16_to_u32_16::<65535, 1023>(v),
        (16, 12) => rescale_u16_to_u32_16::<65535, 4095>(v),
        _ => unreachable!("validated sample depths"),
    }
}

/// Pack interleaved 8-bit YCbCr pixels into planar 4:2:0 storage.
pub(crate) fn pack_ycbcr8<T: Packed8>(pixels: &[u8], width: usize, y: &mut [T], cb: &mut [T], cr: &mut [T]) {
    for_each_band(pixels, width * 6, width, y, cb, cr, |src, y_band, cb_band, cr_band| {
        for (((source, luma), cb_row), cr_row) in src
            .chunks_exact(width * 6)
            .zip(y_band.chunks_exact_mut(width * 2))
            .zip(cb_band.chunks_exact_mut(width / 2))
            .zip(cr_band.chunks_exact_mut(width / 2))
        {
            pack_ycbcr8_row_pair(source, width, luma, cb_row, cr_row);
        }
    });
}

/// Convert interleaved 8-bit RGB (`CHANNELS = 3`) or RGBA (`CHANNELS = 4`) to full-range BT.601 4:2:0.
pub(crate) fn pack_rgb8<const CHANNELS: usize, T: Packed8>(pixels: &[u8], width: usize, y: &mut [T], cb: &mut [T], cr: &mut [T]) {
    let row_pair_bytes = width * CHANNELS * 2;
    for_each_band(pixels, row_pair_bytes, width, y, cb, cr, |src, y_band, cb_band, cr_band| {
        for (((source, luma), cb_row), cr_row) in src
            .chunks_exact(row_pair_bytes)
            .zip(y_band.chunks_exact_mut(width * 2))
            .zip(cb_band.chunks_exact_mut(width / 2))
            .zip(cr_band.chunks_exact_mut(width / 2))
        {
            pack_rgb8_row_pair::<CHANNELS, T>(source, width, luma, cb_row, cr_row);
        }
    });
}

/// Convert interleaved 8-bit RGB (`CHANNELS = 3`) or RGBA (`CHANNELS = 4`) to `depth`-bit full-range BT.601 4:2:0.
pub(crate) fn pack_rgb8_to_wide<const CHANNELS: usize>(pixels: &[u8], width: usize, depth: u8, y: &mut [u16], cb: &mut [u16], cr: &mut [u16]) {
    let row_pair_bytes = width * CHANNELS * 2;
    for_each_band(pixels, row_pair_bytes, width, y, cb, cr, |src, y_band, cb_band, cr_band| {
        for (((source, luma), cb_row), cr_row) in src
            .chunks_exact(row_pair_bytes)
            .zip(y_band.chunks_exact_mut(width * 2))
            .zip(cb_band.chunks_exact_mut(width / 2))
            .zip(cr_band.chunks_exact_mut(width / 2))
        {
            pack_rgb8_to_wide_row_pair::<CHANNELS>(source, width, depth, luma, cb_row, cr_row);
        }
    });
}

/// Convert interleaved little-endian `source_depth`-bit RGB (`CHANNELS = 3`) or RGBA (`CHANNELS = 4`)
/// samples to `depth`-bit full-range BT.601 4:2:0.
pub(crate) fn pack_rgb16<const CHANNELS: usize>(
    pixels: &[u8], width: usize, source_depth: u8, depth: u8, y: &mut [u16], cb: &mut [u16], cr: &mut [u16],
) {
    let row_pair_bytes = width * CHANNELS * 4;
    for_each_band(pixels, row_pair_bytes, width, y, cb, cr, |src, y_band, cb_band, cr_band| {
        for (((source, luma), cb_row), cr_row) in src
            .chunks_exact(row_pair_bytes)
            .zip(y_band.chunks_exact_mut(width * 2))
            .zip(cb_band.chunks_exact_mut(width / 2))
            .zip(cr_band.chunks_exact_mut(width / 2))
        {
            if depth <= 12 {
                pack_rgb16_row_pair_i32::<CHANNELS>(source, width, source_depth, depth, luma, cb_row, cr_row);
            } else {
                pack_rgb16_row_pair_i64::<CHANNELS>(source, width, source_depth, depth, luma, cb_row, cr_row);
            }
        }
    });
}

/// Convert interleaved little-endian `source_depth`-bit RGB (`CHANNELS = 3`) or RGBA (`CHANNELS = 4`)
/// samples to 8-bit full-range BT.601 4:2:0.
pub(crate) fn pack_rgb16_to_8<const CHANNELS: usize, T: Packed8>(
    pixels: &[u8], width: usize, source_depth: u8, y: &mut [T], cb: &mut [T], cr: &mut [T],
) {
    let row_pair_bytes = width * CHANNELS * 4;
    for_each_band(pixels, row_pair_bytes, width, y, cb, cr, |src, y_band, cb_band, cr_band| {
        for (((source, luma), cb_row), cr_row) in src
            .chunks_exact(row_pair_bytes)
            .zip(y_band.chunks_exact_mut(width * 2))
            .zip(cb_band.chunks_exact_mut(width / 2))
            .zip(cr_band.chunks_exact_mut(width / 2))
        {
            pack_rgb16_to_8_row_pair::<CHANNELS, T>(source, width, source_depth, luma, cb_row, cr_row);
        }
    });
}

fn for_each_band<T: Send>(
    pixels: &[u8], row_pair_bytes: usize, width: usize, y: &mut [T], cb: &mut [T], cr: &mut [T],
    process: impl Fn(&[u8], &mut [T], &mut [T], &mut [T]) + Sync,
) {
    let src_band = row_pair_bytes * BAND_ROW_PAIRS;
    if should_parallel(pixels.len(), src_band, MIN_PARALLEL_BYTES) {
        let y_band = width * 2 * BAND_ROW_PAIRS;
        let c_band = (width / 2) * BAND_ROW_PAIRS;
        pixels
            .par_chunks(src_band)
            .zip(y.par_chunks_mut(y_band))
            .zip(cb.par_chunks_mut(c_band))
            .zip(cr.par_chunks_mut(c_band))
            .for_each(|(((s, yb), cbb), crb)| process(s, yb, cbb, crb));
    } else {
        process(pixels, y, cb, cr);
    }
}

const fn deinterleave3_ab(channel: usize) -> [usize; 64] {
    let mut idx = [0; 64];
    let mut i = 0;
    while i < 64 {
        let byte = i * 3 + channel;
        idx[i] = if byte < 128 { byte } else { 0 };
        i += 1;
    }
    idx
}

const fn deinterleave3_c(channel: usize) -> [usize; 64] {
    let mut idx = [0; 64];
    let mut i = 0;
    while i < 64 {
        let byte = i * 3 + channel;
        idx[i] = if byte < 128 { i } else { 64 + (byte - 128) };
        i += 1;
    }
    idx
}

const fn deinterleave4_half(channel: usize) -> [usize; 64] {
    let mut idx = [0; 64];
    let mut i = 0;
    while i < 32 {
        idx[i] = i * 4 + channel;
        i += 1;
    }
    idx
}

const JOIN_HALVES: [usize; 64] = {
    let mut idx = [0; 64];
    let mut i = 0;
    while i < 32 {
        idx[i] = i;
        idx[i + 32] = 64 + i;
        i += 1;
    }
    idx
};

const JOIN_32_TO_64: [usize; 64] = {
    let mut idx = [0; 64];
    let mut i = 0;
    while i < 64 {
        idx[i] = i;
        i += 1;
    }
    idx
};

const EVEN_32: [usize; 32] = {
    let mut idx = [0; 32];
    let mut i = 0;
    while i < 32 {
        idx[i] = i * 2;
        i += 1;
    }
    idx
};

const ODD_32: [usize; 32] = {
    let mut idx = [0; 32];
    let mut i = 0;
    while i < 32 {
        idx[i] = i * 2 + 1;
        i += 1;
    }
    idx
};

const LO_32: [usize; 32] = {
    let mut idx = [0; 32];
    let mut i = 0;
    while i < 32 {
        idx[i] = i;
        i += 1;
    }
    idx
};

const HI_32: [usize; 32] = {
    let mut idx = [0; 32];
    let mut i = 0;
    while i < 32 {
        idx[i] = 32 + i;
        i += 1;
    }
    idx
};

const D3_AB0: [usize; 64] = deinterleave3_ab(0);
const D3_AB1: [usize; 64] = deinterleave3_ab(1);
const D3_AB2: [usize; 64] = deinterleave3_ab(2);
const D3_C0: [usize; 64] = deinterleave3_c(0);
const D3_C1: [usize; 64] = deinterleave3_c(1);
const D3_C2: [usize; 64] = deinterleave3_c(2);
const D4_0: [usize; 64] = deinterleave4_half(0);
const D4_1: [usize; 64] = deinterleave4_half(1);
const D4_2: [usize; 64] = deinterleave4_half(2);

#[inline(always)]
fn deinterleave_3x64(chunk: &[u8; 192]) -> (Simd<u8, 64>, Simd<u8, 64>, Simd<u8, 64>) {
    let v0 = Simd::<u8, 64>::from_slice(&chunk[0..64]);
    let v1 = Simd::<u8, 64>::from_slice(&chunk[64..128]);
    let v2 = Simd::<u8, 64>::from_slice(&chunk[128..192]);
    let c0 = simd_swizzle!(simd_swizzle!(v0, v1, D3_AB0), v2, D3_C0);
    let c1 = simd_swizzle!(simd_swizzle!(v0, v1, D3_AB1), v2, D3_C1);
    let c2 = simd_swizzle!(simd_swizzle!(v0, v1, D3_AB2), v2, D3_C2);
    (c0, c1, c2)
}

#[inline(always)]
fn deinterleave_4x64(chunk: &[u8; 256]) -> (Simd<u8, 64>, Simd<u8, 64>, Simd<u8, 64>) {
    let v0 = Simd::<u8, 64>::from_slice(&chunk[0..64]);
    let v1 = Simd::<u8, 64>::from_slice(&chunk[64..128]);
    let v2 = Simd::<u8, 64>::from_slice(&chunk[128..192]);
    let v3 = Simd::<u8, 64>::from_slice(&chunk[192..256]);
    let c0 = simd_swizzle!(simd_swizzle!(v0, v1, D4_0), simd_swizzle!(v2, v3, D4_0), JOIN_HALVES);
    let c1 = simd_swizzle!(simd_swizzle!(v0, v1, D4_1), simd_swizzle!(v2, v3, D4_1), JOIN_HALVES);
    let c2 = simd_swizzle!(simd_swizzle!(v0, v1, D4_2), simd_swizzle!(v2, v3, D4_2), JOIN_HALVES);
    (c0, c1, c2)
}

#[inline(always)]
fn deinterleave_3x16(chunk: &[u8; 48]) -> (Simd<u8, 16>, Simd<u8, 16>, Simd<u8, 16>) {
    let mut padded = [0u8; 64];
    padded[..48].copy_from_slice(chunk);
    let v = Simd::<u8, 64>::from_array(padded);
    (
        simd_swizzle!(v, [0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 36, 39, 42, 45]),
        simd_swizzle!(v, [1, 4, 7, 10, 13, 16, 19, 22, 25, 28, 31, 34, 37, 40, 43, 46]),
        simd_swizzle!(v, [2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35, 38, 41, 44, 47]),
    )
}

#[inline(always)]
fn deinterleave_4x16(chunk: &[u8; 64]) -> (Simd<u8, 16>, Simd<u8, 16>, Simd<u8, 16>) {
    let v = Simd::<u8, 64>::from_array(*chunk);
    (
        simd_swizzle!(v, [0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60]),
        simd_swizzle!(v, [1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 49, 53, 57, 61]),
        simd_swizzle!(v, [2, 6, 10, 14, 18, 22, 26, 30, 34, 38, 42, 46, 50, 54, 58, 62]),
    )
}

#[inline(always)]
fn average_2x2_u8_64(top: Simd<u8, 64>, bot: Simd<u8, 64>) -> [u8; 32] {
    let t_even = simd_swizzle!(top, EVEN_32).cast::<u16>();
    let t_odd = simd_swizzle!(top, ODD_32).cast::<u16>();
    let b_even = simd_swizzle!(bot, EVEN_32).cast::<u16>();
    let b_odd = simd_swizzle!(bot, ODD_32).cast::<u16>();
    let sum = t_even + t_odd + b_even + b_odd + Simd::splat(2);
    (sum >> Simd::splat(2)).cast::<u8>().to_array()
}

#[inline(always)]
fn average_2x2_u8(top: Simd<u8, 16>, bot: Simd<u8, 16>) -> [u8; 8] {
    let t_even = simd_swizzle!(top, [0, 2, 4, 6, 8, 10, 12, 14]).cast::<u16>();
    let t_odd = simd_swizzle!(top, [1, 3, 5, 7, 9, 11, 13, 15]).cast::<u16>();
    let b_even = simd_swizzle!(bot, [0, 2, 4, 6, 8, 10, 12, 14]).cast::<u16>();
    let b_odd = simd_swizzle!(bot, [1, 3, 5, 7, 9, 11, 13, 15]).cast::<u16>();
    let sum = t_even + t_odd + b_even + b_odd + Simd::splat(2);
    (sum >> Simd::splat(2)).cast::<u8>().to_array()
}

fn pack_ycbcr8_row_pair<T: Packed8>(source: &[u8], width: usize, luma: &mut [T], cb_row: &mut [T], cr_row: &mut [T]) {
    let (top, bottom) = source.split_at(width * 3);
    let (y_top, y_bottom) = luma.split_at_mut(width);

    let (top64, top_rem) = top.as_chunks::<192>();
    let (bot64, bot_rem) = bottom.as_chunks::<192>();
    let (yt64, yt_rem) = y_top.as_chunks_mut::<64>();
    let (yb64, yb_rem) = y_bottom.as_chunks_mut::<64>();
    let (cb32, cb_rem) = cb_row.as_chunks_mut::<32>();
    let (cr32, cr_rem) = cr_row.as_chunks_mut::<32>();

    for (((((tc, bc), yt), yb), cbd), crd) in top64.iter().zip(bot64).zip(yt64).zip(yb64).zip(cb32).zip(cr32) {
        let (ty, tcb, tcr) = deinterleave_3x64(tc);
        let (by, bcb, bcr) = deinterleave_3x64(bc);
        *yt = T::widen(ty.to_array());
        *yb = T::widen(by.to_array());
        *cbd = T::widen(average_2x2_u8_64(tcb, bcb));
        *crd = T::widen(average_2x2_u8_64(tcr, bcr));
    }

    let (top_chunks, top_tail) = top_rem.as_chunks::<48>();
    let (bot_chunks, bot_tail) = bot_rem.as_chunks::<48>();
    let (yt_chunks, yt_tail) = yt_rem.as_chunks_mut::<16>();
    let (yb_chunks, yb_tail) = yb_rem.as_chunks_mut::<16>();
    let (cb_chunks, cb_tail) = cb_rem.as_chunks_mut::<8>();
    let (cr_chunks, cr_tail) = cr_rem.as_chunks_mut::<8>();

    for (((((tc, bc), yt), yb), cbd), crd) in top_chunks.iter().zip(bot_chunks).zip(yt_chunks).zip(yb_chunks).zip(cb_chunks).zip(cr_chunks) {
        let (ty, tcb, tcr) = deinterleave_3x16(tc);
        let (by, bcb, bcr) = deinterleave_3x16(bc);
        *yt = T::widen(ty.to_array());
        *yb = T::widen(by.to_array());
        *cbd = T::widen(average_2x2_u8(tcb, bcb));
        *crd = T::widen(average_2x2_u8(tcr, bcr));
    }

    for (((((tc, bc), yt), yb), cbd), crd) in top_tail
        .as_chunks::<6>()
        .0
        .iter()
        .zip(bot_tail.as_chunks::<6>().0)
        .zip(yt_tail.as_chunks_mut::<2>().0)
        .zip(yb_tail.as_chunks_mut::<2>().0)
        .zip(cb_tail)
        .zip(cr_tail)
    {
        yt[0] = T::from_byte(tc[0]);
        yt[1] = T::from_byte(tc[3]);
        yb[0] = T::from_byte(bc[0]);
        yb[1] = T::from_byte(bc[3]);
        *cbd = T::from_byte(((u16::from(tc[1]) + u16::from(tc[4]) + u16::from(bc[1]) + u16::from(bc[4]) + 2) / 4) as u8);
        *crd = T::from_byte(((u16::from(tc[2]) + u16::from(tc[5]) + u16::from(bc[2]) + u16::from(bc[5]) + 2) / 4) as u8);
    }
}

#[inline(always)]
fn bt601_y_u8_32(r: Simd<u8, 32>, g: Simd<u8, 32>, b: Simd<u8, 32>) -> Simd<u8, 32> {
    let (r, g, b) = (r.cast::<u16>(), g.cast::<u16>(), b.cast::<u16>());
    ((r * Simd::splat(77) + g * Simd::splat(150) + b * Simd::splat(29) + Simd::splat(128)) >> Simd::splat(8)).cast::<u8>()
}

#[inline(always)]
fn bt601_y_u8_64(r: Simd<u8, 64>, g: Simd<u8, 64>, b: Simd<u8, 64>) -> [u8; 64] {
    let lo = bt601_y_u8_32(simd_swizzle!(r, LO_32), simd_swizzle!(g, LO_32), simd_swizzle!(b, LO_32));
    let hi = bt601_y_u8_32(simd_swizzle!(r, HI_32), simd_swizzle!(g, HI_32), simd_swizzle!(b, HI_32));
    simd_swizzle!(lo, hi, JOIN_32_TO_64).to_array()
}

#[inline(always)]
fn sum_2x2_u8_to_i32_16(top: Simd<u8, 32>, bot: Simd<u8, 32>) -> Simd<i32, 16> {
    let te = simd_swizzle!(top, [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30]).cast::<u16>();
    let to = simd_swizzle!(top, [1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31]).cast::<u16>();
    let be = simd_swizzle!(bot, [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30]).cast::<u16>();
    let bo = simd_swizzle!(bot, [1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31]).cast::<u16>();
    (te + to + be + bo).cast::<i32>()
}

#[inline(always)]
fn bt601_chroma_from_sums_16(r_sum: Simd<i32, 16>, g_sum: Simd<i32, 16>, b_sum: Simd<i32, 16>) -> (Simd<u8, 16>, Simd<u8, 16>) {
    let cb = (Simd::splat(128)
        + ((r_sum * Simd::splat(-22) + g_sum * Simd::splat(-42) + (b_sum << Simd::splat(6)) + Simd::splat(256)) >> Simd::splat(9)))
    .simd_clamp(Simd::splat(0), Simd::splat(255))
    .cast::<u8>();
    let cr = (Simd::splat(128)
        + (((r_sum << Simd::splat(6)) + g_sum * Simd::splat(-54) + b_sum * Simd::splat(-10) + Simd::splat(256)) >> Simd::splat(9)))
    .simd_clamp(Simd::splat(0), Simd::splat(255))
    .cast::<u8>();
    (cb, cr)
}

#[inline(always)]
fn bt601_chroma_pair_u8_64(
    tr: Simd<u8, 64>, tg: Simd<u8, 64>, tb: Simd<u8, 64>, br: Simd<u8, 64>, bg: Simd<u8, 64>, bb: Simd<u8, 64>,
) -> ([u8; 32], [u8; 32]) {
    let (cb_lo, cr_lo) = bt601_chroma_from_sums_16(
        sum_2x2_u8_to_i32_16(simd_swizzle!(tr, LO_32), simd_swizzle!(br, LO_32)),
        sum_2x2_u8_to_i32_16(simd_swizzle!(tg, LO_32), simd_swizzle!(bg, LO_32)),
        sum_2x2_u8_to_i32_16(simd_swizzle!(tb, LO_32), simd_swizzle!(bb, LO_32)),
    );
    let (cb_hi, cr_hi) = bt601_chroma_from_sums_16(
        sum_2x2_u8_to_i32_16(simd_swizzle!(tr, HI_32), simd_swizzle!(br, HI_32)),
        sum_2x2_u8_to_i32_16(simd_swizzle!(tg, HI_32), simd_swizzle!(bg, HI_32)),
        sum_2x2_u8_to_i32_16(simd_swizzle!(tb, HI_32), simd_swizzle!(bb, HI_32)),
    );
    let join16 = |lo: Simd<u8, 16>, hi: Simd<u8, 16>| -> [u8; 32] {
        simd_swizzle!(lo, hi, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31])
            .to_array()
    };
    (join16(cb_lo, cb_hi), join16(cr_lo, cr_hi))
}

#[inline(always)]
fn bt601_y_u8_16(r: Simd<u8, 16>, g: Simd<u8, 16>, b: Simd<u8, 16>) -> Simd<u8, 16> {
    let (r, g, b) = (r.cast::<u16>(), g.cast::<u16>(), b.cast::<u16>());
    ((r * Simd::splat(77) + g * Simd::splat(150) + b * Simd::splat(29) + Simd::splat(128)) >> Simd::splat(8)).cast::<u8>()
}

#[inline(always)]
fn bt601_chroma_pair_u8_16(
    tr: Simd<u8, 16>, tg: Simd<u8, 16>, tb: Simd<u8, 16>, br: Simd<u8, 16>, bg: Simd<u8, 16>, bb: Simd<u8, 16>,
) -> ([u8; 8], [u8; 8]) {
    let sum_2x2 = |t: Simd<u8, 16>, b: Simd<u8, 16>| -> Simd<i32, 8> {
        let te = simd_swizzle!(t, [0, 2, 4, 6, 8, 10, 12, 14]).cast::<u16>();
        let to = simd_swizzle!(t, [1, 3, 5, 7, 9, 11, 13, 15]).cast::<u16>();
        let be = simd_swizzle!(b, [0, 2, 4, 6, 8, 10, 12, 14]).cast::<u16>();
        let bo = simd_swizzle!(b, [1, 3, 5, 7, 9, 11, 13, 15]).cast::<u16>();
        (te + to + be + bo).cast::<i32>()
    };
    let r_sum = sum_2x2(tr, br);
    let g_sum = sum_2x2(tg, bg);
    let b_sum = sum_2x2(tb, bb);
    let cb = (Simd::splat(128)
        + ((r_sum * Simd::splat(-22) + g_sum * Simd::splat(-42) + (b_sum << Simd::splat(6)) + Simd::splat(256)) >> Simd::splat(9)))
    .simd_clamp(Simd::splat(0), Simd::splat(255))
    .cast::<u8>()
    .to_array();
    let cr = (Simd::splat(128)
        + (((r_sum << Simd::splat(6)) + g_sum * Simd::splat(-54) + b_sum * Simd::splat(-10) + Simd::splat(256)) >> Simd::splat(9)))
    .simd_clamp(Simd::splat(0), Simd::splat(255))
    .cast::<u8>()
    .to_array();
    (cb, cr)
}

#[inline(always)]
fn bt601_y_16(r: Simd<i32, 16>, g: Simd<i32, 16>, b: Simd<i32, 16>) -> Simd<i32, 16> {
    (r * Simd::splat(19_595) + g * Simd::splat(38_470) + b * Simd::splat(7_471) + Simd::splat(1 << 15)) >> Simd::splat(16)
}

#[inline(always)]
fn bt601_chroma_pair_16(
    tr: Simd<i32, 16>, tg: Simd<i32, 16>, tb: Simd<i32, 16>, br: Simd<i32, 16>, bg: Simd<i32, 16>, bb: Simd<i32, 16>, center: i32, max_sample: i32,
) -> (Simd<i32, 8>, Simd<i32, 8>) {
    let sum_2x2 = |t: Simd<i32, 16>, b: Simd<i32, 16>| -> Simd<i32, 8> {
        let te = simd_swizzle!(t, [0, 2, 4, 6, 8, 10, 12, 14]);
        let to = simd_swizzle!(t, [1, 3, 5, 7, 9, 11, 13, 15]);
        let be = simd_swizzle!(b, [0, 2, 4, 6, 8, 10, 12, 14]);
        let bo = simd_swizzle!(b, [1, 3, 5, 7, 9, 11, 13, 15]);
        te + to + be + bo
    };
    let r_sum = sum_2x2(tr, br);
    let g_sum = sum_2x2(tg, bg);
    let b_sum = sum_2x2(tb, bb);
    let cb_raw = r_sum * Simd::splat(-11_058) + g_sum * Simd::splat(-21_710) + (b_sum << Simd::splat(15));
    let cr_raw = (r_sum << Simd::splat(15)) + g_sum * Simd::splat(-27_439) + b_sum * Simd::splat(-5_329);
    let cb = (Simd::splat(center) + ((cb_raw + Simd::splat(1 << 17)) >> Simd::splat(18))).simd_clamp(Simd::splat(0), Simd::splat(max_sample));
    let cr = (Simd::splat(center) + ((cr_raw + Simd::splat(1 << 17)) >> Simd::splat(18))).simd_clamp(Simd::splat(0), Simd::splat(max_sample));
    (cb, cr)
}

#[inline(always)]
fn deinterleave_u8_64<const CHANNELS: usize>(chunk: &[u8]) -> (Simd<u8, 64>, Simd<u8, 64>, Simd<u8, 64>) {
    if CHANNELS == 3 { deinterleave_3x64(chunk.try_into().unwrap()) } else { deinterleave_4x64(chunk.try_into().unwrap()) }
}

#[inline(always)]
fn deinterleave_u8_16<const CHANNELS: usize>(chunk: &[u8]) -> (Simd<u8, 16>, Simd<u8, 16>, Simd<u8, 16>) {
    if CHANNELS == 3 { deinterleave_3x16(chunk.try_into().unwrap()) } else { deinterleave_4x16(chunk.try_into().unwrap()) }
}

fn pack_rgb8_row_pair<const CHANNELS: usize, T: Packed8>(source: &[u8], width: usize, luma: &mut [T], cb_row: &mut [T], cr_row: &mut [T]) {
    let stride = width * CHANNELS;
    let (top, bottom) = source.split_at(stride);
    let (y_top, y_bottom) = luma.split_at_mut(width);

    let simd64_count = width / 64;
    let chunk64_bytes = CHANNELS * 64;
    let (yt64, yt_rem) = y_top.as_chunks_mut::<64>();
    let (yb64, yb_rem) = y_bottom.as_chunks_mut::<64>();
    let (cb32, cb_rem) = cb_row.as_chunks_mut::<32>();
    let (cr32, cr_rem) = cr_row.as_chunks_mut::<32>();

    for (i, (((yt, yb), cbd), crd)) in yt64.iter_mut().zip(yb64).zip(cb32).zip(cr32).enumerate() {
        let off = i * chunk64_bytes;
        let (tr, tg, tb) = deinterleave_u8_64::<CHANNELS>(&top[off..off + chunk64_bytes]);
        let (br, bg, bb) = deinterleave_u8_64::<CHANNELS>(&bottom[off..off + chunk64_bytes]);
        *yt = T::widen(bt601_y_u8_64(tr, tg, tb));
        *yb = T::widen(bt601_y_u8_64(br, bg, bb));
        let (cb, cr) = bt601_chroma_pair_u8_64(tr, tg, tb, br, bg, bb);
        *cbd = T::widen(cb);
        *crd = T::widen(cr);
    }

    let rem_start = simd64_count * 64;
    let top_rem = &top[rem_start * CHANNELS..];
    let bot_rem = &bottom[rem_start * CHANNELS..];
    let chunk16_bytes = CHANNELS * 16;
    let (yt_chunks, yt_tail) = yt_rem.as_chunks_mut::<16>();
    let (yb_chunks, yb_tail) = yb_rem.as_chunks_mut::<16>();
    let (cb_chunks, cb_tail) = cb_rem.as_chunks_mut::<8>();
    let (cr_chunks, cr_tail) = cr_rem.as_chunks_mut::<8>();

    for (j, (((yt, yb), cbd), crd)) in yt_chunks.iter_mut().zip(yb_chunks).zip(cb_chunks).zip(cr_chunks).enumerate() {
        let off = j * chunk16_bytes;
        let (tr, tg, tb) = deinterleave_u8_16::<CHANNELS>(&top_rem[off..off + chunk16_bytes]);
        let (br, bg, bb) = deinterleave_u8_16::<CHANNELS>(&bot_rem[off..off + chunk16_bytes]);
        *yt = T::widen(bt601_y_u8_16(tr, tg, tb).to_array());
        *yb = T::widen(bt601_y_u8_16(br, bg, bb).to_array());
        let (cb, cr) = bt601_chroma_pair_u8_16(tr, tg, tb, br, bg, bb);
        *cbd = T::widen(cb);
        *crd = T::widen(cr);
    }

    let tail_off = yt_chunks.len() * chunk16_bytes;
    let tail_px = CHANNELS * 2;
    for ((((tc, bc), yt), yb), (cbd, crd)) in top_rem[tail_off..]
        .chunks_exact(tail_px)
        .zip(bot_rem[tail_off..].chunks_exact(tail_px))
        .zip(yt_tail.as_chunks_mut::<2>().0)
        .zip(yb_tail.as_chunks_mut::<2>().0)
        .zip(cb_tail.iter_mut().zip(cr_tail))
    {
        let mut cb_sum = 0_i32;
        let mut cr_sum = 0_i32;
        for (row, y_dst) in [(tc, yt.as_mut_slice()), (bc, yb.as_mut_slice())] {
            for (px, luma_out) in row.as_chunks::<CHANNELS>().0.iter().zip(y_dst) {
                let (r, g, b) = (i32::from(px[0]), i32::from(px[1]), i32::from(px[2]));
                *luma_out = T::from_byte(((77 * r + 150 * g + 29 * b + 128) >> 8) as u8);
                cb_sum += -22 * r - 42 * g + 64 * b;
                cr_sum += 64 * r - 54 * g - 10 * b;
            }
        }
        *cbd = T::from_byte((128 + ((cb_sum + 256) >> 9)).clamp(0, 255) as u8);
        *crd = T::from_byte((128 + ((cr_sum + 256) >> 9)).clamp(0, 255) as u8);
    }
}

#[inline(always)]
fn pack_wide_16(
    tr: Simd<i32, 16>, tg: Simd<i32, 16>, tb: Simd<i32, 16>, br: Simd<i32, 16>, bg: Simd<i32, 16>, bb: Simd<i32, 16>, center: i32, max_sample: i32,
    yt: &mut [u16; 16], yb: &mut [u16; 16], cbd: &mut [u16; 8], crd: &mut [u16; 8],
) {
    *yt = bt601_y_16(tr, tg, tb).cast::<u16>().to_array();
    *yb = bt601_y_16(br, bg, bb).cast::<u16>().to_array();
    let (cb, cr) = bt601_chroma_pair_16(tr, tg, tb, br, bg, bb, center, max_sample);
    *cbd = cb.cast::<u16>().to_array();
    *crd = cr.cast::<u16>().to_array();
}

#[inline(always)]
fn split_u16_32_to_i32_16(v: Simd<u16, 32>) -> (Simd<i32, 16>, Simd<i32, 16>) {
    let lo: Simd<u16, 16> = simd_swizzle!(v, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]);
    let hi: Simd<u16, 16> = simd_swizzle!(v, [16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31]);
    (lo.cast::<i32>(), hi.cast::<i32>())
}

fn pack_rgb8_to_wide_row_pair<const CHANNELS: usize>(
    source: &[u8], width: usize, depth: u8, luma: &mut [u16], cb_row: &mut [u16], cr_row: &mut [u16],
) {
    let stride = width * CHANNELS;
    let (top, bottom) = source.split_at(stride);
    let (y_top, y_bottom) = luma.split_at_mut(width);
    let target_max = (1_i32 << depth) - 1;
    let center = 1_i32 << (depth - 1);

    let simd64_count = width / 64;
    let chunk64_bytes = CHANNELS * 64;
    let (yt64, yt_rem) = y_top.as_chunks_mut::<64>();
    let (yb64, yb_rem) = y_bottom.as_chunks_mut::<64>();
    let (cb32, cb_rem) = cb_row.as_chunks_mut::<32>();
    let (cr32, cr_rem) = cr_row.as_chunks_mut::<32>();

    for (i, (((yt, yb), cbd), crd)) in yt64.iter_mut().zip(yb64).zip(cb32).zip(cr32).enumerate() {
        let off = i * chunk64_bytes;
        let (tr, tg, tb) = deinterleave_u8_64::<CHANNELS>(&top[off..off + chunk64_bytes]);
        let (br, bg, bb) = deinterleave_u8_64::<CHANNELS>(&bottom[off..off + chunk64_bytes]);

        let scale_half = |t: Simd<u8, 32>, b: Simd<u8, 32>| -> [Simd<i32, 16>; 4] {
            let (t0, t1) = split_u16_32_to_i32_16(scale_u8_to_u16_32(t, depth));
            let (b0, b1) = split_u16_32_to_i32_16(scale_u8_to_u16_32(b, depth));
            [t0, t1, b0, b1]
        };
        let [tr0, tr1, br0, br1] = scale_half(simd_swizzle!(tr, LO_32), simd_swizzle!(br, LO_32));
        let [tg0, tg1, bg0, bg1] = scale_half(simd_swizzle!(tg, LO_32), simd_swizzle!(bg, LO_32));
        let [tb0, tb1, bb0, bb1] = scale_half(simd_swizzle!(tb, LO_32), simd_swizzle!(bb, LO_32));
        let [tr2, tr3, br2, br3] = scale_half(simd_swizzle!(tr, HI_32), simd_swizzle!(br, HI_32));
        let [tg2, tg3, bg2, bg3] = scale_half(simd_swizzle!(tg, HI_32), simd_swizzle!(bg, HI_32));
        let [tb2, tb3, bb2, bb3] = scale_half(simd_swizzle!(tb, HI_32), simd_swizzle!(bb, HI_32));

        let (yt_q, _) = yt.as_chunks_mut::<16>();
        let (yb_q, _) = yb.as_chunks_mut::<16>();
        let (cb_q, _) = cbd.as_chunks_mut::<8>();
        let (cr_q, _) = crd.as_chunks_mut::<8>();
        for (q, (r, g, b, rr, gg, bb_q)) in
            [(tr0, tg0, tb0, br0, bg0, bb0), (tr1, tg1, tb1, br1, bg1, bb1), (tr2, tg2, tb2, br2, bg2, bb2), (tr3, tg3, tb3, br3, bg3, bb3)]
                .into_iter()
                .enumerate()
        {
            pack_wide_16(r, g, b, rr, gg, bb_q, center, target_max, &mut yt_q[q], &mut yb_q[q], &mut cb_q[q], &mut cr_q[q]);
        }
    }

    let rem_start = simd64_count * 64;
    let top_rem = &top[rem_start * CHANNELS..];
    let bot_rem = &bottom[rem_start * CHANNELS..];
    let chunk16_bytes = CHANNELS * 16;
    let (yt_chunks, yt_tail) = yt_rem.as_chunks_mut::<16>();
    let (yb_chunks, yb_tail) = yb_rem.as_chunks_mut::<16>();
    let (cb_chunks, cb_tail) = cb_rem.as_chunks_mut::<8>();
    let (cr_chunks, cr_tail) = cr_rem.as_chunks_mut::<8>();
    let scale = |v: Simd<u8, 16>| rescale_simd_depth(v.cast::<u16>(), 8, depth).cast::<i32>();

    for (j, (((yt, yb), cbd), crd)) in yt_chunks.iter_mut().zip(yb_chunks).zip(cb_chunks).zip(cr_chunks).enumerate() {
        let off = j * chunk16_bytes;
        let (tr, tg, tb) = deinterleave_u8_16::<CHANNELS>(&top_rem[off..off + chunk16_bytes]);
        let (br, bg, bb) = deinterleave_u8_16::<CHANNELS>(&bot_rem[off..off + chunk16_bytes]);
        pack_wide_16(scale(tr), scale(tg), scale(tb), scale(br), scale(bg), scale(bb), center, target_max, yt, yb, cbd, crd);
    }

    let tail_off = yt_chunks.len() * chunk16_bytes;
    let tail_px = CHANNELS * 2;
    for ((((tc, bc), yt), yb), (cbd, crd)) in top_rem[tail_off..]
        .chunks_exact(tail_px)
        .zip(bot_rem[tail_off..].chunks_exact(tail_px))
        .zip(yt_tail.as_chunks_mut::<2>().0)
        .zip(yb_tail.as_chunks_mut::<2>().0)
        .zip(cb_tail.iter_mut().zip(cr_tail))
    {
        let mut cb_sum = 0_i32;
        let mut cr_sum = 0_i32;
        for (row, y_dst) in [(tc, yt.as_mut_slice()), (bc, yb.as_mut_slice())] {
            for (px, luma_out) in row.as_chunks::<CHANNELS>().0.iter().zip(y_dst) {
                let r = (i32::from(px[0]) * target_max + 127) / 255;
                let g = (i32::from(px[1]) * target_max + 127) / 255;
                let b = (i32::from(px[2]) * target_max + 127) / 255;
                *luma_out = ((19_595 * r + 38_470 * g + 7_471 * b + (1 << 15)) >> 16) as u16;
                cb_sum += -11_058 * r - 21_710 * g + 32_768 * b;
                cr_sum += 32_768 * r - 27_439 * g - 5_329 * b;
            }
        }
        *cbd = (center + ((cb_sum + (1 << 17)) >> 18)).clamp(0, target_max) as u16;
        *crd = (center + ((cr_sum + (1 << 17)) >> 18)).clamp(0, target_max) as u16;
    }
}

fn pack_rgb16_row_pair_i32<const CHANNELS: usize>(
    source: &[u8], width: usize, source_depth: u8, depth: u8, luma: &mut [u16], cb_row: &mut [u16], cr_row: &mut [u16],
) {
    let row_bytes = width * CHANNELS * 2;
    let (top, bottom) = source.split_at(row_bytes);
    let (y_top, y_bottom) = luma.split_at_mut(width);
    let center = 1_i32 << (depth - 1);
    let max_sample = 2 * center - 1;

    let chunk_bytes = 32 * CHANNELS;
    let (yt_chunks, yt_tail) = y_top.as_chunks_mut::<16>();
    let (yb_chunks, yb_tail) = y_bottom.as_chunks_mut::<16>();
    let (cb_chunks, cb_tail) = cb_row.as_chunks_mut::<8>();
    let (cr_chunks, cr_tail) = cr_row.as_chunks_mut::<8>();

    for (i, (((yt, yb), cbd), crd)) in yt_chunks.iter_mut().zip(yb_chunks).zip(cb_chunks).zip(cr_chunks).enumerate() {
        let off = i * chunk_bytes;
        let t = load_sample_bytes::<CHANNELS>(&top[off..off + chunk_bytes]);
        let b = load_sample_bytes::<CHANNELS>(&bottom[off..off + chunk_bytes]);
        let to_i32 = |v: Simd<u16, 16>| rescale_simd_depth(v, source_depth, depth).cast::<i32>();
        pack_wide_16(to_i32(t[0]), to_i32(t[1]), to_i32(t[2]), to_i32(b[0]), to_i32(b[1]), to_i32(b[2]), center, max_sample, yt, yb, cbd, crd);
    }

    let tail_off = yt_chunks.len() * chunk_bytes;
    let tail_px = CHANNELS * 4;
    for ((((tc, bc), yt), yb), (cbd, crd)) in top[tail_off..]
        .chunks_exact(tail_px)
        .zip(bottom[tail_off..].chunks_exact(tail_px))
        .zip(yt_tail.as_chunks_mut::<2>().0)
        .zip(yb_tail.as_chunks_mut::<2>().0)
        .zip(cb_tail.iter_mut().zip(cr_tail))
    {
        let mut cb_sum = 0_i32;
        let mut cr_sum = 0_i32;
        let px_bytes = CHANNELS * 2;
        for (row, y_dst) in [(tc, yt.as_mut_slice()), (bc, yb.as_mut_slice())] {
            for (px, luma_out) in row.chunks_exact(px_bytes).zip(y_dst) {
                let r = i32::from(rescale_scalar(u16::from_le_bytes([px[0], px[1]]), source_depth, depth));
                let g = i32::from(rescale_scalar(u16::from_le_bytes([px[2], px[3]]), source_depth, depth));
                let b = i32::from(rescale_scalar(u16::from_le_bytes([px[4], px[5]]), source_depth, depth));
                *luma_out = ((19_595 * r + 38_470 * g + 7_471 * b + (1 << 15)) >> 16) as u16;
                cb_sum += -11_058 * r - 21_710 * g + 32_768 * b;
                cr_sum += 32_768 * r - 27_439 * g - 5_329 * b;
            }
        }
        *cbd = (center + ((cb_sum + (1 << 17)) >> 18)).clamp(0, max_sample) as u16;
        *crd = (center + ((cr_sum + (1 << 17)) >> 18)).clamp(0, max_sample) as u16;
    }
}

fn pack_rgb16_row_pair_i64<const CHANNELS: usize>(
    source: &[u8], width: usize, source_depth: u8, depth: u8, luma: &mut [u16], cb_row: &mut [u16], cr_row: &mut [u16],
) {
    let px_bytes = CHANNELS * 2;
    let (top, bottom) = source.split_at(width * px_bytes);
    let (y_top, y_bottom) = luma.split_at_mut(width);
    let center = 1_i64 << (depth - 1);
    for (block, (cb, cr)) in cb_row.iter_mut().zip(cr_row).enumerate() {
        let x = block * 2;
        let mut cb_sum = 0_i64;
        let mut cr_sum = 0_i64;
        for (row, y) in [(top, &mut y_top[x..x + 2]), (bottom, &mut y_bottom[x..x + 2])] {
            for (px, luma) in row[x * px_bytes..][..px_bytes * 2].chunks_exact(px_bytes).zip(y) {
                let r = i64::from(rescale_scalar(u16::from_le_bytes([px[0], px[1]]), source_depth, depth));
                let g = i64::from(rescale_scalar(u16::from_le_bytes([px[2], px[3]]), source_depth, depth));
                let b = i64::from(rescale_scalar(u16::from_le_bytes([px[4], px[5]]), source_depth, depth));
                *luma = ((19_595 * r + 38_470 * g + 7_471 * b + (1 << 15)) >> 16) as u16;
                cb_sum += -11_058 * r - 21_710 * g + 32_768 * b;
                cr_sum += 32_768 * r - 27_439 * g - 5_329 * b;
            }
        }
        *cb = (center + ((cb_sum + (1 << 17)) >> 18)).clamp(0, 2 * center - 1) as u16;
        *cr = (center + ((cr_sum + (1 << 17)) >> 18)).clamp(0, 2 * center - 1) as u16;
    }
}

fn pack_rgb16_to_8_row_pair<const CHANNELS: usize, T: Packed8>(
    source: &[u8], width: usize, source_depth: u8, luma: &mut [T], cb_row: &mut [T], cr_row: &mut [T],
) {
    let row_bytes = width * CHANNELS * 2;
    let (top, bottom) = source.split_at(row_bytes);
    let (y_top, y_bottom) = luma.split_at_mut(width);

    let chunk_bytes = 32 * CHANNELS;
    let (yt_chunks, yt_tail) = y_top.as_chunks_mut::<16>();
    let (yb_chunks, yb_tail) = y_bottom.as_chunks_mut::<16>();
    let (cb_chunks, cb_tail) = cb_row.as_chunks_mut::<8>();
    let (cr_chunks, cr_tail) = cr_row.as_chunks_mut::<8>();

    for (i, (((yt, yb), cbd), crd)) in yt_chunks.iter_mut().zip(yb_chunks).zip(cb_chunks).zip(cr_chunks).enumerate() {
        let off = i * chunk_bytes;
        let t = load_sample_bytes::<CHANNELS>(&top[off..off + chunk_bytes]);
        let b = load_sample_bytes::<CHANNELS>(&bottom[off..off + chunk_bytes]);
        let to_u8 = |v: Simd<u16, 16>| rescale_simd_depth(v, source_depth, 8).cast::<u8>();
        let (tr, tg, tb) = (to_u8(t[0]), to_u8(t[1]), to_u8(t[2]));
        let (br, bg, bb) = (to_u8(b[0]), to_u8(b[1]), to_u8(b[2]));
        *yt = T::widen(bt601_y_u8_16(tr, tg, tb).to_array());
        *yb = T::widen(bt601_y_u8_16(br, bg, bb).to_array());
        let (cb, cr) = bt601_chroma_pair_u8_16(tr, tg, tb, br, bg, bb);
        *cbd = T::widen(cb);
        *crd = T::widen(cr);
    }

    let tail_off = yt_chunks.len() * chunk_bytes;
    let tail_px = CHANNELS * 4;
    for ((((tc, bc), yt), yb), (cbd, crd)) in top[tail_off..]
        .chunks_exact(tail_px)
        .zip(bottom[tail_off..].chunks_exact(tail_px))
        .zip(yt_tail.as_chunks_mut::<2>().0)
        .zip(yb_tail.as_chunks_mut::<2>().0)
        .zip(cb_tail.iter_mut().zip(cr_tail))
    {
        let mut cb_sum = 0_i32;
        let mut cr_sum = 0_i32;
        let px_bytes = CHANNELS * 2;
        for (row, y_dst) in [(tc, yt.as_mut_slice()), (bc, yb.as_mut_slice())] {
            for (px, luma_out) in row.chunks_exact(px_bytes).zip(y_dst) {
                let r = i32::from(rescale_scalar(u16::from_le_bytes([px[0], px[1]]), source_depth, 8));
                let g = i32::from(rescale_scalar(u16::from_le_bytes([px[2], px[3]]), source_depth, 8));
                let b = i32::from(rescale_scalar(u16::from_le_bytes([px[4], px[5]]), source_depth, 8));
                *luma_out = T::from_byte(((77 * r + 150 * g + 29 * b + 128) >> 8) as u8);
                cb_sum += -22 * r - 42 * g + 64 * b;
                cr_sum += 64 * r - 54 * g - 10 * b;
            }
        }
        *cbd = T::from_byte((128 + ((cb_sum + 256) >> 9)).clamp(0, 255) as u8);
        *crd = T::from_byte((128 + ((cr_sum + 256) >> 9)).clamp(0, 255) as u8);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{FramePixels, Yuv420};

    #[test]
    fn shifted_planes_match_8bit_packing_for_all_layouts() {
        for width in [2_u16, 16, 18, 64, 82] {
            let count = usize::from(width) * 4;
            let bytes: Vec<_> = (0..count * 4).map(|i| (i * 37 + i / 11) as u8).collect();
            let words: Vec<_> = (0..count * 4).flat_map(|i| ((i * 457 + i / 3) as u16).to_le_bytes()).collect();
            let mut planar = Yuv420::<u8>::new(width, 4).unwrap();
            let mut shifted = Yuv420::<i16>::new(width, 4).unwrap();
            for frame in [
                FramePixels::Gray8(&bytes[..count]),
                FramePixels::La8(&bytes[..count * 2]),
                FramePixels::Ycbcr8(&bytes[..count * 3]),
                FramePixels::Rgb8(&bytes[..count * 3]),
                FramePixels::Rgba8(&bytes),
                FramePixels::Integer16(&words[..count * 2]),
                FramePixels::Gray16 { pixels: &words[..count * 2], depth: 16 },
                FramePixels::La16 { pixels: &words[..count * 4], depth: 16 },
                FramePixels::Rgb16 { pixels: &words[..count * 6], depth: 16 },
                FramePixels::Rgba16 { pixels: &words, depth: 16 },
            ] {
                planar.pack_frame(frame).unwrap();
                shifted.pack_shifted_8bit_frame(frame).unwrap();
                for (old, new) in planar.planes_mut().into_iter().zip(shifted.planes_mut()) {
                    assert!(old.iter().zip(new).all(|(&a, &mut b)| i16::from(a) << 2 == b), "{width} {frame:?}");
                }
            }
        }
    }

    fn scalar_ycbcr8(pixels: &[u8], width: usize) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        let height = pixels.len() / (width * 3);
        let luma_len = width * height;
        let mut y = vec![0; luma_len];
        let mut cb = vec![0; luma_len / 4];
        let mut cr = vec![0; luma_len / 4];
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
                for (channel, plane) in [(1, &mut cb), (2, &mut cr)] {
                    let o = offset + channel;
                    let sum = u16::from(top[o]) + u16::from(top[o + 3]) + u16::from(bottom[o]) + u16::from(bottom[o + 3]);
                    plane[chroma] = ((sum + 2) / 4) as u8;
                }
            }
        }
        (y, cb, cr)
    }

    #[test]
    fn pack_ycbcr8_matches_scalar_across_widths() {
        for (width, height) in [(2, 2), (14, 4), (16, 4), (18, 4), (34, 6), (512, 512)] {
            let pixels: Vec<u8> = (0..width * height * 3).map(|i| ((i * 73 + 19) % 256) as u8).collect();
            let (ey, ecb, ecr) = scalar_ycbcr8(&pixels, width);
            let mut yuv = Yuv420::<u8>::new(width as u16, height as u16).unwrap();
            yuv.pack(&pixels).unwrap();
            let [ay, acb, acr] = yuv.planes_mut();
            assert_eq!(ay, ey.as_slice(), "y mismatch at {width}x{height}");
            assert_eq!(acb, ecb.as_slice(), "cb mismatch at {width}x{height}");
            assert_eq!(acr, ecr.as_slice(), "cr mismatch at {width}x{height}");
        }
    }

    #[test]
    fn pack_rgb8_matches_rgba8_and_tail() {
        for (width, height) in [(2, 2), (18, 4), (512, 512)] {
            let rgb: Vec<u8> = (0..width * height * 3).map(|i| ((i * 37 + 11) % 256) as u8).collect();
            let rgba: Vec<u8> = rgb.as_chunks::<3>().0.iter().flat_map(|p| [p[0], p[1], p[2], 99]).collect();

            let mut yuv_rgb = Yuv420::<u8>::new(width as u16, height as u16).unwrap();
            let mut yuv_rgba = Yuv420::<u8>::new(width as u16, height as u16).unwrap();
            yuv_rgb.pack_frame(crate::FramePixels::Rgb8(&rgb)).unwrap();
            yuv_rgba.pack_frame(crate::FramePixels::Rgba8(&rgba)).unwrap();

            assert_eq!(yuv_rgb.as_mut_bytes(), yuv_rgba.as_mut_bytes(), "rgb vs rgba mismatch at {width}x{height}");
        }
    }

    #[test]
    fn pack_rgb16_simd_matches_i64() {
        for depth in [10, 12] {
            let max = (1_u16 << depth) - 1;
            for (width, height) in [(2, 2), (18, 4), (256, 256)] {
                let pixels: Vec<u8> = (0..width * height * 3).flat_map(|i| (((i * 197 + 13) as u16) & max).to_le_bytes()).collect();
                let mut simd_yuv = Yuv420::<u16>::new(width as u16, height as u16).unwrap();
                simd_yuv.pack_rgb(&pixels, depth, depth).unwrap();

                let mut ref_yuv = Yuv420::<u16>::new(width as u16, height as u16).unwrap();
                let [ry, rcb, rcr] = ref_yuv.planes_mut();
                for (((source, luma), cb_row), cr_row) in pixels
                    .chunks_exact(width * 12)
                    .zip(ry.chunks_exact_mut(width * 2))
                    .zip(rcb.chunks_exact_mut(width / 2))
                    .zip(rcr.chunks_exact_mut(width / 2))
                {
                    pack_rgb16_row_pair_i64::<3>(source, width, depth, depth, luma, cb_row, cr_row);
                }
                assert_eq!(simd_yuv.planes_mut()[0], ref_yuv.planes_mut()[0], "y16 mismatch depth={depth} {width}x{height}");
                assert_eq!(simd_yuv.planes_mut()[1], ref_yuv.planes_mut()[1], "cb16 mismatch depth={depth} {width}x{height}");
                assert_eq!(simd_yuv.planes_mut()[2], ref_yuv.planes_mut()[2], "cr16 mismatch depth={depth} {width}x{height}");
            }
        }
    }

    #[test]
    fn pack_rgb8_to_wide_matches_scalar_across_widths() {
        for depth in [10, 12] {
            let target_max = (1_i32 << depth) - 1;
            let center = 1_i32 << (depth - 1);
            for (width, height) in [(2, 2), (18, 4), (66, 4), (256, 256)] {
                let rgb: Vec<u8> = (0..width * height * 3).map(|i| ((i * 53 + 7) % 256) as u8).collect();
                let rgba: Vec<u8> = rgb.as_chunks::<3>().0.iter().flat_map(|p| [p[0], p[1], p[2], 123]).collect();

                let mut yuv_rgb = Yuv420::<u16>::new(width as u16, height as u16).unwrap();
                let mut yuv_rgba = Yuv420::<u16>::new(width as u16, height as u16).unwrap();
                yuv_rgb.pack_frame(crate::FramePixels::Rgb8(&rgb), depth).unwrap();
                yuv_rgba.pack_frame(crate::FramePixels::Rgba8(&rgba), depth).unwrap();
                assert_eq!(yuv_rgb.planes_mut()[0], yuv_rgba.planes_mut()[0]);
                assert_eq!(yuv_rgb.planes_mut()[1], yuv_rgba.planes_mut()[1]);
                assert_eq!(yuv_rgb.planes_mut()[2], yuv_rgba.planes_mut()[2]);

                let mut ey = vec![0_u16; width * height];
                let mut ecb = vec![0_u16; width * height / 4];
                let mut ecr = vec![0_u16; width * height / 4];
                for (row_pair, (src, luma)) in rgb.chunks_exact(width * 6).zip(ey.chunks_exact_mut(width * 2)).enumerate() {
                    let (top, bottom) = src.split_at(width * 3);
                    let (y_top, y_bot) = luma.split_at_mut(width);
                    for x in (0..width).step_by(2) {
                        let mut cb_sum = 0_i32;
                        let mut cr_sum = 0_i32;
                        for (row, y_dst) in [(top, &mut y_top[x..x + 2]), (bottom, &mut y_bot[x..x + 2])] {
                            for (px, out) in row[x * 3..][..6].as_chunks::<3>().0.iter().zip(y_dst) {
                                let r = (i32::from(px[0]) * target_max + 127) / 255;
                                let g = (i32::from(px[1]) * target_max + 127) / 255;
                                let b = (i32::from(px[2]) * target_max + 127) / 255;
                                *out = ((19_595 * r + 38_470 * g + 7_471 * b + (1 << 15)) >> 16) as u16;
                                cb_sum += -11_058 * r - 21_710 * g + 32_768 * b;
                                cr_sum += 32_768 * r - 27_439 * g - 5_329 * b;
                            }
                        }
                        let idx = row_pair * (width / 2) + x / 2;
                        ecb[idx] = (center + ((cb_sum + (1 << 17)) >> 18)).clamp(0, target_max) as u16;
                        ecr[idx] = (center + ((cr_sum + (1 << 17)) >> 18)).clamp(0, target_max) as u16;
                    }
                }
                assert_eq!(yuv_rgb.planes_mut()[0], ey.as_slice(), "wide y mismatch depth={depth} {width}x{height}");
                assert_eq!(yuv_rgb.planes_mut()[1], ecb.as_slice(), "wide cb mismatch depth={depth} {width}x{height}");
                assert_eq!(yuv_rgb.planes_mut()[2], ecr.as_slice(), "wide cr mismatch depth={depth} {width}x{height}");
            }
        }
    }

    #[test]
    fn pack_gray_la_and_rescaled_rgb16_match_scalar() {
        let (width, height) = (34, 4);
        let gray8: Vec<u8> = (0..width * height).map(|i| ((i * 29 + 5) % 256) as u8).collect();
        let la8: Vec<u8> = gray8.iter().flat_map(|&l| [l, 177]).collect();

        let mut y_g8 = Yuv420::<u16>::new(width as u16, height as u16).unwrap();
        let mut y_la8 = Yuv420::<u16>::new(width as u16, height as u16).unwrap();
        y_g8.pack_frame(crate::FramePixels::Gray8(&gray8), 10).unwrap();
        y_la8.pack_frame(crate::FramePixels::La8(&la8), 10).unwrap();
        let expected_y10: Vec<u16> = gray8.iter().map(|&v| ((u32::from(v) * 1023 + 127) / 255) as u16).collect();
        assert_eq!(y_g8.planes_mut()[0], expected_y10.as_slice());
        assert_eq!(y_la8.planes_mut()[0], expected_y10.as_slice());

        let rgb16: Vec<u8> = (0..width * height * 3).flat_map(|i| (((i * 617 + 19) % 65536) as u16).to_le_bytes()).collect();
        let rgba16: Vec<u8> = rgb16.as_chunks::<6>().0.iter().flat_map(|p| [p[0], p[1], p[2], p[3], p[4], p[5], 0xff, 0xff]).collect();
        let mut simd_rgb = Yuv420::<u16>::new(width as u16, height as u16).unwrap();
        let mut simd_rgba = Yuv420::<u16>::new(width as u16, height as u16).unwrap();
        simd_rgb.pack_frame(crate::FramePixels::Rgb16 { pixels: &rgb16, depth: 16 }, 12).unwrap();
        simd_rgba.pack_frame(crate::FramePixels::Rgba16 { pixels: &rgba16, depth: 16 }, 12).unwrap();
        assert_eq!(simd_rgb.planes_mut()[0], simd_rgba.planes_mut()[0]);
        assert_eq!(simd_rgb.planes_mut()[1], simd_rgba.planes_mut()[1]);
        assert_eq!(simd_rgb.planes_mut()[2], simd_rgba.planes_mut()[2]);

        let mut ref_yuv = Yuv420::<u16>::new(width as u16, height as u16).unwrap();
        let [ry, rcb, rcr] = ref_yuv.planes_mut();
        for (((source, luma), cb_row), cr_row) in rgb16
            .chunks_exact(width * 12)
            .zip(ry.chunks_exact_mut(width * 2))
            .zip(rcb.chunks_exact_mut(width / 2))
            .zip(rcr.chunks_exact_mut(width / 2))
        {
            pack_rgb16_row_pair_i64::<3>(source, width, 16, 12, luma, cb_row, cr_row);
        }
        assert_eq!(simd_rgb.planes_mut()[0], ref_yuv.planes_mut()[0]);
        assert_eq!(simd_rgb.planes_mut()[1], ref_yuv.planes_mut()[1]);
        assert_eq!(simd_rgb.planes_mut()[2], ref_yuv.planes_mut()[2]);
    }
}
