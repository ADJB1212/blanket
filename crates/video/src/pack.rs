use std::simd::cmp::SimdOrd;
use std::simd::num::{SimdInt, SimdUint};
use std::simd::{Simd, ToBytes, simd_swizzle};

use blanket_kernels::parallel::MIN_PARALLEL_BYTES;
use rayon::prelude::*;

const BAND_ROW_PAIRS: usize = 16;

/// Copy 8-bit grayscale pixels into 4:2:0 planes with neutral chroma.
pub(crate) fn pack_gray8(pixels: &[u8], y: &mut [u8], cb: &mut [u8], cr: &mut [u8]) {
    y.copy_from_slice(pixels);
    cb.fill(128);
    cr.fill(128);
}

/// Convert 8-bit grayscale pixels to `depth`-bit 4:2:0 planes with neutral chroma.
pub(crate) fn pack_gray8_to_wide(pixels: &[u8], depth: u8, y: &mut [u16], cb: &mut [u16], cr: &mut [u16]) {
    let target_max = (1_u32 << depth) - 1;
    let center = 1_u16 << (depth - 1);
    let convert_slice = |src: &[u8], dst: &mut [u16]| {
        let max_v = Simd::<u32, 16>::splat(target_max);
        let half = Simd::<u32, 16>::splat(127);
        let div = Simd::<u32, 16>::splat(255);
        let (src_chunks, src_tail) = src.as_chunks::<16>();
        let (dst_chunks, dst_tail) = dst.as_chunks_mut::<16>();
        for (s, d) in src_chunks.iter().zip(dst_chunks.iter_mut()) {
            let v = Simd::<u8, 16>::from_array(*s).cast::<u32>();
            let scaled = (v * max_v + half) / div;
            *d = scaled.cast::<u16>().to_array();
        }
        for (&s, d) in src_tail.iter().zip(dst_tail.iter_mut()) {
            *d = ((u32::from(s) * target_max + 127) / 255) as u16;
        }
    };
    if pixels.len() >= MIN_PARALLEL_BYTES {
        let chunk = 64 * 1024;
        pixels.par_chunks(chunk).zip(y.par_chunks_mut(chunk)).for_each(|(s, d)| convert_slice(s, d));
    } else {
        convert_slice(pixels, y);
    }
    cb.fill(center);
    cr.fill(center);
}

/// Pack interleaved 8-bit YCbCr pixels into planar 4:2:0 storage.
pub(crate) fn pack_ycbcr8(pixels: &[u8], width: usize, y: &mut [u8], cb: &mut [u8], cr: &mut [u8]) {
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
pub(crate) fn pack_rgb8<const CHANNELS: usize>(pixels: &[u8], width: usize, y: &mut [u8], cb: &mut [u8], cr: &mut [u8]) {
    let row_pair_bytes = width * CHANNELS * 2;
    for_each_band(pixels, row_pair_bytes, width, y, cb, cr, |src, y_band, cb_band, cr_band| {
        for (((source, luma), cb_row), cr_row) in src
            .chunks_exact(row_pair_bytes)
            .zip(y_band.chunks_exact_mut(width * 2))
            .zip(cb_band.chunks_exact_mut(width / 2))
            .zip(cr_band.chunks_exact_mut(width / 2))
        {
            pack_rgb8_row_pair::<CHANNELS>(source, width, luma, cb_row, cr_row);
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

/// Convert interleaved little-endian 16-bit RGB samples to `depth`-bit full-range BT.601 4:2:0.
pub(crate) fn pack_rgb16(pixels: &[u8], width: usize, depth: u8, y: &mut [u16], cb: &mut [u16], cr: &mut [u16]) {
    let row_pair_bytes = width * 12;
    for_each_band(pixels, row_pair_bytes, width, y, cb, cr, |src, y_band, cb_band, cr_band| {
        for (((source, luma), cb_row), cr_row) in src
            .chunks_exact(row_pair_bytes)
            .zip(y_band.chunks_exact_mut(width * 2))
            .zip(cb_band.chunks_exact_mut(width / 2))
            .zip(cr_band.chunks_exact_mut(width / 2))
        {
            if depth <= 12 {
                pack_rgb16_row_pair_i32(source, width, depth, luma, cb_row, cr_row);
            } else {
                pack_rgb16_row_pair_i64(source, width, depth, luma, cb_row, cr_row);
            }
        }
    });
}

fn for_each_band<T: Send>(
    pixels: &[u8], row_pair_bytes: usize, width: usize, y: &mut [T], cb: &mut [T], cr: &mut [T],
    process: impl Fn(&[u8], &mut [T], &mut [T], &mut [T]) + Sync,
) {
    if pixels.len() >= MIN_PARALLEL_BYTES {
        let src_band = row_pair_bytes * BAND_ROW_PAIRS;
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

fn pack_ycbcr8_row_pair(source: &[u8], width: usize, luma: &mut [u8], cb_row: &mut [u8], cr_row: &mut [u8]) {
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
        *yt = ty.to_array();
        *yb = by.to_array();
        *cbd = average_2x2_u8_64(tcb, bcb);
        *crd = average_2x2_u8_64(tcr, bcr);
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
        *yt = ty.to_array();
        *yb = by.to_array();
        *cbd = average_2x2_u8(tcb, bcb);
        *crd = average_2x2_u8(tcr, bcr);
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
        yt[0] = tc[0];
        yt[1] = tc[3];
        yb[0] = bc[0];
        yb[1] = bc[3];
        *cbd = ((u16::from(tc[1]) + u16::from(tc[4]) + u16::from(bc[1]) + u16::from(bc[4]) + 2) / 4) as u8;
        *crd = ((u16::from(tc[2]) + u16::from(tc[5]) + u16::from(bc[2]) + u16::from(bc[5]) + 2) / 4) as u8;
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
fn bt601_chroma_pair_u8_64(
    tr: Simd<u8, 64>, tg: Simd<u8, 64>, tb: Simd<u8, 64>, br: Simd<u8, 64>, bg: Simd<u8, 64>, bb: Simd<u8, 64>,
) -> ([u8; 32], [u8; 32]) {
    let chroma_half = |r_top: Simd<u8, 32>,
                       g_top: Simd<u8, 32>,
                       b_top: Simd<u8, 32>,
                       r_bot: Simd<u8, 32>,
                       g_bot: Simd<u8, 32>,
                       b_bot: Simd<u8, 32>|
     -> (Simd<u8, 16>, Simd<u8, 16>) {
        let (tr, tg, tb) = (r_top.cast::<i16>(), g_top.cast::<i16>(), b_top.cast::<i16>());
        let (br, bg, bb) = (r_bot.cast::<i16>(), g_bot.cast::<i16>(), b_bot.cast::<i16>());
        let t_cb = tr * Simd::splat(-22) + tg * Simd::splat(-42) + tb * Simd::splat(64);
        let b_cb = br * Simd::splat(-22) + bg * Simd::splat(-42) + bb * Simd::splat(64);
        let t_cr = tr * Simd::splat(64) + tg * Simd::splat(-54) + tb * Simd::splat(-10);
        let b_cr = br * Simd::splat(64) + bg * Simd::splat(-54) + bb * Simd::splat(-10);
        let sum_2x2 = |t: Simd<i16, 32>, b: Simd<i16, 32>| -> Simd<u8, 16> {
            let te = simd_swizzle!(t, [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30]);
            let to = simd_swizzle!(t, [1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31]);
            let be = simd_swizzle!(b, [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30]);
            let bo = simd_swizzle!(b, [1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31]);
            let sum = (te + to).cast::<i32>() + (be + bo).cast::<i32>();
            (Simd::splat(128) + ((sum + Simd::splat(256)) >> Simd::splat(9))).simd_clamp(Simd::splat(0), Simd::splat(255)).cast::<u8>()
        };
        (sum_2x2(t_cb, b_cb), sum_2x2(t_cr, b_cr))
    };
    let (cb_lo, cr_lo) = chroma_half(
        simd_swizzle!(tr, LO_32),
        simd_swizzle!(tg, LO_32),
        simd_swizzle!(tb, LO_32),
        simd_swizzle!(br, LO_32),
        simd_swizzle!(bg, LO_32),
        simd_swizzle!(bb, LO_32),
    );
    let (cb_hi, cr_hi) = chroma_half(
        simd_swizzle!(tr, HI_32),
        simd_swizzle!(tg, HI_32),
        simd_swizzle!(tb, HI_32),
        simd_swizzle!(br, HI_32),
        simd_swizzle!(bg, HI_32),
        simd_swizzle!(bb, HI_32),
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
    let (tr, tg, tb) = (tr.cast::<i16>(), tg.cast::<i16>(), tb.cast::<i16>());
    let (br, bg, bb) = (br.cast::<i16>(), bg.cast::<i16>(), bb.cast::<i16>());
    let t_cb = tr * Simd::splat(-22) + tg * Simd::splat(-42) + tb * Simd::splat(64);
    let b_cb = br * Simd::splat(-22) + bg * Simd::splat(-42) + bb * Simd::splat(64);
    let t_cr = tr * Simd::splat(64) + tg * Simd::splat(-54) + tb * Simd::splat(-10);
    let b_cr = br * Simd::splat(64) + bg * Simd::splat(-54) + bb * Simd::splat(-10);

    let sum_2x2 = |t: Simd<i16, 16>, b: Simd<i16, 16>| -> [u8; 8] {
        let te = simd_swizzle!(t, [0, 2, 4, 6, 8, 10, 12, 14]);
        let to = simd_swizzle!(t, [1, 3, 5, 7, 9, 11, 13, 15]);
        let be = simd_swizzle!(b, [0, 2, 4, 6, 8, 10, 12, 14]);
        let bo = simd_swizzle!(b, [1, 3, 5, 7, 9, 11, 13, 15]);
        let sum = (te + to).cast::<i32>() + (be + bo).cast::<i32>();
        (Simd::splat(128) + ((sum + Simd::splat(256)) >> Simd::splat(9))).simd_clamp(Simd::splat(0), Simd::splat(255)).cast::<u8>().to_array()
    };
    (sum_2x2(t_cb, b_cb), sum_2x2(t_cr, b_cr))
}

#[inline(always)]
fn bt601_y_16(r: Simd<i32, 16>, g: Simd<i32, 16>, b: Simd<i32, 16>) -> Simd<i32, 16> {
    (r * Simd::splat(19_595) + g * Simd::splat(38_470) + b * Simd::splat(7_471) + Simd::splat(1 << 15)) >> Simd::splat(16)
}

#[inline(always)]
fn bt601_chroma_pair_16(
    tr: Simd<i32, 16>, tg: Simd<i32, 16>, tb: Simd<i32, 16>, br: Simd<i32, 16>, bg: Simd<i32, 16>, bb: Simd<i32, 16>, center: i32, max_sample: i32,
) -> (Simd<i32, 8>, Simd<i32, 8>) {
    let t_cb = tr * Simd::splat(-11_058) + tg * Simd::splat(-21_710) + tb * Simd::splat(32_768);
    let b_cb = br * Simd::splat(-11_058) + bg * Simd::splat(-21_710) + bb * Simd::splat(32_768);
    let t_cr = tr * Simd::splat(32_768) + tg * Simd::splat(-27_439) + tb * Simd::splat(-5_329);
    let b_cr = br * Simd::splat(32_768) + bg * Simd::splat(-27_439) + bb * Simd::splat(-5_329);

    let sum_2x2 = |t: Simd<i32, 16>, b: Simd<i32, 16>| -> Simd<i32, 8> {
        let te = simd_swizzle!(t, [0, 2, 4, 6, 8, 10, 12, 14]);
        let to = simd_swizzle!(t, [1, 3, 5, 7, 9, 11, 13, 15]);
        let be = simd_swizzle!(b, [0, 2, 4, 6, 8, 10, 12, 14]);
        let bo = simd_swizzle!(b, [1, 3, 5, 7, 9, 11, 13, 15]);
        let sum = te + to + be + bo;
        (Simd::splat(center) + ((sum + Simd::splat(1 << 17)) >> Simd::splat(18))).simd_clamp(Simd::splat(0), Simd::splat(max_sample))
    };
    (sum_2x2(t_cb, b_cb), sum_2x2(t_cr, b_cr))
}

fn pack_rgb8_row_pair<const CHANNELS: usize>(source: &[u8], width: usize, luma: &mut [u8], cb_row: &mut [u8], cr_row: &mut [u8]) {
    let stride = width * CHANNELS;
    let (top, bottom) = source.split_at(stride);
    let (y_top, y_bottom) = luma.split_at_mut(width);

    let simd64_count = width / 64;
    let chunk64_bytes = CHANNELS * 64;
    for i in 0..simd64_count {
        let off = i * chunk64_bytes;
        let (tr, tg, tb) = if CHANNELS == 3 {
            deinterleave_3x64(top[off..off + 192].try_into().unwrap())
        } else {
            deinterleave_4x64(top[off..off + 256].try_into().unwrap())
        };
        let (br, bg, bb) = if CHANNELS == 3 {
            deinterleave_3x64(bottom[off..off + 192].try_into().unwrap())
        } else {
            deinterleave_4x64(bottom[off..off + 256].try_into().unwrap())
        };
        y_top[i * 64..][..64].copy_from_slice(&bt601_y_u8_64(tr, tg, tb));
        y_bottom[i * 64..][..64].copy_from_slice(&bt601_y_u8_64(br, bg, bb));
        let (cb, cr) = bt601_chroma_pair_u8_64(tr, tg, tb, br, bg, bb);
        cb_row[i * 32..][..32].copy_from_slice(&cb);
        cr_row[i * 32..][..32].copy_from_slice(&cr);
    }

    let rem_start = simd64_count * 64;
    let simd16_count = (width - rem_start) / 16;
    let _chunk_bytes = CHANNELS * 16;
    for j in 0..simd16_count {
        let x = rem_start + j * 16;
        let off = x * CHANNELS;
        let (tr, tg, tb) = if CHANNELS == 3 {
            deinterleave_3x16(top[off..off + 48].try_into().unwrap())
        } else {
            deinterleave_4x16(top[off..off + 64].try_into().unwrap())
        };
        let (br, bg, bb) = if CHANNELS == 3 {
            deinterleave_3x16(bottom[off..off + 48].try_into().unwrap())
        } else {
            deinterleave_4x16(bottom[off..off + 64].try_into().unwrap())
        };
        y_top[x..][..16].copy_from_slice(&bt601_y_u8_16(tr, tg, tb).to_array());
        y_bottom[x..][..16].copy_from_slice(&bt601_y_u8_16(br, bg, bb).to_array());
        let (cb, cr) = bt601_chroma_pair_u8_16(tr, tg, tb, br, bg, bb);
        cb_row[x / 2..][..8].copy_from_slice(&cb);
        cr_row[x / 2..][..8].copy_from_slice(&cr);
    }

    let tail_x = rem_start + simd16_count * 16;
    for block in (tail_x / 2)..(width / 2) {
        let x = block * 2;
        let mut cb_sum = 0_i32;
        let mut cr_sum = 0_i32;
        for (row, y_dst) in [(top, &mut y_top[x..x + 2]), (bottom, &mut y_bottom[x..x + 2])] {
            for (px, luma_out) in row[x * CHANNELS..][..CHANNELS * 2].as_chunks::<CHANNELS>().0.iter().zip(y_dst) {
                let (r, g, b) = (i32::from(px[0]), i32::from(px[1]), i32::from(px[2]));
                *luma_out = ((77 * r + 150 * g + 29 * b + 128) >> 8) as u8;
                cb_sum += -22 * r - 42 * g + 64 * b;
                cr_sum += 64 * r - 54 * g - 10 * b;
            }
        }
        cb_row[block] = (128 + ((cb_sum + 256) >> 9)).clamp(0, 255) as u8;
        cr_row[block] = (128 + ((cr_sum + 256) >> 9)).clamp(0, 255) as u8;
    }
}

fn pack_rgb8_to_wide_row_pair<const CHANNELS: usize>(
    source: &[u8], width: usize, depth: u8, luma: &mut [u16], cb_row: &mut [u16], cr_row: &mut [u16],
) {
    let stride = width * CHANNELS;
    let (top, bottom) = source.split_at(stride);
    let (y_top, y_bottom) = luma.split_at_mut(width);
    let target_max = (1_i32 << depth) - 1;
    let center = 1_i32 << (depth - 1);
    let scale = |v: Simd<u8, 16>| (v.cast::<i32>() * Simd::splat(target_max) + Simd::splat(127)) / Simd::splat(255);

    let simd_count = width / 16;
    let chunk_bytes = CHANNELS * 16;
    for i in 0..simd_count {
        let off = i * chunk_bytes;
        let (tr, tg, tb) = if CHANNELS == 3 {
            deinterleave_3x16(top[off..off + 48].try_into().unwrap())
        } else {
            deinterleave_4x16(top[off..off + 64].try_into().unwrap())
        };
        let (br, bg, bb) = if CHANNELS == 3 {
            deinterleave_3x16(bottom[off..off + 48].try_into().unwrap())
        } else {
            deinterleave_4x16(bottom[off..off + 64].try_into().unwrap())
        };
        let (tr, tg, tb) = (scale(tr), scale(tg), scale(tb));
        let (br, bg, bb) = (scale(br), scale(bg), scale(bb));
        y_top[i * 16..][..16].copy_from_slice(&bt601_y_16(tr, tg, tb).cast::<u16>().to_array());
        y_bottom[i * 16..][..16].copy_from_slice(&bt601_y_16(br, bg, bb).cast::<u16>().to_array());
        let (cb, cr) = bt601_chroma_pair_16(tr, tg, tb, br, bg, bb, center, target_max);
        cb_row[i * 8..][..8].copy_from_slice(&cb.cast::<u16>().to_array());
        cr_row[i * 8..][..8].copy_from_slice(&cr.cast::<u16>().to_array());
    }

    let tail_x = simd_count * 16;
    for block in (tail_x / 2)..(width / 2) {
        let x = block * 2;
        let mut cb_sum = 0_i32;
        let mut cr_sum = 0_i32;
        for (row, y_dst) in [(top, &mut y_top[x..x + 2]), (bottom, &mut y_bottom[x..x + 2])] {
            for (px, luma_out) in row[x * CHANNELS..][..CHANNELS * 2].as_chunks::<CHANNELS>().0.iter().zip(y_dst) {
                let r = (i32::from(px[0]) * target_max + 127) / 255;
                let g = (i32::from(px[1]) * target_max + 127) / 255;
                let b = (i32::from(px[2]) * target_max + 127) / 255;
                *luma_out = ((19_595 * r + 38_470 * g + 7_471 * b + (1 << 15)) >> 16) as u16;
                cb_sum += -11_058 * r - 21_710 * g + 32_768 * b;
                cr_sum += 32_768 * r - 27_439 * g - 5_329 * b;
            }
        }
        cb_row[block] = (center + ((cb_sum + (1 << 17)) >> 18)).clamp(0, target_max) as u16;
        cr_row[block] = (center + ((cr_sum + (1 << 17)) >> 18)).clamp(0, target_max) as u16;
    }
}

#[inline(always)]
fn load_rgb16_x8(chunk: &[u8; 48]) -> (Simd<i32, 8>, Simd<i32, 8>, Simd<i32, 8>) {
    let mut padded = [0u8; 64];
    padded[..48].copy_from_slice(chunk);
    let v = Simd::<u8, 64>::from_array(padded);
    let r = simd_swizzle!(v, [0, 1, 6, 7, 12, 13, 18, 19, 24, 25, 30, 31, 36, 37, 42, 43]);
    let g = simd_swizzle!(v, [2, 3, 8, 9, 14, 15, 20, 21, 26, 27, 32, 33, 38, 39, 44, 45]);
    let b = simd_swizzle!(v, [4, 5, 10, 11, 16, 17, 22, 23, 28, 29, 34, 35, 40, 41, 46, 47]);
    (Simd::<u16, 8>::from_le_bytes(r).cast::<i32>(), Simd::<u16, 8>::from_le_bytes(g).cast::<i32>(), Simd::<u16, 8>::from_le_bytes(b).cast::<i32>())
}

#[inline(always)]
fn load_rgb16_x16(chunk: &[u8; 96]) -> (Simd<i32, 16>, Simd<i32, 16>, Simd<i32, 16>) {
    let (r0, g0, b0) = load_rgb16_x8(chunk[..48].try_into().unwrap());
    let (r1, g1, b1) = load_rgb16_x8(chunk[48..].try_into().unwrap());
    (
        simd_swizzle!(r0, r1, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]),
        simd_swizzle!(g0, g1, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]),
        simd_swizzle!(b0, b1, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]),
    )
}

fn pack_rgb16_row_pair_i32(source: &[u8], width: usize, depth: u8, luma: &mut [u16], cb_row: &mut [u16], cr_row: &mut [u16]) {
    let (top, bottom) = source.split_at(width * 6);
    let (y_top, y_bottom) = luma.split_at_mut(width);
    let center = 1_i32 << (depth - 1);
    let max_sample = 2 * center - 1;

    let (top_chunks, top_tail) = top.as_chunks::<96>();
    let (bot_chunks, bot_tail) = bottom.as_chunks::<96>();
    let (yt_chunks, yt_tail) = y_top.as_chunks_mut::<16>();
    let (yb_chunks, yb_tail) = y_bottom.as_chunks_mut::<16>();
    let (cb_chunks, cb_tail) = cb_row.as_chunks_mut::<8>();
    let (cr_chunks, cr_tail) = cr_row.as_chunks_mut::<8>();

    for (((((tc, bc), yt), yb), cbd), crd) in top_chunks.iter().zip(bot_chunks).zip(yt_chunks).zip(yb_chunks).zip(cb_chunks).zip(cr_chunks) {
        let (tr, tg, tb) = load_rgb16_x16(tc);
        let (br, bg, bb) = load_rgb16_x16(bc);
        *yt = bt601_y_16(tr, tg, tb).cast::<u16>().to_array();
        *yb = bt601_y_16(br, bg, bb).cast::<u16>().to_array();
        let (cb, cr) = bt601_chroma_pair_16(tr, tg, tb, br, bg, bb, center, max_sample);
        *cbd = cb.cast::<u16>().to_array();
        *crd = cr.cast::<u16>().to_array();
    }

    for (((((tc, bc), yt), yb), cbd), crd) in top_tail
        .as_chunks::<12>()
        .0
        .iter()
        .zip(bot_tail.as_chunks::<12>().0)
        .zip(yt_tail.as_chunks_mut::<2>().0)
        .zip(yb_tail.as_chunks_mut::<2>().0)
        .zip(cb_tail)
        .zip(cr_tail)
    {
        let mut cb_sum = 0_i32;
        let mut cr_sum = 0_i32;
        for (row, y_dst) in [(tc.as_slice(), yt.as_mut_slice()), (bc.as_slice(), yb.as_mut_slice())] {
            for (&[r0, r1, g0, g1, b0, b1], luma_out) in row.as_chunks::<6>().0.iter().zip(y_dst) {
                let r = i32::from(u16::from_le_bytes([r0, r1]));
                let g = i32::from(u16::from_le_bytes([g0, g1]));
                let b = i32::from(u16::from_le_bytes([b0, b1]));
                *luma_out = ((19_595 * r + 38_470 * g + 7_471 * b + (1 << 15)) >> 16) as u16;
                cb_sum += -11_058 * r - 21_710 * g + 32_768 * b;
                cr_sum += 32_768 * r - 27_439 * g - 5_329 * b;
            }
        }
        *cbd = (center + ((cb_sum + (1 << 17)) >> 18)).clamp(0, max_sample) as u16;
        *crd = (center + ((cr_sum + (1 << 17)) >> 18)).clamp(0, max_sample) as u16;
    }
}

fn pack_rgb16_row_pair_i64(source: &[u8], width: usize, depth: u8, luma: &mut [u16], cb_row: &mut [u16], cr_row: &mut [u16]) {
    let (top, bottom) = source.split_at(width * 6);
    let (y_top, y_bottom) = luma.split_at_mut(width);
    let center = 1_i64 << (depth - 1);
    for (block, (cb, cr)) in cb_row.iter_mut().zip(cr_row).enumerate() {
        let x = block * 2;
        let mut cb_sum = 0_i64;
        let mut cr_sum = 0_i64;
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
        *cb = (center + ((cb_sum + (1 << 17)) >> 18)).clamp(0, 2 * center - 1) as u16;
        *cr = (center + ((cr_sum + (1 << 17)) >> 18)).clamp(0, 2 * center - 1) as u16;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Yuv420;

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
                simd_yuv.pack_rgb(&pixels, depth).unwrap();

                let mut ref_yuv = Yuv420::<u16>::new(width as u16, height as u16).unwrap();
                let [ry, rcb, rcr] = ref_yuv.planes_mut();
                for (((source, luma), cb_row), cr_row) in pixels
                    .chunks_exact(width * 12)
                    .zip(ry.chunks_exact_mut(width * 2))
                    .zip(rcb.chunks_exact_mut(width / 2))
                    .zip(rcr.chunks_exact_mut(width / 2))
                {
                    pack_rgb16_row_pair_i64(source, width, depth, luma, cb_row, cr_row);
                }
                assert_eq!(simd_yuv.planes_mut()[0], ref_yuv.planes_mut()[0], "y16 mismatch depth={depth} {width}x{height}");
                assert_eq!(simd_yuv.planes_mut()[1], ref_yuv.planes_mut()[1], "cb16 mismatch depth={depth} {width}x{height}");
                assert_eq!(simd_yuv.planes_mut()[2], ref_yuv.planes_mut()[2], "cr16 mismatch depth={depth} {width}x{height}");
            }
        }
    }
}
