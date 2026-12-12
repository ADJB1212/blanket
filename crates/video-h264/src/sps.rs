use bitreader::BitReader;
use blanket_codec_common::{CodecErrorKind, validate_dimensions};
use blanket_video::ColorInfo;
use pyo3::prelude::*;

use crate::decoder::corrupt;

pub(super) fn parse(nal: &[u8]) -> PyResult<Option<ColorInfo>> {
    let invalid = || corrupt("invalid H.264 sequence parameter set");
    let [_, profile, _, _, payload @ ..] = nal else { return Err(invalid()) };
    if !matches!(profile, 66 | 77 | 88 | 100) {
        return Err(CodecErrorKind::Unsupported.into_pyerr("unsupported H.264 profile".to_owned(), Some("MP4"), "decode"));
    }
    // Remove emulation prevention bytes before reading the SPS bit fields.
    let mut rbsp = Vec::new();
    rbsp.try_reserve_exact(payload.len()).map_err(|_| pyo3::exceptions::PyMemoryError::new_err("cannot allocate H.264 parameter set"))?;
    for (i, &byte) in payload.iter().enumerate() {
        if byte != 3 || i < 2 || payload[i - 2..i] != [0, 0] {
            rbsp.push(byte);
        }
    }
    let mut bits = BitReader::new(&rbsp);
    let (width, height) = dimensions(&mut bits, *profile).ok_or_else(invalid)?;
    validate_dimensions(width, height).map_err(|msg| CodecErrorKind::ResourceLimit.into_pyerr(msg, Some("MP4"), "decode"))?;
    color(&mut bits).map_err(|_| invalid())
}

// Unsigned Exp-Golomb code. Signed fields use the same code lengths.
fn ue(bits: &mut BitReader<'_>) -> Option<u32> {
    let mut zeros = 0;
    while !bits.read_bool().ok()? {
        zeros += 1;
        if zeros == 32 {
            return None;
        }
    }
    if zeros == 0 {
        return Some(0);
    }
    Some((1 << zeros) - 1 + bits.read_u32(zeros).ok()?)
}

fn scaling_lists(bits: &mut BitReader<'_>) -> Option<()> {
    for i in 0..8 {
        if !bits.read_bool().ok()? {
            continue;
        }
        let mut scale = 8;
        for _ in 0..if i < 6 { 16 } else { 64 } {
            let code = ue(bits)?;
            let delta = if code % 2 == 0 { -i64::from(code / 2) } else { i64::from(code.div_ceil(2)) };
            scale = (scale + delta).rem_euclid(256);
            if scale == 0 {
                break;
            }
        }
    }
    Some(())
}

// Follow seq_parameter_set_data through frame cropping for 8-bit 4:2:0.
fn dimensions(bits: &mut BitReader<'_>, profile: u8) -> Option<(u32, u32)> {
    ue(bits)?; // SPS id
    if profile == 100 {
        if ue(bits)? != 1 || ue(bits)? != 0 || ue(bits)? != 0 {
            return None;
        }
        bits.skip(1).ok()?;
        if bits.read_bool().ok()? {
            scaling_lists(bits)?;
        }
    }
    ue(bits)?; // log2_max_frame_num_minus4
    match ue(bits)? {
        0 => {
            ue(bits)?;
        }
        1 => {
            bits.skip(1).ok()?;
            ue(bits)?;
            ue(bits)?;
            let count = ue(bits)?;
            if count > 255 {
                return None;
            }
            for _ in 0..count {
                ue(bits)?;
            }
        }
        2 => {}
        _ => return None,
    }
    ue(bits)?; // max_num_ref_frames
    bits.skip(1).ok()?;
    let mut width = ue(bits)?.checked_add(1)?.checked_mul(16)?;
    let rows = ue(bits)?.checked_add(1)?;
    let fields = if bits.read_bool().ok()? {
        1
    } else {
        bits.skip(1).ok()?;
        2
    };
    let mut height = rows.checked_mul(16 * fields)?;
    bits.skip(1).ok()?;
    if bits.read_bool().ok()? {
        let horizontal = ue(bits)?.checked_add(ue(bits)?)?;
        let vertical = ue(bits)?.checked_add(ue(bits)?)?;
        width = width.checked_sub(horizontal.checked_mul(2)?)?;
        height = height.checked_sub(vertical.checked_mul(2 * fields)?)?;
    }
    Some((width, height))
}

fn color(bits: &mut BitReader<'_>) -> bitreader::Result<Option<ColorInfo>> {
    if !bits.read_bool()? {
        return Ok(None);
    }
    if bits.read_bool()? && bits.read_u8(8)? == 255 {
        bits.skip(32)?;
    }
    if bits.read_bool()? {
        bits.skip(1)?;
    }
    if !bits.read_bool()? {
        return Ok(None);
    }
    bits.skip(3)?;
    let full_range = bits.read_bool()?;
    let matrix_coefficients = if bits.read_bool()? {
        bits.skip(16)?;
        bits.read_u16(8)?
    } else {
        2
    };
    Ok(Some(ColorInfo { full_range, matrix_coefficients }))
}
