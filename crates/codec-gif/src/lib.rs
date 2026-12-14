#![feature(portable_simd)]

use std::borrow::{Borrow, Cow};
use std::simd::cmp::SimdPartialEq;
use std::simd::num::SimdUint;
use std::simd::{Select, Simd};

use blanket_codec_common::codec_error;
use blanket_core::progress::Progress;
use blanket_core::{Image, PixelMode};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// Writes palette colors over `pixels`, skipping entries with zero alpha.
fn composite_indexed(pixels: &mut [[u8; 4]], indices: &[u8], colors: &[[u8; 4]; 256]) {
    let table = colors.map(u32::from_ne_bytes);
    let alpha_mask = Simd::splat(u32::from_ne_bytes([0, 0, 0, 255]));
    let mut done = 0;
    for (block, indices) in pixels.as_chunks_mut::<8>().0.iter_mut().zip(indices.as_chunks::<8>().0) {
        let new = Simd::<u32, 8>::gather_or_default(&table, Simd::<u8, 8>::from_array(*indices).cast::<usize>());
        let old = Simd::<u32, 8>::from_array(block.map(u32::from_ne_bytes));
        let merged = (new & alpha_mask).simd_ne(Simd::splat(0)).select(new, old);
        *block = merged.to_array().map(u32::to_ne_bytes);
        done += 8;
    }
    for (pixel, &index) in pixels[done..].iter_mut().zip(&indices[done..]) {
        let color = colors[usize::from(index)];
        if color[3] != 0 {
            *pixel = color;
        }
    }
}

pub fn decode_sequence(data: &[u8]) -> Result<blanket_codec_common::Sequence, String> {
    decode_frames(data, None, &Progress::default()).map_err(String::from)
}

pub fn decode_frame(data: &[u8], target: usize) -> Result<blanket_codec_common::Sequence, String> {
    decode_frames(data, Some(target), &Progress::default()).map_err(String::from)
}

pub fn index_sequence(data: &[u8]) -> Result<blanket_codec_common::SequenceInfo, String> {
    use blanket_codec_common::{SequenceInfo, validate_frame_budget};
    let mut options = gif::DecodeOptions::new();
    options.skip_frame_decoding(true);
    options.check_frame_consistency(true);
    let mut decoder = options.read_info(std::io::Cursor::new(data)).map_err(|e| e.to_string())?;
    let (width, height) = (u32::from(decoder.width()), u32::from(decoder.height()));
    let mut total = 0;
    let mut sequence = SequenceInfo::default();
    while decoder.next_frame_info().map_err(|e| e.to_string())?.is_some() {
        validate_frame_budget(&mut total, width, height)?;
        sequence.count += 1;
    }
    sequence.loop_count = match decoder.repeat() {
        gif::Repeat::Infinite => Some(0),
        gif::Repeat::Finite(0) => None,
        gif::Repeat::Finite(n) => Some(u32::from(n)),
    };
    if sequence.count == 0 {
        return Err("GIF contains no frames".into());
    }
    Ok(sequence)
}

pub fn decode_frames(
    data: &[u8], target: Option<usize>, progress: &Progress,
) -> Result<blanket_codec_common::Sequence, blanket_codec_common::DecodeError> {
    use blanket_codec_common::{Frame, Sequence, decode_checkpoint, validate_frame_budget};
    if target == Some(0) {
        return Ok(Sequence { frames: vec![decode_first_frame(data)?], ..Sequence::default() });
    }
    // A still GIF needs no RGBA compositing canvas.
    if target.is_none()
        && let Ok(info) = index_sequence(data)
        && info.count == 1
    {
        let (frame, has_palette) = first_frame(data)?;
        if has_palette {
            return Ok(Sequence { frames: vec![frame], loop_count: info.loop_count, ..Sequence::default() });
        }
    }
    let mut options = gif::DecodeOptions::new();
    options.check_frame_consistency(true);
    options.set_memory_limit(gif::MemoryLimit::Bytes(std::num::NonZeroU64::new(blanket_codec_common::max_image_pixels() as u64 * 4).unwrap()));
    let mut decoder = options.read_info(std::io::Cursor::new(data)).map_err(|e| e.to_string())?;
    let (width, height) = (u32::from(decoder.width()), u32::from(decoder.height()));
    blanket_codec_common::validate_dimensions(width, height)?;
    let palette = decoder.global_palette().map(<[u8]>::to_vec);
    let background_index = decoder.bg_color();
    let background = background_index.and_then(|i| palette.as_deref()?.get(i * 3..i * 3 + 3)).map_or([0; 4], |p| [p[0], p[1], p[2], 255]);
    let mut canvas = blanket_core::raster::alloc_pixels(width as usize * height as usize * 4).map_err(|e| e.to_string())?;
    let mut sequence = Sequence::default();
    let mut total = 0;
    let mut previous = Vec::new();
    let mut frame_index = 0;
    let mut transparent_background = false;
    while let Some(frame) = decoder.read_next_frame().map_err(|e| e.to_string())? {
        validate_frame_budget(&mut total, width, height)?;
        let (x, y, w, h) = (u32::from(frame.left), u32::from(frame.top), u32::from(frame.width), u32::from(frame.height));
        if x + w > width || y + h > height {
            return Err("GIF frame outside canvas".into());
        }
        let entries = frame.palette.as_deref().or(palette.as_deref()).ok_or("missing GIF palette")?;
        let clear = if let Some(index) = frame.transparent {
            entries.get(usize::from(index) * 3..usize::from(index) * 3 + 3).map_or([0; 4], |p| [p[0], p[1], p[2], 0])
        } else {
            background
        };
        if frame_index == 0 {
            transparent_background = frame.transparent.is_some();
            canvas.as_chunks_mut::<4>().0.fill(clear);
        }
        let terminal = target == Some(frame_index);
        if !terminal && frame.dispose == gif::DisposalMethod::Previous && w != 0 {
            previous.clear();
            for row in y..y + h {
                let start = (row as usize * width as usize + x as usize) * 4;
                previous.extend_from_slice(&canvas[start..start + w as usize * 4]);
            }
        }
        let mut colors = [[0; 4]; 256];
        for (dst, &[r, g, b]) in colors.iter_mut().zip(entries.as_chunks::<3>().0) {
            *dst = [r, g, b, 255];
        }
        if let Some(index) = frame.transparent {
            colors[usize::from(index)][3] = 0;
        }
        for row in 0..h as usize {
            let src = row * w as usize;
            let dst = (y as usize + row) * width as usize + x as usize;
            let pixels = &mut canvas.as_chunks_mut::<4>().0[dst..dst + w as usize];
            composite_indexed(pixels, &frame.buffer[src..src + w as usize], &colors);
        }
        if target.is_none_or(|target| target == frame_index) {
            let image = if frame_index == 0 {
                indexed_image(width, height, frame, Some(entries), background_index.unwrap_or(0) as u8)?
            } else if transparent_background {
                let pixels = if terminal { std::mem::take(&mut canvas) } else { canvas.clone() };
                Image::from_pixels(width, height, PixelMode::Rgba, pixels, Some("GIF".into())).map_err(|error| error.to_string())?
            } else {
                let pixels = blanket_convert_kernels::simd::convert(&canvas, PixelMode::Rgba, PixelMode::Rgb);
                Image::from_pixels(width, height, PixelMode::Rgb, pixels, Some("GIF".into())).map_err(|error| error.to_string())?
            };
            sequence.frames.push(Frame { image, duration: Some(f64::from(frame.delay) * 10.0), disposal: frame.dispose as u8, blend: 0 });
        }
        decode_checkpoint(progress)?;
        if terminal {
            return Ok(sequence);
        }
        frame_index += 1;
        if frame.dispose == gif::DisposalMethod::Previous && w != 0 {
            if previous.len() == canvas.len() {
                std::mem::swap(&mut canvas, &mut previous);
            } else {
                for (row, saved) in (y..y + h).zip(previous.chunks_exact(w as usize * 4)) {
                    let start = (row as usize * width as usize + x as usize) * 4;
                    canvas[start..start + w as usize * 4].copy_from_slice(saved);
                }
            }
        } else if frame.dispose == gif::DisposalMethod::Background {
            for row in y..y + h {
                let start = row as usize * width as usize + x as usize;
                canvas.as_chunks_mut::<4>().0[start..start + w as usize].fill(clear);
            }
        }
    }
    sequence.loop_count = match decoder.repeat() {
        gif::Repeat::Infinite => Some(0),
        gif::Repeat::Finite(0) => None,
        gif::Repeat::Finite(n) => Some(u32::from(n)),
    };
    if sequence.frames.is_empty() {
        return Err("GIF contains no frames".into());
    }
    Ok(sequence)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SequenceDelta {
    Disabled,
    PreserveDisposal,
    Automatic,
}

fn delta_frame<'a>(frame: &gif::Frame<'a>, base: &gif::Frame<'_>, global: &[u8]) -> Option<gif::Frame<'a>> {
    let width = usize::from(frame.width);
    let height = usize::from(frame.height);
    let colors = frame.palette.as_deref().unwrap_or(global).as_chunks::<3>().0;
    let base_colors = base.palette.as_deref().unwrap_or(global).as_chunks::<3>().0;
    let (mut left, mut top, mut right, mut bottom) = (width, height, 0, 0);
    for (y, (row, old_row)) in frame.buffer.chunks_exact(width).zip(base.buffer.chunks_exact(width)).enumerate() {
        let mut changed = row
            .iter()
            .zip(old_row)
            .enumerate()
            .filter(|&(_, (&new, &old))| Some(new) != frame.transparent && colors[usize::from(new)] != base_colors[usize::from(old)]);
        if let Some((x, _)) = changed.next() {
            left = left.min(x);
            right = right.max(changed.next_back().map_or(x, |(last, _)| last) + 1);
            top = top.min(y);
            bottom = y + 1;
        }
    }
    if right == 0 {
        (left, top, right, bottom) = (0, 0, 1, 1);
    }
    if (right - left, bottom - top) == (width, height) {
        return None;
    }
    let buffer = (top..bottom).flat_map(|y| frame.buffer[y * width + left..y * width + right].iter().copied()).collect();
    Some(gif::Frame {
        left: left as u16,
        top: top as u16,
        width: (right - left) as u16,
        height: (bottom - top) as u16,
        delay: frame.delay,
        dispose: frame.dispose,
        transparent: frame.transparent,
        palette: frame.palette.clone(),
        buffer: Cow::Owned(buffer),
        ..gif::Frame::default()
    })
}

pub fn encode_sequence(sequence: &blanket_codec_common::Sequence<impl Borrow<Image>>) -> PyResult<Vec<u8>> {
    encode_sequence_with_delta(sequence, SequenceDelta::Disabled)
}

pub fn encode_sequence_with_delta(sequence: &blanket_codec_common::Sequence<impl Borrow<Image>>, delta: SequenceDelta) -> PyResult<Vec<u8>> {
    let first = sequence.frames.first().ok_or_else(|| PyValueError::new_err("empty sequence"))?.image.borrow();
    if first.width() == 0 || first.height() == 0 || first.width() > 65535 || first.height() > 65535 {
        return Err(PyValueError::new_err("GIF dimensions must be between 1 and 65535"));
    }
    let mut global = Vec::new();
    let mut transparent = None;
    if let Some((mode, entries)) = first.palette() {
        for (index, entry) in entries.chunks_exact(mode.channels()).enumerate() {
            global.extend_from_slice(&entry[..3]);
            match entry.get(3).copied() {
                None | Some(255) => {}
                Some(0) if transparent.is_none() => transparent = Some(index as u8),
                _ => return Err(PyValueError::new_err("GIF shared palettes allow a single fully transparent entry")),
            }
        }
    }
    let keep = delta == SequenceDelta::Automatic
        && transparent.is_none()
        && (!global.is_empty()
            || sequence
                .frames
                .iter()
                .all(|frame| frame.image.borrow().pixel_data().is_ok_and(|pixels| pixels.as_chunks::<4>().0.iter().all(|pixel| pixel[3] != 0))));
    let mut output = Vec::new();
    {
        let mut encoder = gif::Encoder::new(&mut output, first.width() as u16, first.height() as u16, &global).map_err(codec_error)?;
        if let Some(count) = sequence.loop_count {
            encoder.set_repeat(if count == 0 { gif::Repeat::Infinite } else { gif::Repeat::Finite(count as u16) }).map_err(codec_error)?;
        }
        let mut pixels = Vec::new();
        let mut base = None;
        for frame in &sequence.frames {
            let image = frame.image.borrow();
            let (width, height) = (first.width() as u16, first.height() as u16);
            let source = image.pixel_data()?;
            if image.size() != first.size() || (global.is_empty() && image.pixel_mode() != PixelMode::Rgba) {
                return Err(PyValueError::new_err("GIF frames must share the canvas size and use RGBA or a shared palette"));
            }
            if image.palette() != first.palette() {
                return Err(PyValueError::new_err("GIF frames must use the same shared palette"));
            }
            let mut encoded = if global.is_empty() {
                pixels.clear();
                pixels.extend_from_slice(source);
                gif::Frame::from_rgba_speed(width, height, &mut pixels, 10)
            } else {
                if source.iter().any(|&index| usize::from(index) >= global.len() / 3) {
                    return Err(PyValueError::new_err("GIF frame index exceeds the shared palette size"));
                }
                gif::Frame { width, height, transparent, buffer: Cow::Borrowed(source), ..gif::Frame::default() }
            };
            encoded.delay = (frame.duration.unwrap_or(0.0) / 10.0) as u16;
            use gif::DisposalMethod::{Any, Background, Keep, Previous};
            encoded.dispose = if keep {
                Keep
            } else {
                gif::DisposalMethod::from_u8(frame.disposal).ok_or_else(|| PyValueError::new_err("invalid GIF disposal"))?
            };
            let cropped =
                if matches!(encoded.dispose, Keep | Previous) { base.as_ref().and_then(|base| delta_frame(&encoded, base, &global)) } else { None };
            encoder.write_frame(cropped.as_ref().unwrap_or(&encoded)).map_err(codec_error)?;
            if delta != SequenceDelta::Disabled {
                match encoded.dispose {
                    Keep if encoded.transparent.is_none_or(|index| !encoded.buffer.contains(&index)) => base = Some(encoded),
                    Previous => {}
                    Any | Background | Keep => base = None,
                }
            }
        }
    }
    Ok(output)
}

pub fn decode_gif(data: &[u8]) -> Result<Image, String> {
    Ok(decode_first_frame(data)?.image)
}

fn decode_first_frame(data: &[u8]) -> Result<blanket_codec_common::Frame, String> {
    first_frame(data).map(|(frame, _)| frame)
}

/// Decode frame zero as an indexed image, reporting whether any palette was present.
fn first_frame(data: &[u8]) -> Result<(blanket_codec_common::Frame, bool), String> {
    let mut options = gif::DecodeOptions::new();
    options.check_frame_consistency(true);
    options.set_memory_limit(gif::MemoryLimit::Bytes(std::num::NonZeroU64::new(blanket_codec_common::max_image_pixels() as u64 * 4).unwrap()));
    let mut decoder = options.read_info(std::io::Cursor::new(data)).map_err(|error| error.to_string())?;
    let (width, height) = (u32::from(decoder.width()), u32::from(decoder.height()));
    blanket_codec_common::validate_dimensions(width, height)?;
    let global_palette = decoder.global_palette().map(<[u8]>::to_vec);
    let background = decoder.bg_color().unwrap_or(0) as u8;
    let frame = decoder.read_next_frame().map_err(|error| error.to_string())?.ok_or("GIF contains no frames")?;
    if u32::from(frame.left) + u32::from(frame.width) > width || u32::from(frame.top) + u32::from(frame.height) > height {
        return Err("GIF frame outside canvas".into());
    }
    let palette = frame.palette.as_deref().or(global_palette.as_deref());
    let image = indexed_image(width, height, frame, palette, background)?;
    Ok((
        blanket_codec_common::Frame { image, duration: Some(f64::from(frame.delay) * 10.0), disposal: frame.dispose as u8, blend: 0 },
        palette.is_some(),
    ))
}

fn indexed_image(width: u32, height: u32, frame: &gif::Frame<'_>, palette: Option<&[u8]>, background: u8) -> Result<Image, String> {
    let mut pixels = blanket_core::buffers::reserved(width as usize * height as usize).map_err(|error| error.to_string())?;
    pixels.resize(width as usize * height as usize, frame.transparent.unwrap_or(background));
    for row in 0..usize::from(frame.height) {
        let offset = row * usize::from(frame.width);
        let source = &frame.buffer[offset..offset + usize::from(frame.width)];
        let start = (usize::from(frame.top) + row) * width as usize + usize::from(frame.left);
        pixels[start..start + source.len()].copy_from_slice(source);
    }
    let mut image = Image::from_pixels(width, height, PixelMode::L, pixels, Some("GIF".into())).map_err(|error| error.to_string())?;
    if let Some(palette) = palette
        && palette.as_chunks::<3>().0.iter().enumerate().any(|(index, color)| *color != [index as u8; 3])
    {
        image.set_palette_data(Some((PixelMode::Rgb, palette.to_vec()))).map_err(|error| error.to_string())?;
    }
    Ok(image)
}

pub fn encode_gif(image: &Image, pixels: &[u8]) -> PyResult<Vec<u8>> {
    if image.width() == 0 || image.height() == 0 {
        return Err(PyValueError::new_err("cannot encode an empty image"));
    }
    if image.width() > 65535 || image.height() > 65535 {
        return Err(PyValueError::new_err("GIF dimensions must be between 1 and 65535"));
    }
    let mut output = Vec::new();
    if let Some((mode, entries)) = &image.palette() {
        let mut palette = Vec::with_capacity(entries.len());
        let mut transparent = None;
        let mut remap_transparency = false;
        for (index, entry) in entries.chunks_exact(mode.channels()).enumerate() {
            palette.extend_from_slice(&entry[..3]);
            if *mode == PixelMode::Rgba && entry[3] == 0 {
                remap_transparency |= transparent.is_some();
                transparent.get_or_insert(index as u8);
            }
        }
        let required = usize::from(pixels.iter().copied().max().unwrap_or(0)) + 1;
        palette.resize(palette.len().max(required * 3), 0);
        let buffer = if let Some(index) = transparent.filter(|_| remap_transparency) {
            Cow::Owned(pixels.iter().map(|&pixel| if entries.get(usize::from(pixel) * 4 + 3) == Some(&0) { index } else { pixel }).collect())
        } else {
            Cow::Borrowed(pixels)
        };
        let frame = gif::Frame { width: image.width() as u16, height: image.height() as u16, transparent, buffer, ..gif::Frame::default() };
        gif::Encoder::new(&mut output, frame.width, frame.height, &palette).map_err(codec_error)?.write_frame(&frame).map_err(codec_error)?;
    } else if image.pixel_mode() == PixelMode::L {
        let mut used = [false; 256];
        for &value in pixels {
            used[usize::from(value)] = true;
        }
        let mut palette = Vec::with_capacity(768);
        let mut indices = [0; 256];
        for (value, &present) in used.iter().enumerate() {
            if present {
                indices[value] = (palette.len() / 3) as u8;
                palette.extend_from_slice(&[value as u8; 3]);
            }
        }
        let buffer = if palette.len() == 768 { Cow::Borrowed(pixels) } else { Cow::Owned(pixels.iter().map(|&v| indices[usize::from(v)]).collect()) };
        let frame = gif::Frame { width: image.width() as u16, height: image.height() as u16, buffer, ..gif::Frame::default() };
        gif::Encoder::new(&mut output, frame.width, frame.height, &palette).map_err(codec_error)?.write_frame(&frame).map_err(codec_error)?;
    } else {
        let (width, height) = (image.width() as u16, image.height() as u16);
        let mut frame = match image.pixel_mode() {
            PixelMode::Rgb => gif::Frame::from_rgb(width, height, pixels),
            PixelMode::Rgba => gif::Frame::from_rgba(width, height, &mut pixels.to_vec()),
            mode => return Err(codec_error(format!("cannot write mode {} as GIF", mode.as_str()))),
        };
        frame.dispose = gif::DisposalMethod::Background;
        gif::Encoder::new(&mut output, width, height, &[]).map_err(codec_error)?.write_frame(&frame).map_err(codec_error)?;
    }

    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn indexed_composite_skips_transparent_entries_across_blocks_and_tails() {
        let mut colors = [[0; 4]; 256];
        for (i, color) in colors.iter_mut().enumerate() {
            *color = [i as u8, (i * 3) as u8, (i * 7) as u8, if i % 5 == 0 { 0 } else { 255 }];
        }
        for count in [0, 1, 7, 8, 9, 16, 23] {
            let indices: Vec<u8> = (0..count).map(|i| (i * 37 + 3) as u8).collect();
            let background: Vec<[u8; 4]> = (0..count).map(|i| [9, i as u8, 8, 7]).collect();
            let mut actual = background.clone();
            composite_indexed(&mut actual, &indices, &colors);
            let expected: Vec<[u8; 4]> =
                background.iter().zip(&indices).map(|(&old, &i)| if colors[usize::from(i)][3] != 0 { colors[usize::from(i)] } else { old }).collect();
            assert_eq!(actual, expected);
        }
    }

    #[test]
    fn empty_animation_returns_an_error() {
        let sequence = blanket_codec_common::Sequence::<Image>::default();
        assert!(encode_sequence(&sequence).is_err());
    }
}
