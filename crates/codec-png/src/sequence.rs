use std::borrow::Borrow;
use std::io::Cursor;

use blanket_codec_common::{DecodeError, Frame, SaveOptions, Sequence, codec_error, validate_frame_budget};
use blanket_core::progress::Progress;
use blanket_core::{Image, PixelMode};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

trait CanvasSample: Copy + Into<u64> + Send + Sync {
    const MAX_SAMPLE: u64;
    fn read(bytes: &[u8]) -> Self;
    fn value(value: u64) -> Self;
    fn pack(canvas: &[[Self; 4]], mode: PixelMode) -> Vec<u8>;
    fn pack_owned(canvas: Vec<[Self; 4]>, mode: PixelMode) -> Vec<u8> {
        Self::pack(&canvas, mode)
    }
    fn composite(src: [Self; 4], dst: &mut [Self; 4], over: bool, clear: [Self; 4]) {
        let max = Self::MAX_SAMPLE;
        let sa = src[3].into();
        let da = dst[3].into();
        if !over || sa == max || (da == 0 && sa != 0) {
            *dst = src;
            return;
        }
        if sa == 0 {
            if da == 0 {
                *dst = clear;
            }
            return;
        }
        let source_weight = sa * max;
        let destination_weight = da * (max - sa);
        let alpha = source_weight + destination_weight;
        for c in 0..3 {
            dst[c] = Self::value((src[c].into() * source_weight + dst[c].into() * destination_weight + alpha / 2) / alpha);
        }
        dst[3] = Self::value((alpha + max / 2) / max);
    }
    fn copy_row(source: &[u8], color: png::ColorType, canvas: &mut [[Self; 4]]) -> bool;
}

impl CanvasSample for u8 {
    const MAX_SAMPLE: u64 = 255;
    fn read(bytes: &[u8]) -> Self {
        bytes[0]
    }
    fn value(value: u64) -> Self {
        value as u8
    }
    fn pack(canvas: &[[Self; 4]], mode: PixelMode) -> Vec<u8> {
        match mode {
            PixelMode::One | PixelMode::L => canvas.iter().map(|pixel| pixel[0]).collect(),
            PixelMode::La => canvas.iter().map(|pixel| [pixel[0], pixel[3]]).collect::<Vec<_>>().into_flattened(),
            PixelMode::Rgb => blanket_convert_kernels::simd::convert(canvas.as_flattened(), PixelMode::Rgba, PixelMode::Rgb),
            PixelMode::Rgba => canvas.as_flattened().to_vec(),
            _ => unreachable!("validated APNG output mode"),
        }
    }
    fn copy_row(source: &[u8], color: png::ColorType, canvas: &mut [[Self; 4]]) -> bool {
        match color {
            png::ColorType::Rgba => canvas.as_flattened_mut().copy_from_slice(source),
            png::ColorType::Rgb => {
                for (dst, src) in canvas.iter_mut().zip(source.as_chunks::<3>().0) {
                    *dst = [src[0], src[1], src[2], 255];
                }
            }
            png::ColorType::Grayscale => {
                for (dst, &value) in canvas.iter_mut().zip(source) {
                    *dst = [value, value, value, 255];
                }
            }
            png::ColorType::GrayscaleAlpha => {
                for (dst, src) in canvas.iter_mut().zip(source.as_chunks::<2>().0) {
                    *dst = [src[0], src[0], src[0], src[1]];
                }
            }
            png::ColorType::Indexed => return false,
        }
        true
    }
    fn pack_owned(canvas: Vec<[Self; 4]>, mode: PixelMode) -> Vec<u8> {
        if mode == PixelMode::Rgba { canvas.into_flattened() } else { Self::pack(&canvas, mode) }
    }
}

impl CanvasSample for u16 {
    const MAX_SAMPLE: u64 = 65535;
    fn read(bytes: &[u8]) -> Self {
        u16::from_be_bytes([bytes[0], bytes[1]])
    }
    fn value(value: u64) -> Self {
        value as u16
    }
    fn pack(canvas: &[[Self; 4]], _mode: PixelMode) -> Vec<u8> {
        canvas.iter().map(|pixel| pixel.map(u16::to_le_bytes)).collect::<Vec<_>>().into_flattened().into_flattened()
    }
    fn copy_row(source: &[u8], color: png::ColorType, canvas: &mut [[Self; 4]]) -> bool {
        if color != png::ColorType::Rgba {
            return false;
        }
        for (src, dst) in source.as_chunks::<8>().0.iter().zip(canvas) {
            *dst = std::array::from_fn(|c| u16::from_be_bytes([src[c * 2], src[c * 2 + 1]]));
        }
        true
    }
}

fn palette_color(index: usize, palette: &[u8]) -> [u8; 3] {
    let start = index * 3;
    palette.get(start..start + 3).and_then(|rgb| rgb.try_into().ok()).unwrap_or([0; 3])
}

fn expand_indexed_pixel<T: CanvasSample>(pixel: &mut [T; 4], palette: &[u8], transparent_index: Option<usize>) {
    if pixel[3].into() != 0 || transparent_index.is_some() {
        let rgb = palette_color(pixel[0].into() as usize, palette);
        pixel[..3].copy_from_slice(&rgb.map(|value| T::value(u64::from(value))));
    }
}

pub fn decode_sequence(data: &[u8]) -> Result<Sequence, DecodeError> {
    decode_frames(data, None, &Progress::default())
}

pub fn decode_frame(data: &[u8], target: usize) -> Result<Sequence, DecodeError> {
    decode_frames(data, Some(target), &Progress::default())
}

pub fn index_sequence(data: &[u8]) -> Result<blanket_codec_common::SequenceInfo, String> {
    use blanket_codec_common::SequenceInfo;
    let mut reader = super::decoder(data).read_info().map_err(|e| e.to_string())?;
    let Some(animation) = reader.info().animation_control else {
        validate_frame_budget(&mut 0, reader.info().width, reader.info().height)?;
        return Ok(SequenceInfo { count: 1, ..SequenceInfo::default() });
    };
    let default_image = reader.info().frame_control.is_none();
    let count = animation.num_frames.checked_add(u32::from(default_image)).ok_or("APNG frame count overflow")?;
    let mut pixels = (reader.info().width as usize)
        .checked_mul(reader.info().height as usize)
        .and_then(|pixels| pixels.checked_mul(count.saturating_sub(1) as usize))
        .ok_or("APNG pixel count overflow")?;
    validate_frame_budget(&mut pixels, reader.info().width, reader.info().height)?;
    for _ in 1..count {
        reader.next_frame_info().map_err(|e| e.to_string())?;
    }
    if count == 0 {
        return Err("APNG contains no frames".into());
    }
    Ok(SequenceInfo { count: count as usize, loop_count: Some(animation.num_plays), default_image })
}

pub fn decode_frames(data: &[u8], target: Option<usize>, progress: &Progress) -> Result<Sequence, DecodeError> {
    let mut decoder = super::decoder(data);
    if decoder.read_header_info().map_err(DecodeError::with_diagnostic_source)?.color_type != png::ColorType::Indexed {
        decoder.set_transformations(png::Transformations::EXPAND);
    }
    let reader = decoder.read_info().map_err(DecodeError::with_diagnostic_source)?;
    let Some(animation) = reader.info().animation_control else {
        if reader.info().color_type == png::ColorType::Indexed {
            return super::decode_indexed(reader, progress).map(Sequence::single);
        }
        if reader.info().color_type == png::ColorType::Grayscale && reader.info().bit_depth == png::BitDepth::One {
            return super::decode_png_with_progress(data, progress).map(Sequence::single);
        }
        return super::decode_png_reader(reader, false, progress).map(Sequence::single);
    };
    if reader.info().bit_depth == png::BitDepth::Sixteen {
        decode_animation::<u16>(reader, animation, target, progress)
    } else {
        decode_animation::<u8>(reader, animation, target, progress)
    }
}

fn composite_rows<T: CanvasSample>(buffer: &[u8], canvas: &mut [[T; 4]], stride: usize, x: usize, output: &png::OutputInfo, over: bool) {
    let width = output.width as usize;
    let color = output.color_type;
    let step = color.samples() * size_of::<T>();
    let max = T::value(T::MAX_SAMPLE);
    let opaque = matches!(color, png::ColorType::Rgb | png::ColorType::Grayscale);
    let rows = (blanket_core::parallel::CHUNK_PIXELS / width).max(1).min(canvas.len() / stride);
    blanket_core::parallel::chunks_mut_above(canvas, stride * rows, 256 << 10, |band, dst| {
        for (i, row) in dst.chunks_exact_mut(stride).enumerate() {
            let src = &buffer[(band * rows + i) * output.line_size..][..output.line_size];
            let row = &mut row[x..x + width];
            if (!over || opaque) && T::copy_row(src, color, row) {
                continue;
            }
            for (pixel, dst) in src.chunks_exact(step).zip(row) {
                let sample = |c: usize| T::read(&pixel[c * size_of::<T>()..]);
                let src = match color {
                    png::ColorType::Grayscale => [sample(0), sample(0), sample(0), max],
                    png::ColorType::GrayscaleAlpha => [sample(0), sample(0), sample(0), sample(1)],
                    png::ColorType::Rgb => [sample(0), sample(1), sample(2), max],
                    png::ColorType::Rgba => [sample(0), sample(1), sample(2), sample(3)],
                    png::ColorType::Indexed => unreachable!(),
                };
                T::composite(src, dst, over, [T::value(0); 4]);
            }
        }
    });
}

fn decode_animation<T: CanvasSample>(
    mut reader: png::Reader<Cursor<&[u8]>>, animation: png::AnimationControl, target: Option<usize>, progress: &Progress,
) -> Result<Sequence, DecodeError> {
    let (width, height) = (reader.info().width, reader.info().height);
    let color_type = reader.info().color_type;
    let bit_depth = reader.info().bit_depth;
    let palette = reader.info().palette.as_deref().map(<[u8]>::to_vec);
    let alpha = reader.info().trns.as_deref().map(<[u8]>::to_vec);
    let color_key = match (color_type, bit_depth, alpha.as_deref()) {
        (png::ColorType::Grayscale, png::BitDepth::Eight, Some(&[gray])) => Some([u64::from(gray); 3]),
        (png::ColorType::Rgb, png::BitDepth::Eight, Some(&[r, g, b])) => Some([r, g, b].map(u64::from)),
        _ => None,
    };
    let indexed = reader.output_color_type().0 == png::ColorType::Indexed;
    let mut indexed_canvas = indexed;
    let default_image = reader.info().frame_control.is_none();
    let count = animation.num_frames.checked_add(u32::from(default_image)).ok_or("APNG frame count overflow")?;
    if count == 0 {
        return Err("APNG contains no frames".into());
    }
    let mut total =
        (width as usize).checked_mul(height as usize).and_then(|v| v.checked_mul(count as usize - 1)).ok_or("APNG pixel count overflow")?;
    validate_frame_budget(&mut total, width, height)?;
    let mut sequence = Sequence { loop_count: Some(animation.num_plays), default_image, ..Sequence::default() };
    let mut buffer =
        blanket_core::raster::alloc_pixels(reader.output_buffer_size().ok_or("PNG buffer overflow")?).map_err(DecodeError::with_source)?;
    let mut canvas = Vec::new();
    let length = width as usize * height as usize;
    canvas.try_reserve_exact(length).map_err(|_| "cannot allocate APNG canvas")?;
    let zero = T::value(0);
    let transparent_index = alpha.as_deref().and_then(|alpha| alpha.iter().position(|&sample| sample == 0));
    let mut opacity = [255; 256];
    if indexed && let Some(values) = &alpha {
        let count = values.len().min(opacity.len());
        opacity[..count].copy_from_slice(&values[..count]);
    }
    let mut clear = if indexed {
        let index = T::value(transparent_index.unwrap_or(0) as u64);
        [index, index, index, zero]
    } else {
        [zero; 4]
    };
    canvas.resize(length, clear);
    let mut previous = Vec::new();
    for frame_index in 0..count {
        if progress.enabled() && frame_index > 0 {
            reader.next_frame_info().map_err(DecodeError::with_diagnostic_source)?;
        }
        if indexed && reader.info().interlaced && bit_depth != png::BitDepth::Eight {
            buffer.fill(0);
        }
        let output = super::read_frame(&mut reader, &mut buffer, progress)?;
        let control = reader.info().frame_control;
        let (x, y) = control.map_or((0, 0), |c| (c.x_offset, c.y_offset));
        if output.width == 0
            || output.height == 0
            || x.checked_add(output.width).is_none_or(|v| v > width)
            || y.checked_add(output.height).is_none_or(|v| v > height)
        {
            return Err("APNG frame outside canvas".into());
        }
        let terminal = frame_index + 1 == count || target == Some(frame_index as usize);
        let restore_previous = control.is_some_and(|c| c.dispose_op == png::DisposeOp::Previous) && !terminal;
        // Decoding still validates the stream. Indexed frames can promote the canvas.
        if !indexed && restore_previous && target.is_some() && !(default_image && frame_index == 0) {
            continue;
        }
        if !indexed && !terminal && target.is_some() {
            if default_image && frame_index == 0 {
                continue;
            }
            if control.is_some_and(|c| c.dispose_op == png::DisposeOp::Background) {
                clear_region(&mut canvas, width, x, y, &output, clear);
                continue;
            }
        }
        if terminal {
            drop(std::mem::take(&mut previous));
        }
        if restore_previous {
            previous.clear();
            previous.try_reserve_exact(output.width as usize * output.height as usize).map_err(|_| "cannot allocate APNG snapshot")?;
            let band = &canvas[y as usize * width as usize..(y + output.height) as usize * width as usize];
            if output.width == width {
                previous.extend_from_slice(band);
            } else {
                for row in band.chunks_exact(width as usize) {
                    previous.extend_from_slice(&row[x as usize..(x + output.width) as usize]);
                }
            }
        }
        let bytes = size_of::<T>();
        let over = control.is_some_and(|c| c.blend_op == png::BlendOp::Over) && frame_index != u32::from(default_image);
        let stride = width as usize;
        if !indexed {
            let rows = &mut canvas[y as usize * stride..(y + output.height) as usize * stride];
            composite_rows(&buffer, rows, stride, x as usize, &output, over);
        } else {
            // Partial alpha can promote the entire indexed canvas, including saved pixels.
            let entries = palette.as_deref().ok_or("missing APNG palette")?;
            let bits = output.bit_depth as usize;
            for row in 0..output.height as usize {
                for col in 0..output.width as usize {
                    let index = (buffer[row * output.line_size + col * bits / 8] >> (8 - bits - col * bits % 8)) & ((1u16 << bits) - 1) as u8;
                    let value = T::value(u64::from(index));
                    let a = opacity[usize::from(index)];
                    let mut src = [value, value, value, T::value(u64::from(a))];
                    let position = (y as usize + row) * stride + x as usize + col;
                    if indexed_canvas && over && (1..255).contains(&a) && canvas[position][3].into() != 0 {
                        for pixel in canvas.iter_mut().chain(&mut previous) {
                            expand_indexed_pixel(pixel, entries, transparent_index);
                        }
                        indexed_canvas = false;
                        clear = [zero; 4];
                    }
                    if !indexed_canvas {
                        expand_indexed_pixel(&mut src, entries, transparent_index);
                    }
                    T::composite(src, &mut canvas[position], over, clear);
                }
            }
        }
        if terminal {
            drop(std::mem::take(&mut buffer));
        }
        if target.is_none_or(|target| target == frame_index as usize) {
            let indexed_with_clear = indexed_canvas && transparent_index.is_none() && canvas.iter().any(|pixel| pixel[3].into() == 0);
            let needs_alpha = bytes == 1
                && matches!(color_type, png::ColorType::Rgb | png::ColorType::Grayscale)
                && !(output.width == width
                    && output.height == height
                    && matches!(output.color_type, png::ColorType::Rgb | png::ColorType::Grayscale))
                && canvas.iter().any(|&[r, g, b, a]| a.into() == 0 && color_key != Some([r.into(), g.into(), b.into()]));
            let mode = if bytes == 2 || indexed && (!indexed_canvas || indexed_with_clear) {
                PixelMode::Rgba
            } else {
                match color_type {
                    png::ColorType::Grayscale if needs_alpha => PixelMode::La,
                    png::ColorType::Rgb if needs_alpha => PixelMode::Rgba,
                    png::ColorType::Grayscale if bit_depth == png::BitDepth::One => PixelMode::One,
                    png::ColorType::Grayscale | png::ColorType::Indexed => PixelMode::L,
                    png::ColorType::GrayscaleAlpha => PixelMode::La,
                    png::ColorType::Rgb => PixelMode::Rgb,
                    png::ColorType::Rgba => PixelMode::Rgba,
                }
            };
            let mut pixels = if terminal { T::pack_owned(std::mem::take(&mut canvas), mode) } else { T::pack(&canvas, mode) };
            if indexed_with_clear {
                let entries = palette.as_deref().ok_or("missing APNG palette")?;
                for pixel in pixels.as_chunks_mut::<4>().0 {
                    if pixel[3] != 0 {
                        let rgb = palette_color(usize::from(pixel[0]), entries);
                        pixel[..3].copy_from_slice(&rgb);
                    }
                }
            }
            let mut image = if bytes == 2 {
                Image::from_sample_bytes(width, height, PixelMode::Rgba, pixels, 16, Some("PNG".into()))
            } else {
                Image::from_pixels(width, height, mode, pixels, Some("PNG".into()))
            }
            .map_err(DecodeError::with_source)?;
            if indexed_canvas && !indexed_with_clear {
                image.set_palette_data(Some((PixelMode::Rgb, palette.clone().ok_or("missing APNG palette")?))).map_err(DecodeError::with_source)?;
            }
            sequence.frames.push(Frame {
                image,
                duration: control.map(|c| f64::from(c.delay_num) / f64::from(if c.delay_den == 0 { 100 } else { c.delay_den }) * 1000.0),
                disposal: control.map_or(0, |c| c.dispose_op as u8),
                blend: control.map_or(0, |c| c.blend_op as u8),
            });
        }
        if target == Some(frame_index as usize) {
            if frame_index + 1 == count {
                reader.finish().map_err(DecodeError::with_diagnostic_source)?;
            }
            return Ok(sequence);
        }
        if terminal {
            break;
        }
        if default_image && frame_index == 0 {
            canvas.fill(clear);
        } else if restore_previous {
            if previous.len() == canvas.len() {
                std::mem::swap(&mut canvas, &mut previous);
            } else if output.width == width {
                canvas[y as usize * width as usize..(y + output.height) as usize * width as usize].copy_from_slice(&previous);
            } else {
                for (row, saved) in (y..y + output.height).zip(previous.chunks_exact(output.width as usize)) {
                    let start = row as usize * width as usize + x as usize;
                    canvas[start..start + output.width as usize].copy_from_slice(saved);
                }
            }
        } else if control.is_some_and(|c| c.dispose_op == png::DisposeOp::Background) {
            clear_region(&mut canvas, width, x, y, &output, clear);
        }
    }
    reader.finish().map_err(DecodeError::with_diagnostic_source)?;
    Ok(sequence)
}

fn clear_region<T: CanvasSample>(canvas: &mut [[T; 4]], width: u32, x: u32, y: u32, output: &png::OutputInfo, clear: [T; 4]) {
    for row in y..y + output.height {
        let start = row as usize * width as usize + x as usize;
        canvas[start..start + output.width as usize].fill(clear);
    }
}

pub fn frame_delay(duration: f64) -> PyResult<(u16, u16)> {
    if !duration.is_finite() || !(0.0..=65_535_000.0).contains(&duration) {
        return Err(PyValueError::new_err("cannot write duration"));
    }
    let value = duration / 1000.0;
    let mut remaining = value;
    let (mut p0, mut q0, mut p1, mut q1) = (0u64, 1u64, 1u64, 0u64);
    loop {
        let a = remaining.floor() as u64;
        if (q1 != 0 && a > (65535 - q0) / q1) || (p1 != 0 && a > (65535 - p0) / p1) {
            break;
        }
        let (p2, q2) = (p0 + a * p1, q0 + a * q1);
        (p0, q0, p1, q1) = (p1, q1, p2, q2);
        let fraction = remaining - a as f64;
        if fraction == 0.0 {
            break;
        }
        remaining = 1.0 / fraction;
    }
    if q1 == 0 {
        return Err(PyValueError::new_err("cannot write duration"));
    }
    let k = (65535 - p0).checked_div(p1).unwrap_or(u64::MAX).min((65535 - q0) / q1);
    let (p2, q2) = (p0 + k * p1, q0 + k * q1);
    if q2 > 0 && (p2 as f64 / q2 as f64 - value).abs() < (p1 as f64 / q1 as f64 - value).abs() {
        (p1, q1) = (p2, q2);
    }
    let numerator = u16::try_from(p1).map_err(|_| PyValueError::new_err("cannot write duration"))?;
    Ok((numerator, q1 as u16))
}

pub fn encode_sequence(sequence: &Sequence<impl Borrow<Image>>, options: SaveOptions) -> PyResult<Vec<u8>> {
    if sequence.frames.is_empty() {
        return Err(PyValueError::new_err("empty sequence"));
    }
    let size = (
        sequence.frames.iter().map(|frame| frame.image.borrow().width()).max().unwrap(),
        sequence.frames.iter().map(|frame| frame.image.borrow().height()).max().unwrap(),
    );
    encode_sequence_regions(sequence, options, size, &vec![(0, 0); sequence.frames.len()])
}

pub fn encode_sequence_regions(
    sequence: &Sequence<impl Borrow<Image>>, options: SaveOptions, size: (u32, u32), offsets: &[(u32, u32)],
) -> PyResult<Vec<u8>> {
    let first = sequence.frames.first().ok_or_else(|| PyValueError::new_err("empty sequence"))?.image.borrow();
    if offsets.len() != sequence.frames.len() || (sequence.default_image && sequence.frames.len() < 2) {
        return Err(PyValueError::new_err("invalid animation frames or offsets"));
    }
    for (frame, &(x, y)) in sequence.frames.iter().zip(offsets) {
        let image = frame.image.borrow();
        if !matches!(image.pixel_mode(), PixelMode::One | PixelMode::L | PixelMode::La | PixelMode::Rgb | PixelMode::Rgba)
            || image.pixel_mode() != first.pixel_mode()
            || image.bit_depth() != first.bit_depth()
            || x.checked_add(image.width()).is_none_or(|right| right > size.0)
            || y.checked_add(image.height()).is_none_or(|bottom| bottom > size.1)
            || image.palette().as_ref().is_some_and(|(mode, _)| !matches!(mode, PixelMode::Rgb | PixelMode::Rgba))
        {
            return Err(PyValueError::new_err("invalid animation frame mode, depth, or bounds"));
        }
    }
    let mut output = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut output, size.0, size.1);
        encoder.set_color(if first.palette().is_some() {
            png::ColorType::Indexed
        } else {
            match first.pixel_mode() {
                PixelMode::One | PixelMode::L => png::ColorType::Grayscale,
                PixelMode::La => png::ColorType::GrayscaleAlpha,
                PixelMode::Rgb => png::ColorType::Rgb,
                _ => png::ColorType::Rgba,
            }
        });
        if let Some((mode, entries)) = &first.palette() {
            let mut rgb = Vec::new();
            let mut alpha = Vec::new();
            for entry in entries.chunks_exact(mode.channels()) {
                rgb.extend_from_slice(&entry[..3]);
                if *mode == PixelMode::Rgba {
                    alpha.push(entry[3]);
                }
            }
            let mut required = 0;
            for frame in &sequence.frames {
                let pixels = frame.image.borrow().pixel_data()?;
                if required < 255 {
                    required = required.max(pixels.iter().copied().max().unwrap_or(0));
                }
            }
            rgb.resize(rgb.len().max((usize::from(required) + 1) * 3), 0);
            encoder.set_palette(rgb);
            if !alpha.is_empty() {
                encoder.set_trns(alpha);
            }
        }
        encoder.set_depth(if first.bit_depth() > 8 {
            png::BitDepth::Sixteen
        } else if first.pixel_mode() == PixelMode::One {
            png::BitDepth::One
        } else {
            png::BitDepth::Eight
        });
        encoder
            .set_animated(
                u32::try_from(sequence.frames.len() - usize::from(sequence.default_image)).map_err(codec_error)?,
                sequence.loop_count.unwrap_or(0),
            )
            .map_err(codec_error)?;
        encoder.set_sep_def_img(sequence.default_image).map_err(codec_error)?;
        encoder.set_deflate_compression(if options.compress_level == 0 {
            png::DeflateCompression::NoCompression
        } else {
            png::DeflateCompression::Level(options.compress_level)
        });
        let mut writer = encoder.write_header().map_err(codec_error)?;
        let mut pixels = Vec::new();
        for (i, frame) in sequence.frames.iter().enumerate() {
            let image = frame.image.borrow();
            writer.reset_frame_position().map_err(codec_error)?;
            writer.set_frame_dimension(image.width(), image.height()).map_err(codec_error)?;
            writer.set_frame_position(offsets[i].0, offsets[i].1).map_err(codec_error)?;
            if !(sequence.default_image && i == 0) {
                let duration = frame.duration.unwrap_or(0.0);
                let (num, den) = frame_delay(duration)?;
                writer.set_frame_delay(num, den).map_err(codec_error)?;
                writer
                    .set_dispose_op(png::DisposeOp::from_u8(frame.disposal).ok_or_else(|| PyValueError::new_err("invalid APNG disposal"))?)
                    .map_err(codec_error)?;
                writer
                    .set_blend_op(png::BlendOp::from_u8(frame.blend).ok_or_else(|| PyValueError::new_err("invalid APNG blend"))?)
                    .map_err(codec_error)?;
            }
            if first.bit_depth() > 8 {
                let raw = image.raw_data()?;
                pixels.resize(raw.len(), 0);
                blanket_convert_kernels::simd::samples_to_be16(raw, &mut pixels, image.bit_depth());
                writer.write_image_data(&pixels).map_err(codec_error)?;
            } else if image.pixel_mode() == PixelMode::One {
                let packed = blanket_core::raster::pack_bilevel(image.pixel_data()?, image.width() as usize, image.height() as usize);
                writer.write_image_data(&packed).map_err(codec_error)?;
            } else {
                writer.write_image_data(image.pixel_data()?).map_err(codec_error)?;
            }
        }
        writer.finish().map_err(codec_error)?;
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalid_public_encoder_inputs_return_errors() {
        let sequence: Sequence<Image> = Sequence { frames: vec![], loop_count: None, default_image: false };
        assert!(encode_sequence(&sequence, SaveOptions::default()).is_err());
        assert!(encode_sequence_regions(&sequence, SaveOptions::default(), (1, 1), &[]).is_err());
        let image = Image::from_pixels(1, 1, PixelMode::Rgb, vec![0; 3], None).unwrap();
        assert!(super::super::encode_palette_png(&image, 1).is_err());
        assert!(super::super::encode_png(&image, &[], 1).is_err());
        let sequence = Sequence::single(image);
        assert!(encode_sequence_regions(&sequence, SaveOptions::default(), (1, 1), &[]).is_err());
    }

    #[test]
    fn canvas_packing_selects_output_channels_without_rgba_intermediate() {
        for count in [0, 1, 15, 16, 17, 65537] {
            let storage: Vec<[u8; 4]> = (0..count + 1).map(|i| std::array::from_fn(|c| (i * 71 + c * 37) as u8)).collect();
            let canvas = &storage[1..];
            for (mode, channels) in [
                (PixelMode::One, &[0][..]),
                (PixelMode::L, &[0]),
                (PixelMode::La, &[0, 3]),
                (PixelMode::Rgb, &[0, 1, 2]),
                (PixelMode::Rgba, &[0, 1, 2, 3]),
            ] {
                let expected: Vec<u8> = canvas.iter().flat_map(|pixel| channels.iter().map(move |&c| pixel[c])).collect();
                assert_eq!(<u8 as CanvasSample>::pack(canvas, mode), expected);
            }
        }
    }

    #[test]
    fn animated_sources_preserve_modes_and_sample_widths() {
        for wide in [false, true] {
            let samples = if wide { [0x1234_u16, 0x4567, 0x89ab, 0xcdef] } else { [17, 81, 157, 239] };
            let max = if wide { 65535 } else { 255 };
            for color in [png::ColorType::Grayscale, png::ColorType::GrayscaleAlpha, png::ColorType::Rgb, png::ColorType::Rgba] {
                let source: Vec<u16> = samples[..color.samples()].repeat(17 * 3);
                let pixels: Vec<u8> =
                    if wide { source.iter().flat_map(|v| v.to_be_bytes()).collect() } else { source.iter().map(|&v| v as u8).collect() };
                let mut encoded = Vec::new();
                let mut encoder = png::Encoder::new(&mut encoded, 17, 3);
                encoder.set_color(color);
                encoder.set_depth(if wide { png::BitDepth::Sixteen } else { png::BitDepth::Eight });
                encoder.set_animated(2, 0).unwrap();
                let mut writer = encoder.write_header().unwrap();
                writer.write_image_data(&pixels).unwrap();
                writer.set_dispose_op(png::DisposeOp::Previous).unwrap();
                writer.write_image_data(&pixels).unwrap();
                writer.finish().unwrap();
                let expected = match color {
                    png::ColorType::Grayscale => [samples[0], samples[0], samples[0], max],
                    png::ColorType::GrayscaleAlpha => [samples[0], samples[0], samples[0], samples[1]],
                    png::ColorType::Rgb => [samples[0], samples[1], samples[2], max],
                    _ => samples,
                }
                .repeat(17 * 3);
                let expected: Vec<u8> = if wide { expected.iter().flat_map(|v| v.to_le_bytes()).collect() } else { pixels };
                let sequence = decode_sequence(&encoded).unwrap();
                for frame in sequence.frames {
                    let mode = if wide {
                        PixelMode::Rgba
                    } else {
                        match color {
                            png::ColorType::Grayscale => PixelMode::L,
                            png::ColorType::GrayscaleAlpha => PixelMode::La,
                            png::ColorType::Rgb => PixelMode::Rgb,
                            _ => PixelMode::Rgba,
                        }
                    };
                    assert_eq!(frame.image.pixel_mode(), mode);
                    assert_eq!(frame.image.raw_data().unwrap(), expected);
                }
            }
        }
    }

    #[test]
    fn partial_disposal_restores_changing_regions_at_both_depths() {
        for wide in [false, true] {
            let max = if wide { 65535_u16 } else { 255 };
            let red = [max, 0, 0, max];
            let green = [0, max, 0, max];
            let blue = [0, 0, max, max];
            let frames = [
                (0, 0, 19, 5, png::DisposeOp::None, red),
                (2, 1, 17, 3, png::DisposeOp::Previous, green),
                (7, 2, 1, 1, png::DisposeOp::Previous, blue),
                (1, 0, 16, 2, png::DisposeOp::Background, green),
                (18, 4, 1, 1, png::DisposeOp::None, blue),
            ];
            let pack = |pixels: &[[u16; 4]], big_endian: bool| -> Vec<u8> {
                let samples = pixels.iter().flatten().copied();
                if !wide {
                    samples.map(|v| v as u8).collect()
                } else if big_endian {
                    samples.flat_map(u16::to_be_bytes).collect()
                } else {
                    samples.flat_map(u16::to_le_bytes).collect()
                }
            };
            let mut data = Vec::new();
            let mut encoder = png::Encoder::new(&mut data, 19, 5);
            encoder.set_color(png::ColorType::Rgba);
            encoder.set_depth(if wide { png::BitDepth::Sixteen } else { png::BitDepth::Eight });
            encoder.set_animated(frames.len() as u32, 0).unwrap();
            let mut writer = encoder.write_header().unwrap();
            for &(x, y, w, h, disposal, color) in &frames {
                writer.set_frame_position(0, 0).unwrap();
                writer.set_frame_dimension(w, h).unwrap();
                writer.set_frame_position(x, y).unwrap();
                writer.set_dispose_op(disposal).unwrap();
                writer.write_image_data(&pack(&vec![color; w as usize * h as usize], true)).unwrap();
            }
            writer.finish().unwrap();
            let sequence = decode_sequence(&data).unwrap();
            assert_eq!(sequence.frames.len(), frames.len());
            for (i, &(x, y, w, h, _, color)) in frames.iter().enumerate() {
                let mut expected = vec![red; 19 * 5];
                if i == 4 {
                    for row in 0..2 {
                        expected[row * 19 + 1..row * 19 + 17].fill([0; 4]);
                    }
                }
                for row in y..y + h {
                    expected[row as usize * 19 + x as usize..row as usize * 19 + (x + w) as usize].fill(color);
                }
                let image = &sequence.frames[i].image;
                assert_eq!(image.bit_depth(), if wide { 16 } else { 8 });
                assert_eq!(image.raw_data().unwrap(), pack(&expected, false));
            }
        }
    }
}
