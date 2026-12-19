//! Playback edits and APNG delta planning.

use blanket_core::{Image, PixelMode};
use blanket_image_ops::convert::{convert, convert_palette_alpha, convert_transparent_alpha};
use pyo3::exceptions::{PyIndexError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyInt};

type Bounds = (usize, usize, usize, usize);
type PlannedFrame = (usize, Option<Bounds>, f64, u8, u8);
type FramePlan = ((u32, u32), Vec<PlannedFrame>);

fn frame_index(frame: i64, len: usize) -> PyResult<usize> {
    let index = if frame < 0 { len as i64 + frame } else { frame };
    if index < 0 || index as usize >= len {
        return Err(PyIndexError::new_err("playback frame index out of range"));
    }
    Ok(index as usize)
}

fn validate_animation(images: &[PyRef<'_, Image>], matching_mode: bool) -> PyResult<()> {
    let Some(first) = images.first() else {
        return Err(PyValueError::new_err("the animation must contain at least one frame"));
    };
    if first.width() == 0 || first.height() == 0 || images.iter().any(|image| image.size() != first.size() || image.bit_depth() != first.bit_depth())
    {
        return Err(PyValueError::new_err("animation frames must have matching nonempty sizes and sample depths"));
    }
    if matching_mode && images.iter().any(|image| image.mode() != first.mode()) {
        return Err(PyValueError::new_err("animation frames must have matching modes"));
    }
    Ok(())
}

#[pyfunction]
pub(crate) fn _validate_animation(images: Vec<PyRef<'_, Image>>, matching_mode: bool) -> PyResult<()> {
    validate_animation(&images, matching_mode)
}

/// Map output frames to their playback indices and optional duration overrides.
#[pyfunction]
#[pyo3(signature = (images, *, hold=None, duplicate=None, reverse=false))]
pub(crate) fn _edit_frame_plan(
    images: Vec<PyRef<'_, Image>>, hold: Option<(i64, f64)>, duplicate: Option<(i64, u32)>, reverse: bool,
) -> PyResult<Vec<(usize, Option<f64>)>> {
    validate_animation(&images, true)?;
    let len = images.len();
    let mut plan: Vec<_> = (0..len).map(|i| (i, None)).collect();
    match (hold, duplicate, reverse) {
        (Some((frame, duration)), None, false) => {
            if !duration.is_finite() || duration < 0.0 {
                return Err(PyValueError::new_err("duration must be finite and nonnegative"));
            }
            plan[frame_index(frame, len)?].1 = Some(duration);
        }
        (None, Some((frame, count)), false) => {
            let index = frame_index(frame, len)?;
            if count == 0 {
                return Err(PyValueError::new_err("count must be positive"));
            }
            let total = len.saturating_add(count as usize);
            let (width, height) = images[0].size();
            if total > blanket_codec_common::max_image_pixels() / width as usize / height as usize {
                return Err(PyValueError::new_err("duplicate exceeds the sequence pixel limit"));
            }
            plan.splice(index + 1..index + 1, std::iter::repeat_n((index, None), count as usize));
        }
        (None, None, true) => plan.reverse(),
        _ => return Err(PyValueError::new_err("expected one playback edit")),
    }
    Ok(plan)
}

fn rgba(py: Python<'_>, image: &Image, transparency: Option<&Bound<'_, PyAny>>) -> PyResult<Image> {
    if image.palette().is_some() {
        if let Some(value) = transparency {
            if value.is_instance_of::<PyInt>() {
                return convert_palette_alpha(py, image, "RGBA", None, Some(value.extract()?), None);
            }
            if value.is_instance_of::<PyBytes>() {
                return convert_palette_alpha(py, image, "RGBA", Some(value.extract()?), None, None);
            }
        }
    } else if matches!(image.pixel_mode(), PixelMode::One | PixelMode::L | PixelMode::Rgb)
        && let Some(value) = transparency
    {
        let key = if value.is_instance_of::<PyInt>() { vec![value.extract()?] } else { value.extract()? };
        return convert_transparent_alpha(py, image, "RGBA", key, None);
    }
    convert(py, image, "RGBA", None)
}

fn is_opaque(py: Python<'_>, image: &Image, has_transparency_key: bool) -> PyResult<bool> {
    if has_transparency_key {
        return Ok(false);
    }
    if let Some((mode, _)) = image.palette() {
        return Ok(*mode == PixelMode::Rgb);
    }
    let mode = image.pixel_mode();
    if matches!(mode, PixelMode::La | PixelMode::Rgba) {
        let pixels = image.pixel_data()?;
        use blanket_core::pixels::alpha_is_opaque;
        return Ok(py.detach(|| if mode == PixelMode::La { alpha_is_opaque::<2>(pixels) } else { alpha_is_opaque::<4>(pixels) }));
    }
    Ok(true)
}

fn area(bounds: Bounds) -> usize {
    (bounds.2 - bounds.0) * (bounds.3 - bounds.1)
}

fn plan_source_frames(
    py: Python<'_>, images: &[PyRef<'_, Image>], durations: &[f64], start: usize, choose_disposal: bool,
) -> PyResult<Vec<PlannedFrame>> {
    let mut records = Vec::with_capacity(images.len() - start);
    let mut base = start;
    let delta =
        |a: usize, b: usize| Ok::<_, PyErr>(blanket_composite::chops::_difference_bbox(py, &images[a], &images[b], None)?.unwrap_or((0, 0, 1, 1)));
    let mut bounds = None;
    for (i, &duration) in durations.iter().enumerate().skip(start) {
        let mut disposal = 0;
        let mut next_bounds = None;
        if i + 1 < images.len() {
            let keep = delta(i + 1, i)?;
            next_bounds = Some(keep);
            if choose_disposal && i > start && area(keep) > 1 {
                let restore = delta(i + 1, base)?;
                if area(restore) < area(keep) {
                    disposal = 2;
                    next_bounds = Some(restore);
                }
            }
        }
        records.push((i, bounds, duration, disposal, 0));
        if disposal == 0 {
            base = i;
        }
        bounds = next_bounds;
    }
    Ok(records)
}

#[pyfunction]
pub(crate) fn _png_frame_plan(
    py: Python<'_>, images: Vec<PyRef<'_, Image>>, durations: Vec<f64>, disposals: Vec<u8>, blends: Vec<u8>,
    transparencies: Vec<Option<Bound<'_, PyAny>>>, default_image: bool, duration_known: bool, optimize: bool, choose_disposal: bool,
) -> PyResult<FramePlan> {
    let start = usize::from(default_image);
    if images.len() <= start || [durations.len(), disposals.len(), blends.len(), transparencies.len()].iter().any(|&n| n != images.len()) {
        return Err(PyValueError::new_err("invalid frame arrays"));
    }
    let canvas = images.iter().fold((0, 0), |(w, h), image| (w.max(image.width()), h.max(image.height())));
    if optimize
        && images
            .iter()
            .all(|image| image.size() == canvas && image.pixel_mode() == images[0].pixel_mode() && image.bit_depth() == images[0].bit_depth())
        && disposals.iter().chain(&blends).all(|&value| value == 0)
    {
        return Ok((canvas, plan_source_frames(py, &images, &durations, start, choose_disposal)?));
    }
    if images.iter().any(|image| image.bit_depth() != 8) {
        let records = (start..images.len()).map(|i| (i, None, durations[i], disposals[i], blends[i])).collect();
        return Ok((canvas, records));
    }
    let mut records: Vec<PlannedFrame> = Vec::new();
    let mut comparison_base: Option<(usize, Option<Bounds>)> = None;
    for (position, frame) in images.iter().enumerate().skip(start) {
        let mut bbox = None;
        let (duration, disposal, blend) = (durations[position], disposals[position], blends[position]);
        let replaces_pixels = blend == 0 || is_opaque(py, frame, transparencies[position].is_some())?;
        if let Some((base_index, clear)) = comparison_base
            && replaces_pixels
            && disposal != 1
            && frame.size() == images[base_index].size()
        {
            let base = &images[base_index];
            let clear = clear.map(|(l, t, r, b)| (l as u32, t as u32, r as u32, b as u32));
            let direct = frame.pixel_mode() == base.pixel_mode()
                && frame.palette().is_none()
                && base.palette().is_none()
                && (clear.is_none() || matches!(frame.pixel_mode(), PixelMode::La | PixelMode::Rgba))
                && transparencies[position].is_none()
                && transparencies[base_index].is_none();
            if direct {
                bbox = blanket_composite::chops::_difference_bbox(py, frame, base, clear)?;
            } else {
                let current = rgba(py, frame, transparencies[position].as_ref())?;
                let comparison = rgba(py, base, transparencies[base_index].as_ref())?;
                bbox = blanket_composite::chops::_difference_bbox(py, &current, &comparison, clear)?;
            }
            if bbox.is_none()
                && !optimize
                && duration_known
                && disposal == 0
                && let Some((_, _, previous_duration, 0, previous_blend)) = records.last_mut()
                && *previous_blend == blend
                && blanket_codecs::codecs::frame_delay(*previous_duration + duration).is_ok()
            {
                *previous_duration += duration;
                continue;
            }
            if bbox.is_none() && optimize {
                bbox = Some((0, 0, 1, 1));
            }
        }
        // PREVIOUS leaves the pre-frame canvas intact, even across consecutive frames.
        if disposal == 1 || (disposal == 2 && records.is_empty()) {
            let (width, height) = if records.is_empty() && !default_image { canvas } else { frame.size() };
            comparison_base = Some((position, Some(bbox.unwrap_or((0, 0, width as usize, height as usize)))));
        } else if disposal == 0 {
            comparison_base = replaces_pixels.then_some((position, None));
        }
        records.push((position, bbox, duration, disposal, blend));
    }
    Ok((canvas, records))
}
