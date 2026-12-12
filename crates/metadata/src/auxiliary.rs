use std::collections::HashSet;

use blanket_codec_heif::{AuxiliaryImage, LinkedImage, auxiliary_images};
use pyo3::prelude::*;

use crate::isobmff::take_box;
use crate::tiff::{invalid, slice};

#[pyfunction]
pub fn _container_auxiliary(py: Python<'_>, data: &[u8], format: &str) -> PyResult<Vec<AuxiliaryImage>> {
    py.detach(|| match format {
        "JPEG" => crate::mpf::auxiliary_images(data),
        "HEIF" | "AVIF" => auxiliary_images(data, format, linked_images(data)?.links).map_err(|err| err.into_pyerr(Some(format))),
        _ => Ok(Vec::new()),
    })
}

#[derive(Default)]
struct Items<'a> {
    links: Vec<LinkedImage>,
    maps: Vec<(u32, u32, u32)>,
    locations: &'a [u8],
    inline: &'a [u8],
}

fn linked_images(mut data: &[u8]) -> PyResult<Items<'_>> {
    while !data.is_empty() {
        let (kind, payload) = take_box(&mut data)?;
        if kind == b"meta" {
            return meta_links(slice(payload, 4, payload.len().saturating_sub(4))?);
        }
    }
    Ok(Items::default())
}

fn meta_links(mut data: &[u8]) -> PyResult<Items<'_>> {
    let mut primary = None;
    let mut tone_maps = HashSet::new();
    let mut references = None;
    let mut items = Items::default();
    while !data.is_empty() {
        let (kind, payload) = take_box(&mut data)?;
        match kind {
            b"pitm" => primary = Some(item_id(payload, 4, payload.first() == Some(&1))?),
            b"iinf" => read_tone_map_ids(payload, &mut tone_maps)?,
            b"iref" => references = Some(payload),
            b"grpl" => read_stereo_pairs(payload, &mut items.links)?,
            b"iloc" => items.locations = payload,
            b"idat" => items.inline = payload,
            _ => {}
        }
    }
    if let (Some(primary), Some(references)) = (primary, references)
        && !tone_maps.is_empty()
    {
        let wide = match references.first() {
            Some(0) => false,
            Some(1) => true,
            _ => return Err(invalid("invalid HEIF item reference version")),
        };
        let width = if wide { 4 } else { 2 };
        let mut boxes = slice(references, 4, references.len().saturating_sub(4))?;
        while !boxes.is_empty() {
            let (kind, payload) = take_box(&mut boxes)?;
            if kind != b"dimg" {
                continue;
            }
            let derived = item_id(payload, 0, wide)?;
            if !tone_maps.contains(&derived) {
                continue;
            }
            if slice(payload, width, 2)? != [0, 2] || payload.len() != 3 * width + 2 {
                return Err(invalid("invalid tone-map image references"));
            }
            let base = item_id(payload, width + 2, wide)?;
            let gain = item_id(payload, 2 * width + 2, wide)?;
            if base == primary || derived == primary {
                items.links.push(("gain_map", gain, None));
                items.maps.push((derived, base, gain));
            }
        }
    }
    Ok(items)
}

#[pyfunction]
pub fn _gain_map(py: Python<'_>, data: &[u8], format: &str) -> PyResult<(blanket_core::Image, blanket_core::Image, Vec<u8>)> {
    py.detach(|| {
        if format == "JPEG" {
            return crate::mpf::gain_map(data);
        }
        if !matches!(format, "HEIF" | "AVIF") {
            return Err(invalid("expected a gain-map JPEG, HEIF or AVIF"));
        }
        let items = linked_images(data)?;
        let &[(derived, base, gain)] = items.maps.as_slice() else {
            return Err(invalid("expected one HEIF tone-map item"));
        };
        let payload = tone_map_data(data, items.locations, items.inline, derived)?;
        let metadata = payload.strip_prefix(&[0]).ok_or_else(|| invalid("unsupported HEIF tone-map version"))?;
        let (base, gain) = blanket_codec_heif::gain_map_images(data, format, base, gain).map_err(|err| err.into_pyerr(Some(format)))?;
        Ok((base, gain, metadata.to_vec()))
    })
}

fn number(input: &mut &[u8], bytes: usize) -> PyResult<usize> {
    if bytes > 8 {
        return Err(invalid("invalid HEIF item field width"));
    }
    let mut buf = [0; 8];
    buf[8 - bytes..].copy_from_slice(slice(input, 0, bytes)?);
    *input = &input[bytes..];
    usize::try_from(u64::from_be_bytes(buf)).map_err(|_| invalid("HEIF item field overflow"))
}

fn tone_map_data(file: &[u8], mut locations: &[u8], inline: &[u8], id: u32) -> PyResult<Vec<u8>> {
    let version = number(&mut locations, 4)? >> 24;
    if version > 2 {
        return Err(invalid("unsupported HEIF item location version"));
    }
    let sizes = number(&mut locations, 2)?;
    let offset_size = sizes >> 12;
    let length_size = (sizes >> 8) & 15;
    let base_size = (sizes >> 4) & 15;
    let index_size = if version == 0 { 0 } else { sizes & 15 };
    let width = if version == 2 { 4 } else { 2 };
    for _ in 0..number(&mut locations, width)? {
        let item = number(&mut locations, width)?;
        let method = if version == 0 { 0 } else { number(&mut locations, 2)? & 15 };
        let reference = number(&mut locations, 2)?;
        let base = number(&mut locations, base_size)?;
        let count = number(&mut locations, 2)?;
        if item != id as usize {
            let skip = count * (index_size + offset_size + length_size);
            locations = locations.get(skip..).ok_or_else(|| invalid("truncated HEIF item extents"))?;
            continue;
        }
        let data = match (reference, method) {
            (0, 0) => file,
            (0, 1) => inline,
            _ => return Err(invalid("unsupported HEIF tone-map location")),
        };
        let mut result = Vec::new();
        for _ in 0..count {
            number(&mut locations, index_size)?;
            let start = base.checked_add(number(&mut locations, offset_size)?).ok_or_else(|| invalid("HEIF tone-map offset overflow"))?;
            let length = number(&mut locations, length_size)?;
            if length == 0 || length > 65535 - result.len() {
                return Err(invalid("invalid HEIF tone-map payload length"));
            }
            result.extend_from_slice(slice(data, start, length)?);
        }
        return Ok(result);
    }
    Err(invalid("missing HEIF tone-map location"))
}

fn read_tone_map_ids(data: &[u8], ids: &mut HashSet<u32>) -> PyResult<()> {
    let start = if data.first() == Some(&0) { 6 } else { 8 };
    let mut boxes = slice(data, start, data.len().saturating_sub(start))?;
    while !boxes.is_empty() {
        let (kind, payload) = take_box(&mut boxes)?;
        if kind != b"infe" {
            continue;
        }
        let type_offset = match payload.first() {
            Some(2) => 8,
            Some(3) => 10,
            _ => continue,
        };
        if slice(payload, type_offset, 4)? == b"tmap" {
            ids.insert(item_id(payload, 4, type_offset == 10)?);
        }
    }
    Ok(())
}

fn read_stereo_pairs(mut data: &[u8], links: &mut Vec<LinkedImage>) -> PyResult<()> {
    while !data.is_empty() {
        let (kind, payload) = take_box(&mut data)?;
        if kind != b"ster" {
            continue;
        }
        let group = item_id(payload, 4, true)?;
        if item_id(payload, 8, true)? != 2 {
            return Err(invalid("a stereo group must contain two images"));
        }
        links.push(("stereo_left", item_id(payload, 12, true)?, Some(group)));
        links.push(("stereo_right", item_id(payload, 16, true)?, Some(group)));
    }
    Ok(())
}

fn item_id(data: &[u8], offset: usize, wide: bool) -> PyResult<u32> {
    if wide {
        Ok(u32::from_be_bytes(slice(data, offset, 4)?.try_into().expect("four bytes")))
    } else {
        Ok(u32::from(u16::from_be_bytes(slice(data, offset, 2)?.try_into().expect("two bytes"))))
    }
}
