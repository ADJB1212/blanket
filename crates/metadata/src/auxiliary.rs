use std::collections::HashSet;

use blanket_codec_heif::{AuxiliaryImage, LinkedImage, auxiliary_images};
use pyo3::prelude::*;

use crate::isobmff::take_box;
use crate::tiff::{invalid, slice};

#[pyfunction]
pub fn _container_auxiliary(py: Python<'_>, data: &[u8], format: &str) -> PyResult<Vec<AuxiliaryImage>> {
    py.detach(|| match format {
        "JPEG" => crate::mpf::auxiliary_images(data),
        "HEIF" | "AVIF" => auxiliary_images(data, format, linked_images(data)?).map_err(|err| err.into_pyerr(Some(format))),
        _ => Ok(Vec::new()),
    })
}

fn linked_images(mut data: &[u8]) -> PyResult<Vec<LinkedImage>> {
    while !data.is_empty() {
        let (kind, payload) = take_box(&mut data)?;
        if kind == b"meta" {
            return meta_links(slice(payload, 4, payload.len().saturating_sub(4))?);
        }
    }
    Ok(Vec::new())
}

fn meta_links(mut data: &[u8]) -> PyResult<Vec<LinkedImage>> {
    let mut primary = None;
    let mut tone_maps = HashSet::new();
    let mut references = None;
    let mut links = Vec::new();
    while !data.is_empty() {
        let (kind, payload) = take_box(&mut data)?;
        match kind {
            b"pitm" => primary = Some(item_id(payload, 4, payload.first() == Some(&1))?),
            b"iinf" => read_tone_map_ids(payload, &mut tone_maps)?,
            b"iref" => references = Some(payload),
            b"grpl" => read_stereo_pairs(payload, &mut links)?,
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
                links.push(("gain_map", gain, None));
            }
        }
    }
    Ok(links)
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
