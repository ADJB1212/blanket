use std::collections::HashMap;

use blanket_codec_common::{DecodeError, validate_frame_budget};
use blanket_codec_heif::AuxiliaryImage;
use pyo3::prelude::*;

use crate::iptc::{Segment, jpeg_segments};
use crate::tiff::{Tiff, invalid, slice};

const XMP: &[u8] = b"http://ns.adobe.com/xap/1.0/\0";
const ISO_GAIN_MAP: &[u8] = b"urn:iso:std:iso:ts:21496:-1\0";
const MP_TYPE_MASK: u32 = 0xff_ffff;
const MP_FORMAT_MASK: u32 = 0x0700_0000;
const MP_STEREO: u32 = 0x02_0002;
const MP_GAIN_MAP: u32 = 0x05_0000;

struct MpImage<'a> {
    id: u32,
    offset: usize,
    attributes: u32,
    data: &'a [u8],
}

fn pictures(data: &[u8]) -> PyResult<Vec<(&'static str, u32, &[u8])>> {
    let segments = jpeg_segments(data)?;
    let mut indexes = segments.iter().filter(|segment| segment.marker == 0xe2 && data[segment.payload..segment.end].starts_with(b"MPF\0"));
    let Some(index) = indexes.next() else { return Ok(Vec::new()) };
    if indexes.next().is_some() {
        return Err(invalid("multiple JPEG MPF indexes"));
    }
    let tiff_offset = index.payload + 4;
    let tiff = Tiff::new(&data[tiff_offset..index.end])?;
    let count_tag = tiff.find(tiff.root, 0xb001)?.ok_or_else(|| invalid("missing JPEG MP image count"))?;
    if tiff.short(count_tag + 2)? != 4 || tiff.long(count_tag + 4)? != 1 {
        return Err(invalid("invalid JPEG MP image count"));
    }
    let count = tiff.long(count_tag + 8)? as usize;
    let table = tiff.find(tiff.root, 0xb002)?.ok_or_else(|| invalid("missing JPEG MP entries"))?;
    if count == 0 || tiff.short(table + 2)? != 7 || count.checked_mul(16) != Some(tiff.long(table + 4)? as usize) {
        return Err(invalid("invalid JPEG MP entry count"));
    }
    let entries = Tiff { data: tiff.value(table)?, little: tiff.little, root: 0 };
    let primary_attributes = entries.long(0)?;
    let primary_end = entries.long(4)? as usize;
    if entries.long(8)? != 0 || primary_end < index.end || primary_end > data.len() {
        return Err(invalid("invalid JPEG MP primary bounds"));
    }
    let roles = xmp_documents(data, &segments).find_map(|doc| container_roles(&doc, primary_end)).unwrap_or_default();
    let mut images = Vec::new();
    for i in 1..count {
        let pos = i * 16;
        let attributes = entries.long(pos)?;
        let length = entries.long(pos + 4)? as usize;
        let offset = (entries.long(pos + 8)? as usize).checked_add(tiff_offset).ok_or_else(|| invalid("JPEG MP offset overflow"))?;
        if length < 4 || offset < primary_end {
            return Err(invalid("invalid JPEG MP image bounds"));
        }
        images.push(MpImage { id: i as u32 + 1, offset, attributes, data: slice(data, offset, length)? });
    }
    images.sort_unstable_by_key(|image| image.offset);
    let mut end = primary_end;
    for image in &images {
        if image.offset < end {
            return Err(invalid("overlapping JPEG MP images"));
        }
        end = image.offset + image.data.len();
    }
    if primary_attributes & MP_TYPE_MASK == MP_STEREO {
        images.push(MpImage { id: 1, offset: 0, attributes: primary_attributes, data: &data[..primary_end] });
    }
    images.sort_unstable_by_key(|image| image.id);
    let mut result = Vec::new();
    for MpImage { id, offset, attributes, data: encoded } in images {
        let kind_code = attributes & MP_TYPE_MASK;
        if kind_code >> 16 == 1 || attributes & MP_FORMAT_MASK != 0 {
            continue;
        }
        let kind = match kind_code {
            MP_GAIN_MAP => "gain_map",
            MP_STEREO => "stereo",
            _ => roles.get(&(offset, encoded.len())).copied().unwrap_or_else(|| secondary_role(encoded)),
        };
        if kind == "preview" {
            continue;
        }
        result.push((kind, id, encoded));
    }
    Ok(result)
}

pub(super) fn gain_map(data: &[u8]) -> PyResult<(blanket_core::Image, blanket_core::Image, Vec<u8>)> {
    let mut maps = pictures(data)?.into_iter().filter(|entry| entry.0 == "gain_map");
    let (_, _, encoded) = maps.next().ok_or_else(|| invalid("missing JPEG MPF gain map"))?;
    if maps.next().is_some() {
        return Err(invalid("ambiguous JPEG gain maps"));
    }
    let mut metadata = None;
    for segment in jpeg_segments(encoded)? {
        if segment.marker == 0xe2
            && let Some(payload) = encoded[segment.payload..segment.end].strip_prefix(ISO_GAIN_MAP)
            && metadata.replace(payload).is_some()
        {
            return Err(invalid("duplicate ISO gain map metadata"));
        }
    }
    let metadata = metadata.ok_or_else(|| invalid("missing ISO 21496-1 metadata"))?;
    let mut total = 0;
    for input in [data, encoded] {
        let header = blanket_codec_jpeg::inspect(input).map_err(jpeg_error)?;
        validate_frame_budget(&mut total, header.width, header.height).map_err(jpeg_error)?;
    }
    let primary = blanket_codec_jpeg::decode_jpeg(data).map_err(|err| err.into_pyerr(Some("JPEG")))?;
    let image = blanket_codec_jpeg::decode_jpeg(encoded).map_err(|err| err.into_pyerr(Some("JPEG")))?;
    Ok((primary, image, metadata.to_vec()))
}

pub(super) fn auxiliary_images(data: &[u8]) -> PyResult<Vec<AuxiliaryImage>> {
    let mut total = 0;
    let mut result = Vec::new();
    for (kind, id, encoded) in pictures(data)? {
        let header = blanket_codec_jpeg::inspect(encoded).map_err(jpeg_error)?;
        validate_frame_budget(&mut total, header.width, header.height).map_err(jpeg_error)?;
        let image =
            blanket_codec_jpeg::decode_jpeg(encoded).map_err(|err| err.with_context(format!("JPEG MP image {id}")).into_pyerr(Some("JPEG")))?;
        result.push((kind, id, None, image));
    }
    Ok(result)
}

fn jpeg_error(message: String) -> PyErr {
    DecodeError::from(message).into_pyerr(Some("JPEG"))
}

fn xmp_documents<'a>(data: &'a [u8], segments: &'a [Segment]) -> impl Iterator<Item = roxmltree::Document<'a>> {
    segments.iter().filter(|segment| segment.marker == 0xe1).filter_map(|segment| {
        let text = std::str::from_utf8(data[segment.payload..segment.end].strip_prefix(XMP)?).ok()?;
        roxmltree::Document::parse(text.trim_end_matches('\0')).ok()
    })
}

fn container_roles(doc: &roxmltree::Document<'_>, primary_end: usize) -> Option<HashMap<(usize, usize), &'static str>> {
    const CONTAINER: &str = "http://ns.google.com/photos/1.0/container/";
    const ITEM: &str = "http://ns.google.com/photos/1.0/container/item/";
    let directory = doc.descendants().find(|node| node.has_tag_name((CONTAINER, "Directory")))?;
    let mut items = directory.descendants().filter(|node| node.attribute((ITEM, "Semantic")).is_some());
    let primary = items.next()?;
    if primary.attribute((ITEM, "Semantic"))? != "Primary" {
        return None;
    }
    let mut offset = primary_end.checked_add(primary.attribute((ITEM, "Padding")).unwrap_or("0").parse().ok()?)?;
    let mut roles = HashMap::new();
    for item in items {
        let length = item.attribute((ITEM, "Length"))?.parse().ok()?;
        if let Some(kind) = match item.attribute((ITEM, "Semantic"))? {
            "GainMap" => Some("gain_map"),
            "Depth" | "DepthMap" | "Disparity" => Some("depth"),
            "Alpha" => Some("alpha"),
            "Thumbnail" | "Preview" => Some("preview"),
            _ => None,
        } {
            roles.insert((offset, length), kind);
        }
        offset = offset.checked_add(length)?;
    }
    Some(roles)
}

fn secondary_role(data: &[u8]) -> &'static str {
    let Ok(segments) = jpeg_segments(data) else { return "other" };
    if segments.iter().any(|segment| segment.marker == 0xe2 && data[segment.payload..segment.end].starts_with(ISO_GAIN_MAP)) {
        return "gain_map";
    }
    for doc in xmp_documents(data, &segments) {
        let matches = |namespace| {
            doc.descendants()
                .any(|node| node.tag_name().namespace() == Some(namespace) || node.attributes().any(|attr| attr.namespace() == Some(namespace)))
        };
        if matches("http://ns.adobe.com/hdr-gain-map/1.0/") {
            return "gain_map";
        }
        if matches("http://ns.google.com/photos/1.0/depthmap/") {
            return "depth";
        }
    }
    "other"
}
