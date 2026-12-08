//! Read embedded C2PA stores and their JUMBF contents.

use minicbor::Decoder;
use minicbor::data::Type;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

use super::iptc::jpeg_segments;
use super::isobmff::{box_header, take_box};
use super::tiff::{invalid, slice};

const TYPE_SUFFIX: &[u8] = b"\x00\x11\x00\x10\x80\x00\x00\xaa\x00\x38\x9b\x71";
const HEIF_UUID: &[u8] = b"\xd8\xfe\xc3\xd6\x1b\x0e\x48\x3c\x92\x97\x58\x28\x87\x7e\xc4\x81";
const MAX_STORE_SIZE: usize = 64 << 20;

type Bytes<'py> = Bound<'py, PyBytes>;
type Signer = (Option<i64>, Vec<Vec<u8>>);
type PySigner<'py> = (Option<i64>, Vec<Bytes<'py>>);
type PyAssertion<'py> = (String, Bytes<'py>, Vec<(Bytes<'py>, Bytes<'py>)>);
type PyManifest<'py> = (String, &'static str, Option<PySigner<'py>>, Vec<PyAssertion<'py>>, Option<Bytes<'py>>);
pub type C2PAReport<'py> = (String, Vec<PyManifest<'py>>);

struct Manifest {
    label: String,
    kind: &'static str,
    signer: Option<Signer>,
    assertions: Vec<Assertion>,
    compressed: Option<Vec<u8>>,
}

struct Assertion {
    label: String,
    uuid: [u8; 16],
    contents: Vec<([u8; 4], Vec<u8>)>,
}

pub fn inspect_c2pa<'py>(py: Python<'py>, data: &[u8], format: &str) -> PyResult<Option<C2PAReport<'py>>> {
    let manifests = py.detach(|| inspect(data, format))?;
    let Some(active) = manifests.last().map(|manifest| manifest.label.clone()) else { return Ok(None) };
    let manifests = manifests
        .into_iter()
        .map(|manifest| {
            let signer = manifest.signer.map(|(alg, chain)| (alg, chain.into_iter().map(|der| PyBytes::new(py, &der)).collect()));
            let assertions = manifest
                .assertions
                .into_iter()
                .map(|assertion| {
                    let contents = assertion.contents.into_iter().map(|(kind, data)| (PyBytes::new(py, &kind), PyBytes::new(py, &data))).collect();
                    (assertion.label, PyBytes::new(py, &assertion.uuid), contents)
                })
                .collect();
            (manifest.label, manifest.kind, signer, assertions, manifest.compressed.map(|data| PyBytes::new(py, &data)))
        })
        .collect();
    Ok(Some((active, manifests)))
}

fn inspect(data: &[u8], format: &str) -> PyResult<Vec<Manifest>> {
    let mut manifests = Vec::new();
    match format {
        "JPEG" => {
            if let Some(store) = jpeg_store(data)? {
                read_store(&store, &mut manifests)?;
            }
        }
        "PNG" | "WEBP" => {
            if let Some(store) = chunk_store(data, format == "PNG")? {
                read_store(store, &mut manifests)?;
            }
        }
        "HEIF" | "AVIF" => {
            for store in heif_stores(data)?.into_iter().flatten() {
                read_store(store, &mut manifests)?;
            }
        }
        _ => return Err(invalid("C2PA inspection requires JPEG, PNG, WebP, HEIF, or AVIF")),
    }
    Ok(manifests)
}

fn jpeg_store(data: &[u8]) -> PyResult<Option<Vec<u8>>> {
    let mut store = Vec::new();
    let mut instance: Option<(u16, u32, &[u8], usize)> = None;
    for segment in jpeg_segments(data)?.into_iter().filter(|segment| segment.marker == 0xeb) {
        let packet = &data[segment.payload..segment.end];
        let Some(packet) = packet.strip_prefix(b"JP").filter(|packet| packet.len() >= 6) else { continue };
        let id = u16::from_be_bytes(packet[..2].try_into().expect("two bytes"));
        let sequence = u32::from_be_bytes(packet[2..6].try_into().expect("four bytes"));
        let part = &packet[6..];
        if let Some((store_id, previous, header, length)) = &mut instance
            && *store_id == id
        {
            let bytes = part.strip_prefix(*header).filter(|bytes| !bytes.is_empty());
            let bytes = bytes
                .filter(|bytes| Some(sequence) == previous.checked_add(1) && bytes.len() <= *length - store.len())
                .ok_or_else(|| invalid("invalid JPEG C2PA continuation"))?;
            store.extend_from_slice(bytes);
            *previous = sequence;
            continue;
        }
        let Ok((b"jumb", length, header_size)) = box_header(part) else { continue };
        let Some(description) = part.get(header_size..) else { continue };
        let Ok((b"jumd", _, description_header)) = box_header(description) else { continue };
        if !description[description_header..].starts_with(b"c2pa") || !description[description_header + 4..].starts_with(TYPE_SUFFIX) {
            continue;
        }
        if instance.is_some() || sequence != 1 || part.len() > length {
            return Err(invalid("invalid or duplicate JPEG C2PA store"));
        }
        check_size(length)?;
        instance = Some((id, sequence, &part[..header_size], length));
        store.extend_from_slice(part);
    }
    match instance {
        Some((_, _, _, length)) if store.len() == length => Ok(Some(store)),
        Some(_) => Err(invalid("incomplete JPEG C2PA store")),
        None => Ok(None),
    }
}

fn chunk_store(data: &[u8], png: bool) -> PyResult<Option<&[u8]>> {
    let mut chunks = if png {
        data.strip_prefix(b"\x89PNG\r\n\x1a\n").ok_or_else(|| invalid("invalid PNG signature"))?
    } else {
        let header = slice(data, 0, 12)?;
        if &header[..4] != b"RIFF" || &header[8..] != b"WEBP" {
            return Err(invalid("invalid WebP signature"));
        }
        let length = u32::from_le_bytes(header[4..8].try_into().expect("four bytes")) as usize;
        slice(data, 8, length)?.get(4..).ok_or_else(|| invalid("invalid WebP size"))?
    };
    let mut store = None;
    while !chunks.is_empty() {
        let header = slice(chunks, 0, 8)?;
        let (kind, length, trailer) = if png {
            (&header[4..], u32::from_be_bytes(header[..4].try_into().expect("four bytes")) as usize, 4)
        } else {
            let length = u32::from_le_bytes(header[4..].try_into().expect("four bytes")) as usize;
            (&header[..4], length, length % 2)
        };
        let payload = slice(chunks, 8, length)?;
        let remainder = &chunks[8 + length..];
        let suffix = slice(remainder, 0, trailer)?;
        if (png && kind == b"caBX") || (!png && kind == b"C2PA") {
            if png {
                let mut crc = crc32fast::Hasher::new();
                crc.update(kind);
                crc.update(payload);
                if crc.finalize().to_be_bytes() != suffix {
                    return Err(invalid("invalid PNG C2PA chunk CRC"));
                }
            }
            set_store(&mut store, payload)?;
        }
        if png && kind == b"IEND" {
            return Ok(store);
        }
        chunks = &remainder[trailer..];
    }
    if png { Err(invalid("missing PNG end chunk")) } else { Ok(store) }
}

fn heif_stores(mut data: &[u8]) -> PyResult<[Option<&[u8]>; 2]> {
    let mut manifest = None;
    let mut original = None;
    let mut update = None;
    while !data.is_empty() {
        let (kind, body) = take_box(&mut data)?;
        if kind != b"uuid" {
            continue;
        }
        let Some(body) = body.strip_prefix(HEIF_UUID) else { continue };
        let body = body.strip_prefix(&[0; 4]).ok_or_else(|| invalid("invalid HEIF C2PA box version or flags"))?;
        let (purpose, payload) = split_nul(body)?;
        match purpose {
            b"manifest" | b"original" => {
                let payload = payload.get(8..).ok_or_else(|| invalid("missing HEIF C2PA merkle offset"))?;
                let store = if purpose == b"manifest" { &mut manifest } else { &mut original };
                set_store(store, payload)?;
            }
            b"update" => set_store(&mut update, payload)?,
            _ => {}
        }
    }
    if manifest.is_some() && (original.is_some() || update.is_some()) {
        return Err(invalid("conflicting HEIF C2PA stores"));
    }
    Ok([manifest.or(original), update])
}

fn set_store<'data>(store: &mut Option<&'data [u8]>, payload: &'data [u8]) -> PyResult<()> {
    if store.is_some() {
        return Err(invalid("duplicate C2PA store"));
    }
    check_size(payload.len())?;
    *store = Some(payload);
    Ok(())
}

fn check_size(size: usize) -> PyResult<()> {
    if size > MAX_STORE_SIZE {
        return Err(invalid("C2PA store exceeds 64 MiB"));
    }
    Ok(())
}

fn split_nul(data: &[u8]) -> PyResult<(&[u8], &[u8])> {
    let end = memchr::memchr(0, data).ok_or_else(|| invalid("unterminated C2PA string"))?;
    Ok((&data[..end], &data[end + 1..]))
}

fn describe(mut data: &[u8]) -> PyResult<(&[u8; 16], Option<&str>, &[u8])> {
    let (kind, description) = take_box(&mut data)?;
    if kind != b"jumd" {
        return Err(invalid("missing JUMBF description"));
    }
    let (header, fields) = description.split_at_checked(17).ok_or_else(|| invalid("truncated JUMBF description"))?;
    let uuid = header[..16].try_into().expect("sixteen bytes");
    let label = if header[16] & 2 != 0 { Some(std::str::from_utf8(split_nul(fields)?.0).map_err(|_| invalid("invalid JUMBF label"))?) } else { None };
    Ok((uuid, label, data))
}

fn c2pa_type(uuid: &[u8; 16]) -> Option<&[u8]> {
    uuid.ends_with(TYPE_SUFFIX).then_some(&uuid[..4])
}

fn read_store(mut data: &[u8], manifests: &mut Vec<Manifest>) -> PyResult<()> {
    let (kind, body) = take_box(&mut data)?;
    if kind != b"jumb" || data.iter().any(|&byte| byte != 0) {
        return Err(invalid("invalid C2PA manifest store box"));
    }
    let (uuid, label, mut body) = describe(body)?;
    if c2pa_type(uuid) != Some(b"c2pa") || label != Some("c2pa") {
        return Err(invalid("invalid C2PA manifest store description"));
    }
    let start = manifests.len();
    while !body.is_empty() {
        let (kind, value) = take_box(&mut body)?;
        if kind != b"jumb" {
            continue;
        }
        let (uuid, label, children) = describe(value)?;
        let kind = match c2pa_type(uuid) {
            Some(b"c2ma" | b"c2md") => "standard",
            Some(b"c2um") => "update",
            Some(b"c2cm") => "compressed",
            Some(b"c2tm") => "timestamp",
            _ => continue,
        };
        let label = label.ok_or_else(|| invalid("missing C2PA manifest label"))?;
        manifests.push(read_manifest(label, kind, children)?);
    }
    if manifests.len() == start {
        return Err(invalid("C2PA store contains no manifests"));
    }
    Ok(())
}

fn read_manifest(label: &str, kind: &'static str, mut data: &[u8]) -> PyResult<Manifest> {
    let mut manifest = Manifest { label: label.into(), kind, signer: None, assertions: Vec::new(), compressed: None };
    if kind == "compressed" {
        manifest.compressed = Some(content(data, *b"brob")?.to_vec());
        return Ok(manifest);
    }
    while !data.is_empty() {
        let (kind, body) = take_box(&mut data)?;
        if kind != b"jumb" {
            continue;
        }
        let (uuid, _, children) = describe(body)?;
        match c2pa_type(uuid) {
            Some(b"c2as") => read_assertions(children, &mut manifest.assertions)?,
            Some(b"c2cs") => {
                if manifest.signer.is_some() {
                    return Err(invalid("duplicate C2PA signature"));
                }
                let signer = read_signer(content(children, *b"cbor")?).map_err(|_| invalid("invalid C2PA COSE signature metadata"))?;
                manifest.signer = Some(signer);
            }
            _ => {}
        }
    }
    Ok(manifest)
}

fn content(mut data: &[u8], expected: [u8; 4]) -> PyResult<&[u8]> {
    while !data.is_empty() {
        let (kind, body) = take_box(&mut data)?;
        if *kind == expected {
            return Ok(body);
        }
    }
    Err(invalid("missing C2PA content box"))
}

fn read_assertions(mut data: &[u8], assertions: &mut Vec<Assertion>) -> PyResult<()> {
    while !data.is_empty() {
        let (kind, body) = take_box(&mut data)?;
        if kind != b"jumb" {
            continue;
        }
        let (uuid, label, mut body) = describe(body)?;
        let label = label.ok_or_else(|| invalid("missing C2PA assertion label"))?;
        let mut contents = Vec::new();
        while !body.is_empty() {
            let (kind, payload) = take_box(&mut body)?;
            contents.push((*kind, payload.to_vec()));
        }
        assertions.push(Assertion { label: label.into(), uuid: *uuid, contents });
    }
    Ok(())
}

#[derive(Default)]
struct Headers<'data> {
    algorithm: Option<i64>,
    chain: Option<Vec<&'data [u8]>>,
    legacy_chain: Option<Vec<&'data [u8]>>,
}

type CborResult<T> = Result<T, minicbor::decode::Error>;

fn read_headers<'data>(decoder: &mut Decoder<'data>) -> CborResult<Headers<'data>> {
    let mut headers = Headers::default();
    let count = decoder.map()?.ok_or_else(|| minicbor::decode::Error::message("expected a definite COSE header map"))?;
    for _ in 0..count {
        let key_type = decoder.datatype()?;
        if key_type == Type::String {
            if decoder.str()? == "x5chain" {
                headers.legacy_chain = Some(read_chain(decoder)?);
            } else {
                decoder.skip()?;
            }
        } else {
            match decoder.i64()? {
                1 => headers.algorithm = Some(decoder.i64()?),
                33 => headers.chain = Some(read_chain(decoder)?),
                _ => decoder.skip()?,
            }
        }
    }
    Ok(headers)
}

fn read_chain<'data>(decoder: &mut Decoder<'data>) -> CborResult<Vec<&'data [u8]>> {
    if let Some(count) = decoder.probe().array().ok().flatten() {
        decoder.array()?;
        (0..count).map(|_| decoder.bytes()).collect()
    } else {
        Ok(vec![decoder.bytes()?])
    }
}

fn read_signer(data: &[u8]) -> CborResult<Signer> {
    let malformed = || minicbor::decode::Error::message("expected COSE_Sign1");
    let mut decoder = Decoder::new(data);
    if decoder.datatype()? == Type::Tag && decoder.tag()?.as_u64() != 18 {
        return Err(malformed());
    }
    if decoder.array()? != Some(4) {
        return Err(malformed());
    }
    let protected = decoder.bytes()?;
    let protected = if protected.is_empty() {
        Headers::default()
    } else {
        let mut decoder = Decoder::new(protected);
        let headers = read_headers(&mut decoder)?;
        if decoder.position() != protected.len() {
            return Err(malformed());
        }
        headers
    };
    let unprotected = read_headers(&mut decoder)?;
    decoder.null()?;
    decoder.bytes()?;
    if decoder.position() != data.len() {
        return Err(malformed());
    }
    let chain = protected.chain.or(unprotected.chain).or(protected.legacy_chain).or(unprotected.legacy_chain).unwrap_or_default();
    Ok((protected.algorithm.or(unprotected.algorithm), chain.into_iter().map(<[u8]>::to_vec).collect()))
}
