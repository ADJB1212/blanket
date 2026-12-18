//! Checked classic TIFF fields and append-only directory updates.

use std::iter::StepBy;
use std::ops::Range;
use std::simd::num::SimdFloat;
use std::simd::{Simd, ToBytes};

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

pub(super) fn invalid(message: &str) -> PyErr {
    PyValueError::new_err(message.to_owned())
}

pub(super) fn slice(data: &[u8], start: usize, length: usize) -> PyResult<&[u8]> {
    data.get(start..start.checked_add(length).ok_or_else(|| invalid("metadata offset overflow"))?).ok_or_else(|| invalid("truncated metadata"))
}

#[pyfunction]
pub fn _tiff_doubles_finite(py: Python<'_>, data: &[u8], start: usize, length: usize, big_endian: bool) -> PyResult<bool> {
    let values = slice(data, start, length)?;
    if !values.len().is_multiple_of(8) {
        return Err(invalid("invalid TIFF DOUBLE length"));
    }
    Ok(py.detach(|| {
        let (blocks, tail) = values.as_chunks::<32>();
        for block in blocks {
            let bytes = Simd::from_array(*block);
            let bits = if big_endian { Simd::<u64, 4>::from_be_bytes(bytes) } else { Simd::<u64, 4>::from_le_bytes(bytes) };
            if !Simd::<f64, 4>::from_bits(bits).is_finite().all() {
                return false;
            }
        }
        tail.as_chunks::<8>().0.iter().all(|&bytes| {
            let value = if big_endian { f64::from_be_bytes(bytes) } else { f64::from_le_bytes(bytes) };
            value.is_finite()
        })
    }))
}

#[derive(Clone, Debug)]
pub(super) struct Field {
    pub tag: u16,
    pub kind: u16,
    pub count: u32,
    pub bytes: Vec<u8>,
}

pub(super) struct Tiff<'a> {
    pub data: &'a [u8],
    pub little: bool,
    pub root: usize,
}

impl<'a> Tiff<'a> {
    pub(super) fn new(raw: &'a [u8]) -> PyResult<Self> {
        let data = raw.strip_prefix(b"Exif\0\0").unwrap_or(raw);
        let little = match slice(data, 0, 2)? {
            b"II" => true,
            b"MM" => false,
            _ => return Err(invalid("invalid EXIF/TIFF byte order")),
        };
        let mut result = Self { data, little, root: 0 };
        if result.short(2)? != 42 {
            return Err(invalid("only classic TIFF metadata is supported"));
        }
        result.root = result.long(4)? as usize;
        Ok(result)
    }

    pub(super) fn short(&self, pos: usize) -> PyResult<u16> {
        let bytes = slice(self.data, pos, 2)?.try_into().expect("two bytes");
        Ok(if self.little { u16::from_le_bytes(bytes) } else { u16::from_be_bytes(bytes) })
    }

    pub(super) fn long(&self, pos: usize) -> PyResult<u32> {
        let bytes = slice(self.data, pos, 4)?.try_into().expect("four bytes");
        Ok(if self.little { u32::from_le_bytes(bytes) } else { u32::from_be_bytes(bytes) })
    }

    pub(super) fn directory(&self, offset: usize) -> PyResult<(StepBy<Range<usize>>, u32)> {
        if offset == 0 {
            return Ok(((0..0).step_by(12), 0));
        }
        let count = usize::from(self.short(offset)?);
        let start = offset.checked_add(2).ok_or_else(|| invalid("TIFF directory overflow"))?;
        slice(self.data, start, count * 12 + 4)?;
        let end = start + count * 12;
        Ok(((start..end).step_by(12), self.long(end)?))
    }

    pub(super) fn find(&self, offset: usize, tag: u16) -> PyResult<Option<usize>> {
        let mut result = None;
        for pos in self.directory(offset)?.0 {
            if self.short(pos)? == tag {
                if result.is_some() {
                    return Err(invalid("duplicate TIFF metadata tag"));
                }
                result = Some(pos);
            }
        }
        Ok(result)
    }

    pub(super) fn nested(&self, tag: u16) -> PyResult<usize> {
        let Some(pos) = self.find(self.root, tag)? else { return Ok(0) };
        if self.short(pos + 2)? != 4 || self.long(pos + 4)? != 1 {
            return Err(invalid("invalid EXIF directory pointer"));
        }
        Ok(self.long(pos + 8)? as usize)
    }

    pub(super) fn value(&self, pos: usize) -> PyResult<&'a [u8]> {
        let width = match self.short(pos + 2)? {
            1 | 2 | 6 | 7 => 1,
            3 | 8 => 2,
            4 | 9 | 11 | 13 => 4,
            5 | 10 | 12 => 8,
            _ => return Err(invalid("unsupported TIFF metadata field type")),
        };
        let size = (self.long(pos + 4)? as usize).checked_mul(width).ok_or_else(|| invalid("TIFF field size overflow"))?;
        let start = if size <= 4 { pos + 8 } else { self.long(pos + 8)? as usize };
        slice(self.data, start, size)
    }

    pub(super) fn text(&self, offset: usize, tag: u16) -> PyResult<Option<&'a str>> {
        let Some(pos) = self.find(offset, tag)? else { return Ok(None) };
        if self.short(pos + 2)? != 2 {
            return Err(invalid("EXIF timestamp must be ASCII"));
        }
        let raw = self.value(pos)?;
        let raw = raw.strip_suffix(&[0]).unwrap_or(raw);
        let text = std::str::from_utf8(raw).map_err(|_| invalid("invalid EXIF ASCII field"))?;
        Ok(Some(text))
    }

    pub(super) fn numbers(&self, offset: usize, tag: u16) -> PyResult<Option<Vec<f64>>> {
        let Some(pos) = self.find(offset, tag)? else { return Ok(None) };
        let kind = self.short(pos + 2)?;
        let raw = self.value(pos)?;
        let short = |bytes: &[u8]| {
            let bytes = bytes.try_into().expect("two bytes");
            if self.little { u16::from_le_bytes(bytes) } else { u16::from_be_bytes(bytes) }
        };
        let long = |bytes: &[u8]| {
            let bytes = bytes.try_into().expect("four bytes");
            if self.little { u32::from_le_bytes(bytes) } else { u32::from_be_bytes(bytes) }
        };
        let values = match kind {
            1 => raw.iter().map(|v| f64::from(*v)).collect(),
            3 => raw.as_chunks::<2>().0.iter().map(|v| f64::from(short(v))).collect(),
            4 => raw.as_chunks::<4>().0.iter().map(|v| f64::from(long(v))).collect(),
            5 => raw.as_chunks::<8>().0.iter().map(|v| f64::from(long(&v[..4])) / f64::from(long(&v[4..]))).collect(),
            _ => return Err(invalid("unsupported numeric EXIF metadata type")),
        };
        Ok(Some(values))
    }

    pub(super) fn put_short(&self, value: u16) -> [u8; 2] {
        if self.little { value.to_le_bytes() } else { value.to_be_bytes() }
    }

    pub(super) fn put_long(&self, value: u32) -> [u8; 4] {
        if self.little { value.to_le_bytes() } else { value.to_be_bytes() }
    }

    fn offsets(&self, pos: usize) -> PyResult<impl ExactSizeIterator<Item = usize> + '_> {
        let width = match self.short(pos + 2)? {
            3 => 2,
            4 | 13 => 4,
            _ => return Err(invalid("invalid TIFF offset type")),
        };
        let data = self.value(pos)?;
        Ok(data.chunks_exact(width).map(move |bytes| {
            if width == 2 {
                let pair = bytes.try_into().expect("two-byte offset");
                usize::from(if self.little { u16::from_le_bytes(pair) } else { u16::from_be_bytes(pair) })
            } else {
                let word = bytes.try_into().expect("four-byte offset");
                (if self.little { u32::from_le_bytes(word) } else { u32::from_be_bytes(word) }) as usize
            }
        }))
    }

    // Keep live payloads at their original offsets so opaque MakerNotes stay valid.
    // The caller appends a new root. Unreachable directories and values are discarded.
    pub(super) fn without_gps(&self) -> PyResult<Vec<u8>> {
        let mut output = vec![0; self.data.len()];
        let mut end = 8;
        let mut budget = self.data.len().saturating_mul(4);
        let mut keep = |start: usize, len: usize| -> PyResult<()> {
            budget = budget.checked_sub(len).ok_or_else(|| invalid("excessive overlapping TIFF data"))?;
            let bytes = slice(self.data, start, len)?;
            output[start..start + len].copy_from_slice(bytes);
            end = end.max(start + len);
            Ok(())
        };
        keep(0, 8)?;
        let mut pending = vec![self.root];
        let mut seen = std::collections::HashSet::new();
        while let Some(offset) = pending.pop() {
            if offset == 0 || !seen.insert(offset) {
                continue;
            }
            let (positions, next) = self.directory(offset)?;
            if offset != self.root {
                keep(offset, positions.len() * 12 + 6)?;
            }
            pending.push(next as usize);
            for pos in positions {
                let tag = self.short(pos)?;
                if tag == 34853 && offset == self.root {
                    continue;
                }
                let len = self.value(pos)?.len();
                if len > 4 {
                    keep(self.long(pos + 8)? as usize, len)?;
                }
                if matches!(tag, 330 | 34665 | 40965) || self.short(pos + 2)? == 13 {
                    pending.extend(self.offsets(pos)?);
                }
            }
            // Strip, tile and JPEG thumbnail payloads are referenced indirectly.
            for (starts, lengths) in [(273, 279), (324, 325), (513, 514)] {
                let Some(pos) = self.find(offset, starts)? else { continue };
                let sizes = self.find(offset, lengths)?.ok_or_else(|| invalid("missing TIFF image byte counts"))?;
                let (starts, lengths) = (self.offsets(pos)?, self.offsets(sizes)?);
                if starts.len() != lengths.len() {
                    return Err(invalid("mismatched TIFF image byte counts"));
                }
                for (start, len) in starts.zip(lengths) {
                    keep(start, len)?;
                }
            }
        }
        output.truncate(end);
        Ok(output)
    }

    pub(super) fn append_directory(&self, output: &mut Vec<u8>, offset: usize, changes: &[(u16, Option<Field>)]) -> PyResult<u32> {
        let (positions, next) = self.directory(offset)?;
        let mut entries = Vec::with_capacity(positions.len() + changes.len());
        for pos in positions {
            let tag = self.short(pos)?;
            if !changes.iter().any(|(key, _)| *key == tag) {
                entries.push((tag, slice(self.data, pos, 12)?.try_into().expect("directory entry")));
            }
        }
        for (_, field) in changes {
            let Some(field) = field else { continue };
            let mut entry = [0; 12];
            entry[..2].copy_from_slice(&self.put_short(field.tag));
            entry[2..4].copy_from_slice(&self.put_short(field.kind));
            entry[4..8].copy_from_slice(&self.put_long(field.count));
            if field.bytes.len() <= 4 {
                entry[8..8 + field.bytes.len()].copy_from_slice(&field.bytes);
            } else {
                if output.len() & 1 != 0 {
                    output.push(0);
                }
                let start = u32::try_from(output.len()).map_err(|_| invalid("TIFF metadata exceeds 4 GiB"))?;
                entry[8..].copy_from_slice(&self.put_long(start));
                output.extend_from_slice(&field.bytes);
            }
            entries.push((field.tag, entry));
        }
        entries.sort_by_key(|(tag, _)| *tag);
        let count = u16::try_from(entries.len()).map_err(|_| invalid("too many TIFF entries"))?;
        if output.len() & 1 != 0 {
            output.push(0);
        }
        let start = u32::try_from(output.len()).map_err(|_| invalid("TIFF metadata exceeds 4 GiB"))?;
        output.extend_from_slice(&self.put_short(count));
        for (_, entry) in entries {
            output.extend_from_slice(&entry);
        }
        output.extend_from_slice(&self.put_long(next));
        Ok(start)
    }
}
