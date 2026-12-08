use pyo3::PyResult;

use super::tiff::{invalid, slice};

pub(super) fn box_header(data: &[u8]) -> PyResult<(&[u8; 4], usize, usize)> {
    let header = slice(data, 0, 8)?;
    let kind = header[4..].try_into().expect("four bytes");
    let length = u32::from_be_bytes(header[..4].try_into().expect("four bytes"));
    let (length, header_size) = match length {
        0 => (data.len() as u64, 8),
        1 => (u64::from_be_bytes(slice(data, 8, 8)?.try_into().expect("eight bytes")), 16),
        _ => (u64::from(length), 8),
    };
    let length = usize::try_from(length).map_err(|_| invalid("metadata box size overflow"))?;
    if length < header_size {
        return Err(invalid("invalid metadata box size"));
    }
    Ok((kind, length, header_size))
}

pub(super) fn take_box<'data>(data: &mut &'data [u8]) -> PyResult<(&'data [u8; 4], &'data [u8])> {
    let (kind, length, header_size) = box_header(data)?;
    let (value, rest) = data.split_at_checked(length).ok_or_else(|| invalid("truncated metadata box"))?;
    *data = rest;
    Ok((kind, &value[header_size..]))
}
