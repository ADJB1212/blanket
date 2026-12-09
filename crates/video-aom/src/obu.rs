use pyo3::exceptions::PyOSError;
use pyo3::prelude::*;

const SEQUENCE_HEADER: u8 = 1;
const TEMPORAL_DELIMITER: u8 = 2;

pub(super) fn strip_temporal_delimiter(mut sample: &[u8]) -> PyResult<&[u8]> {
    while sample.first().is_some_and(|header| obu_type(*header) == TEMPORAL_DELIMITER) {
        let (length, _) = obu_payload(sample).ok_or_else(|| PyOSError::new_err("libaom returned an invalid AV1 temporal delimiter"))?;
        sample = &sample[length..];
    }
    if sample.is_empty() {
        return Err(PyOSError::new_err("libaom returned an empty AV1 sample"));
    }
    Ok(sample)
}

pub(super) fn decoder_config(sample: &[u8]) -> PyResult<Vec<u8>> {
    let (size, [first, _, _, fourth, ..]) = obu_payload(sample)
        .filter(|_| obu_type(sample[0]) == SEQUENCE_HEADER)
        .ok_or_else(|| PyOSError::new_err("libaom did not return an AV1 sequence header in the first sample"))?
    else {
        return Err(PyOSError::new_err("libaom returned a truncated AV1 sequence header"));
    };
    // The encoder uses a regular video sequence header without timing info.
    if first & 0x0c != 0 {
        return Err(PyOSError::new_err("libaom returned an unexpected AV1 sequence header"));
    }
    let level = fourth >> 3;
    let tier = u8::from(level > 7) & (fourth >> 2);
    // 8-bit, non-monochrome 4:2:0 with unspecified chroma location.
    let mut config = vec![0x81, (first & 0xe0) | level, (tier << 7) | 0x0c, 0];
    config.extend_from_slice(&sample[..size]);
    Ok(config)
}

fn obu_type(header: u8) -> u8 {
    (header >> 3) & 0x0f
}

fn obu_payload(data: &[u8]) -> Option<(usize, &[u8])> {
    let header = *data.first()?;
    if header & 2 == 0 {
        return None;
    }
    let header_len = 1 + usize::from((header >> 2) & 1);
    let mut payload_len = 0u64;
    for (index, &byte) in data.get(header_len..)?.iter().take(8).enumerate() {
        payload_len |= u64::from(byte & 0x7f) << (index * 7);
        if byte & 0x80 == 0 {
            let start = header_len + index + 1;
            let end = start.checked_add(usize::try_from(payload_len).ok()?)?;
            return Some((end, data.get(start..end)?));
        }
    }
    None
}
