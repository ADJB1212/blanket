use memchr::memmem;
use pyo3::PyResult;
use pyo3::exceptions::PyOSError;

const OPI: u8 = 12;
const DCI: u8 = 13;
const VPS: u8 = 14;
const SPS: u8 = 15;
const PPS: u8 = 16;

fn nal_units(data: &[u8]) -> PyResult<impl Iterator<Item = PyResult<(u8, &[u8])>>> {
    let mut starts = memmem::find_iter(data, b"\0\0\x01");
    let mut start = starts.next().ok_or_else(|| PyOSError::new_err("VVenC returned an invalid Annex B access unit"))? + 3;
    Ok(starts.chain(std::iter::once(data.len())).map(move |end| {
        // Exclude the optional zero byte before a start code and any trailing zeros.
        let unit = &data[start..end];
        start = end + 3;
        let length = unit.iter().rposition(|&byte| byte != 0).map_or(0, |last| last + 1);
        let nal = &unit[..length];
        let kind = *nal.get(1).ok_or_else(|| PyOSError::new_err("VVenC returned a truncated NAL unit"))? >> 3;
        Ok((kind, nal))
    }))
}

pub(super) fn write_sample(payload: &[u8], sample: &mut dyn std::io::Write) -> PyResult<usize> {
    let mut len = 0;
    for nal in nal_units(payload)? {
        let (kind, data) = nal?;
        if matches!(kind, OPI..=PPS) {
            continue;
        }
        let size = u32::try_from(data.len()).map_err(|_| PyOSError::new_err("VVC NAL unit is too large"))?;
        sample.write_all(&size.to_be_bytes())?;
        sample.write_all(data)?;
        len += 4 + data.len();
    }
    if len == 0 {
        return Err(PyOSError::new_err("VVenC returned an empty video sample"));
    }
    Ok(len)
}

pub(super) fn decoder_config(headers: &[u8], width: u16, height: u16) -> PyResult<Vec<u8>> {
    let mut parameters = [None; 5];
    for nal in nal_units(headers)? {
        let (kind, data) = nal?;
        if matches!(kind, OPI..=PPS) {
            parameters[usize::from(kind - OPI)] = Some(data);
        }
    }
    let [opi, dci, vps, Some(sps), Some(pps)] = parameters else {
        return Err(PyOSError::new_err("VVenC did not return SPS and PPS headers"));
    };

    let mut config = vec![0, 0, 0, 0, 0xff]; // FullBox header, 4-byte lengths, PTL present.
    append_ptl(sps, &mut config).ok_or_else(|| PyOSError::new_err("VVenC returned an invalid SPS profile-tier-level record"))?;
    config.extend_from_slice(&width.to_be_bytes());
    config.extend_from_slice(&height.to_be_bytes());
    config.extend_from_slice(&[0, 0]); // Unspecified average frame rate.
    let arrays = [(DCI, dci), (OPI, opi), (VPS, vps), (SPS, Some(sps)), (PPS, Some(pps))];
    config.push(arrays.iter().filter(|(_, nal)| nal.is_some()).count() as u8);
    for (kind, data) in arrays.into_iter().filter_map(|(kind, nal)| Some((kind, nal?))) {
        config.push(0x80 | kind);
        if matches!(kind, VPS..=PPS) {
            config.extend_from_slice(&[0, 1]);
        }
        let size = u16::try_from(data.len()).map_err(|_| PyOSError::new_err("VVC parameter set is too large"))?;
        config.extend_from_slice(&size.to_be_bytes());
        config.extend_from_slice(data);
    }
    Ok(config)
}

fn append_ptl(sps: &[u8], config: &mut Vec<u8>) -> Option<()> {
    let mut rbsp = Vec::with_capacity(sps.len());
    let mut zeros = 0;
    for &byte in sps.get(2..)? {
        if zeros == 2 && byte == 3 {
            zeros = 0;
            continue;
        }
        rbsp.push(byte);
        zeros = if byte == 0 { zeros + 1 } else { 0 };
    }

    let [_, sps_flags, profile_tier, level, constraints @ ..] = rbsp.as_slice() else { return None };
    let sublayers = (sps_flags >> 5) + 1;
    let chroma_format = (sps_flags >> 3) & 3;
    if sps_flags & 1 == 0 || sublayers > 7 {
        return None;
    }
    // Output layer set 0, constant frame rate, and 10-bit samples.
    config.extend_from_slice(&[0, (sublayers << 4) | 4 | chroma_format, 0x5f]);

    let constraint_bytes = if constraints.first()? & 0x20 == 0 {
        1
    } else {
        // Two PTL flags, gci_present_flag, 71 fixed GCI bits, then an
        // 8-bit count and that many extension bits, padded to a byte.
        let extension_bits = (*constraints.get(9)? << 2) | (*constraints.get(10)? >> 6);
        (82 + usize::from(extension_bits)).div_ceil(8)
    };
    config.extend_from_slice(&[constraint_bytes as u8, *profile_tier, *level]);
    config.extend_from_slice(constraints.get(..constraint_bytes)?);
    let mut sub_profiles = constraints.get(constraint_bytes..)?;
    if sublayers > 1 {
        let flags = *sub_profiles.first()?;
        let flags = flags & (u8::MAX << (9 - sublayers));
        let levels_end = 1 + flags.count_ones() as usize;
        config.push(flags);
        config.extend_from_slice(sub_profiles.get(1..levels_end)?);
        sub_profiles = sub_profiles.get(levels_end..)?;
    }
    let size = 1 + usize::from(*sub_profiles.first()?) * 4;
    config.extend_from_slice(sub_profiles.get(..size)?);
    Some(())
}
