use std::borrow::Cow;
use std::sync::Arc;

use blanket_codec_common::{CodecErrorKind, validate_dimensions};
use pyo3::prelude::*;

use crate::{VideoData, VideoTiming};

const MAX_MOOV_BYTES: usize = 128 * 1024 * 1024;
const MAX_SAMPLE_BYTES: usize = 128 * 1024 * 1024;
const MAX_SAMPLE_COUNT: usize = 10_000_000;

/// Supported MP4 video track codecs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VideoCodec {
    Av1,
    H264,
    Hevc,
    Vvc,
}

impl VideoCodec {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Av1 => "av1",
            Self::H264 => "h264",
            Self::Hevc => "hevc",
            Self::Vvc => "vvc",
        }
    }
}

/// Optional container-level color parameters from an `nclx` `colr` box.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ColorInfo {
    pub matrix_coefficients: u16,
    pub full_range: bool,
}

/// Codec-specific initialization metadata parsed from the MP4 sample entry.
#[derive(Debug)]
pub struct TrackInfo {
    pub codec: VideoCodec,
    pub width: u32,
    pub height: u32,
    pub config: Vec<u8>,
    pub color: Option<ColorInfo>,
}

#[derive(Clone, Copy, Debug)]
struct SampleLocation {
    offset: u64,
    size: u32,
}

// Keep constant sizes implicit and store offsets only at chunk boundaries.
#[derive(Debug, Default)]
struct SampleTable {
    constant: u32,
    sizes: Vec<u32>,
    offsets: Vec<u64>,
    ends: Vec<u32>,
    chunk: usize,
    index: usize,
    offset: u64,
}

impl Iterator for SampleTable {
    type Item = SampleLocation;

    fn next(&mut self) -> Option<Self::Item> {
        let &end = self.ends.get(self.chunk)?;
        let size = if self.constant == 0 { self.sizes[self.index] } else { self.constant };
        let location = SampleLocation { offset: self.offset, size };
        self.index += 1;
        if self.index == end as usize {
            self.chunk += 1;
            self.offset = self.offsets.get(self.chunk).copied().unwrap_or_default();
        } else {
            self.offset += u64::from(size);
        }
        Some(location)
    }
}

/// Streaming reader for samples of the first visual track in an MP4 container.
#[derive(Debug)]
pub(crate) struct Mp4Demuxer {
    input: Arc<VideoData>,
    track: TrackInfo,
    timing: Option<VideoTiming>,
    samples: SampleTable,
}

impl Mp4Demuxer {
    /// Validate the MP4 container and locate samples for its first video track.
    pub(crate) fn new(input: Arc<VideoData>) -> PyResult<Self> {
        let file_len = input.len() as u64;
        let moov = read_moov(&input, file_len)?;
        let (track, timing, samples) = parse_moov(&moov, file_len)?;
        Ok(Self { input, track, timing, samples })
    }

    /// Metadata and decoder configuration for the selected visual track.
    #[must_use]
    pub(crate) fn track(&self) -> &TrackInfo {
        &self.track
    }

    pub(crate) fn timing(&self) -> Option<VideoTiming> {
        self.timing
    }

    /// Borrow the next in-memory sample or read a file-backed sample into `buffer`.
    pub(crate) fn next_sample<'a>(&'a mut self, buffer: &'a mut Vec<u8>) -> PyResult<Option<&'a [u8]>> {
        let Some(sample) = self.samples.next() else {
            return Ok(None);
        };
        let size = sample.size as usize;
        if size > MAX_SAMPLE_BYTES {
            return Err(resource_error("MP4 sample size exceeds limit"));
        }
        match self.input.as_ref() {
            VideoData::Memory(bytes) => Ok(Some(VideoData::slice(bytes.as_ref(), sample.offset, size)?)),
            VideoData::File { .. } => {
                if buffer.len() < size {
                    buffer
                        .try_reserve_exact(size - buffer.len())
                        .map_err(|_| pyo3::exceptions::PyMemoryError::new_err("cannot allocate MP4 sample"))?;
                    buffer.resize(size, 0);
                }
                let data = &mut buffer[..size];
                self.input.read_exact_at(sample.offset, data)?;
                Ok(Some(data))
            }
        }
    }
}

fn read_moov(input: &VideoData, file_len: u64) -> PyResult<Cow<'_, [u8]>> {
    let mut offset = 0_u64;
    let mut seen_ftyp = false;
    let mut moov = None;

    while offset < file_len {
        let mut header = [0_u8; 8];
        if file_len - offset < 8 {
            return Err(corrupt_error("truncated MP4 box header"));
        }
        input.read_exact_at(offset, &mut header)?;
        let raw_size = u32::from_be_bytes([header[0], header[1], header[2], header[3]]);
        let tag: [u8; 4] = [header[4], header[5], header[6], header[7]];
        let (box_size, header_len) = match raw_size {
            0 => (file_len - offset, 8_u64),
            1 => {
                if file_len - offset < 16 {
                    return Err(corrupt_error("truncated extended MP4 box header"));
                }
                let mut ext = [0_u8; 8];
                input.read_exact_at(offset + 8, &mut ext)?;
                (u64::from_be_bytes(ext), 16_u64)
            }
            size => (u64::from(size), 8_u64),
        };
        if box_size < header_len || box_size > file_len - offset {
            return Err(corrupt_error("invalid MP4 box size"));
        }
        if offset == 0 {
            if &tag != b"ftyp" {
                return Err(corrupt_error("input is not an MP4 file"));
            }
            seen_ftyp = true;
        }
        if &tag == b"moov" {
            if moov.is_some() {
                return Err(corrupt_error("MP4 contains multiple moov boxes"));
            }
            let payload_len = usize::try_from(box_size - header_len)
                .ok()
                .filter(|&len| len <= MAX_MOOV_BYTES)
                .ok_or_else(|| resource_error("MP4 moov box exceeds size limit"))?;
            moov = Some(input.read_range(offset + header_len, payload_len)?);
        } else if &tag == b"moof" {
            return Err(unsupported_error("fragmented MP4 streams are not supported"));
        }
        offset += box_size;
    }

    if !seen_ftyp {
        return Err(corrupt_error("input is not an MP4 file"));
    }
    moov.ok_or_else(|| corrupt_error("MP4 container has no moov box"))
}

fn parse_moov(moov: &[u8], file_len: u64) -> PyResult<(TrackInfo, Option<VideoTiming>, SampleTable)> {
    for (tag, payload) in BoxIter::new(moov) {
        let (tag, payload) = (tag?, payload);
        if &tag != b"trak" {
            continue;
        }
        let Some(mdia) = find_child(payload, *b"mdia")? else { continue };
        let Some(hdlr) = find_child(mdia, *b"hdlr")? else { continue };
        let Some(handler_type) = hdlr.get(8..12) else {
            return Err(corrupt_error("truncated MP4 hdlr box"));
        };
        if handler_type != b"vide" {
            continue;
        }
        let minf = find_child(mdia, *b"minf")?.ok_or_else(|| corrupt_error("MP4 video track is missing minf box"))?;
        let stbl = find_child(minf, *b"stbl")?.ok_or_else(|| corrupt_error("MP4 video track is missing stbl box"))?;
        let track = parse_stsd(stbl)?;
        let timing = find_child(mdia, *b"mdhd")?.and_then(parse_mdhd);
        let samples = parse_sample_table(stbl, file_len)?;
        return Ok((track, timing, samples));
    }

    Err(unsupported_error("MP4 contains no video track"))
}

fn parse_mdhd(mdhd: &[u8]) -> Option<VideoTiming> {
    let (timescale, ticks) = match *mdhd.first()? {
        0 => {
            let ticks = read_u32_be(mdhd.get(16..20)?)?;
            if ticks == u32::MAX {
                return None;
            }
            (read_u32_be(mdhd.get(12..16)?)?, u64::from(ticks))
        }
        1 => (read_u32_be(mdhd.get(20..24)?)?, u64::from_be_bytes(*mdhd.get(24..32)?.first_chunk()?)),
        _ => return None,
    };
    (timescale > 0 && ticks > 0 && ticks < u64::MAX).then_some(VideoTiming { timescale, ticks })
}

fn parse_stsd(stbl: &[u8]) -> PyResult<TrackInfo> {
    let stsd = find_child(stbl, *b"stsd")?.ok_or_else(|| corrupt_error("MP4 video track is missing stsd box"))?;
    let entry_count = stsd.get(4..8).and_then(read_u32_be).ok_or_else(|| corrupt_error("truncated MP4 stsd box"))?;
    if entry_count == 0 {
        return Err(corrupt_error("MP4 stsd box contains no sample entries"));
    }
    let (entry_tag, entry_payload) = BoxIter::new(&stsd[8..]).next().ok_or_else(|| corrupt_error("truncated MP4 sample entry"))?;
    let entry_tag = entry_tag?;
    let (codec, config_tag) = match &entry_tag {
        b"av01" => (VideoCodec::Av1, *b"av1C"),
        b"avc1" | b"avc3" => (VideoCodec::H264, *b"avcC"),
        b"hvc1" | b"hev1" => (VideoCodec::Hevc, *b"hvcC"),
        b"vvc1" | b"vvi1" => (VideoCodec::Vvc, *b"vvcC"),
        other => {
            let name = String::from_utf8_lossy(other);
            return Err(unsupported_error(&format!("unsupported MP4 video codec '{name}'")));
        }
    };
    if entry_payload.len() < 78 {
        return Err(corrupt_error("truncated MP4 visual sample entry"));
    }
    let width = u32::from(u16::from_be_bytes([entry_payload[24], entry_payload[25]]));
    let height = u32::from(u16::from_be_bytes([entry_payload[26], entry_payload[27]]));
    if width > 0 && height > 0 {
        validate_dimensions(width, height).map_err(|msg| resource_error(&msg))?;
    }
    let children = &entry_payload[78..];
    let payload = find_child(children, config_tag)?
        .ok_or_else(|| corrupt_error(&format!("MP4 video sample entry is missing {} box", String::from_utf8_lossy(&config_tag))))?;
    let mut config = Vec::new();
    config.try_reserve_exact(payload.len()).map_err(|_| pyo3::exceptions::PyMemoryError::new_err("cannot allocate MP4 configuration"))?;
    config.extend_from_slice(payload);
    // An ICC colr box may precede the one with coding coefficients.
    let mut color = None;
    for (tag, payload) in BoxIter::new(children) {
        if tag? == *b"colr" {
            color = color.or_else(|| parse_colr(payload));
        }
    }
    Ok(TrackInfo { codec, width, height, config, color })
}

fn parse_colr(colr: &[u8]) -> Option<ColorInfo> {
    let full_range = match colr.get(..4)? {
        b"nclx" => colr.get(10)? & 0x80 != 0,
        // QuickTime omits the range flag.
        b"nclc" => false,
        _ => return None,
    };
    let matrix_coefficients = u16::from_be_bytes(*colr.get(8..10)?.first_chunk()?);
    Some(ColorInfo { matrix_coefficients, full_range })
}

fn parse_sample_table(stbl: &[u8], file_len: u64) -> PyResult<SampleTable> {
    let (constant, count, entries) = parse_stsz(stbl, file_len)?;
    let mut chunks = parse_chunk_offsets(stbl)?;
    let stsc = find_child(stbl, *b"stsc")?.ok_or_else(|| corrupt_error("MP4 video track is missing stsc box"))?;
    let stsc_count = stsc.get(4..8).and_then(read_u32_be).map(|n| n as usize).ok_or_else(|| corrupt_error("truncated MP4 stsc box"))?;
    let stsc_entries =
        stsc.get(8..8_usize.saturating_add(stsc_count.saturating_mul(12))).ok_or_else(|| corrupt_error("truncated MP4 stsc entries"))?;
    let runs = stsc_entries.as_chunks::<12>().0;
    let parse_run = |entry: &[u8; 12]| {
        let [first, count, desc] = *entry.as_chunks::<4>().0 else { unreachable!() };
        (u32::from_be_bytes(first), u32::from_be_bytes(count), u32::from_be_bytes(desc))
    };
    let mut previous = 0;
    for (first, count, _) in runs.iter().map(parse_run) {
        if first == 0 || count == 0 {
            return Err(corrupt_error("invalid MP4 stsc entry"));
        }
        if first <= previous {
            return Err(corrupt_error("unsorted MP4 stsc entries"));
        }
        previous = first;
    }
    if count == 0 && runs.is_empty() && chunks.len() == 0 {
        return Ok(SampleTable::default());
    }
    if previous as usize > chunks.len() {
        return Err(corrupt_error("MP4 stsc entry exceeds chunk count"));
    }
    if runs.first().map(|entry| parse_run(entry).0) != Some(1) {
        return Err(corrupt_error("MP4 stsc table does not start at chunk 1"));
    }

    let memory_error = |_| pyo3::exceptions::PyMemoryError::new_err("cannot allocate MP4 sample table");
    let mut samples = SampleTable { constant, ..SampleTable::default() };
    if constant == 0 {
        samples.sizes.try_reserve_exact(count).map_err(memory_error)?;
    }
    let capacity = chunks.len().min(count);
    samples.offsets.try_reserve_exact(capacity).map_err(memory_error)?;
    samples.ends.try_reserve_exact(capacity).map_err(memory_error)?;
    let mut index = 0_usize;
    let mut runs = runs.iter().map(parse_run).peekable();
    while let Some((first, per_chunk, desc)) = runs.next() {
        let chunk_count = runs.peek().map_or_else(|| chunks.len(), |next| (next.0 - first) as usize);
        for offset in chunks.by_ref().take(chunk_count) {
            if desc != 1 {
                return Err(unsupported_error("multiple MP4 sample descriptions are not supported"));
            }
            let end = index
                .checked_add(per_chunk as usize)
                .filter(|&end| end <= count)
                .ok_or_else(|| corrupt_error("MP4 chunk exceeds declared sample count"))?;
            let bytes = if constant == 0 {
                samples.sizes.extend(entries[index..end].iter().copied().map(u32::from_be_bytes));
                samples.sizes[index..end].iter().map(|&size| u64::from(size)).sum()
            } else {
                u64::from(constant) * (end - index) as u64
            };
            if offset.checked_add(bytes).is_none_or(|end| end > file_len) {
                return Err(corrupt_error("MP4 sample extends past end of file"));
            }
            samples.offsets.push(offset);
            samples.ends.push(end as u32);
            index = end;
        }
    }
    if index != count {
        return Err(corrupt_error("MP4 sample-to-chunk table does not cover all samples"));
    }
    samples.offset = samples.offsets[0];
    Ok(samples)
}

fn parse_stsz(stbl: &[u8], file_len: u64) -> PyResult<(u32, usize, &[[u8; 4]])> {
    let stsz = find_child(stbl, *b"stsz")?.ok_or_else(|| corrupt_error("MP4 video track is missing stsz box"))?;
    let [_, constant, count] = stsz.get(..12).ok_or_else(|| corrupt_error("truncated MP4 stsz box"))?.as_chunks::<4>().0 else { unreachable!() };
    let constant = u32::from_be_bytes(*constant);
    let count = u32::from_be_bytes(*count) as usize;
    if count > MAX_SAMPLE_COUNT {
        return Err(resource_error("MP4 sample count exceeds limit"));
    }
    let entries = stsz[12..].as_chunks::<4>().0;
    if constant == 0 {
        if entries.len() < count {
            return Err(corrupt_error("truncated MP4 stsz sample sizes"));
        }
    } else if u64::from(constant) * count as u64 > file_len {
        return Err(corrupt_error("MP4 sample table exceeds file length"));
    }
    Ok((constant, count, entries))
}

fn parse_chunk_offsets(stbl: &[u8]) -> PyResult<impl ExactSizeIterator<Item = u64> + '_> {
    let (table, size) = if let Some(stco) = find_child(stbl, *b"stco")? {
        (stco, 4)
    } else if let Some(co64) = find_child(stbl, *b"co64")? {
        (co64, 8)
    } else {
        return Err(corrupt_error("MP4 video track is missing chunk offset box"));
    };
    let count = table.get(4..8).and_then(read_u32_be).map(|n| n as usize).ok_or_else(|| corrupt_error("truncated MP4 chunk offset box"))?;
    let entries = table.get(8..8_usize.saturating_add(count.saturating_mul(size))).ok_or_else(|| corrupt_error("truncated MP4 chunk offsets"))?;
    Ok(entries.chunks_exact(size).map(move |entry| {
        if size == 4 { u64::from(u32::from_be_bytes(*entry.first_chunk().unwrap())) } else { u64::from_be_bytes(*entry.first_chunk().unwrap()) }
    }))
}

struct BoxIter<'a> {
    remaining: &'a [u8],
}

impl<'a> BoxIter<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { remaining: data }
    }
}

impl<'a> Iterator for BoxIter<'a> {
    type Item = (PyResult<[u8; 4]>, &'a [u8]);

    fn next(&mut self) -> Option<Self::Item> {
        // QuickTime may end a sample entry with a 32-bit zero.
        if self.remaining.is_empty() || self.remaining == [0; 4] {
            return None;
        }
        if self.remaining.len() < 8 {
            self.remaining = &[];
            return Some((Err(corrupt_error("truncated MP4 child box")), &[]));
        }
        let raw_size = u32::from_be_bytes([self.remaining[0], self.remaining[1], self.remaining[2], self.remaining[3]]);
        let tag = [self.remaining[4], self.remaining[5], self.remaining[6], self.remaining[7]];
        let (size, header_len) = match raw_size {
            0 => (self.remaining.len(), 8),
            1 => {
                let Some(ext) = self.remaining.get(8..16) else {
                    self.remaining = &[];
                    return Some((Err(corrupt_error("truncated extended MP4 child box")), &[]));
                };
                let Ok(size) = usize::try_from(u64::from_be_bytes([ext[0], ext[1], ext[2], ext[3], ext[4], ext[5], ext[6], ext[7]])) else {
                    self.remaining = &[];
                    return Some((Err(corrupt_error("MP4 child box size overflow")), &[]));
                };
                (size, 16)
            }
            size => (size as usize, 8),
        };
        if size < header_len || size > self.remaining.len() {
            self.remaining = &[];
            return Some((Err(corrupt_error("invalid MP4 child box size")), &[]));
        }
        let (current, rest) = self.remaining.split_at(size);
        self.remaining = rest;
        Some((Ok(tag), &current[header_len..]))
    }
}

fn find_child(data: &[u8], target: [u8; 4]) -> PyResult<Option<&[u8]>> {
    for (tag, payload) in BoxIter::new(data) {
        if tag? == target {
            return Ok(Some(payload));
        }
    }
    Ok(None)
}

fn read_u32_be(bytes: &[u8]) -> Option<u32> {
    Some(u32::from_be_bytes(bytes.try_into().ok()?))
}

/// Iterate length-prefixed NAL units inside an AVC, HEVC or VVC MP4 sample.
pub fn iter_length_prefixed_nals(mut data: &[u8], length_size: u8) -> impl Iterator<Item = PyResult<&[u8]>> {
    let len_bytes = usize::from(length_size);
    let mut done = !matches!(length_size, 1 | 2 | 4);
    let mut bad_config = done;
    std::iter::from_fn(move || {
        if bad_config {
            bad_config = false;
            return Some(Err(corrupt_error("invalid NAL unit length size")));
        }
        if done || data.is_empty() {
            return None;
        }
        let Some((len_slice, rest)) = data.split_at_checked(len_bytes) else {
            done = true;
            return Some(Err(corrupt_error("truncated NAL unit length prefix")));
        };
        let nal_len = match len_bytes {
            1 => usize::from(len_slice[0]),
            2 => usize::from(u16::from_be_bytes([len_slice[0], len_slice[1]])),
            4 => u32::from_be_bytes([len_slice[0], len_slice[1], len_slice[2], len_slice[3]]) as usize,
            _ => unreachable!(),
        };
        let Some((nal, tail)) = rest.split_at_checked(nal_len) else {
            done = true;
            return Some(Err(corrupt_error("truncated NAL unit payload")));
        };
        data = tail;
        Some(Ok(nal))
    })
}

fn corrupt_error(message: &str) -> PyErr {
    CodecErrorKind::Corrupt.into_pyerr(message.to_owned(), Some("MP4"), "decode")
}

fn unsupported_error(message: &str) -> PyErr {
    CodecErrorKind::Unsupported.into_pyerr(message.to_owned(), Some("MP4"), "decode")
}

fn resource_error(message: &str) -> PyErr {
    CodecErrorKind::ResourceLimit.into_pyerr(message.to_owned(), Some("MP4"), "decode")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mp4_box(tag: [u8; 4], payload: &[u8]) -> Vec<u8> {
        let len = u32::try_from(8 + payload.len()).unwrap();
        let mut out = len.to_be_bytes().to_vec();
        out.extend_from_slice(&tag);
        out.extend_from_slice(payload);
        out
    }

    fn full_box(tag: [u8; 4], payload: &[u8]) -> Vec<u8> {
        let mut full = vec![0, 0, 0, 0];
        full.extend_from_slice(payload);
        mp4_box(tag, &full)
    }

    #[test]
    fn parses_constant_stsz_co64_and_multi_run_stsc() {
        let mut entry = vec![0_u8; 78];
        entry[24..26].copy_from_slice(&64_u16.to_be_bytes());
        entry[26..28].copy_from_slice(&64_u16.to_be_bytes());
        entry.extend_from_slice(&mp4_box(*b"av1C", &[0x81, 0, 0, 0]));
        let mut stsd_payload = 1_u32.to_be_bytes().to_vec();
        stsd_payload.extend_from_slice(&mp4_box(*b"av01", &entry));
        let stsd = full_box(*b"stsd", &stsd_payload);

        let mut stsz_payload = 10_u32.to_be_bytes().to_vec();
        stsz_payload.extend_from_slice(&3_u32.to_be_bytes());
        let stsz = full_box(*b"stsz", &stsz_payload);

        let mut stsc_payload = 2_u32.to_be_bytes().to_vec();
        for (first, count, desc) in [(1_u32, 2_u32, 1_u32), (2, 1, 1)] {
            stsc_payload.extend_from_slice(&first.to_be_bytes());
            stsc_payload.extend_from_slice(&count.to_be_bytes());
            stsc_payload.extend_from_slice(&desc.to_be_bytes());
        }
        let stsc = full_box(*b"stsc", &stsc_payload);

        let mut co64_payload = 2_u32.to_be_bytes().to_vec();
        co64_payload.extend_from_slice(&100_u64.to_be_bytes());
        co64_payload.extend_from_slice(&200_u64.to_be_bytes());
        let co64 = full_box(*b"co64", &co64_payload);

        let stbl = mp4_box(*b"stbl", &[stsd, stsz, stsc, co64].concat());
        let minf = mp4_box(*b"minf", &stbl);
        let mut hdlr_payload = vec![0_u8; 4];
        hdlr_payload.extend_from_slice(b"vide");
        let hdlr = full_box(*b"hdlr", &hdlr_payload);
        let mdia = mp4_box(*b"mdia", &[hdlr, minf].concat());
        let trak = mp4_box(*b"trak", &mdia);

        let (track, timing, samples) = parse_moov(&trak, 500).unwrap();
        assert_eq!(track.codec, VideoCodec::Av1);
        assert_eq!((track.width, track.height), (64, 64));
        assert!(timing.is_none());
        assert!(samples.sizes.is_empty());
        let samples: Vec<_> = samples.collect();
        assert_eq!(samples.len(), 3);
        assert_eq!((samples[0].offset, samples[0].size), (100, 10));
        assert_eq!((samples[1].offset, samples[1].size), (110, 10));
        assert_eq!((samples[2].offset, samples[2].size), (200, 10));
    }

    #[test]
    fn rejects_inconsistent_chunk_coverage() {
        Python::initialize();
        let words = |values: &[u32]| values.iter().flat_map(|v| v.to_be_bytes()).collect::<Vec<_>>();
        let offsets = full_box(*b"stco", &words(&[2, 100, 200]));
        for (count, runs) in [(1, vec![1, 1, 1, 1]), (3, vec![1, 1, 2, 1]), (3, vec![1, 1, 1, 1]), (2, vec![2, 1, 1, 1, 3, 1, 1]), (0, vec![0])] {
            let sizes = full_box(*b"stsz", &words(&[10, count]));
            let mapping = full_box(*b"stsc", &words(&runs));
            let table = [sizes.as_slice(), &mapping, &offsets].concat();
            assert!(parse_sample_table(&table, 500).is_err());
        }
    }

    #[test]
    fn length_prefixed_nal_iterator_validates_boundaries() {
        Python::initialize();
        let data = [0, 0, 0, 2, 0xaa, 0xbb, 0, 0, 0, 1, 0xcc];
        let nals: Vec<&[u8]> = iter_length_prefixed_nals(&data, 4).collect::<PyResult<Vec<_>>>().unwrap();
        assert_eq!(nals, vec![&[0xaa, 0xbb][..], &[0xcc][..]]);
        assert!(iter_length_prefixed_nals(&[0, 0, 0, 5, 0xaa], 4).next().unwrap().is_err());
        assert!(iter_length_prefixed_nals(&[0x01], 4).next().unwrap().is_err());
        assert!(iter_length_prefixed_nals(&[0x01, 0xaa], 3).next().unwrap().is_err());
    }
}
