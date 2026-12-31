//! Lossless optimization applied only during image saving.
//!
//! The normal save is the size and fidelity baseline. JPEG optimization works
//! on that save's DCT coefficients; JXL and HEIF candidates must decode to exactly
//! the same samples. This does not undo loss introduced by the requested save,
//! and does not reuse an opened image's original encoded source.

use std::borrow::Cow;
#[cfg(test)]
use std::collections::HashMap;
use std::sync::OnceLock;

use blanket_codecs::codecs::{self, ImageFormat, JpegCoding, JxlThreads, SaveOptions};
use blanket_core::parallel;
use blanket_core::parallel::CandidateLimit;
use blanket_core::progress::Progress;
use blanket_core::raster::{Image, PixelMode};
use pyo3::exceptions::{PyOSError, PyValueError};
use pyo3::prelude::*;
use rayon::prelude::*;

use crate::compressor_simd as pixels;
use crate::report::{CompressionCandidate, Search};

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<LosslessImageCompressor>()?;
    module.add_class::<crate::lossy_compressor::LossyImageCompressor>()
}

#[derive(Debug, FromPyObject)]
pub enum Compressor {
    Lossless(LosslessImageCompressor),
    Lossy(crate::lossy_compressor::LossyImageCompressor),
}

impl Compressor {
    pub fn encode(&self, image: &Image, format: ImageFormat, options: SaveOptions) -> PyResult<Vec<u8>> {
        self.encode_with_progress(image, format, options, &Progress::default())
    }

    pub fn encode_with_progress(&self, image: &Image, format: ImageFormat, options: SaveOptions, progress: &Progress) -> PyResult<Vec<u8>> {
        self.encode_with_search(image, format, options, &mut Search::new(progress, None))
    }

    pub fn encode_with_search(&self, image: &Image, format: ImageFormat, options: SaveOptions, search: &mut Search<'_>) -> PyResult<Vec<u8>> {
        match self {
            Self::Lossless(compressor) => compressor.encode_with_search(image, format, options, search),
            Self::Lossy(compressor) => compressor.encode_with_search(image, format, options, search),
        }
    }

    pub fn metric(&self) -> Option<String> {
        match self {
            Self::Lossless(_) => None,
            Self::Lossy(compressor) => compressor.metric.clone(),
        }
    }
}

#[pyclass(name = "_LosslessImageCompressor", module = "blanket._blanket", frozen, from_py_object)]
#[derive(Clone, Debug)]
pub struct LosslessImageCompressor {
    #[pyo3(get)]
    pub effort: u8,
}

#[pymethods]
impl LosslessImageCompressor {
    #[new]
    #[pyo3(signature = (*, effort=7))]
    fn new(effort: u8) -> PyResult<Self> {
        if !(1..=10).contains(&effort) {
            return Err(PyValueError::new_err("effort must be between 1 and 10"));
        }
        Ok(Self { effort })
    }
}

impl LosslessImageCompressor {
    pub fn encode(&self, image: &Image, format: ImageFormat, options: SaveOptions) -> PyResult<Vec<u8>> {
        self.encode_with_search(image, format, options, &mut Search::new(&Progress::default(), None))
    }

    pub(crate) fn encode_with_search(&self, image: &Image, format: ImageFormat, options: SaveOptions, search: &mut Search<'_>) -> PyResult<Vec<u8>> {
        match format {
            // Empty images fall through to the normal encoder's error.
            ImageFormat::Png if image.bit_depth() == 8 && image.width() != 0 && image.height() != 0 => {
                self.optimize_png(image, options.compress_level, search)
            }
            ImageFormat::Jpeg => self.optimize_jpeg(image, options, search),
            ImageFormat::Webp => self.optimize_webp(image, options, search),
            ImageFormat::Jxl | ImageFormat::Heif => self.optimize_sample_codec(image, format, options, search),
            _ => {
                let mut output = codecs::encode(image, format, options)?;
                search.baseline(format, options, output.len());
                if format == ImageFormat::Svg {
                    // The trace writer uses newlines only to separate tags and terminate the document.
                    let before = output.len();
                    output.retain(|&byte| byte != b'\n');
                    let compact = search.trial(|| CompressionCandidate::new("strip_whitespace", format, options), output.len(), Some(true), None);
                    if output.len() < before {
                        search.selected = compact;
                    }
                }
                Ok(output)
            }
        }
    }

    fn optimize_webp(&self, image: &Image, options: SaveOptions, search: &mut Search<'_>) -> PyResult<Vec<u8>> {
        let format = ImageFormat::Webp;
        let mut output = codecs::encode(image, format, options)?;
        search.baseline(format, options, output.len());
        let reference = codecs::decode(&output, format).map_err(codec_error)?;
        search.progress.checkpoint()?;
        for method in (0..=6).rev().take(usize::from(self.effort)) {
            let variants = [(image, options, "webp_method"), (&reference, SaveOptions { lossless: true, ..options }, "lossless_reencode")];
            for (source, options, strategy) in variants {
                let candidate = codecs::encode_webp_variant(source, options, method)?;
                let size = candidate.len();
                let eligible = keep_equivalent(&mut output, candidate, &reference, format)?;
                let index = search.trial(
                    || CompressionCandidate { webp_method: Some(method), ..CompressionCandidate::new(strategy, format, options) },
                    size,
                    eligible,
                    None,
                );
                if eligible == Some(true) {
                    search.selected = index;
                }
                search.progress.checkpoint()?;
            }
        }
        Ok(output)
    }

    fn optimize_jpeg(&self, image: &Image, options: SaveOptions, search: &mut Search<'_>) -> PyResult<Vec<u8>> {
        // Keep ordinary Huffman JPEG compatibility; arithmetic coding is not
        // supported by many consumers. Every candidate shares the normal
        // save's coefficients, quantization tables, subsampling, partial edge
        // blocks, and markers: only the entropy coding differs. Encoding each
        // directly from pixels is cheaper than the normal save followed by a
        // full entropy decode and re-encode of it, and lets the normal save
        // run alongside the candidates. The normal save is job zero, so it
        // wins ties and reports its validation errors first.
        const JOBS: [JpegCoding; 3] = [JpegCoding::BASELINE, JpegCoding { optimize: true, .. }, JpegCoding { optimize: true, progressive: true }];
        let jobs = &JOBS[..if self.effort >= 3 { 3 } else { 2 }];
        let work_bytes = image.raw_data()?.len();
        let start = search.reserve(jobs.iter().enumerate().map(|(index, coding)| {
            let strategy = if index == 0 { "baseline" } else { "jpeg_entropy" };
            let options = SaveOptions {
                jpeg_optimize: options.jpeg_optimize || coding.optimize,
                jpeg_progressive: options.jpeg_progressive || coding.progressive,
                ..options
            };
            CompressionCandidate::new(strategy, ImageFormat::Jpeg, options)
        }));
        let output = best_candidate(jobs, work_bytes, usize::MAX, search.progress, |index, &coding, _| {
            let candidate = codecs::encode_jpeg_variant(image, options, coding)?;
            search.complete(start.map(|start| start + index), Some(candidate.len()), Some(true), None);
            Ok(Some(candidate))
        })?;
        let output = choose(search, start, output);
        Ok(output.expect("the normal save always produces a candidate"))
    }

    fn optimize_sample_codec(&self, image: &Image, format: ImageFormat, options: SaveOptions, search: &mut Search<'_>) -> PyResult<Vec<u8>> {
        // Candidate encoders use one thread each, avoiding nested libjxl pools.
        // Account conservatively for libjxl's larger working set when deciding
        // whether multiple encoders fit the candidate memory budget.
        let work_bytes = image.raw_data()?.len().saturating_mul(4);
        let candidate_count = usize::from(self.effort) - usize::from(options.effort <= self.effort);
        if format == ImageFormat::Jxl
            && image.raw_data()?.len() >= codecs::JXL_PARALLEL_MIN_BYTES
            && parallel::candidate_workers(work_bytes, candidate_count) > 1
        {
            return self.optimize_jxl_parallel(image, options, work_bytes, search);
        }
        let mut prepared = PreparedSampleCodec::new(image, format)?;
        let mut output = prepared.encode(options, true)?;
        search.selected = search.trial(
            || {
                let mut candidate = CompressionCandidate::new("baseline", format, options);
                if format == ImageFormat::Heif && prepared.supports_effort() {
                    candidate.encoder_effort = Some(6);
                }
                candidate
            },
            output.len(),
            Some(true),
            None,
        );
        search.progress.checkpoint()?;
        let mut reference = None;
        let mut priority = 0;
        // More thorough encoders usually set the tightest size bound. Try them
        // first to avoid decoding intermediate winners, but retain the old
        // ascending-effort tie priority so output remains deterministic.
        for effort in (1..=self.effort).rev() {
            let candidate_options = SaveOptions { effort, ..options };
            // The normal JXL encoder already tried this setting. HEIF's normal
            // preset is medium (effort 6 in the search below).
            if !prepared.supports_effort() || (format == ImageFormat::Jxl && effort == options.effort) || (format == ImageFormat::Heif && effort == 6)
            {
                continue;
            }
            let candidate = prepared.encode(candidate_options, false)?;
            let size = candidate.len();
            let eligible = keep_equivalent_ranked(&mut output, candidate, &mut reference, format, &mut priority, effort)?;
            let index = search.trial(
                || CompressionCandidate { encoder_effort: Some(effort), ..CompressionCandidate::new("encoder_effort", format, candidate_options) },
                size,
                eligible,
                None,
            );
            if eligible == Some(true) {
                search.selected = index;
            }
            search.progress.checkpoint()?;
        }
        drop(prepared);
        if !options.lossless {
            // A lossless representation of a lossy save's decoded samples can
            // be smaller, especially for flat graphics. Never recompress those
            // samples lossily: even unchanged quality would introduce loss.
            if reference.is_none() {
                reference = Some(codecs::decode(&output, format).map_err(codec_error)?);
            }
            let reference_image = reference.as_ref().expect("baseline decoded above");
            let mut prepared = PreparedSampleCodec::new(reference_image, format)?;
            let supports_effort = prepared.supports_effort();
            let efforts = if supports_effort { self.effort } else { 1 };
            // Lossless trials follow source trials when encoded sizes tie.
            let mut lossless_priority = priority;
            for effort in (1..=efforts).rev() {
                let options = SaveOptions { lossless: true, quality: 100, effort, ..options };
                let candidate = prepared.encode(options, false)?;
                let size = candidate.len();
                let rank = self.effort + effort;
                let eligible =
                    if (size, rank) < (output.len(), lossless_priority) { Some(equivalent(&candidate, reference_image, format)?) } else { None };
                let index = search.trial(
                    || CompressionCandidate {
                        encoder_effort: supports_effort.then_some(effort),
                        ..CompressionCandidate::new("lossless_reencode", format, options)
                    },
                    size,
                    eligible,
                    None,
                );
                if eligible == Some(true) {
                    output = candidate;
                    lossless_priority = rank;
                    search.selected = index;
                }
                search.progress.checkpoint()?;
            }
        }
        Ok(output)
    }

    fn optimize_jxl_parallel(&self, image: &Image, options: SaveOptions, work_bytes: usize, search: &mut Search<'_>) -> PyResult<Vec<u8>> {
        let prepared = codecs::PreparedJxl::new(image)?;
        let baseline = prepared.encode(options)?;
        search.baseline(ImageFormat::Jxl, options, baseline.len());
        search.progress.checkpoint()?;
        let reference = OnceLock::new();
        let jobs: Vec<_> = (1..=self.effort).filter(|&effort| effort != options.effort).collect();
        // The memory budget may admit fewer concurrent candidates than there
        // are threads. Split the remaining threads among the candidates so
        // the slowest encoder, which bounds the whole search, does not run
        // alone on one core while the rest of the pool idles.
        let threads = |jobs: usize| JxlThreads::Fixed(codecs::jxl_candidate_threads(image, parallel::candidate_workers(work_bytes, jobs)));
        let candidate_threads = threads(jobs.len());
        let candidate = jxl_candidates(&prepared, options, "encoder_effort", &jobs, work_bytes, baseline.len(), candidate_threads, search, || {
            // Decode the baseline at most once, and only if a candidate could win.
            reference.get_or_init(|| codecs::decode(&baseline, ImageFormat::Jxl)).as_ref().map_err(codec_error)
        })?;
        let mut output = candidate.unwrap_or(baseline);
        drop(prepared);
        if !options.lossless {
            let reference = reference.get_or_init(|| codecs::decode(&output, ImageFormat::Jxl)).as_ref().map_err(codec_error)?;
            let prepared = codecs::PreparedJxl::new(reference)?;
            let jobs: Vec<_> = (1..=self.effort).collect();
            let candidate_threads = threads(jobs.len());
            let options = SaveOptions { lossless: true, quality: 100, ..options };
            let candidate =
                jxl_candidates(&prepared, options, "lossless_reencode", &jobs, work_bytes, output.len(), candidate_threads, search, || {
                    Ok(reference)
                })?;
            if let Some(candidate) = candidate {
                output = candidate;
            }
        }
        Ok(output)
    }

    fn optimize_png(&self, image: &Image, compress_level: u8, search: &mut Search<'_>) -> PyResult<Vec<u8>> {
        let pixels = image.pixel_data()?;
        // Prepare every pixel representation first, then search all of their
        // filter and level trials in one queue alongside the normal save.
        // Preparation is a few cheap passes over the pixels; the trials are
        // whole deflate runs, so one queue keeps every worker busy instead of
        // draining the pool between representations.
        let mut candidates = vec![PngCandidate {
            color: match image.pixel_mode() {
                PixelMode::L => png::ColorType::Grayscale,
                PixelMode::Rgb => png::ColorType::Rgb,
                PixelMode::Rgba => png::ColorType::Rgba,
                _ => return Err(PyValueError::new_err("unsupported mode for PNG optimization")),
            },
            pixels: Cow::Borrowed(pixels),
            source: true,
            ..
        }];
        let properties = self.palette_candidates(image, pixels, &mut candidates);
        self.gray_or_key_candidates(image, pixels, &mut candidates, properties);
        self.search_png(image, &candidates, compress_level, None, search)
    }

    fn png_levels(&self, compress_level: u8) -> Vec<u8> {
        let mut levels = vec![compress_level.max(self.effort.min(9))];
        let extras: &[u8] = match self.effort {
            10 => &[1, 2, 3, 4, 5, 6, 7, 8, 9],
            9 => &[6, 9],
            _ => &[],
        };
        for &level in extras {
            if !levels.contains(&level) {
                levels.push(level);
            }
        }
        levels
    }

    fn png_jobs(&self, compress_level: u8, baseline: bool) -> Vec<(u8, png::Filter)> {
        let filters = [
            png::Filter::Adaptive,
            png::Filter::NoFilter,
            png::Filter::Sub,
            png::Filter::Up,
            png::Filter::MinEntropy,
            png::Filter::Avg,
            png::Filter::Paeth,
        ];
        let count = match self.effort {
            1..=2 => 1,
            3..=4 => 2,
            5..=6 => 5,
            _ => filters.len(),
        };
        self.png_levels(compress_level)
            .into_iter()
            .flat_map(|level| filters[..count].iter().map(move |&filter| (level, filter)))
            // The normal save already encoded this exact representation with
            // Adaptive filtering. Level zero uses a different encoder path,
            // and reduced representations must still try every candidate.
            .filter(|&(level, filter)| !(baseline && compress_level != 0 && level == compress_level && filter == png::Filter::Adaptive))
            .collect()
    }

    /// Search every representation's filter and level trials as one queue.
    /// Ties favor earlier jobs: the normal save, then representations and
    /// their trials in order. With `baseline`, that existing encoding is the
    /// fallback and the initial exclusive bound instead of the normal save.
    fn search_png(
        &self, image: &Image, candidates: &[PngCandidate<'_>], compress_level: u8, baseline: Option<Vec<u8>>, search: &mut Search<'_>,
    ) -> PyResult<Vec<u8>> {
        let pixels = image.pixel_data()?;
        let mut jobs = Vec::new();
        if baseline.is_none() {
            jobs.push(PngJob::NormalSave);
        }
        for (candidate, representation) in candidates.iter().enumerate() {
            let trials = self.png_jobs(compress_level, representation.source);
            jobs.extend(trials.into_iter().map(|(level, filter)| PngJob::Trial { candidate, level, filter }));
        }
        let limit = baseline.as_ref().map_or(usize::MAX, Vec::len);
        let start = search.reserve(jobs.iter().map(|job| match *job {
            PngJob::NormalSave => CompressionCandidate::new("baseline", ImageFormat::Png, SaveOptions { compress_level, .. }),
            PngJob::Trial { candidate, level, filter } => CompressionCandidate {
                png_filter: Some(format!("{filter:?}")),
                png_color: Some(format!("{:?}", candidates[candidate].color)),
                png_bit_depth: Some(candidates[candidate].depth as u8),
                png_representation: Some(candidate),
                ..CompressionCandidate::new("png_filter", ImageFormat::Png, SaveOptions { compress_level: level, .. })
            },
        }));
        let best = best_candidate(&jobs, pixels.len(), limit, search.progress, |index, job, bound| {
            let candidate = match *job {
                PngJob::NormalSave => Some(codecs::encode_png(image, pixels, compress_level)?),
                PngJob::Trial { candidate, level, filter } => {
                    let candidate = &candidates[candidate];
                    // Skip representations whose mandatory bytes alone cannot beat the winner.
                    if candidate.minimum_size(image) >= bound.get() {
                        return Ok(None);
                    }
                    candidate.encode_bounded(image, filter, level, bound)?
                }
            };
            if let Some(candidate) = &candidate {
                search.complete(start.map(|start| start + index), Some(candidate.len()), Some(true), None);
            }
            Ok(candidate)
        })?;
        let best = choose(search, start, best);
        Ok(best.or(baseline).expect("the normal save always produces an encoding"))
    }

    fn gray_or_key_candidates<'a>(&self, image: &Image, pixels: &'a [u8], candidates: &mut Vec<PngCandidate<'a>>, properties: Option<(bool, bool)>) {
        let channels = image.pixel_mode().channels();
        let (grayscale, opaque) = properties.unwrap_or_else(|| pixels::properties(pixels, channels));
        if image.pixel_mode() == PixelMode::Rgba && (opaque || grayscale) {
            // Retain every alpha and hidden color sample. Gray+alpha supports
            // arbitrary transparency even when a single tRNS key cannot.
            let (color, reduced) = if opaque {
                (png::ColorType::Rgb, blanket_convert_kernels::simd::convert(pixels, PixelMode::Rgba, PixelMode::Rgb))
            } else {
                (png::ColorType::GrayscaleAlpha, pixels::select(pixels, channels, true, 0))
            };
            candidates.push(PngCandidate { color, pixels: Cow::Owned(reduced), .. });
        }
        let mut key: Option<&[u8]> = None;
        if image.pixel_mode() == PixelMode::Rgba && !opaque {
            let first = pixels.as_chunks::<4>().0.iter().find(|p| p[3] != 255).expect("non-opaque image");
            if first[3] != 0 || !pixels::matches_key(pixels, [first[0], first[1], first[2]]) {
                return;
            }
            key = Some(&first[..3]);
        }
        if !grayscale && key.is_none() {
            return;
        }
        let mut gray: Cow<'a, [u8]> = if grayscale && channels == 1 {
            Cow::Borrowed(pixels)
        } else if grayscale {
            Cow::Owned(pixels::select(pixels, channels, false, 0))
        } else {
            Cow::Borrowed(&[][..])
        };
        let depths: &[usize] = if grayscale { &[1, 2, 4, 8] } else { &[8] };
        let minimum_depth = if grayscale { pixels::min_gray_depth(&gray) } else { 8 };
        for &bits in depths {
            if bits == 8 && image.pixel_mode() == PixelMode::L {
                // The unchanged source representation is already a candidate.
                continue;
            }
            if matches!(bits, 2 | 4) && key.is_some_and(|key| key[0] != 0) {
                continue;
            }
            if bits < minimum_depth {
                continue;
            }
            let step = 255 / ((1 << bits) - 1);
            let packed = if grayscale && bits < 8 {
                Cow::Owned(pixels::pack_gray_rows(&gray, image.width() as usize, bits))
            } else if grayscale {
                // Eight bits is the last depth, so hand over the samples.
                std::mem::replace(&mut gray, Cow::Borrowed(&[][..]))
            } else {
                Cow::Owned(blanket_convert_kernels::simd::convert(pixels, PixelMode::Rgba, PixelMode::Rgb))
            };
            let transparency: Vec<u8> = match key {
                Some(key) if grayscale => ((usize::from(key[0]) / step) as u16).to_be_bytes().to_vec(),
                Some(key) => key.iter().flat_map(|&v| u16::from(v).to_be_bytes()).collect(),
                None => Vec::new(),
            };
            candidates.push(PngCandidate {
                color: if grayscale { png::ColorType::Grayscale } else { png::ColorType::Rgb },
                depth: png_depth(bits),
                pixels: packed,
                transparency,
                ..
            });
        }
    }

    /// Build an exact palette, never quantizing or discarding invisible colors.
    fn palette_candidates<'a>(&self, image: &Image, pixels: &'a [u8], candidates: &mut Vec<PngCandidate<'a>>) -> Option<(bool, bool)> {
        let channels = image.pixel_mode().channels();
        let (lookup, entries) = palette_entries_with_lookup(pixels, channels)?;
        // Every source color is present, including hidden RGB samples.
        // Inspect at most 256 entries instead of scanning the image again.
        let properties = (
            channels == 1 || entries.iter().all(|(pixel, _)| pixel[0] == pixel[1] && pixel[1] == pixel[2]),
            channels != 4 || entries.iter().all(|(pixel, _)| pixel[3] == 255),
        );
        let colors = entries.len();
        let mut palette = Vec::with_capacity(colors * 3);
        let mut alpha = Vec::with_capacity(colors);
        let mut frequencies = Vec::with_capacity(colors);
        let mut gray_mapping = [0; 256];
        for (index, (pixel, count)) in entries.into_iter().enumerate() {
            if channels == 1 {
                gray_mapping[usize::from(pixel[0])] = index as u8;
                palette.extend_from_slice(&[pixel[0]; 3]);
            } else {
                palette.extend_from_slice(&pixel[..3]);
            }
            frequencies.push(count);
            alpha.push(if channels == 4 { pixel[3] } else { 255 });
        }
        let bits = match colors {
            0 => return Some(properties),
            1..=2 => 1,
            3..=4 => 2,
            5..=16 => 4,
            _ => 8,
        };
        let indices = if channels == 1 {
            pixels::remap(pixels, &gray_mapping)
        } else {
            let lookup = lookup.as_ref().expect("lookup populated for multi-channel images");
            let mut indices = vec![0; pixels.len() / channels];
            parallel::chunks_mut_above(&mut indices, 64 << 10, 256 << 10, |i, dst| {
                let src = &pixels[i * 64 * 1024 * channels..][..dst.len() * channels];
                let mut previous: Option<(u32, u8)> = None;
                if channels == 4 {
                    let pixels_rgba = src.as_chunks::<4>().0;
                    let mut p = 0;
                    while p + 4 <= dst.len() {
                        let k0 = u32::from_le_bytes(pixels_rgba[p]);
                        if let Some((old, val)) = previous
                            && k0 == old
                            && u32::from_le_bytes(pixels_rgba[p + 1]) == old
                            && u32::from_le_bytes(pixels_rgba[p + 2]) == old
                            && u32::from_le_bytes(pixels_rgba[p + 3]) == old
                        {
                            dst[p..p + 4].fill(val);
                            p += 4;
                            continue;
                        }
                        for (&pixel, index) in pixels_rgba[p..p + 4].iter().zip(&mut dst[p..p + 4]) {
                            let key = u32::from_le_bytes(pixel);
                            *index = match previous {
                                Some((old, value)) if old == key => value,
                                _ => {
                                    let value = lookup.find(key).expect("palette contains every pixel") as u8;
                                    previous = Some((key, value));
                                    value
                                }
                            };
                        }
                        p += 4;
                    }
                    for (&pixel, index) in pixels_rgba[p..].iter().zip(&mut dst[p..]) {
                        let key = u32::from_le_bytes(pixel);
                        *index = match previous {
                            Some((old, value)) if old == key => value,
                            _ => {
                                let value = lookup.find(key).expect("palette contains every pixel") as u8;
                                previous = Some((key, value));
                                value
                            }
                        };
                    }
                } else {
                    for (pixel, index) in src.chunks_exact(channels).zip(dst) {
                        let key = pixel_key(pixel);
                        *index = match previous {
                            Some((old, value)) if old == key => value,
                            _ => {
                                let value = lookup.find(key).expect("palette contains every pixel") as u8;
                                previous = Some((key, value));
                                value
                            }
                        };
                    }
                }
            });
            indices
        };
        let original: Vec<usize> = (0..colors).collect();
        let mut orders = vec![original.clone()];
        if self.effort >= 3 {
            let mut frequency = original.clone();
            frequency.sort_by_key(|&i| (alpha[i] == 255, std::cmp::Reverse(frequencies[i])));
            if !orders.contains(&frequency) {
                orders.push(frequency);
            }
        }
        if self.effort >= 5 {
            let mut color = original;
            color.sort_by_key(|&i| (alpha[i] == 255, palette[3 * i], palette[3 * i + 1], palette[3 * i + 2], alpha[i]));
            if !orders.contains(&color) {
                orders.push(color);
            }
        }
        let mut original_8bit = None;
        for (order_index, order) in orders.into_iter().enumerate() {
            let mut mapping = [0_u8; 256];
            let mut rgb = Vec::with_capacity(colors * 3);
            let mut transparency = Vec::with_capacity(colors);
            for (new, &old) in order.iter().enumerate() {
                mapping[old] = new as u8;
                rgb.extend_from_slice(&palette[3 * old..3 * old + 3]);
                transparency.push(alpha[old]);
            }
            transparency.truncate(transparency.iter().rposition(|&a| a != 255).map_or(0, |i| i + 1));
            let fuse_mapping = order_index != 0 && (self.effort < 8 || bits == 8);
            let mut remapped = if order_index == 0 || fuse_mapping { None } else { Some(pixels::remap(&indices, &mapping)) };
            for depth in [1, 2, 4, 8] {
                if depth < bits || (depth != bits && self.effort < 8) {
                    continue;
                }
                let samples = if depth == 8 {
                    match remapped.take() {
                        Some(remapped) => remapped,
                        None if fuse_mapping => pixels::remap(&indices, &mapping),
                        None => {
                            original_8bit = Some(candidates.len());
                            Vec::new()
                        }
                    }
                } else if fuse_mapping {
                    pixels::pack_mapped_rows(&indices, image.width() as usize, depth, &mapping)
                } else {
                    pack_rows(remapped.as_deref().unwrap_or(&indices), image.width() as usize, depth)
                };
                candidates.push(PngCandidate {
                    color: png::ColorType::Indexed,
                    depth: png_depth(depth),
                    pixels: Cow::Owned(samples),
                    palette: rgb.clone(),
                    transparency: transparency.clone(),
                    ..
                });
            }
        }
        if let Some(index) = original_8bit {
            candidates[index].pixels = Cow::Owned(indices);
        }
        Some(properties)
    }
}

/// One unit of the PNG search queue.
#[derive(Clone, Copy)]
enum PngJob {
    /// The normal save: the size baseline and the fallback output.
    NormalSave,
    /// Encode one representation with one filter and deflate level.
    Trial { candidate: usize, level: u8, filter: png::Filter },
}

#[cfg(test)]
type PaletteCounts<'a> = HashMap<&'a [u8], (usize, usize)>;

#[cfg(test)]
fn count_colors(pixels: &[u8], channels: usize, base: usize) -> Option<PaletteCounts<'_>> {
    let mut counts = HashMap::new();
    for (i, pixel) in pixels.chunks_exact(channels).enumerate() {
        let entry = counts.entry(pixel).or_insert((0, base + i));
        entry.0 += 1;
        if counts.len() > 256 {
            return None;
        }
    }
    Some(counts)
}

fn pixel_key(pixel: &[u8]) -> u32 {
    match pixel.len() {
        1 => u32::from(pixel[0]),
        3 => u32::from_le_bytes([pixel[0], pixel[1], pixel[2], 255]),
        4 => u32::from_le_bytes(pixel.try_into().expect("RGBA pixel")),
        _ => unreachable!("validated pixel mode"),
    }
}

// Four slots per palette entry keep linear probing at most 25% full.
const COLOR_LOOKUP_SIZE: usize = 1024;
// Odd avalanche multiplier mixes packed color channels before slot selection.
const COLOR_HASH_MULTIPLIER: u32 = 0x7feb_352d;
// XOR folds mix the upper key bits into the low table-index bits.
const COLOR_HASH_INITIAL_SHIFT: u32 = 16;
const COLOR_HASH_FINAL_SHIFT: u32 = 15;

/// At most 256 exact colors, with at most 25% occupancy. Integer keys avoid
/// hashing a slice (and its length) for each pixel. Even colliding input has a
/// fixed, small bound; overflow rejects the palette rather than growing it.
#[derive(Default)]
struct ColorLookup {
    keys: [u32; COLOR_LOOKUP_SIZE] = [0; COLOR_LOOKUP_SIZE],
    values: [u16; COLOR_LOOKUP_SIZE] = [u16::MAX; COLOR_LOOKUP_SIZE],
}

impl ColorLookup {
    fn slot(&self, key: u32) -> usize {
        let mixed = (key ^ (key >> COLOR_HASH_INITIAL_SHIFT)).wrapping_mul(COLOR_HASH_MULTIPLIER);
        let mut slot = ((mixed ^ (mixed >> COLOR_HASH_FINAL_SHIFT)) as usize) & (COLOR_LOOKUP_SIZE - 1);
        while self.values[slot] != u16::MAX && self.keys[slot] != key {
            slot = (slot + 1) & (COLOR_LOOKUP_SIZE - 1);
        }
        slot
    }

    fn find(&self, key: u32) -> Option<usize> {
        let value = self.values[self.slot(key)];
        (value != u16::MAX).then_some(usize::from(value))
    }

    fn insert(&mut self, key: u32, value: usize) {
        let slot = self.slot(key);
        self.keys[slot] = key;
        self.values[slot] = value as u16;
    }
}

struct ColorCounts {
    lookup: ColorLookup,
    entries: Vec<(u32, usize, usize)>,
}

impl ColorCounts {
    fn new() -> Self {
        Self { lookup: ColorLookup::default(), entries: Vec::with_capacity(256) }
    }

    fn add(&mut self, key: u32, count: usize, first: usize) -> Option<usize> {
        if let Some(index) = self.lookup.find(key) {
            let entry = &mut self.entries[index];
            entry.1 += count;
            entry.2 = entry.2.min(first);
            Some(index)
        } else if self.entries.len() < 256 {
            let index = self.entries.len();
            self.lookup.insert(key, index);
            self.entries.push((key, count, first));
            Some(index)
        } else {
            None
        }
    }

    fn count(pixels: &[u8], channels: usize, base: usize) -> Option<Self> {
        let mut result = Self::new();
        let mut previous: Option<(u32, usize)> = None;
        if channels == 4 {
            let chunks = pixels.as_chunks::<4>().0;
            let mut i = 0;
            while i + 4 <= chunks.len() {
                let k0 = u32::from_le_bytes(chunks[i]);
                if let Some((old, index)) = previous
                    && k0 == old
                    && u32::from_le_bytes(chunks[i + 1]) == old
                    && u32::from_le_bytes(chunks[i + 2]) == old
                    && u32::from_le_bytes(chunks[i + 3]) == old
                {
                    result.entries[index].1 += 4;
                    i += 4;
                    continue;
                }
                for offset in 0..4 {
                    let key = u32::from_le_bytes(chunks[i + offset]);
                    if let Some((old, index)) = previous
                        && old == key
                    {
                        result.entries[index].1 += 1;
                    } else {
                        previous = Some((key, result.add(key, 1, base + i + offset)?));
                    }
                }
                i += 4;
            }
            for (offset, pixel) in chunks[i..].iter().enumerate() {
                let key = u32::from_le_bytes(*pixel);
                if let Some((old, index)) = previous
                    && old == key
                {
                    result.entries[index].1 += 1;
                } else {
                    previous = Some((key, result.add(key, 1, base + i + offset)?));
                }
            }
        } else {
            for (i, pixel) in pixels.chunks_exact(channels).enumerate() {
                let key = pixel_key(pixel);
                if let Some((old, index)) = previous
                    && old == key
                {
                    result.entries[index].1 += 1;
                } else {
                    previous = Some((key, result.add(key, 1, base + i)?));
                }
            }
        }
        Some(result)
    }

    fn merge(mut self, other: Self) -> Option<Self> {
        for (color, count, first) in other.entries {
            self.add(color, count, first)?;
        }
        Some(self)
    }
}

type PaletteEntries<'a> = Vec<(&'a [u8], usize)>;

fn palette_entries_with_lookup(pixels: &[u8], channels: usize) -> Option<(Option<ColorLookup>, PaletteEntries<'_>)> {
    if channels == 1 {
        let mut counts = [0_usize; 256];
        let mut first = Vec::with_capacity(256);
        for (i, &value) in pixels.iter().enumerate() {
            let count = &mut counts[usize::from(value)];
            if *count == 0 {
                first.push(i);
            }
            *count += 1;
        }
        let entries = first.into_iter().map(|i| (&pixels[i..=i], counts[usize::from(pixels[i])])).collect();
        return Some((None, entries));
    }
    let chunk = channels << 16;
    let counts = if parallel::should_parallel(pixels.len(), chunk, 256 << 10) {
        let prefix_len = pixels.len().min(channels << 12);
        let prefix = ColorCounts::count(&pixels[..prefix_len], channels, 0)?;
        let remaining = pixels[prefix_len..]
            .par_chunks(chunk)
            .enumerate()
            .map(|(i, src)| ColorCounts::count(src, channels, prefix_len / channels + i * 64 * 1024))
            .try_reduce(ColorCounts::new, ColorCounts::merge)?;
        prefix.merge(remaining)?
    } else {
        ColorCounts::count(pixels, channels, 0)?
    };
    let mut entries = counts.entries;
    entries.sort_unstable_by_key(|&(_, _, first)| first);
    let mut lookup = counts.lookup;
    for (new_index, &(key, _, _)) in entries.iter().enumerate() {
        lookup.insert(key, new_index);
    }
    let slices = entries.into_iter().map(|(_, count, first)| (&pixels[first * channels..(first + 1) * channels], count)).collect();
    Some((Some(lookup), slices))
}

#[cfg(test)]
fn palette_entries(pixels: &[u8], channels: usize) -> Option<Vec<(&[u8], usize)>> {
    palette_entries_with_lookup(pixels, channels).map(|(_, entries)| entries)
}

/// One exact pixel representation of the image, ready to encode.
struct PngCandidate<'a> {
    color: png::ColorType,
    depth: png::BitDepth = png::BitDepth::Eight,
    pixels: Cow<'a, [u8]>,
    palette: Vec<u8> = Vec::new(),
    transparency: Vec<u8> = Vec::new(),
    /// The normal save already encoded this representation with Adaptive
    /// filtering at the requested level; skip repeating that trial.
    source: bool = false,
}

impl PngCandidate<'_> {
    /// Smallest PNG any filter and level could produce for this candidate.
    fn minimum_size(&self, image: &Image) -> usize {
        // Signature, IHDR, one IDAT header/CRC, and IEND.
        let chunk_size = |data: &[u8]| if data.is_empty() { 0 } else { 12 + data.len() };
        let containers = 8 + 25 + 12 + 12 + chunk_size(&self.palette) + chunk_size(&self.transparency);
        // The zlib stream wraps deflate in a 2-byte header and 4-byte Adler-32.
        // Deflate sees every packed sample plus one filter byte per row, and
        // a length-258 match against a 1-bit literal/length and 1-bit
        // distance code is its densest encoding: 258 bytes per 2 bits.
        let row_bytes = (image.width() as usize * self.color.samples() * self.depth as usize).div_ceil(8);
        let raw = image.height() as usize * (1 + row_bytes);
        containers + 6 + raw.div_ceil(258 * 4)
    }

    #[cfg(test)]
    fn plain<'a>(color: png::ColorType, depth: png::BitDepth, pixels: &'a [u8]) -> PngCandidate<'a> {
        PngCandidate { color, depth, pixels: Cow::Borrowed(pixels), .. }
    }

    #[cfg(test)]
    fn encode(&self, image: &Image, filter: png::Filter, level: u8) -> PyResult<Vec<u8>> {
        Ok(self.encode_bounded(image, filter, level, &CandidateLimit::new(usize::MAX))?.expect("unbounded PNG"))
    }

    /// Encode unless the output reaches `limit`, which concurrent winners may
    /// tighten while this encoder runs.
    fn encode_bounded(&self, image: &Image, filter: png::Filter, level: u8, limit: &CandidateLimit) -> PyResult<Option<Vec<u8>>> {
        let initial_cap = self.minimum_size(image).min(limit.get().saturating_sub(1));
        let mut output = CandidateWriter { bytes: Vec::with_capacity(initial_cap), limit, .. };
        let result = (|| {
            let mut encoder = png::Encoder::new(&mut output, image.width(), image.height());
            encoder.set_color(self.color);
            encoder.set_depth(self.depth);
            encoder.set_filter(filter);
            encoder.set_deflate_compression(png::DeflateCompression::Level(level));
            if !self.palette.is_empty() {
                encoder.set_palette(self.palette.as_slice());
            }
            if !self.transparency.is_empty() {
                encoder.set_trns(self.transparency.as_slice());
            }
            let mut writer = encoder.write_header()?;
            writer.write_image_data(&self.pixels)?;
            writer.finish()?;
            Ok::<_, png::EncodingError>(())
        })();
        match result {
            Err(png::EncodingError::IoError(error))
                if error
                    .get_ref()
                    .is_some_and(<dyn std::error::Error + std::marker::Send + std::marker::Sync + 'static>::is::<CandidateLimitReached>) =>
            {
                Ok(None)
            }
            Err(error) => Err(codec_error(error)),
            Ok(()) => Ok(Some(output.bytes)),
        }
    }
}

/// Stop collecting a candidate as soon as it cannot strictly beat the bound.
/// Track our own cancellation so unrelated encoder errors still propagate.
struct CandidateWriter<'a> {
    bytes: Vec<u8> = Vec::new(),
    /// Shared with concurrent trials, so a winner elsewhere stops this one.
    limit: &'a CandidateLimit,
    exceeded: bool = false,
}

#[derive(Debug)]
struct CandidateLimitReached;

impl std::fmt::Display for CandidateLimitReached {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("PNG candidate cannot improve the baseline")
    }
}

impl std::error::Error for CandidateLimitReached {}

impl std::io::Write for CandidateWriter<'_> {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        let limit = self.limit.get();
        if self.exceeded || (!bytes.is_empty() && bytes.len() >= limit.saturating_sub(self.bytes.len())) {
            self.exceeded = true;
            return Err(std::io::Error::other(CandidateLimitReached));
        }
        let required = self.bytes.len() + bytes.len();
        if required > self.bytes.capacity() {
            // Retain amortized growth without Vec's doubling overshooting
            // the maximum useful candidate size. reserve_exact takes an
            // amount relative to length, not existing capacity.
            let capacity = self.bytes.capacity().saturating_mul(2).max(required).min(limit.saturating_sub(1));
            self.bytes.reserve_exact(capacity - self.bytes.len());
        }
        self.bytes.extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn png_depth(bits: usize) -> png::BitDepth {
    match bits {
        1 => png::BitDepth::One,
        2 => png::BitDepth::Two,
        4 => png::BitDepth::Four,
        8 => png::BitDepth::Eight,
        _ => unreachable!("PNG packing uses 1, 2, 4, or 8 bits"),
    }
}

fn pack_rows(samples: &[u8], width: usize, bits: usize) -> Vec<u8> {
    pixels::pack_rows(samples, width, bits)
}

fn codec_error(error: impl std::fmt::Display) -> PyErr {
    PyOSError::new_err(error.to_string())
}

fn best_candidate<T: Sync>(
    jobs: &[T], work_bytes: usize, limit: usize, progress: &Progress, encode: impl Fn(usize, &T, &CandidateLimit) -> PyResult<Option<Vec<u8>>> + Sync,
) -> PyResult<Option<(usize, Vec<u8>)>> {
    if !progress.enabled() {
        return parallel::best_candidate_indexed(jobs, work_bytes, limit, encode);
    }
    // Report between jobs on the caller, where callbacks can run nested operations.
    parallel::best_candidate_indexed(jobs, 0, limit, |index, job, bound| {
        let candidate = encode(index, job, bound)?;
        progress.checkpoint()?;
        Ok(candidate)
    })
}

fn choose(search: &mut Search<'_>, start: Option<usize>, candidate: Option<(usize, Vec<u8>)>) -> Option<Vec<u8>> {
    candidate.map(|(index, bytes)| {
        search.selected = start.map(|start| start + index);
        bytes
    })
}

fn jxl_candidates<'image>(
    prepared: &codecs::PreparedJxl<'_>, options: SaveOptions<'_>, strategy: &'static str, jobs: &[u8], work_bytes: usize, size_limit: usize,
    threads: JxlThreads, search: &mut Search<'_>, reference: impl Fn() -> PyResult<&'image Image> + Sync,
) -> PyResult<Option<Vec<u8>>> {
    let format = ImageFormat::Jxl;
    let start = search.reserve(jobs.iter().map(|&effort| CompressionCandidate::new(strategy, format, SaveOptions { effort, ..options })));
    let best = best_candidate(jobs, work_bytes, size_limit, search.progress, |index, &effort, limit| {
        let candidate = prepared.encode_with_threads(SaveOptions { effort, ..options }, threads)?;
        let size = candidate.len();
        let eligible = if size < limit.get() { Some(equivalent(&candidate, reference()?, format)?) } else { None };
        search.complete(start.map(|start| start + index), Some(size), eligible, None);
        Ok((eligible == Some(true)).then_some(candidate))
    })?;
    Ok(choose(search, start, best))
}

fn keep_equivalent(output: &mut Vec<u8>, candidate: Vec<u8>, reference: &Image, format: ImageFormat) -> PyResult<Option<bool>> {
    if candidate.len() >= output.len() {
        return Ok(None);
    }
    let eligible = equivalent(&candidate, reference, format)?;
    if eligible {
        *output = candidate;
    }
    Ok(Some(eligible))
}

fn equivalent(candidate: &[u8], reference: &Image, format: ImageFormat) -> PyResult<bool> {
    let decoded = codecs::decode(candidate, format).map_err(codec_error)?;
    Ok((decoded.width(), decoded.height(), decoded.pixel_mode(), decoded.bit_depth())
        == (reference.width(), reference.height(), reference.pixel_mode(), reference.bit_depth())
        && pixels::equal(decoded.raw_data()?, reference.raw_data()?))
}

fn keep_equivalent_ranked(
    output: &mut Vec<u8>, candidate: Vec<u8>, reference: &mut Option<Image>, format: ImageFormat, priority: &mut u8, rank: u8,
) -> PyResult<Option<bool>> {
    let before = output.len();
    if candidate.len() < before {
        let eligible = keep_equivalent_lazy(output, candidate, reference, format)?;
        if eligible == Some(true) {
            *priority = rank;
        }
        Ok(eligible)
    } else if candidate.len() == before && rank < *priority {
        let reference = reference.as_ref().expect("a prior winner was verified");
        let eligible = candidate == *output || equivalent(&candidate, reference, format)?;
        if eligible {
            *output = candidate;
            *priority = rank;
        }
        Ok(Some(eligible))
    } else {
        Ok(None)
    }
}

fn keep_equivalent_lazy(output: &mut Vec<u8>, candidate: Vec<u8>, reference: &mut Option<Image>, format: ImageFormat) -> PyResult<Option<bool>> {
    if candidate.len() >= output.len() {
        return Ok(None);
    }
    if reference.is_none() {
        // Decode before replacing output, so the reference always describes
        // the normal save, even after several successful replacements.
        *reference = Some(codecs::decode(output, format).map_err(codec_error)?);
    }
    keep_equivalent(output, candidate, reference.as_ref().expect("baseline decoded above"), format)
}

enum PreparedSampleCodec<'a> {
    Jxl(codecs::PreparedJxl<'a>),
    Heif(codecs::PreparedHeif),
}

impl<'a> PreparedSampleCodec<'a> {
    fn new(image: &'a Image, format: ImageFormat) -> PyResult<Self> {
        match format {
            ImageFormat::Jxl => Ok(Self::Jxl(codecs::PreparedJxl::new(image)?)),
            ImageFormat::Heif => Ok(Self::Heif(codecs::PreparedHeif::new(image)?)),
            _ => unreachable!("sample codec search only supports JXL and HEIF"),
        }
    }

    fn supports_effort(&self) -> bool {
        match self {
            Self::Jxl(_) => true,
            Self::Heif(prepared) => prepared.supports_presets(),
        }
    }

    fn encode(&mut self, options: SaveOptions, baseline: bool) -> PyResult<Vec<u8>> {
        const PRESETS: [&str; 10] = ["ultrafast", "superfast", "veryfast", "faster", "fast", "medium", "slow", "slower", "veryslow", "placebo"];
        match self {
            Self::Jxl(prepared) => {
                if baseline {
                    prepared.encode(options)
                } else {
                    prepared.encode_candidate(options)
                }
            }
            Self::Heif(prepared) => prepared.encode(options, if baseline { "medium" } else { PRESETS[usize::from(options.effort - 1)] }),
        }
    }
}

#[cfg(test)]
mod tests {
    use blanket_core::raster::PixelMode;

    use super::*;

    #[test]
    fn parallel_jxl_search_matches_serial_candidates() {
        let compressor = LosslessImageCompressor { effort: 7 };
        let serial = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        let parallel = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();
        for mode in [PixelMode::L, PixelMode::Rgb, PixelMode::Rgba] {
            for depth in [8, 10, 12, 16] {
                let samples: Vec<u16> = (0..257 * 129 * mode.channels()).map(|i| ((i * 71 + i / 13) % (1 << depth)) as u16).collect();
                let image = if depth == 8 {
                    Image::from_pixels(257, 129, mode, samples.into_iter().map(|v| v as u8).collect(), None).unwrap()
                } else {
                    Image::from_samples(257, 129, mode, samples, depth, None).unwrap()
                };
                for lossless in [false, true] {
                    let options = SaveOptions { quality: 71, lossless, effort: 1, .. };
                    let expected = serial.install(|| compressor.encode(&image, ImageFormat::Jxl, options)).unwrap();
                    let recorder = crate::report::Recorder::default();
                    let progress = Progress::default();
                    let mut search = Search::new(&progress, Some(&recorder));
                    let work_bytes = image.raw_data().unwrap().len() * 4;
                    let actual = parallel.install(|| compressor.optimize_jxl_parallel(&image, options, work_bytes, &mut search)).unwrap();
                    let selected = search.selected.unwrap();
                    let report = recorder.finish(ImageFormat::Jxl, selected, actual.len(), None, None).unwrap();
                    assert_eq!(report.selected().size, Some(actual.len()));
                    assert_eq!(report.selected().rmse, Some(0.0));
                    assert_eq!(actual, expected, "mode={mode:?}, depth={depth}, lossless={lossless}");
                }
            }
        }
    }

    #[test]
    fn reordered_sample_search_matches_ascending_reference() {
        let compressor = LosslessImageCompressor { effort: 3 };
        for format in [ImageFormat::Jxl, ImageFormat::Heif] {
            for mode in [PixelMode::L, PixelMode::Rgb, PixelMode::Rgba] {
                for depth in [8, 12] {
                    let samples: Vec<u16> = (0..17 * 19 * mode.channels()).map(|i| ((i * 71 + i / 13) % (1 << depth)) as u16).collect();
                    let image = if depth == 8 {
                        Image::from_pixels(17, 19, mode, samples.into_iter().map(|v| v as u8).collect(), None).unwrap()
                    } else {
                        Image::from_samples(17, 19, mode, samples, depth, None).unwrap()
                    };
                    for lossless in [false, true] {
                        let options = SaveOptions { quality: 71, lossless, effort: 2, .. };
                        let mut expected = codecs::encode(&image, format, options).unwrap();
                        let reference = codecs::decode(&expected, format).unwrap();
                        // Fresh preparation per candidate is the old behavior
                        // for JXL; normal encoding also gives fresh HEIF state.
                        for effort in 1..=compressor.effort {
                            if format == ImageFormat::Jxl && effort == options.effort {
                                continue;
                            }
                            let candidate =
                                PreparedSampleCodec::new(&image, format).unwrap().encode(SaveOptions { effort, ..options }, false).unwrap();
                            keep_equivalent(&mut expected, candidate, &reference, format).unwrap();
                        }
                        if !lossless {
                            for effort in 1..=compressor.effort {
                                let candidate = PreparedSampleCodec::new(&reference, format)
                                    .unwrap()
                                    .encode(SaveOptions { lossless: true, quality: 100, effort, ..options }, false)
                                    .unwrap();
                                keep_equivalent(&mut expected, candidate, &reference, format).unwrap();
                            }
                        }
                        assert_eq!(
                            compressor.encode(&image, format, options).unwrap(),
                            expected,
                            "{format:?}, {mode:?}, depth={depth}, lossless={lossless}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn direct_jpeg_coding_matches_transforming_the_normal_save() {
        // Partial MCUs on both edges must survive unchanged in every coding.
        for mode in [PixelMode::L, PixelMode::Rgb] {
            for (width, height) in [(1, 1), (67, 35), (256, 8)] {
                let samples = (0..width * height * mode.channels()).map(|i| (i * 71 + i / 13) as u8).collect();
                let image = Image::from_pixels(width as u32, height as u32, mode, samples, None).unwrap();
                for quality in [1, 75, 100] {
                    let options = SaveOptions { quality, .. };
                    let baseline = codecs::encode(&image, ImageFormat::Jpeg, options).unwrap();
                    assert_eq!(codecs::encode_jpeg_variant(&image, options, JpegCoding::BASELINE).unwrap(), baseline);
                    for progressive in [false, true] {
                        let mut transformer = turbojpeg::Transformer::new().unwrap();
                        let mut transform = turbojpeg::Transform::default();
                        transform.optimize = true;
                        transform.progressive = progressive;
                        let expected = transformer.transform_to_owned(&transform, &baseline).unwrap().to_vec();
                        let coding = JpegCoding { optimize: true, progressive };
                        assert_eq!(
                            codecs::encode_jpeg_variant(&image, options, coding).unwrap(),
                            expected,
                            "{mode:?} {width}x{height} quality {quality} progressive {progressive}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn jpeg_search_keeps_the_normal_save_unless_a_candidate_is_smaller() {
        let image = Image::from_pixels(64, 48, PixelMode::Rgb, (0..64 * 48 * 3).map(|i| (i * 71 + i / 13) as u8).collect(), None).unwrap();
        let options = SaveOptions { .. };
        let baseline = codecs::encode(&image, ImageFormat::Jpeg, options).unwrap();
        for threads in [1, 4] {
            rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap().install(|| {
                for effort in [1, 3, 10] {
                    let mut expected = baseline.clone();
                    for progressive in [false, true].into_iter().take(if effort >= 3 { 2 } else { 1 }) {
                        let candidate = codecs::encode_jpeg_variant(&image, options, JpegCoding { optimize: true, progressive }).unwrap();
                        if candidate.len() < expected.len() {
                            expected = candidate;
                        }
                    }
                    let output = LosslessImageCompressor { effort }.encode(&image, ImageFormat::Jpeg, options).unwrap();
                    assert_eq!(output, expected, "effort {effort}, threads {threads}");
                    assert!(output.len() < baseline.len());
                }
            });
        }
        // Codec validation still rejects unsupported input before any search.
        let rgba = Image::from_pixels(4, 4, PixelMode::Rgba, vec![0; 64], None).unwrap();
        assert!(codecs::encode(&rgba, ImageFormat::Jpeg, options).is_err());
        assert!(LosslessImageCompressor { effort: 7 }.encode(&rgba, ImageFormat::Jpeg, options).is_err());
    }

    #[test]
    fn png_queue_matches_sequential_representation_search() {
        let width = 37;
        let height = 23;
        let count = width * height;
        // Opaque color, exact palette with transparency, gray with a key,
        // and packable gray: every representation family in one test.
        let images = [
            Image::from_pixels(
                width,
                height,
                PixelMode::Rgba,
                (0..count).flat_map(|i| [(i * 7) as u8, (i * 13) as u8, (i / 37) as u8, 255]).collect(),
                None,
            )
            .unwrap(),
            Image::from_pixels(
                width,
                height,
                PixelMode::Rgba,
                (0..count).flat_map(|i| [(i % 5 * 50) as u8, (i % 3 * 100) as u8, 7, if i % 11 == 0 { 0 } else { 255 }]).collect(),
                None,
            )
            .unwrap(),
            Image::from_pixels(
                width,
                height,
                PixelMode::Rgba,
                (0..count).flat_map(|i| if i % 9 == 0 { [3, 3, 3, 0] } else { [(i * 31) as u8, (i * 31) as u8, (i * 31) as u8, 255] }).collect(),
                None,
            )
            .unwrap(),
            Image::from_pixels(width, height, PixelMode::L, (0..count).map(|i| (i % 4 * 85) as u8).collect(), None).unwrap(),
            Image::from_pixels(width, height, PixelMode::Rgb, (0..count).flat_map(|i| [(i * 71) as u8; 3]).collect(), None).unwrap(),
        ];
        for image in &images {
            let pixels = image.pixel_data().unwrap();
            for effort in [1, 3, 5, 7, 8, 10] {
                let compressor = LosslessImageCompressor { effort };
                for compress_level in [0, 6, 9] {
                    let mut candidates = vec![PngCandidate {
                        color: match image.pixel_mode() {
                            PixelMode::L => png::ColorType::Grayscale,
                            PixelMode::Rgb => png::ColorType::Rgb,
                            PixelMode::Rgba => png::ColorType::Rgba,
                            _ => unreachable!("test images are only L, RGB, or RGBA"),
                        },
                        pixels: Cow::Borrowed(pixels),
                        source: true,
                        ..
                    }];
                    let properties = compressor.palette_candidates(image, pixels, &mut candidates);
                    if let Some(properties) = properties {
                        assert_eq!(properties, pixels::properties(pixels, image.pixel_mode().channels()));
                    }
                    compressor.gray_or_key_candidates(image, pixels, &mut candidates, None);
                    // Reference: the normal save, then each representation's
                    // trials in order, accepting only strictly smaller output.
                    let mut expected = codecs::encode_png(image, pixels, compress_level).unwrap();
                    for candidate in &candidates {
                        for (level, filter) in compressor.png_jobs(compress_level, candidate.source) {
                            let encoded = candidate.encode(image, filter, level).unwrap();
                            if encoded.len() < expected.len() {
                                expected = encoded;
                            }
                        }
                    }
                    for threads in [1, 4] {
                        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
                        let output = pool.install(|| compressor.encode(image, ImageFormat::Png, SaveOptions { compress_level, .. })).unwrap();
                        assert_eq!(output, expected, "{:?} effort {effort} level {compress_level} threads {threads}", image.pixel_mode());
                    }
                    let decoded = codecs::decode(&expected, ImageFormat::Png).unwrap();
                    assert_eq!(decoded.width(), image.width());
                    assert_eq!(decoded.height(), image.height());
                }
            }
        }
    }

    #[test]
    fn candidate_writer_follows_a_tightening_bound() {
        use std::io::Write;
        let bound = CandidateLimit::new(100);
        let mut writer = CandidateWriter { limit: &bound, .. };
        writer.write_all(&[1; 40]).unwrap();
        // A concurrent winner of 45 bytes leaves no room to beat it.
        bound.tighten(46);
        assert!(writer.write_all(&[2; 6]).is_err());
        assert_eq!(writer.bytes, [1; 40]);
        // Unlike a rejected write, tightening never truncates collected bytes.
        let bound = CandidateLimit::new(100);
        let mut writer = CandidateWriter { limit: &bound, .. };
        writer.write_all(&[1; 40]).unwrap();
        bound.tighten(46);
        writer.write_all(&[2; 5]).unwrap();
        assert_eq!(writer.bytes.len(), 45);
        assert!(writer.write_all(&[3]).is_err());
    }

    #[test]
    fn ranked_verification_preserves_first_candidate_ties() {
        let encode = |tag: &str, value: u8| {
            let mut output = Vec::new();
            let mut encoder = png::Encoder::new(&mut output, 1, 1);
            encoder.set_color(png::ColorType::Grayscale);
            encoder.set_depth(png::BitDepth::Eight);
            encoder.add_text_chunk("rank".into(), tag.into()).unwrap();
            let mut writer = encoder.write_header().unwrap();
            writer.write_image_data(&[value]).unwrap();
            writer.finish().unwrap();
            output
        };
        let first = encode("one", 71);
        let second = encode("two", 71);
        assert_eq!(first.len(), second.len());
        let mut output = first.clone();
        let mut reference = Some(codecs::decode(&first, ImageFormat::Png).unwrap());
        let mut priority = 3;
        keep_equivalent_ranked(&mut output, second.clone(), &mut reference, ImageFormat::Png, &mut priority, 2).unwrap();
        assert_eq!(output, second);
        keep_equivalent_ranked(&mut output, first.clone(), &mut reference, ImageFormat::Png, &mut priority, 1).unwrap();
        assert_eq!(output, first);
        keep_equivalent_ranked(&mut output, encode("bad", 72), &mut reference, ImageFormat::Png, &mut priority, 0).unwrap();
        assert_eq!(output, first);
        assert_eq!(priority, 1);
    }

    #[test]
    fn integer_palette_counts_match_reference_with_collisions_and_runs() {
        let empty = ColorLookup::default();
        let keys: Vec<_> = (0..1_000_000_u32).filter(|&key| empty.slot(key) == 0).take(257).collect();
        assert_eq!(keys.len(), 257);
        for channels in [3, 4] {
            for count in [1, 2, 16, 256, 257] {
                let source: Vec<u8> =
                    keys[..count].iter().chain(keys[..count].iter().rev()).flat_map(|key| key.to_le_bytes()[..channels].repeat(17)).collect();
                let expected = count_colors(&source, channels, 0).map(|counts| {
                    let mut entries: Vec<_> = counts.into_iter().collect();
                    entries.sort_unstable_by_key(|(_, (_, first))| *first);
                    entries.into_iter().map(|(pixel, (count, _))| (pixel, count)).collect::<Vec<_>>()
                });
                assert_eq!(palette_entries(&source, channels), expected);
            }
        }
    }

    #[test]
    fn png_chunk_bound_skips_impossible_representations() {
        let image = Image::from_pixels(1, 1, PixelMode::L, vec![0], None).unwrap();
        for (palette, transparency) in [(&[][..], &[][..]), (&[0, 0, 0][..], &[][..]), (&[0, 0, 0][..], &[0][..])] {
            let candidate = PngCandidate {
                color: if palette.is_empty() { png::ColorType::Grayscale } else { png::ColorType::Indexed },
                pixels: Cow::Borrowed(&[0]),
                palette: palette.to_vec(),
                transparency: transparency.to_vec(),
                ..
            };
            let encoded = candidate.encode(&image, png::Filter::Adaptive, 6).unwrap();
            assert!(candidate.minimum_size(&image) < encoded.len());
            // Chunk containers, zlib header/trailer, and one byte of deflate
            // for the two raw bytes (filter byte plus sample).
            let minimum = 57 + 6 + 1 + if palette.is_empty() { 0 } else { 15 } + if transparency.is_empty() { 0 } else { 13 };
            assert_eq!(candidate.minimum_size(&image), minimum);
            // Invalid samples prove no encoder is invoked when mandatory
            // chunk bytes alone rule out an improvement.
            let invalid = [PngCandidate { pixels: Cow::Borrowed(&[]), ..candidate }];
            let compressor = LosslessImageCompressor { effort: 10 };
            let progress = Progress::default();
            let mut search = Search::new(&progress, None);
            let output = compressor.search_png(&image, &invalid, 6, Some(vec![19; minimum]), &mut search).unwrap();
            assert_eq!(output, vec![19; minimum]);
            assert!(compressor.search_png(&image, &invalid, 6, Some(vec![19; minimum + 1]), &mut search).is_err());
        }
    }

    #[test]
    fn png_payload_bound_tracks_geometry_and_stays_below_every_encoding() {
        let compressor = LosslessImageCompressor { effort: 10 };
        // Constant images are the most compressible input deflate can see.
        // Tall, narrow images make the row count dwarf the encoded size, so
        // counting each filter byte as an output byte would prune winners.
        for (mode, color) in
            [(PixelMode::L, png::ColorType::Grayscale), (PixelMode::Rgb, png::ColorType::Rgb), (PixelMode::Rgba, png::ColorType::Rgba)]
        {
            for (width, height) in [(1, 1), (1, 4096), (4096, 1), (300, 200)] {
                let image = Image::from_pixels(width, height, mode, vec![0; (width * height) as usize * mode.channels()], None).unwrap();
                let candidate = PngCandidate::plain(color, png::BitDepth::Eight, image.pixel_data().unwrap());
                let minimum = candidate.minimum_size(&image);
                let raw = height as usize * (1 + width as usize * mode.channels());
                assert_eq!(minimum, 57 + 6 + raw.div_ceil(1032));
                for (level, filter) in compressor.png_jobs(6, false) {
                    let encoded = candidate.encode(&image, filter, level).unwrap();
                    assert!(minimum < encoded.len(), "{mode:?} {width}x{height} level {level} {filter:?}: {minimum} >= {}", encoded.len());
                }
                // A baseline at the bound rules the candidate out without
                // encoding; one byte more must run the encoder on the samples.
                let invalid = [PngCandidate { pixels: Cow::Borrowed(&[]), ..candidate }];
                let progress = Progress::default();
                let mut search = Search::new(&progress, None);
                assert_eq!(compressor.search_png(&image, &invalid, 6, Some(vec![19; minimum]), &mut search).unwrap(), vec![19; minimum]);
                assert!(compressor.search_png(&image, &invalid, 6, Some(vec![19; minimum + 1]), &mut search).is_err());
            }
        }
        // Packed depths shrink rows, and the bound must follow the packed width.
        let image = Image::from_pixels(1000, 100, PixelMode::L, vec![0; 100_000], None).unwrap();
        let bound = |depth| PngCandidate::plain(png::ColorType::Grayscale, depth, &[]).minimum_size(&image);
        assert_eq!(bound(png::BitDepth::Eight), 63 + (100 * 1001_usize).div_ceil(1032));
        assert_eq!(bound(png::BitDepth::Four), 63 + (100 * 501_usize).div_ceil(1032));
        assert_eq!(bound(png::BitDepth::Two), 63 + (100 * 251_usize).div_ceil(1032));
        assert_eq!(bound(png::BitDepth::One), 63 + (100 * 126_usize).div_ceil(1032));
    }

    #[test]
    fn candidate_writer_caps_capacity_growth() {
        use std::io::Write;
        for limit in [2, 12, 257, 1025] {
            let bound = CandidateLimit::new(limit);
            let mut writer = CandidateWriter { limit: &bound, .. };
            for _ in 1..limit {
                writer.write_all(&[42]).unwrap();
                assert!(writer.bytes.capacity() < limit);
            }
            assert_eq!(writer.bytes, vec![42; limit - 1]);
            assert!(writer.write_all(&[42]).is_err());
            assert!(writer.bytes.capacity() < limit);
        }
    }

    #[test]
    fn bounded_png_preserves_winners_and_rejects_ties() {
        for (mode, color) in
            [(PixelMode::L, png::ColorType::Grayscale), (PixelMode::Rgb, png::ColorType::Rgb), (PixelMode::Rgba, png::ColorType::Rgba)]
        {
            let samples = (0..17 * 9 * mode.channels()).map(|i| (i * 71 + i / 13) as u8).collect();
            let image = Image::from_pixels(17, 9, mode, samples, None).unwrap();
            let candidate = PngCandidate::plain(color, png::BitDepth::Eight, image.pixel_data().unwrap());
            for (level, filter) in (LosslessImageCompressor { effort: 10 }).png_jobs(6, false) {
                let expected = candidate.encode(&image, filter, level).unwrap();
                for limit in [0, 8, 33, expected.len() - 1, expected.len()] {
                    assert!(candidate.encode_bounded(&image, filter, level, &CandidateLimit::new(limit)).unwrap().is_none());
                }
                assert_eq!(candidate.encode_bounded(&image, filter, level, &CandidateLimit::new(expected.len() + 1)).unwrap(), Some(expected));
            }
            let invalid = PngCandidate { pixels: Cow::Borrowed(&[]), ..candidate };
            assert!(invalid.encode_bounded(&image, png::Filter::Adaptive, 6, &CandidateLimit::new(usize::MAX)).is_err());
            // Dropping the writer after an input error attempts IEND. That
            // cleanup exceeding the limit must not hide the original error.
            assert!(invalid.encode_bounded(&image, png::Filter::Adaptive, 6, &CandidateLimit::new(34)).is_err());
        }
    }

    #[test]
    fn candidate_writer_never_retains_a_losing_chunk() {
        use std::io::Write;
        let bound = CandidateLimit::new(10);
        let mut writer = CandidateWriter { limit: &bound, .. };
        writer.write_all(&[1; 9]).unwrap();
        assert!(writer.write_all(&[2; 1024]).is_err());
        assert_eq!(writer.bytes, [1; 9]);
        assert!(writer.write_all(&[3]).is_err());
    }

    #[test]
    fn png_search_skips_only_the_existing_baseline() {
        for effort in 1..=10 {
            let compressor = LosslessImageCompressor { effort };
            for level in 0..=9 {
                let all = compressor.png_jobs(level, false);
                let remaining = compressor.png_jobs(level, true);
                let expected: Vec<_> = all
                    .into_iter()
                    .filter(|&(candidate_level, filter)| !(level != 0 && candidate_level == level && filter == png::Filter::Adaptive))
                    .collect();
                assert_eq!(remaining, expected);
            }
        }
        assert!(LosslessImageCompressor { effort: 1 }.png_jobs(6, true).is_empty());
    }

    #[test]
    fn skipped_png_candidates_are_identical_to_normal_saves() {
        for (mode, color) in
            [(PixelMode::L, png::ColorType::Grayscale), (PixelMode::Rgb, png::ColorType::Rgb), (PixelMode::Rgba, png::ColorType::Rgba)]
        {
            for (width, height) in [(1, 1), (17, 9), (257, 129)] {
                let samples = (0..width * height * mode.channels()).map(|i| (i * 71 + i / 13) as u8).collect();
                let image = Image::from_pixels(width as u32, height as u32, mode, samples, None).unwrap();
                let candidate = PngCandidate::plain(color, png::BitDepth::Eight, image.pixel_data().unwrap());
                for level in 1..=9 {
                    assert_eq!(
                        codecs::encode_png(&image, &candidate.pixels, level).unwrap(),
                        candidate.encode(&image, png::Filter::Adaptive, level).unwrap()
                    );
                }
            }
        }
    }

    #[test]
    fn lazy_verification_decodes_only_smaller_candidates_and_keeps_original_reference() {
        let image = Image::from_pixels(32, 32, PixelMode::Rgba, [19, 73, 151, 0].repeat(1024), None).unwrap();
        let baseline = codecs::encode_png(&image, image.pixel_data().unwrap(), 0).unwrap();
        let mut output = baseline.clone();
        let mut reference = None;
        keep_equivalent_lazy(&mut output, baseline.clone(), &mut reference, ImageFormat::Png).unwrap();
        assert!(reference.is_none());
        let changed = Image::from_pixels(32, 32, PixelMode::Rgba, [0, 0, 0, 0].repeat(1024), None).unwrap();
        let changed = codecs::encode_png(&changed, changed.pixel_data().unwrap(), 9).unwrap();
        assert!(changed.len() < baseline.len());
        keep_equivalent_lazy(&mut output, changed, &mut reference, ImageFormat::Png).unwrap();
        assert_eq!(output, baseline);
        let candidate = codecs::encode_png(&image, image.pixel_data().unwrap(), 9).unwrap();
        assert!(candidate.len() < baseline.len());
        keep_equivalent_lazy(&mut output, candidate.clone(), &mut reference, ImageFormat::Png).unwrap();
        assert_eq!(output, candidate);
        assert_eq!(reference.unwrap().raw_data().unwrap(), image.raw_data().unwrap());
    }

    #[test]
    fn gray_palette_histogram_preserves_counts_and_first_occurrence() {
        for count in [0, 1, 255, 256, 257, 131_073] {
            let source: Vec<u8> = (0..count).map(|i| (255 - (i * 71 % 256)) as u8).collect();
            let entries = palette_entries(&source, 1).unwrap();
            let mut expected: Vec<_> = count_colors(&source, 1, 0).unwrap().into_iter().collect();
            expected.sort_unstable_by_key(|(_, (_, first))| *first);
            assert_eq!(entries, expected.into_iter().map(|(pixel, (count, _))| (pixel, count)).collect::<Vec<_>>());
        }
    }

    #[test]
    fn palette_counts_preserve_first_occurrence_across_workers() {
        let mut source: Vec<u8> = (0..131_073).flat_map(|i| [(i % 256) as u8, 19, 37, 255]).collect();
        let run = || palette_entries(&source, 4).unwrap();
        let serial = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap().install(run);
        let parallel = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap().install(run);
        assert_eq!(serial, parallel);
        assert_eq!(serial[0], (&[0, 19, 37, 255][..], 513));
        assert_eq!(serial[255], (&[255, 19, 37, 255][..], 512));
        source.extend_from_slice(&[0, 20, 37, 255]);
        // Overflow only in the last chunk must also reject the whole palette.
        assert!(rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap().install(|| palette_entries(&source, 4)).is_none());
    }

    #[test]
    fn rejects_smaller_candidates_that_change_samples_or_layout() {
        let reference = Image::from_pixels(2, 1, PixelMode::Rgba, vec![1, 2, 3, 0, 4, 5, 6, 255], None).unwrap();
        let mut invisible_color = reference.clone();
        invisible_color.pixels_mut().unwrap()[0] = 0;
        let mut alpha = reference.clone();
        alpha.pixels_mut().unwrap()[3] = 1;
        let layout = Image::from_pixels(1, 2, PixelMode::Rgba, reference.raw_data().unwrap().to_vec(), None).unwrap();
        for changed in [invisible_color, alpha, layout] {
            let candidate = codecs::encode_png(&changed, changed.pixel_data().unwrap(), 6).unwrap();
            let mut output = vec![42; candidate.len() + 1];
            let baseline = output.clone();
            keep_equivalent(&mut output, candidate, &reference, ImageFormat::Png).unwrap();
            assert_eq!(output, baseline);
        }
    }

    #[test]
    fn accepts_only_strictly_smaller_equivalent_candidates() {
        let reference = Image::from_pixels(1, 1, PixelMode::L, vec![71], None).unwrap();
        let candidate = codecs::encode_png(&reference, reference.pixel_data().unwrap(), 6).unwrap();
        let mut output = vec![42; candidate.len() + 1];
        keep_equivalent(&mut output, candidate.clone(), &reference, ImageFormat::Png).unwrap();
        assert_eq!(output, candidate);
        for length in [candidate.len(), candidate.len() - 1] {
            let mut output = vec![42; length];
            let baseline = output.clone();
            keep_equivalent(&mut output, candidate.clone(), &reference, ImageFormat::Png).unwrap();
            assert_eq!(output, baseline);
        }
    }
}
