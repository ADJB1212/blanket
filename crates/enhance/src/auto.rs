//! Estimate tone, color balance, and local detail from visible pixels.

mod simd;
#[cfg(test)]
mod tests;

use blanket_core::color::luminance;
use blanket_core::parallel::{CHUNK_PIXELS, MIN_PARALLEL_BYTES, chunks_mut_above};
use blanket_core::{Image, PixelMode, samples};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use simd::Sample;

struct Adjustments {
    gain: f32,
    pivot: f32,
    contrast: f32,
    shadows: f32,
    highlights: f32,
    balance: [f32; 3],
    vibrance: f32,
}

#[derive(Default)]
struct Neutrals {
    weight: u64,
    sums: [u64; 3],
}

impl Neutrals {
    fn add(&mut self, rgb: [u16; 3], weight: u64) {
        self.weight += weight;
        for (sum, value) in self.sums.iter_mut().zip(rgb) {
            *sum += weight * u64::from(value);
        }
    }

    fn cast(&self) -> [f32; 3] {
        let [r, g, b] = self.sums.map(|v| v as f32);
        let gray = 0.299 * r + 0.587 * g + 0.114 * b;
        [r, g, b].map(|v| v / gray - 1.0)
    }
}

fn balance([mid, bright]: [Neutrals; 2], total: u64) -> [f32; 3] {
    // Require evidence at two brightness levels before correcting a cast.
    if mid.weight.min(bright.weight) * 50 < total {
        return [0.0; 3];
    }
    let a = mid.cast();
    let b = bright.cast();
    // Compare direction and relative magnitude. A neutral band or
    // opposing casts give no evidence for a shared illuminant.
    let agreement = a.iter().zip(b).map(|(x, y)| 2.0 * x * y).sum::<f32>();
    let energy = a.iter().chain(&b).map(|v| v * v).sum::<f32>();
    let confidence = agreement.max(0.0) / (energy + 0.0001);
    std::array::from_fn(|i| -0.35 * confidence * (a[i] + b[i]))
}

fn expose(value: f32, gain: f32) -> f32 {
    // Scale midtones while rolling off smoothly into fixed black and white.
    value * gain / (1.0 + value * (gain - 1.0))
}

fn coverage<T: Copy + Into<u16>>(pixel: &[T], maximum: u16, key: &[u16]) -> u16 {
    if pixel.len().is_multiple_of(2) {
        pixel[pixel.len() - 1].into()
    } else if !key.is_empty() && pixel.iter().copied().map(Into::into).eq(key.iter().copied()) {
        0
    } else {
        maximum
    }
}

fn analyze<T: Sample, const C: usize, const VECTOR: bool>(source: &Frame<'_, T>, noise: f32) -> Option<Adjustments> {
    let Frame { data: pixels, channels, maximum, key, .. } = *source;
    let mut histogram = vec![0_u64; usize::from(maximum) + 1];
    let mut chroma = 0_u64;
    let mut neutrals = [Neutrals::default(), Neutrals::default()];
    let max = u32::from(maximum);
    let done = if VECTOR { simd::histogram::<T, C>(source, &mut histogram, &mut chroma, &mut neutrals) } else { 0 };
    for pixel in pixels[done..].chunks_exact(channels) {
        let weight = u64::from(coverage(pixel, maximum, key));
        let gray = if channels >= 3 {
            let [r, g, b] = [pixel[0], pixel[1], pixel[2]].map(Into::into);
            let high = r.max(g).max(b);
            let range = high - r.min(g).min(b);
            chroma += weight * u64::from(range);
            let gray = luminance(r, g, b);
            if u32::from(gray) * 4 >= max && u32::from(high) * 100 < max * 97 && u32::from(range) * 5 <= u32::from(high) {
                let band = usize::from(u32::from(gray) * 5 >= max * 3);
                neutrals[band].add([r, g, b], weight);
            }
            gray
        } else {
            pixel[0].into()
        };
        histogram[usize::from(gray)] += weight;
    }
    let total = histogram.iter().sum::<u64>();
    if total == 0 {
        return None;
    }
    // Trim the outer 2% at each end so isolated highlights and shadows
    // cannot set the contrast or dominate the exposure estimate.
    let trim = total / 50;
    let mut cumulative = 0;
    let mut sum = 0;
    let mut low = usize::from(maximum);
    let mut high = 0;
    let mut dark = 0;
    let mut bright = 0;
    for (bin, weight) in histogram.into_iter().enumerate() {
        let start = cumulative.max(trim);
        cumulative += weight;
        let kept = cumulative.min(total - trim).saturating_sub(start);
        if kept > 0 {
            low = low.min(bin);
            high = bin;
            sum += kept * bin as u64;
            if bin * 5 < usize::from(maximum) {
                dark += kept;
            } else if bin * 5 > 4 * usize::from(maximum) {
                bright += kept;
            }
        }
    }
    if low == high {
        return None;
    }
    let center = (sum as f32 / (total - 2 * trim) as f32 / f32::from(maximum)).clamp(0.001, 0.999);
    let span = (high - low) as f32 / f32::from(maximum);
    // A narrow histogram may be mostly sensor noise.
    let signal = (1.0 - 4.0 * noise / (high - low) as f32).max(0.0);
    let color = chroma as f32 / total as f32 / f32::from(maximum);
    let gain = (2.2 * (0.5 - center)).exp2();
    let tail = |weight: u64| (weight as f32 / (total - 2 * trim) as f32 - 0.20).clamp(0.0, 0.55);
    Some(Adjustments {
        gain,
        pivot: expose(center, gain),
        contrast: 0.55 * (0.85 - span).max(0.0) * signal,
        shadows: tail(dark),
        highlights: tail(bright),
        balance: balance(neutrals, total),
        vibrance: 0.24 * (1.0 - 3.0 * color).max(0.0),
    })
}

struct Frame<'a, T> {
    data: &'a [T],
    width: usize,
    channels: usize,
    maximum: u16,
    key: &'a [u16],
}

impl<T: Copy + Into<u16>> Frame<'_, T> {
    fn opaque_gray(&self, index: usize) -> Option<f32> {
        let pixel = &self.data[index * self.channels..][..self.channels];
        if coverage(pixel, self.maximum, self.key) != self.maximum {
            return None;
        }
        let sample = |i: usize| f32::from(pixel[i].into());
        Some(if self.channels < 3 { sample(0) } else { 0.299 * sample(0) + 0.587 * sample(1) + 0.114 * sample(2) })
    }

    fn noise(&self) -> f32 {
        // The diagonal difference cancels linear gradients. Estimate its
        // median magnitude on a bounded grid of low-contrast 2x2 patches.
        let height = self.data.len() / self.channels / self.width;
        let mut bins = [0_u32; 64];
        let mut count = 0;
        let unit = f32::from(self.maximum) / 1024.0;
        for y in (0..height - 1).step_by(height.div_ceil(256)) {
            for x in (0..self.width - 1).step_by(self.width.div_ceil(256)) {
                let i = y * self.width + x;
                let [Some(a), Some(b), Some(c), Some(d)] = [i, i + 1, i + self.width, i + self.width + 1].map(|p| self.opaque_gray(p)) else {
                    continue;
                };
                if a.max(b).max(c).max(d) - a.min(b).min(c).min(d) > 96.0 * unit {
                    continue;
                }
                let residual = ((a - b) - (c - d)).abs() * 0.5;
                bins[((residual / unit).round() as usize).min(63)] += 1;
                count += 1;
            }
        }
        if count < 16 {
            return 0.0;
        }
        let mut cumulative = 0;
        for (i, weight) in bins.into_iter().enumerate() {
            cumulative += weight;
            if cumulative * 2 >= count {
                return (1.48 * i as f32).min(32.0) * unit;
            }
        }
        0.0
    }

    fn detail(&self, index: usize, gray: f32, noise: f32) -> f32 {
        let w = self.width;
        if index < w || index + w >= self.data.len() / self.channels || index.is_multiple_of(w) || (index + 1).is_multiple_of(w) {
            return 0.0;
        }
        let mut sum = 0.0;
        let mut edge = 0.0_f32;
        for neighbor in [index - 1, index + 1, index - w, index + w] {
            let Some(value) = self.opaque_gray(neighbor) else {
                return 0.0;
            };
            sum += value;
            edge = edge.max((gray - value).abs());
        }
        let residual = gray - sum * 0.25;
        let max = f32::from(self.maximum);
        // Smooth small fluctuations and sharpen moderate detail. Suppress
        // both effects near hard edges to avoid ringing.
        let protection = (2.0 - edge / (0.08 * max)).clamp(0.0, 1.0);
        let smooth = if noise > 0.0 { (2.0 - edge / (2.0 * noise)).clamp(0.0, 1.0) } else { 0.0 };
        let signal = (residual.abs() - 2.0 * noise - max / 1024.0).max(0.0);
        protection * (0.55 * signal.copysign(residual) - 0.5 * smooth * residual)
    }
}

fn apply<T: Sample>(pixels: &mut [T], source: Frame<'_, T>, strength: f32, pack: impl Fn(u16) -> T + Sync + Send) {
    match source.channels {
        1 => apply_channels::<T, 1, true>(pixels, source, strength, pack),
        2 => apply_channels::<T, 2, true>(pixels, source, strength, pack),
        3 => apply_channels::<T, 3, true>(pixels, source, strength, pack),
        4 => apply_channels::<T, 4, true>(pixels, source, strength, pack),
        _ => unreachable!("validated auto enhancement mode"),
    }
}

fn apply_channels<T: Sample, const C: usize, const VECTOR: bool>(
    pixels: &mut [T], source: Frame<'_, T>, strength: f32, pack: impl Fn(u16) -> T + Sync + Send,
) {
    let Frame { channels, maximum, key, .. } = source;
    if strength == 0.0 || pixels.is_empty() {
        return;
    }
    let noise = source.noise();
    let Some(settings) = analyze::<T, C, VECTOR>(&source, noise) else {
        return;
    };
    let max = f32::from(maximum);
    let [r, g, b] = settings.balance;
    let cast_range = r.max(g).max(b) - r.min(g).min(b);
    let balance_limit = 0.75 / cast_range.max(f32::EPSILON);
    let params = simd::Params { settings: &settings, balance_limit, strength, noise };
    let tone = |gray: f32| {
        let x = expose(gray / max, settings.gain);
        let delta = settings.contrast * (x - settings.pivot);
        // Taper each side to its endpoint without clipping the tails.
        let taper = if delta < 0.0 { x / settings.pivot } else { (1.0 - x) / (1.0 - settings.pivot) };
        let y = x + delta * taper;
        let inverse = 1.0 - y;
        let lift = settings.shadows * inverse.powi(3) - settings.highlights * y.powi(3);
        (y + y * inverse * lift) * max
    };
    let blend = |old: f32, new: f32| pack((old + strength * (new - old)).round().clamp(0.0, max) as u16);
    // A visible pixel must not round onto the transparency key.
    let avoid_key = |pixel: &mut [T], original: &[u16]| {
        if !key.is_empty() && coverage(pixel, maximum, key) == 0 {
            for ((value, &before), &hidden) in pixel.iter_mut().zip(original).zip(key) {
                if before != hidden {
                    *value = pack(if before < hidden { hidden - 1 } else { hidden + 1 });
                    break;
                }
            }
        }
    };
    chunks_mut_above(pixels, CHUNK_PIXELS * channels, MIN_PARALLEL_BYTES, |chunk_index, chunk| {
        let mut index = chunk_index * CHUNK_PIXELS;
        let mut output = chunk;
        while !output.is_empty() {
            let x = index % source.width;
            if VECTOR && output.len() >= C * 16 && x + 16 <= source.width && simd::process::<T, C>(&source, index, x, output, &params) {
                index += 16;
                output = &mut output[16 * C..];
                continue;
            }
            let (pixel, rest) = output.split_at_mut(C);
            output = rest;
            let current = index;
            index += 1;
            let opacity = coverage(pixel, maximum, key);
            if opacity == 0 {
                continue;
            }
            let adjust = |gray: f32| {
                let y = tone(gray);
                let detail = if opacity == maximum { source.detail(current, gray, noise) } else { 0.0 };
                (y + detail * (4.0 * y / max * (1.0 - y / max))).clamp(0.0, max)
            };
            if channels < 3 {
                let original = pixel[0].into();
                let gray = f32::from(original);
                pixel[0] = blend(gray, adjust(gray));
                avoid_key(pixel, &[original]);
                continue;
            }
            let original = [pixel[0], pixel[1], pixel[2]].map(Into::into);
            let [r, g, b] = original.map(f32::from);
            let gray = 0.299 * r + 0.587 * g + 0.114 * b;
            let target = adjust(gray);
            let range = r.max(g).max(b) - r.min(g).min(b);
            // Protect exact grays and taper correction on strongly colored pixels.
            let amount = gray.min(balance_limit * range) * (1.0 - range / max).powi(2);
            let corrected = std::array::from_fn(|i| f32::from(original[i]) + amount * settings.balance[i]);
            let [red, green, blue] = corrected;
            let low = red.min(green).min(blue);
            let high = red.max(green).max(blue);
            // Keep hue by shrinking all three offsets together at gamut limits.
            let mut scale = 1.0 + settings.vibrance * (1.0 - range / max);
            if low < gray {
                scale = scale.min(target / (gray - low));
            }
            if high > gray {
                scale = scale.min((max - target) / (high - gray));
            }
            for (sample, value) in pixel.iter_mut().zip(corrected) {
                *sample = blend(f32::from((*sample).into()), target + scale * (value - gray));
            }
            avoid_key(pixel, &original);
        }
    });
}

#[pyfunction]
pub(crate) fn enhance_auto(py: Python<'_>, image: &Image, strength: f64, key: Vec<u16>) -> PyResult<Image> {
    if !(0.0..=1.0).contains(&strength) {
        return Err(PyValueError::new_err("strength must be between 0 and 1"));
    }
    let mode = image.pixel_mode();
    let channels = mode.channels();
    let width = image.width() as usize;
    if samples::supported(image) {
        return py.detach(|| {
            let source = samples::view(image)?;
            samples::with_output(image, Some(&source), |pixels| {
                let frame = Frame { data: &source, width, channels, maximum: samples::maximum(image), key: &key };
                apply(pixels, frame, strength as f32, std::convert::identity);
            })
        });
    }
    if !matches!(mode, PixelMode::L | PixelMode::La | PixelMode::Rgb | PixelMode::Rgba) {
        return Err(PyValueError::new_err("auto enhancement requires grayscale or RGB images with optional alpha"));
    }
    let source = image.pixel_data()?;
    py.detach(|| {
        let mut pixels = blanket_core::buffers::copy(source)?;
        let frame = Frame { data: source, width, channels, maximum: 255, key: &key };
        apply(&mut pixels, frame, strength as f32, |v| v as u8);
        Image::from_pixels(image.width(), image.height(), mode, pixels, None)
    })
}
