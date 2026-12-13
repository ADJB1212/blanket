//! Estimate tone, color balance, and local detail from visible pixels.

mod exposure;
mod illuminant;
mod local;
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
    exposure: exposure::Exposure,
    gain: f32,
    black: f32,
    white: f32,
    slope: f32,
    offset: f32,
    toe: f32,
    shoulder: f32,
    shadows: f32,
    highlights: f32,
    gamma: f32,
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
    value * gain / ((1.0 - value) + value * gain)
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

fn percentile_bin<T: Into<u64>>(bins: impl IntoIterator<Item = (usize, T)>, mut skip: u64) -> f32 {
    for (bin, count) in bins {
        let weight = count.into();
        if weight > skip {
            return bin as f32;
        }
        skip -= weight;
    }
    unreachable!("rank must be below total histogram weight")
}

fn analyze<T: Sample, const C: usize, const VECTOR: bool>(source: &Frame<'_, T>, noise: [f32; 3]) -> Option<Adjustments> {
    let Frame { data: pixels, channels, maximum, key, .. } = *source;
    let mut histogram = vec![0_u64; usize::from(maximum) + 1];
    let mut extrema = vec![0_u64; if C >= 3 { histogram.len() } else { 0 }];
    let mut chroma = 0_u64;
    let mut neutrals = [Neutrals::default(), Neutrals::default()];
    let max = u32::from(maximum);
    let done = if VECTOR { simd::histogram::<T, C>(source, &mut histogram, &mut extrema, &mut chroma, &mut neutrals) } else { 0 };
    for pixel in pixels[done..].chunks_exact(channels) {
        let weight = u64::from(coverage(pixel, maximum, key));
        let gray = if channels >= 3 {
            let [r, g, b] = [pixel[0], pixel[1], pixel[2]].map(Into::into);
            let high = r.max(g).max(b);
            let low = r.min(g).min(b);
            extrema[usize::from(low)] += weight;
            extrema[usize::from(high)] += weight;
            let range = high - low;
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
    let mut peak = 0;
    let mut deep = 0;
    let mut pale = 0;
    // Respect channel headroom even when saturated colors have moderate luma.
    let bounds = if C >= 3 { &extrema } else { &histogram };
    let bins = bounds.iter().copied().enumerate();
    let outer_low = percentile_bin(bins.clone(), total / 100);
    let outer_high = percentile_bin(bins.rev(), total / 100);
    for (bin, weight) in histogram.into_iter().enumerate() {
        let start = cumulative.max(trim);
        cumulative += weight;
        let kept = cumulative.min(total - trim).saturating_sub(start);
        if kept > 0 {
            peak = peak.max(kept);
            low = low.min(bin);
            high = bin;
            sum += kept * bin as u64;
            if bin * 5 < usize::from(maximum) {
                dark += kept;
                if bin > 0 && bin * 25 <= usize::from(maximum) {
                    deep += kept;
                }
            } else if bin * 5 > 4 * usize::from(maximum) {
                bright += kept;
                if bin < usize::from(maximum) && (usize::from(maximum) - bin) * 25 <= usize::from(maximum) {
                    pale += kept;
                }
            }
        }
    }
    if low == high {
        // Opponent-channel noise can be invisible in the luma histogram.
        return (noise[1] > 0.0 || noise[2] > 0.0).then_some(Adjustments {
            exposure: exposure::Exposure::default(),
            gain: 1.0,
            black: 0.0,
            white: 1.0,
            slope: 1.0,
            offset: 0.0,
            toe: 0.0,
            shoulder: 0.0,
            shadows: 0.0,
            highlights: 0.0,
            gamma: 0.0,
            balance: [0.0; 3],
            vibrance: 0.0,
        });
    }
    let center = (sum as f32 / (total - 2 * trim) as f32 / f32::from(maximum)).clamp(0.001, 0.999);
    // Reduce global corrections when distinct regions need opposite adjustments.
    let exposure = exposure::Exposure::measure(source, noise[0]);
    let global = 1.0 - exposure.strength;
    // A narrow histogram may be mostly sensor noise.
    let signal = (1.0 - 4.0 * noise[0] / (high - low) as f32).max(0.0);
    let color = chroma as f32 / total as f32 / f32::from(maximum);
    // Reserve headroom for detail beyond the trimmed luma interval.
    let black = (0.2 * low as f32 + 0.8 * outer_low) / f32::from(maximum);
    let white = (0.2 * high as f32 + 0.8 * outer_high) / f32::from(maximum);
    let span = white - black;
    let left = (black - 0.025).max(0.0);
    let right = (0.975 - white).max(0.0);
    let missing = left + right;
    // Large flat fills are weak evidence for a photographic black or white point.
    let confidence = (1.0 - 1.6 * (peak as f32 / total as f32 - 0.05).max(0.0)).max(0.25);
    let faded = ((missing - 0.08) / 0.36).clamp(0.0, 1.0);
    let expansion = ((0.24 + 0.72 * faded) * signal * confidence * global).min(1.65 * span / missing.max(0.001));
    let slope = 1.0 + expansion * missing / span;
    let offset = black - expansion * left;
    let headroom = 1.0 - white - expansion * right;
    // Rational tails match the interior slope and reach exact black and white.
    let bend = |gap: f32, remaining: f32| {
        if gap > 0.0 { (slope / remaining - 1.0 / gap).max(0.0) } else { 0.0 }
    };
    let mapped_center = offset + (center - black) * slope;
    let gain = ((0.5 - mapped_center) * (0.22 + missing + 2.5 * (0.4 - span).max(0.0)) * global).exp2();
    let tail = |weight: u64| (weight as f32 / (total - 2 * trim) as f32 - 0.20).clamp(0.0, 0.55);
    // Strongly backlit scenes need both tails adjusted. Be conservative
    // with a single crowded tail in an otherwise full-range image.
    let recovery = (0.28 + missing + 4.0 * tail(dark).min(tail(bright))).min(1.0);
    // A crowded, unclipped tail in a wide-range scene suggests a nonlinear
    // exposure error. Apply less correction after a large linear stretch.
    let crowded = |weight: u64, mean: f32| {
        let fraction = weight as f32 / (total - 2 * trim) as f32;
        ((fraction - 0.045) * 5.0).clamp(0.0, 0.8) * ((0.45 - mean) * 5.0).clamp(0.0, 1.0)
    };
    let gamma = (crowded(deep, mapped_center) - crowded(pale, 1.0 - mapped_center)) * (1.0 - faded) * confidence;
    let muted = (1.0 - 3.0 * color).max(0.0);
    // A raised black point biases white balance and hides chroma.
    let haze = (5.0 * left).min(1.0) * faded * (2.0 * confidence - 1.0).max(0.0);
    let balance = source.illuminant(balance(neutrals, total)).map(|v| v * (1.0 - 0.75 * haze));
    let cast = balance.into_iter().map(f32::abs).fold(0.0, f32::max);
    let restore_color = (slope - 1.0) * (span * 3.0).min(1.0) * (1.0 - 50.0 * cast).max(haze);
    Some(Adjustments {
        exposure,
        gain,
        black,
        white,
        slope,
        offset,
        toe: bend(black, offset),
        shoulder: bend(1.0 - white, headroom),
        shadows: recovery * tail(dark),
        highlights: recovery * tail(bright),
        gamma: gamma * global,
        balance,
        vibrance: 0.15 * muted + 0.85 * restore_color,
    })
}

struct Frame<'a, T> {
    data: &'a [T],
    width: usize,
    channels: usize,
    maximum: u16,
    key: &'a [u16],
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
    let Some(settings) = analyze::<T, C, VECTOR>(&source, noise.global) else {
        return;
    };
    let max = f32::from(maximum);
    let [r, g, b] = settings.balance;
    let cast_range = r.max(g).max(b) - r.min(g).min(b);
    let balance_limit = 0.75 / cast_range.max(f32::EPSILON);
    let params = simd::Params { settings: &settings, balance_limit, strength, noise: &noise };
    let tone = |gray: f32, gain: f32| {
        let x = gray / max;
        if x <= 0.0 || x >= 1.0 {
            return gray;
        }
        let anchor = x.clamp(settings.black, settings.white);
        let base = settings.offset + settings.slope * (anchor - settings.black);
        let d = x - anchor;
        let bend = if d < 0.0 { settings.toe } else { settings.shoulder };
        let y = expose((base + settings.slope * d / (1.0 + bend * d.abs())).clamp(0.0, 1.0), settings.gain * gain);
        let inverse = 1.0 - y;
        let lift = settings.shadows * inverse.powi(3) - settings.highlights * y.powi(3);
        let curve = if settings.gamma >= 0.0 { y.sqrt() - y } else { inverse.sqrt() - inverse };
        (y + y * inverse * lift + settings.gamma * curve) * max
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
            if VECTOR && output.len() >= C * 16 && x + 16 <= source.width && simd::process::<T, C>(&source, index, output, &params) {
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
            let local = source.local(current, &noise);
            let adjust = |gray: f32| {
                let clean = gray + local.smooth;
                let y = tone(clean, settings.exposure.gain(x, current / source.width, clean / max));
                (y + local.detail * (4.0 * y / max * (1.0 - y / max))).clamp(0.0, max)
            };
            if channels < 3 {
                let original = pixel[0].into();
                let gray = f32::from(original);
                pixel[0] = blend(gray, adjust(gray));
                avoid_key(pixel, &[original]);
                continue;
            }
            let original = [pixel[0], pixel[1], pixel[2]].map(Into::into);
            let gray = 0.299 * f32::from(original[0]) + 0.587 * f32::from(original[1]) + 0.114 * f32::from(original[2]);
            let rgb = std::array::from_fn(|i| f32::from(original[i]) + local.color[i]);
            let [r, g, b] = rgb;
            let target = adjust(gray);
            let range = r.max(g).max(b) - r.min(g).min(b);
            // Protect exact grays and taper correction on strongly colored pixels.
            let amount = gray.min(balance_limit * range) * (1.0 - range / max).powi(2);
            let corrected = std::array::from_fn(|i| rgb[i] + amount * settings.balance[i]);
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
