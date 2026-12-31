//! Restore tone, color balance, and detail from visible image content.
//!
//! Samples are processed as sRGB-encoded floats in whole planes. The stages
//! run in order: colored veil removal, white balance, denoising, black and
//! white points, and an adaptive tone curve applied through a local
//! Laplacian filter. Color follows the tone changes.

pub(crate) mod gpu;
mod illuminant;
mod laplacian;
mod noise;
mod plane;
#[cfg(test)]
mod tests;
mod tone;

use std::simd::Select;
use std::simd::cmp::SimdPartialOrd;
use std::simd::num::SimdFloat;

use blanket_core::parallel::{CHUNK_PIXELS, chunks_mut_above, min_parallel_bytes};
use blanket_core::{Image, PixelMode, samples};
use plane::{Floats, Size};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// Rec. 601 luma weights, matching grayscale conversion.
const LUMA: [f32; 3] = [0.299, 0.587, 0.114];
/// Shortest side with enough context for the spatial stages.
const MIN_SIDE: usize = 8;
/// Keeps color ratios stable where luma approaches black.
const RATIO_FLOOR: f32 = 0.02;
/// Offset of the log encoding, which bounds the gain of deep shadows.
const LOG_FLOOR: f32 = 0.05;
/// Extra texture gain of the local Laplacian filter.
const CLARITY: f32 = 0.3;
/// Smallest difference that counts as texture: two 8-bit steps, so that
/// quantized gradients do not band.
const CORE: f32 = 2.0 / 255.0;
/// Weight of a featureless pixel in the tone histogram, and the detail
/// level beyond which more contrast adds no weight.
const DETAIL_FLOOR: f32 = 0.02;
const DETAIL_CEILING: f32 = 0.2;
/// Shared black offset at which a colored offset is fully trusted.
const VEIL: f32 = 0.04;
/// Shares of exactly repeated pixels between which the correction fades out.
const FLAT: (f32, f32) = (0.5, 0.9);
/// Tone beyond which out-of-range results are compressed, and the share of
/// pixels that may clip instead.
const KNEE: f32 = 0.8;
const OVERSHOOT: f32 = 0.001;
/// Largest saturation gain, applied to muted images.
const VIBRANCE: f32 = 0.25;

trait Sample: Copy + Send + Sync + Into<u16> {}

impl<T: Copy + Send + Sync + Into<u16>> Sample for T {}

struct Frame<'a, T> {
    data: &'a [T],
    width: usize,
    channels: usize,
    maximum: u16,
    key: &'a [u16],
}

fn coverage<T: Sample>(pixel: &[T], maximum: u16, key: &[u16]) -> u16 {
    if pixel.len().is_multiple_of(2) {
        pixel[pixel.len() - 1].into()
    } else if !key.is_empty() && pixel.iter().copied().map(Into::into).eq(key.iter().copied()) {
        0
    } else {
        maximum
    }
}

fn smoothstep(value: f32) -> f32 {
    let t = value.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Confidence that the image is continuous-tone. Flat fills, as in charts,
/// screenshots, and pixel art, repeat samples exactly. Their colors are
/// deliberate, so the correction fades out as they come to dominate.
/// Clipped areas count half, since photos hold them too. Hidden pixels do
/// not count.
fn continuity<T: Sample>(data: &[T], known: &[bool], size: Size, channels: usize, maximum: u16) -> f32 {
    let Size { width, height } = size;
    let colors = if channels >= 3 { 3 } else { 1 };
    let pixel = |i: usize| &data[i * channels..(i + 1) * channels];
    let clipped = |i: usize| [0, maximum].into_iter().any(|limit| pixel(i)[..colors].iter().all(|&sample| sample.into() == limit));
    let same = |a: usize, b: usize| !known[b] || pixel(a).iter().zip(pixel(b)).all(|(&a, &b)| a.into() == b.into());
    let (mut flat, mut total) = (0_usize, 0_usize);
    for y in 0..height {
        for x in 0..width - 1 {
            let i = y * width + x;
            if known[i] {
                let weight = if clipped(i) { 1 } else { 2 };
                total += weight;
                // The last row has only its horizontal neighbor to match.
                if same(i, i + 1) && (y + 1 == height || same(i, i + width)) {
                    flat += weight;
                }
            }
        }
    }
    continuous(flat as f32, total as f32)
}

/// Continuity from the weights of flat and all compared pixels.
fn continuous(flat: f32, total: f32) -> f32 {
    let share = flat / total.max(1.0);
    1.0 - smoothstep((share - FLAT.0) / (FLAT.1 - FLAT.0))
}

/// Colored part of each channel's black level.
fn veils(blacks: [f32; 3]) -> [f32; 3] {
    let common = blacks.into_iter().fold(f32::MAX, f32::min);
    blacks.map(|black| tone::confidence(black - common) * (black - common) * (common / VEIL).min(1.0))
}

/// Noise that survives denoising, after the stretch.
fn residue(noise: f32, slope: f32) -> f32 {
    0.3 * noise * slope
}

/// Saturation gain for a colorfulness measured after the stretch. Muted
/// images gain saturation. Near-monochrome ones keep their tint.
fn vibrance(colorfulness: f32) -> f32 {
    VIBRANCE * (1.0 - colorfulness / 0.25).max(0.0) * smoothstep((colorfulness - 0.01) / 0.03)
}

/// Shaping controls of the Laplacian filter at one reference: texture keeps
/// its contrast ratio where the curve is flat.
fn shaping(curve: &tone::Curve, residue: f32, reference: f32) -> (f32, f32) {
    let mapped = |log: f32| (curve.map(log.exp() - LOG_FLOOR) + LOG_FLOOR).ln();
    let reach = laplacian::STEP / 2.0;
    let restore = (1.0 - (mapped(reference + reach) - mapped(reference - reach)) / (2.0 * reach)).max(0.0);
    let core = (2.5 * residue).max(CORE) / reference.exp();
    (restore, core)
}

/// Rational compression that maps `peak` onto 1 beyond the knee.
fn bend(peak: f32) -> f32 {
    let (reach, room) = (peak - KNEE, 1.0 - KNEE);
    (reach - room) / (reach * room)
}

/// Restored local contrast can push tones past black or white. Compress the
/// range beyond each knee to fit instead of clipping its detail.
fn contain(tones: &mut [f32]) {
    let rank = (tones.len() as f32 * OVERSHOOT) as usize;
    for flip in [false, true] {
        let side = |tone: f32| if flip { 1.0 - tone } else { tone };
        let mut beyond: Vec<f32> = tones.iter().map(|&tone| side(tone)).filter(|&tone| tone > 1.0).collect();
        if beyond.len() <= rank {
            continue;
        }
        let index = beyond.len() - 1 - rank;
        let (_, &mut peak, _) = beyond.select_nth_unstable_by(index, f32::total_cmp);
        let bend = bend(peak);
        plane::apply(
            tones,
            [],
            |tone, []| {
                let side = |v| if flip { Floats::splat(1.0) - v } else { v };
                let excess = side(tone) - Floats::splat(KNEE);
                let active = excess.simd_gt(Floats::splat(0.0));
                let excess = active.select(excess, Floats::splat(0.0));
                let mapped = Floats::splat(KNEE) + excess / (Floats::splat(1.0) + Floats::splat(bend) * excess);
                active.select(side(mapped), tone)
            },
            |tone, []| {
                let excess = side(tone) - KNEE;
                if excess > 0.0 { side(KNEE + excess / (1.0 + bend * excess)) } else { tone }
            },
        );
    }
}

fn enhance<T: Sample>(pixels: &mut [T], source: Frame<'_, T>, strength: f32, pack: impl Fn(u16) -> T + Sync + Send) {
    let Frame { data, width, channels, maximum, key } = source;
    if strength == 0.0 || data.is_empty() {
        return;
    }
    let size = Size { width, height: data.len() / channels / width };
    let max = f32::from(maximum);
    let colors = if channels >= 3 { 3 } else { 1 };
    let weights: Vec<f32> = data.chunks_exact(channels).map(|pixel| f32::from(coverage(pixel, maximum, key)) / max).collect();
    let known: Vec<bool> = weights.iter().map(|&weight| weight > 0.0).collect();
    let strength = strength * continuity(data, &known, size, channels, maximum);
    if strength == 0.0 || !known.contains(&true) {
        return;
    }
    let mut planes: Vec<Vec<f32>> =
        (0..colors).map(|c| data.chunks_exact(channels).map(|pixel| f32::from(pixel[c].into()) / max).collect()).collect();
    let luma = |planes: &[Vec<f32>], i: usize| {
        if colors == 3 { LUMA[0] * planes[0][i] + LUMA[1] * planes[1][i] + LUMA[2] * planes[2][i] } else { planes[0][i] }
    };

    // Haze and fading lift each channel's darkest tones by a different
    // amount. Remove the colored part before estimating the light. Without a
    // shared offset, a raised channel may only reflect saturated colors.
    if colors == 3 {
        let blacks: [f32; 3] = std::array::from_fn(|c| {
            let mut histogram = tone::Histogram::new();
            planes[c].iter().zip(&weights).for_each(|(&value, &weight)| histogram.add(value, weight));
            histogram.quantile(tone::OUTLIERS)
        });
        for (plane, veil) in planes.iter_mut().zip(veils(blacks)) {
            if veil > 0.0 {
                plane::apply(plane, [], |v, []| (v - Floats::splat(veil)).simd_max(Floats::splat(0.0)), |v, []| (v - veil).max(0.0));
            }
        }
    }

    let spatial = size.width >= MIN_SIDE && size.height >= MIN_SIDE;
    let mut noise = noise::Noise::default();
    if spatial {
        for plane in &mut planes {
            plane::fill(plane, &known, size);
        }
        if colors == 3 {
            let gains = illuminant::gains(&planes, &known, size);
            for (plane, gain) in planes.iter_mut().zip(gains) {
                if gain != 1.0 {
                    plane::apply(plane, [], |v, []| v * Floats::splat(gain), |v, []| v * gain);
                }
            }
        }
        noise = noise::Noise::measure(&planes, &known, size, 1.0 / max);
        if noise.peak() > 0.0 {
            noise::denoise(&mut planes, size, &noise);
        }
    }

    // Tone statistics weight each pixel by its opacity.
    let mut low = tone::Histogram::new();
    let mut high = tone::Histogram::new();
    let mut chroma = 0.0_f64;
    let mut range = (f32::MAX, f32::MIN);
    for (i, &weight) in weights.iter().enumerate() {
        if weight > 0.0 {
            let (darkest, brightest) = planes.iter().fold((f32::MAX, f32::MIN), |(low, high), plane| (low.min(plane[i]), high.max(plane[i])));
            low.add(darkest, weight);
            high.add(brightest, weight);
            chroma += f64::from(weight * (brightest - darkest));
            let gray = luma(&planes, i);
            range = (range.0.min(gray), range.1.max(gray));
        }
    }
    // Uniform luma has no tone to analyze.
    let flat = range.1 - range.0 < 0.5 / max;
    let levels = if flat { tone::Levels::IDENTITY } else { tone::Levels::measure(&low, &high, noise.peak()) };
    let mut tones: Vec<f32> = (0..size.area()).map(|i| levels.map(luma(&planes, i))).collect();
    let residue = residue(noise.peak(), levels.slope);
    if !flat {
        // Weight tones by nearby detail: exposure should serve the textured
        // subject, not a featureless sky or backdrop.
        let measure = |tones: &[f32]| {
            let mut histogram = tone::Histogram::new();
            for (i, (&tone, &weight)) in tones.iter().zip(&weights).enumerate() {
                if weight > 0.0 {
                    let detail = if spatial {
                        let x = (i % width).clamp(1, width - 2);
                        let y = (i / width).clamp(1, size.height - 2);
                        let center = y * width + x;
                        (tones[center + 1] - tones[center - 1]).abs() + (tones[center + width] - tones[center - width]).abs()
                    } else {
                        0.0
                    };
                    histogram.add(tone, weight * (DETAIL_FLOOR + detail.min(DETAIL_CEILING)));
                }
            }
            tone::Curve::measure(&histogram, residue)
        };
        if spatial {
            let decode = |log: f32| log.exp() - LOG_FLOOR;
            let logs: Vec<f32> = tones.iter().map(|&tone| (tone.max(0.0) + LOG_FLOOR).ln()).collect();
            let curve = measure(&tones);
            let mapped = |log: f32| (curve.map(decode(log)) + LOG_FLOOR).ln();
            let base: Vec<f32> = logs.iter().map(|&log| mapped(log)).collect();
            let filtered = laplacian::filter(&logs, &base, size, |reference| {
                let (restore, core) = shaping(&curve, residue, reference);
                laplacian::detail(restore, CLARITY, core)
            });
            tones.iter_mut().zip(filtered).for_each(|(tone, log)| *tone = decode(log));
            contain(&mut tones);
        } else {
            let curve = measure(&tones);
            tones.iter_mut().for_each(|tone| *tone = curve.map(*tone));
        }
    }
    let vibrance = vibrance(levels.slope * (chroma / f64::from(weights.iter().sum::<f32>())) as f32);

    let blend = |old: T, new: f32| {
        let old = f32::from(old.into());
        pack((old + strength * (new * max - old)).round().clamp(0.0, max) as u16)
    };
    chunks_mut_above(pixels, CHUNK_PIXELS * channels, min_parallel_bytes(), |chunk_index, chunk| {
        for (offset, pixel) in chunk.chunks_exact_mut(channels).enumerate() {
            let i = chunk_index * CHUNK_PIXELS + offset;
            if !known[i] {
                continue;
            }
            let original: [u16; 3] = std::array::from_fn(|c| pixel[c.min(colors - 1)].into());
            let gray = luma(&planes, i);
            let target = tones[i].clamp(0.0, 1.0);
            if colors == 1 {
                pixel[0] = blend(pixel[0], target);
            } else {
                let offsets: [f32; 3] = std::array::from_fn(|c| planes[c][i] - gray);
                let lowest = offsets.into_iter().fold(0.0, f32::min);
                let highest = offsets.into_iter().fold(0.0, f32::max);
                // Stretching scales color with luma. Later tone changes act
                // as exposure changes, which keep color ratios.
                let exposure = (target + RATIO_FLOOR) / (levels.map(gray) + RATIO_FLOOR);
                let mut scale = levels.slope * exposure * (1.0 + vibrance * (1.0 - (highest - lowest)).powi(2));
                // Keep hue by shrinking all three offsets together at gamut limits.
                if lowest < 0.0 {
                    scale = scale.min(target / -lowest);
                }
                if highest > 0.0 {
                    scale = scale.min((1.0 - target) / highest);
                }
                for (sample, offset) in pixel.iter_mut().zip(offsets) {
                    *sample = blend(*sample, target + scale * offset);
                }
            }
            // A visible pixel must not round onto the transparency key.
            if !key.is_empty() && coverage(pixel, maximum, key) == 0 {
                for ((value, before), &hidden) in pixel.iter_mut().zip(original).zip(key) {
                    if before != hidden {
                        *value = pack(if before < hidden { hidden - 1 } else { hidden + 1 });
                        break;
                    }
                }
            }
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
                enhance(pixels, frame, strength as f32, std::convert::identity);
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
        enhance(&mut pixels, frame, strength as f32, |v| v as u8);
        Image::from_pixels(image.width(), image.height(), mode, pixels, None)
    })
}
