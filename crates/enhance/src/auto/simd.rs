use std::simd::cmp::{SimdOrd, SimdPartialEq, SimdPartialOrd};
use std::simd::num::{SimdFloat, SimdUint};
use std::simd::{Select, Simd, StdFloat};

use blanket_core::color::luminance_simd;
use blanket_core::pixels::{Samples, load, load_samples, store, store_samples};

use super::{Adjustments, Frame, Neutrals};

type Float = Simd<f32, 16>;
type Wide = Simd<u32, 16>;

pub(super) trait Sample: Copy + Send + Sync + Into<u16> {
    fn read<const C: usize>(input: &[Self]) -> [Samples; C];
    fn write<const C: usize>(output: &mut [Self], values: [Samples; C]);
}

impl Sample for u8 {
    #[inline]
    fn read<const C: usize>(input: &[Self]) -> [Samples; C] {
        load::<C>(input).map(|v| v.cast())
    }

    #[inline]
    fn write<const C: usize>(output: &mut [Self], values: [Samples; C]) {
        store(output, values.map(|v| v.cast()));
    }
}

impl Sample for u16 {
    #[inline]
    fn read<const C: usize>(input: &[Self]) -> [Samples; C] {
        load_samples(input)
    }

    #[inline]
    fn write<const C: usize>(output: &mut [Self], values: [Samples; C]) {
        store_samples(output, values);
    }
}

#[inline]
fn coverage<const C: usize>(values: &[Samples; C], maximum: u16, key: &[u16]) -> Samples {
    if C.is_multiple_of(2) {
        return values[C - 1];
    }
    let full = Samples::splat(maximum);
    if key.len() != C {
        return full;
    }
    let mut hidden = values[0].simd_eq(Samples::splat(key[0]));
    for i in 1..C {
        hidden &= values[i].simd_eq(Samples::splat(key[i]));
    }
    hidden.select(Samples::splat(0), full)
}

pub(super) fn histogram<T: Sample, const C: usize>(source: &Frame<'_, T>, bins: &mut [u64], chroma: &mut u64, neutrals: &mut [Neutrals; 2]) -> usize {
    let maximum = Wide::splat(source.maximum.into());
    let blocks = source.data.chunks_exact(16 * C);
    let done = source.data.len() - blocks.remainder().len();
    for block in blocks {
        let values = T::read::<C>(block);
        let weight = coverage(&values, source.maximum, source.key);
        let gray = if C >= 3 {
            let [r, g, b] = [values[0], values[1], values[2]].map(|v| v.cast::<u32>());
            let high = r.simd_max(g).simd_max(b);
            let range = high - r.simd_min(g).simd_min(b);
            let gray = luminance_simd(r, g, b);
            // Individual products fit u32, but their sum needs u64.
            *chroma += (weight.cast::<u32>() * range).cast::<u64>().reduce_sum();
            let neutral = (gray * Wide::splat(4)).simd_ge(maximum)
                & (high * Wide::splat(100)).simd_lt(maximum * Wide::splat(97))
                & (range * Wide::splat(5)).simd_le(high);
            let bright = (gray * Wide::splat(5)).simd_ge(maximum * Wide::splat(3));
            for (band, mask) in neutrals.iter_mut().zip([neutral & !bright, neutral & bright]) {
                if mask.any() {
                    let weights = mask.select(weight.cast::<u32>(), Wide::splat(0));
                    band.weight += u64::from(weights.reduce_sum());
                    for (sum, channel) in band.sums.iter_mut().zip([r, g, b]) {
                        *sum += (channel * weights).cast::<u64>().reduce_sum();
                    }
                }
            }
            gray.cast()
        } else {
            values[0]
        };
        // Repeated bin indices must accumulate independently.
        for (bin, opacity) in gray.to_array().into_iter().zip(weight.to_array()) {
            bins[usize::from(bin)] += u64::from(opacity);
        }
    }
    done
}

#[inline]
fn gray<const C: usize>(values: &[Samples; C]) -> Float {
    if C < 3 {
        return values[0].cast();
    }
    Float::splat(0.299) * values[0].cast() + Float::splat(0.587) * values[1].cast() + Float::splat(0.114) * values[2].cast()
}

#[inline]
fn detail<T: Sample, const C: usize>(source: &Frame<'_, T>, index: usize, center: Float, opacity: Samples, noise: f32) -> Float {
    let w = source.width;
    let zero = Float::splat(0.0);
    if index < w || index + w + 16 > source.data.len() / C {
        return zero;
    }
    let full = Samples::splat(source.maximum);
    let mut opaque = opacity.simd_eq(full);
    let mut sum = zero;
    let mut edge = zero;
    for neighbor in [index - 1, index + 1, index - w, index + w] {
        let values = T::read::<C>(&source.data[neighbor * C..]);
        opaque &= coverage(&values, source.maximum, source.key).simd_eq(full);
        let value = gray(&values);
        sum += value;
        edge = edge.simd_max((center - value).abs());
    }
    let residual = center - sum * Float::splat(0.25);
    let max = f32::from(source.maximum);
    let one = Float::splat(1.0);
    let two = Float::splat(2.0);
    let protection = (two - edge / Float::splat(0.08 * max)).simd_clamp(zero, one);
    let smooth = if noise > 0.0 { (two - edge / Float::splat(2.0 * noise)).simd_clamp(zero, one) } else { zero };
    let signal = (residual.abs() - Float::splat(2.0 * noise) - Float::splat(max / 1024.0)).simd_max(zero);
    let result = protection * (Float::splat(0.55) * signal.copysign(residual) - Float::splat(0.5) * smooth * residual);
    opaque.select(result, zero)
}

pub(super) struct Params<'a> {
    pub settings: &'a Adjustments,
    pub balance_limit: f32,
    pub strength: f32,
    pub noise: f32,
}

#[inline]
pub(super) fn process<T: Sample, const C: usize>(source: &Frame<'_, T>, index: usize, x: usize, output: &mut [T], params: &Params<'_>) -> bool {
    let settings = params.settings;
    let zero = Float::splat(0.0);
    let one = Float::splat(1.0);
    let max = Float::splat(f32::from(source.maximum));
    let mut values = T::read::<C>(&source.data[index * C..]);
    let opacity = coverage(&values, source.maximum, source.key);
    let center = gray(&values);
    let mut local = detail::<T, C>(source, index, center, opacity, params.noise);
    // Horizontal loads can cross a row only in these two lanes.
    if x == 0 {
        local[0] = 0.0;
    }
    if x + 16 == source.width {
        local[15] = 0.0;
    }
    let v = center / max;
    let gain = Float::splat(settings.gain);
    let pivot = Float::splat(settings.pivot);
    let exposed = v * gain / (one + v * (gain - one));
    let delta = Float::splat(settings.contrast) * (exposed - pivot);
    let taper = delta.simd_lt(zero).select(exposed / pivot, (one - exposed) / (one - pivot));
    let y = exposed + delta * taper;
    let inverse = one - y;
    let lift = Float::splat(settings.shadows) * (inverse * inverse * inverse) - Float::splat(settings.highlights) * (y * y * y);
    let tone = (y + y * inverse * lift) * max;
    let target = (tone + local * (Float::splat(4.0) * tone / max * (one - tone / max))).simd_clamp(zero, max);
    let hidden = opacity.simd_eq(Samples::splat(0));
    let blend = |old: Samples, new: Float| {
        let v = old.cast::<f32>();
        let adjusted = (v + Float::splat(params.strength) * (new - v)).round().simd_clamp(zero, max);
        hidden.select(old, adjusted.cast())
    };
    if C < 3 {
        values[0] = blend(values[0], target);
    } else {
        let rgb = [values[0], values[1], values[2]].map(|c| c.cast::<f32>());
        let [r, g, b] = rgb;
        let range = r.simd_max(g).simd_max(b) - r.simd_min(g).simd_min(b);
        let muted = one - range / max;
        let amount = center.simd_min(Float::splat(params.balance_limit) * range) * (muted * muted);
        let corrected = std::array::from_fn(|i| rgb[i] + amount * Float::splat(settings.balance[i]));
        let [r, g, b] = corrected;
        let low = r.simd_min(g).simd_min(b);
        let high = r.simd_max(g).simd_max(b);
        let mut scale = one + Float::splat(settings.vibrance) * muted;
        scale = low.simd_lt(center).select(scale.simd_min(target / (center - low)), scale);
        scale = high.simd_gt(center).select(scale.simd_min((max - target) / (high - center)), scale);
        for (band, value) in values.iter_mut().zip(corrected) {
            *band = blend(*band, target + scale * (value - center));
        }
    }
    // Let the scalar path resolve rare new transparency-key collisions.
    if !source.key.is_empty() && (coverage(&values, source.maximum, source.key).simd_eq(Samples::splat(0)) & !hidden).any() {
        return false;
    }
    T::write(output, values);
    true
}
