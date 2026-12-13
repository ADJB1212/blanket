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

pub(super) fn histogram<T: Sample, const C: usize>(
    source: &Frame<'_, T>, bins: &mut [u64], extrema: &mut [u64], chroma: &mut u64, neutrals: &mut [Neutrals; 2],
) -> usize {
    let maximum = Wide::splat(source.maximum.into());
    let blocks = source.data.chunks_exact(16 * C);
    let done = source.data.len() - blocks.remainder().len();
    for block in blocks {
        let values = T::read::<C>(block);
        let weight = coverage(&values, source.maximum, source.key);
        let gray = if C >= 3 {
            let [r, g, b] = [values[0], values[1], values[2]].map(|v| v.cast::<u32>());
            let high = r.simd_max(g).simd_max(b);
            let low = r.simd_min(g).simd_min(b);
            let range = high - low;
            for ((lo, hi), opacity) in low.to_array().into_iter().zip(high.to_array()).zip(weight.to_array()) {
                extrema[lo as usize] += u64::from(opacity);
                extrema[hi as usize] += u64::from(opacity);
            }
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

pub(super) struct Params<'a> {
    pub settings: &'a Adjustments,
    pub balance_limit: f32,
    pub strength: f32,
    pub noise: &'a super::local::Noise,
}

#[inline]
pub(super) fn process<T: Sample, const C: usize>(source: &Frame<'_, T>, index: usize, output: &mut [T], params: &Params<'_>) -> bool {
    let settings = params.settings;
    let zero = Float::splat(0.0);
    let one = Float::splat(1.0);
    let max = Float::splat(f32::from(source.maximum));
    let mut values = T::read::<C>(&source.data[index * C..]);
    let opacity = coverage(&values, source.maximum, source.key);
    let center = gray(&values);
    let local = std::array::from_fn(|i| source.local(index + i, params.noise));
    let x = (center + Float::from_array(local.map(|p| p.smooth))) / max;
    let black = Float::splat(settings.black);
    let anchor = x.simd_clamp(black, Float::splat(settings.white));
    let slope = Float::splat(settings.slope);
    let base = Float::splat(settings.offset) + slope * (anchor - black);
    let d = x - anchor;
    let bend = d.simd_lt(zero).select(Float::splat(settings.toe), Float::splat(settings.shoulder));
    let v = base + slope * d / (one + bend * d.abs());
    let v = (x.simd_le(zero) | x.simd_ge(one)).select(x, v).simd_clamp(zero, one);
    let col = index % source.width;
    let row = index / source.width;
    let gain = Float::splat(settings.gain) * Float::from_array(std::array::from_fn(|i| settings.exposure.gain(col + i, row, x[i])));
    let y = v * gain / ((one - v) + v * gain);
    let inverse = one - y;
    let lift = Float::splat(settings.shadows) * (inverse * inverse * inverse) - Float::splat(settings.highlights) * (y * y * y);
    let curve = if settings.gamma >= 0.0 { y.sqrt() - y } else { inverse.sqrt() - inverse };
    let tone = (y + y * inverse * lift + Float::splat(settings.gamma) * curve) * max;
    let detail = Float::from_array(local.map(|p| p.detail));
    let target = (tone + detail * (Float::splat(4.0) * tone / max * (one - tone / max))).simd_clamp(zero, max);
    let hidden = opacity.simd_eq(Samples::splat(0));
    let blend = |old: Samples, new: Float| {
        let v = old.cast::<f32>();
        let adjusted = (v + Float::splat(params.strength) * (new - v)).round().simd_clamp(zero, max);
        hidden.select(old, adjusted.cast())
    };
    if C < 3 {
        values[0] = blend(values[0], target);
    } else {
        let rgb = std::array::from_fn(|i| values[i].cast::<f32>() + Float::from_array(local.map(|p| p.color[i])));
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
