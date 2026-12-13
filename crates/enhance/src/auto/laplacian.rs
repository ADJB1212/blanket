//! Edge-aware tone and detail manipulation with fast local Laplacian filters
//! (Paris et al. 2011, Aubry et al. 2014), on log-encoded lightness.

use std::simd::StdFloat;
use std::simd::num::SimdFloat;

use super::plane::{self, Floats, Size, downsample, rows, upsample};

/// Log differences below this amplitude count as texture rather than edges.
pub(super) const DETAIL: f32 = 0.3;
/// Spacing of the reference intensities. The shaping functions vary slowly
/// at this scale, which keeps the interpolation between them accurate.
pub(super) const STEP: f32 = DETAIL / 3.0;

pub(super) fn detail(restore: f32, clarity: f32, core: f32) -> (impl Fn(Floats) -> Floats, impl Fn(f32) -> f32) {
    let vector = move |d: Floats| {
        let squared = d * d;
        let limited = Floats::splat(DETAIL) * d / (Floats::splat(DETAIL * DETAIL) + squared).sqrt();
        let bump = Floats::splat(1.0) + squared / Floats::splat(DETAIL * DETAIL);
        let texture = d * squared / ((squared + Floats::splat(core * core)) * bump * bump);
        Floats::splat(restore) * limited + Floats::splat(clarity) * texture
    };
    let scalar = move |d: f32| {
        let squared = d * d;
        let limited = DETAIL * d / (DETAIL * DETAIL + squared).sqrt();
        let bump = 1.0 + squared / (DETAIL * DETAIL);
        let texture = d * squared / ((squared + core * core) * bump * bump);
        restore * limited + clarity * texture
    };
    (vector, scalar)
}

/// Reference intensities that span the input range from `low` to `high`.
pub(super) fn references(low: f32, high: f32) -> impl Iterator<Item = f32> {
    let count = ((high - low) / STEP).ceil() as usize + 1;
    (0..count).map(move |sample| low + sample as f32 * STEP)
}

/// Rebuild `base` so that each Laplacian coefficient comes from the image
/// `base + shape(reference)(input - reference)`, where `reference` is the
/// local average of `input` at the coefficient's scale.
pub(super) fn filter<V, S>(input: &[f32], base: &[f32], size: Size, shape: impl Fn(f32) -> (V, S)) -> Vec<f32>
where
    V: Fn(Floats) -> Floats + Sync,
    S: Fn(f32) -> f32 + Sync,
{
    let mut sizes = vec![size];
    while let Some(&last) = sizes.last()
        && last.width.min(last.height) >= 4
    {
        sizes.push(last.half());
    }
    let top = sizes.len() - 1;
    let (low, high) = input.iter().fold((f32::MAX, f32::MIN), |(low, high), &v| (low.min(v), high.max(v)));
    let references = references(low, high);
    // Gaussian pyramid of the input above its first level.
    let mut gaussian: Vec<Vec<f32>> = Vec::with_capacity(top);
    for &size in &sizes[..top] {
        let next = downsample(gaussian.last().map_or(input, Vec::as_slice), size);
        gaussian.push(next);
    }
    let mut output: Vec<Vec<f32>> = sizes.iter().map(|size| vec![0.0; size.area()]).collect();
    for reference in references {
        let (vector, scalar) = shape(reference);
        let mut current = vec![0.0; size.area()];
        rows(&mut current, size.width, |y, row| {
            let span = y * size.width..(y + 1) * size.width;
            plane::apply(
                row,
                [&input[span.clone()], &base[span]],
                |_, [input, base]| base + vector(input - Floats::splat(reference)),
                |_, [input, base]| base + scalar(input - reference),
            );
        });
        for level in 0..=top {
            let width = sizes[level].width;
            // The coarsest level keeps the remapped image itself.
            let (next, smooth) = if level < top {
                let next = downsample(&current, sizes[level]);
                let smooth = upsample(&next, sizes[level]);
                (next, smooth)
            } else {
                (Vec::new(), vec![0.0; sizes[level].area()])
            };
            let guide = if level == 0 { input } else { &gaussian[level - 1] };
            rows(&mut output[level], width, |y, row| {
                let span = y * width..(y + 1) * width;
                // Linear interpolation between neighboring references.
                plane::apply(
                    row,
                    [&guide[span.clone()], &current[span.clone()], &smooth[span]],
                    |value, [guide, current, smooth]| {
                        let delta = (guide - Floats::splat(reference)).abs();
                        let weight = (Floats::splat(1.0) - delta / Floats::splat(STEP)).simd_max(Floats::splat(0.0));
                        value + weight * (current - smooth)
                    },
                    |value, [guide, current, smooth]| {
                        let weight = (1.0 - (guide - reference).abs() / STEP).max(0.0);
                        value + weight * (current - smooth)
                    },
                );
            });
            current = next;
        }
    }
    let mut result = output.pop().unwrap_or_default();
    for level in (0..top).rev() {
        let mut detail = std::mem::take(&mut output[level]);
        let coarse = upsample(&result, sizes[level]);
        plane::add(&mut detail, &coarse);
        result = detail;
    }
    result
}
