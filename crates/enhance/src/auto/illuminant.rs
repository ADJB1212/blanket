//! Estimate the light color from several independent statistical cues.

use super::plane::Size;

/// Longest side of the analysis thumbnail.
const THUMBNAIL: usize = 320;
/// Minkowski norm for the shades-of-gray and gray-edge estimates.
const NORM: i32 = 6;
/// Casts weaker than this log-chromaticity distance are left alone.
const TOLERANCE: f32 = 0.02;
/// Largest share of an agreed cast to remove.
const CORRECTION: f32 = 0.6;
/// Largest log-chromaticity shift, so a dominant object color cannot be
/// mistaken for an extreme light.
const LIMIT: f32 = 0.25;

pub(super) type Rgb = [f32; 3];

/// Mean color of the entries ranked first by `key`.
fn leading(mut entries: Vec<(f32, Rgb)>, fraction: f32) -> Option<Rgb> {
    let count = ((entries.len() as f32 * fraction) as usize).max(16);
    if entries.len() < 2 * count {
        return None;
    }
    entries.select_nth_unstable_by(count, |a, b| a.0.total_cmp(&b.0));
    let mut sum = [0.0; 3];
    for (_, color) in &entries[..count] {
        for (total, value) in sum.iter_mut().zip(color) {
            *total += value;
        }
    }
    Some(sum)
}

/// Cell side of the analysis thumbnail and its size in cells.
pub(super) fn thumbnail(size: Size) -> (usize, Size) {
    let factor = size.width.max(size.height).div_ceil(THUMBNAIL);
    (factor, Size { width: size.width / factor, height: size.height / factor })
}

/// Whether a cell average carries color evidence: clipped or sparse cells do not.
pub(super) fn valid(count: usize, factor: usize, color: Rgb) -> bool {
    2 * count >= factor * factor && color.into_iter().all(|v| (0.02..0.97).contains(&v))
}

/// Per-channel gains that neutralize the estimated light color, or unit
/// gains when the cues disagree.
pub(super) fn gains(planes: &[Vec<f32>], known: &[bool], size: Size) -> Rgb {
    let (factor, Size { width, height }) = thumbnail(size);
    // Average visible samples.
    let cells: Vec<Option<Rgb>> = (0..width * height)
        .map(|i| {
            let mut sum = [0.0; 3];
            let mut count = 0;
            for y in i / width * factor..(i / width + 1) * factor {
                for x in i % width * factor..(i % width + 1) * factor {
                    let index = y * size.width + x;
                    if known[index] {
                        count += 1;
                        for (total, plane) in sum.iter_mut().zip(planes) {
                            *total += plane[index];
                        }
                    }
                }
            }
            let color = sum.map(|v| v / count as f32);
            valid(count, factor, color).then_some(color)
        })
        .collect();
    estimate(&cells, width, height)
}

/// Gains from thumbnail cells in row order, `None` where a cell is invalid.
pub(super) fn estimate(cells: &[Option<Rgb>], width: usize, height: usize) -> Rgb {
    let mut shades = [0.0_f64; 3];
    let mut edges = [0.0_f64; 3];
    let mut bright = Vec::new();
    let mut grays = Vec::new();
    for y in 1..height.saturating_sub(1) {
        for x in 1..width.saturating_sub(1) {
            let i = y * width + x;
            let [Some(center), Some(left), Some(right), Some(up), Some(down)] = [i, i - 1, i + 1, i - width, i + width].map(|j| cells[j]) else {
                continue;
            };
            let luma = 0.299 * center[0] + 0.587 * center[1] + 0.114 * center[2];
            bright.push((-luma, center));
            let mut contrast = [0.0; 3];
            for c in 0..3 {
                shades[c] += f64::from(center[c].powi(NORM));
                let gradient = (right[c] - left[c]).hypot(down[c] - up[c]);
                edges[c] += f64::from(gradient.powi(NORM));
                contrast[c] = (right[c] / left[c]).ln().hypot((down[c] / up[c]).ln());
            }
            // A gray surface changes all channels by the same ratio, whatever
            // the light color (Qian et al., "On Finding Gray Pixels").
            let mean = contrast.iter().sum::<f32>() / 3.0;
            if mean > 0.02 && luma > 0.1 {
                let spread = contrast.iter().map(|v| (v - mean).powi(2)).sum::<f32>().sqrt();
                grays.push((spread / mean, center));
            }
        }
    }
    let root = |sums: [f64; 3]| sums.map(|v| v.powf(1.0 / f64::from(NORM)) as f32);
    let estimates = [(bright.len() >= 256).then(|| root(shades)), (edges[1] > 0.0).then(|| root(edges)), leading(bright, 0.03), leading(grays, 0.02)];
    let mut casts: Vec<[f32; 2]> =
        estimates.into_iter().flatten().filter(|e| e.iter().all(|&v| v > 0.0)).map(|[r, g, b]| [(r / g).ln(), (b / g).ln()]).collect();
    if casts.len() < 3 {
        return [1.0; 3];
    }
    // Judge each chromaticity axis alone: trust a cast only as far as it
    // exceeds the spread between the cues.
    let shift = [0, 1].map(|k| {
        casts.sort_by(|a, b| a[k].total_cmp(&b[k]));
        let median = (casts[(casts.len() - 1) / 2][k] + casts[casts.len() / 2][k]) / 2.0;
        let dispersion = casts.iter().map(|c| (c[k] - median).abs()).sum::<f32>() / casts.len() as f32;
        let energy = median * median;
        let amount = CORRECTION * energy / (energy + (2.0 * dispersion).powi(2) + TOLERANCE * TOLERANCE);
        (amount * median).clamp(-LIMIT, LIMIT)
    });
    let gains = [(-shift[0]).exp(), 1.0, (-shift[1]).exp()];
    // Keep the luma of neutral surfaces.
    let luma = 0.299 * gains[0] + 0.587 * gains[1] + 0.114 * gains[2];
    gains.map(|v| v / luma)
}
