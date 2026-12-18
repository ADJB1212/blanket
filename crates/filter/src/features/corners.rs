use std::simd::Simd;
use std::simd::cmp::SimdPartialOrd;
use std::simd::num::SimdFloat;

use blanket_core::Image;
use blanket_core::buffers::reserved;
use blanket_core::parallel::should_parallel;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

use super::{Point, peak_offset};
use crate::edges;

const HARRIS_K: f64 = 0.04;
const FAST_RADIUS: usize = 3;
const FAST_ARC: usize = 9;
const FAST_RING: [(isize, isize); 16] =
    [(0, -3), (1, -3), (2, -2), (3, -1), (3, 0), (3, 1), (2, 2), (1, 3), (0, 3), (-1, 3), (-2, 2), (-3, 1), (-3, 0), (-3, -1), (-2, -2), (-1, -3)];

const RESPONSE_LANES: usize = 4;
type Responses = Simd<f64, RESPONSE_LANES>;

fn harris<const VECTOR: bool>(source: &[f32], width: usize, height: usize, response: &mut [f64]) -> PyResult<()> {
    // The tensor and gradient each read one neighboring row in either direction.
    let rows = (65536 / width).max(16);
    let band = rows * width;
    let interior = &mut response[2 * width..(height - 2) * width];
    let process = |(i, dst): (usize, &mut [f64])| {
        let input = &source[i * band..][..dst.len() + 4 * width];
        harris_strip::<VECTOR>(input, width, input.len() / width, dst)
    };
    if should_parallel(interior.len(), band, 256 * 1024) {
        interior.par_chunks_mut(band).enumerate().try_for_each(process)
    } else {
        interior.chunks_mut(band).enumerate().try_for_each(process)
    }
}

fn harris_strip<const VECTOR: bool>(source: &[f32], width: usize, height: usize, response: &mut [f64]) -> PyResult<()> {
    let (gx, gy) = edges::gradients::<true>(source, width, height, (1.0, 2.0))?;
    for y in 2..height - 2 {
        let mut x = 2;
        while VECTOR && x + RESPONSE_LANES <= width - 2 {
            let mut xx = Responses::splat(0.0);
            let mut yy = xx;
            let mut xy = xx;
            for row in y - 1..=y + 1 {
                for i in row * width + x - 1..=row * width + x + 1 {
                    let dx = Simd::<f32, RESPONSE_LANES>::from_slice(&gx[i..]).cast::<f64>();
                    let dy = Simd::<f32, RESPONSE_LANES>::from_slice(&gy[i..]).cast::<f64>();
                    xx += dx * dx;
                    yy += dy * dy;
                    xy += dx * dy;
                }
            }
            let trace = xx + yy;
            let score = xx * yy - xy * xy - Responses::splat(HARRIS_K) * (trace * trace);
            score.copy_to_slice(&mut response[(y - 2) * width + x..]);
            x += RESPONSE_LANES;
        }
        for x in x..width - 2 {
            let mut xx = 0.0;
            let mut yy = 0.0;
            let mut xy = 0.0;
            for row in y - 1..=y + 1 {
                for i in row * width + x - 1..=row * width + x + 1 {
                    let (dx, dy) = (f64::from(gx[i]), f64::from(gy[i]));
                    xx += dx * dx;
                    yy += dy * dy;
                    xy += dx * dy;
                }
            }
            response[(y - 2) * width + x] = xx * yy - xy * xy - HARRIS_K * (xx + yy).powi(2);
        }
    }
    Ok(())
}

const FAST_LANES: usize = 8;
type Samples = Simd<f32, FAST_LANES>;

fn fast_block(source: &[f32], width: usize, x: usize, y: usize) -> Simd<f64, FAST_LANES> {
    const RING: usize = FAST_RING.len();
    let center = Samples::from_slice(&source[y * width + x..]);
    let samples = FAST_RING.map(|(dx, dy)| {
        let index = y.wrapping_add_signed(dy) * width + x.wrapping_add_signed(dx);
        Samples::from_slice(&source[index..])
    });
    // Every nine-sample arc spans an opposite pair on the ring.
    let possible = (0..RING / 2).any(|i| {
        let (a, b) = (samples[i], samples[i + RING / 2]);
        (a.simd_min(b).simd_gt(center) | a.simd_max(b).simd_lt(center)).any()
    });
    if !possible {
        return Simd::splat(0.0);
    }
    let mut minima = samples;
    let mut maxima = samples;
    // Build extrema over arcs of length 2, 4, and 8, then include the ninth sample.
    for step in [1, 2, 4] {
        minima = std::array::from_fn(|i| minima[i].simd_min(minima[(i + step) % RING]));
        maxima = std::array::from_fn(|i| maxima[i].simd_max(maxima[(i + step) % RING]));
    }
    let mut bright = Samples::splat(f32::NEG_INFINITY);
    let mut dark = Samples::splat(f32::INFINITY);
    for i in 0..RING {
        let last = samples[(i + FAST_ARC - 1) % RING];
        bright = bright.simd_max(minima[i].simd_min(last));
        dark = dark.simd_min(maxima[i].simd_max(last));
    }
    let center = center.cast::<f64>();
    (bright.cast::<f64>() - center).simd_max(center - dark.cast::<f64>()).simd_max(Simd::splat(0.0))
}

fn fast<const VECTOR: bool>(source: &[f32], width: usize, height: usize, response: &mut [f64]) {
    for y in FAST_RADIUS..height - FAST_RADIUS {
        let mut x = FAST_RADIUS;
        while VECTOR && x + FAST_LANES <= width - FAST_RADIUS {
            fast_block(source, width, x, y).copy_to_slice(&mut response[y * width + x..]);
            x += FAST_LANES;
        }
        for x in x..width - FAST_RADIUS {
            let center = source[y * width + x];
            let mut ring = [0.0; FAST_RING.len() + FAST_ARC - 1];
            for (&(dx, dy), value) in FAST_RING.iter().zip(&mut ring) {
                let (nx, ny) = (x.wrapping_add_signed(dx), y.wrapping_add_signed(dy));
                *value = f64::from(source[ny * width + nx]) - f64::from(center);
            }
            ring.copy_within(..FAST_ARC - 1, FAST_RING.len());
            let mut score: f64 = 0.0;
            for arc in ring.windows(FAST_ARC) {
                if arc[0] > score {
                    score = score.max(arc.iter().copied().fold(f64::INFINITY, f64::min));
                } else if -arc[0] > score {
                    score = score.max(-arc.iter().copied().fold(f64::NEG_INFINITY, f64::max));
                }
            }
            response[y * width + x] = score;
        }
    }
}

fn peaks<const VECTOR: bool>(response: &[f64], width: usize, height: usize, margin: usize, cutoff: f64, inclusive: bool, limit: usize) -> Vec<Point> {
    let mut selected = Vec::new();
    let rank = |&a: &usize, &b: &usize| response[b].total_cmp(&response[a]).then_with(|| a.cmp(&b));
    let batch = limit.saturating_mul(2).max(512);
    let mut select = |index| {
        selected.push(index);
        if selected.len() == batch {
            selected.select_nth_unstable_by(limit, rank);
            selected.truncate(limit);
        }
    };
    for y in margin..height - margin {
        let mut x = margin;
        while VECTOR && x + RESPONSE_LANES <= width - margin {
            let index = y * width + x;
            let load = |i| Responses::from_slice(&response[i..]);
            let center = load(index);
            let threshold = Responses::splat(cutoff);
            let within = if inclusive { center.simd_ge(threshold) } else { center.simd_gt(threshold) };
            let eligible = within & center.simd_gt(Responses::splat(0.0));
            if eligible.any() {
                let earlier = load(index - width - 1).simd_max(load(index - width)).simd_max(load(index - width + 1)).simd_max(load(index - 1));
                let later = load(index + width - 1).simd_max(load(index + width)).simd_max(load(index + width + 1)).simd_max(load(index + 1));
                let mut active = (eligible & center.simd_gt(earlier) & center.simd_ge(later)).to_bitmask();
                while active != 0 {
                    select(index + active.trailing_zeros() as usize);
                    active &= active - 1;
                }
            }
            x += RESPONSE_LANES;
        }
        for x in x..width - margin {
            let index = y * width + x;
            let score = response[index];
            if score <= 0.0 || score < cutoff || (!inclusive && score == cutoff) {
                continue;
            }
            let suppressed = (y - 1..=y + 1)
                .any(|row| (row * width + x - 1..=row * width + x + 1).any(|i| response[i] > score || (i < index && response[i] == score)));
            if !suppressed {
                select(index);
            }
        }
    }
    if selected.len() > limit {
        selected.select_nth_unstable_by(limit, rank);
        selected.truncate(limit);
    }
    selected.sort_unstable_by(rank);
    selected
        .into_iter()
        .map(|index| {
            let (x, y) = (index % width, index / width);
            let refine = |step| peak_offset(response[index - step], response[index], response[index + step]);
            let dx = if x > margin && x + 1 < width - margin { refine(1) } else { 0.0 };
            let dy = if y > margin && y + 1 < height - margin { refine(width) } else { 0.0 };
            (x as f64 + dx, y as f64 + dy)
        })
        .collect()
}

#[pyfunction(signature = (image, method, threshold, limit=None))]
pub fn filter_corners(py: Python<'_>, image: &Image, method: &str, threshold: f64, limit: Option<usize>) -> PyResult<Vec<Point>> {
    let margin = match method {
        "harris" => 2,
        "fast" => FAST_RADIUS,
        _ => return Err(PyValueError::new_err("method must be 'harris' or 'fast'")),
    };
    if !(0.0..=1.0).contains(&threshold) {
        return Err(PyValueError::new_err("threshold must be finite and in [0, 1]"));
    }
    py.detach(|| {
        let (width, height) = (image.width() as usize, image.height() as usize);
        let source = edges::luminance(image)?;
        if width <= 2 * margin || height <= 2 * margin {
            return Ok(Vec::new());
        }
        let mut response = reserved(source.len())?;
        response.resize(source.len(), 0.0);
        let cutoff = if method == "harris" {
            harris::<true>(&source, width, height, &mut response)?;
            threshold * response.iter().copied().fold(0.0, f64::max)
        } else {
            fast::<true>(&source, width, height, &mut response);
            threshold
        };
        drop(source);
        Ok(peaks::<true>(&response, width, height, margin, cutoff, method == "harris", limit.unwrap_or(usize::MAX)))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounded_peaks_match_full_ranking_with_ties() {
        let mut response = vec![0.0; 64 * 64];
        for y in (3..60).step_by(3) {
            for x in (3..60).step_by(3) {
                response[y * 64 + x] = 1.0 + ((x + y) % 7) as f64;
            }
        }
        let all = peaks::<false>(&response, 64, 64, 2, 0.0, false, usize::MAX);
        assert_eq!(all.len(), 19 * 19);
        for limit in [0, 1, 4, 32, 128, all.len() - 1, all.len(), 512] {
            assert_eq!(peaks::<true>(&response, 64, 64, 2, 0.0, false, limit), all[..limit.min(all.len())]);
        }
    }

    #[test]
    fn vector_corner_responses_match_scalar_with_unaligned_rows_and_tails() {
        for width in [7, 8, 9, 10, 13, 14, 15, 21, 22, 23, 37] {
            for height in [7, 11, 18, 37] {
                let count = width * height;
                let input: Vec<_> = (0..count + 2).map(|i| ((i * 719 + i / 31 * 331) % 4093) as f32 / 4093.0).collect();
                let input = &input[1..=count];
                for method in ["harris", "fast"] {
                    let mut vector = vec![0.0; count + 2];
                    let mut scalar = vector.clone();
                    for output in [&mut vector, &mut scalar] {
                        output[0] = 42.0;
                        output[count + 1] = 42.0;
                    }
                    let (vector_response, scalar_response) = (&mut vector[1..=count], &mut scalar[1..=count]);
                    let margin = if method == "harris" {
                        harris::<true>(input, width, height, vector_response).unwrap();
                        harris::<false>(input, width, height, scalar_response).unwrap();
                        2
                    } else {
                        fast::<true>(input, width, height, vector_response);
                        fast::<false>(input, width, height, scalar_response);
                        FAST_RADIUS
                    };
                    for (cutoff, inclusive) in [(0.0, false), (0.05, true), (0.15, false)] {
                        assert_eq!(
                            peaks::<true>(vector_response, width, height, margin, cutoff, inclusive, usize::MAX),
                            peaks::<false>(scalar_response, width, height, margin, cutoff, inclusive, usize::MAX)
                        );
                    }
                    assert_eq!(vector, scalar, "{method}, {width}x{height}");
                    assert_eq!((vector[0], vector[count + 1]), (42.0, 42.0));
                }
            }
        }
    }
}
