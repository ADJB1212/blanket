use blanket_core::Image;
use blanket_core::buffers::reserved;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use super::{Point, peak_offset};
use crate::edges;

const HARRIS_K: f64 = 0.04;
const FAST_RADIUS: usize = 3;
const FAST_ARC: usize = 9;
const FAST_RING: [(isize, isize); 16] =
    [(0, -3), (1, -3), (2, -2), (3, -1), (3, 0), (3, 1), (2, 2), (1, 3), (0, 3), (-1, 3), (-2, 2), (-3, 1), (-3, 0), (-3, -1), (-2, -2), (-1, -3)];

fn harris(source: &[f32], width: usize, height: usize, response: &mut [f64]) -> PyResult<()> {
    let (gx, gy) = edges::gradients::<true>(source, width, height, (1.0, 2.0))?;
    for y in 2..height - 2 {
        for x in 2..width - 2 {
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
            response[y * width + x] = xx * yy - xy * xy - HARRIS_K * (xx + yy).powi(2);
        }
    }
    Ok(())
}

fn fast(source: &[f32], width: usize, height: usize, response: &mut [f64]) {
    for y in FAST_RADIUS..height - FAST_RADIUS {
        for x in FAST_RADIUS..width - FAST_RADIUS {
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

fn peaks(response: &[f64], width: usize, height: usize, margin: usize, cutoff: f64, inclusive: bool) -> Vec<Point> {
    let mut selected = Vec::new();
    for y in margin..height - margin {
        for x in margin..width - margin {
            let index = y * width + x;
            let score = response[index];
            if score <= 0.0 || score < cutoff || (!inclusive && score == cutoff) {
                continue;
            }
            let suppressed = (y - 1..=y + 1)
                .any(|row| (row * width + x - 1..=row * width + x + 1).any(|i| response[i] > score || (i < index && response[i] == score)));
            if !suppressed {
                selected.push(index);
            }
        }
    }
    selected.sort_unstable_by(|&a, &b| response[b].total_cmp(&response[a]).then_with(|| a.cmp(&b)));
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

#[pyfunction]
pub(super) fn filter_corners(py: Python<'_>, image: &Image, method: &str, threshold: f64) -> PyResult<Vec<Point>> {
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
            harris(&source, width, height, &mut response)?;
            threshold * response.iter().copied().fold(0.0, f64::max)
        } else {
            fast(&source, width, height, &mut response);
            threshold
        };
        Ok(peaks(&response, width, height, margin, cutoff, method == "harris"))
    })
}
