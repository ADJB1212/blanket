//! Estimate broad illumination differences without storing a full-size gain map.

use super::{Frame, Sample, coverage};

#[derive(Clone, Copy, Default)]
struct Cell {
    mean: f32,
    variance: f32,
    weight: f32,
}

#[derive(Default)]
pub(super) struct Exposure {
    cells: Vec<Cell>,
    cols: usize,
    rows: usize,
    x_scale: f32,
    y_scale: f32,
    pivot: f32,
    pub strength: f32,
}

impl Exposure {
    pub(super) fn measure<T: Sample>(source: &Frame<'_, T>, noise: f32) -> Self {
        let width = source.width;
        let height = source.data.len() / source.channels / width;
        let cols = (width / 8).min(16);
        let rows = (height / 8).min(16);
        if cols < 3 || rows < 3 {
            return Self::default();
        }
        let mut cells = Vec::with_capacity(cols * rows);
        let max = f64::from(source.maximum);
        let mut total = 0.0;
        let mut sum = 0.0;
        for row in 0..rows {
            for col in 0..cols {
                let mut weight = 0.0;
                let mut first = 0.0;
                let mut second = 0.0;
                for y in row * height / rows..(row + 1) * height / rows {
                    for x in col * width / cols..(col + 1) * width / cols {
                        let i = (y * width + x) * source.channels;
                        let pixel = &source.data[i..i + source.channels];
                        let alpha = f64::from(coverage(pixel, source.maximum, source.key)) / max;
                        let sample = |k: usize| f64::from(pixel[k].into());
                        let gray = if source.channels < 3 { sample(0) } else { 0.299 * sample(0) + 0.587 * sample(1) + 0.114 * sample(2) };
                        let v = gray / max;
                        weight += alpha;
                        first += alpha * v;
                        second += alpha * v * v;
                    }
                }
                total += weight;
                sum += first;
                let mean = first / weight.max(f64::EPSILON);
                let variance = (second / weight.max(f64::EPSILON) - mean * mean).max(0.0);
                cells.push(Cell { mean: mean as f32, variance: variance as f32, weight: weight as f32 });
            }
        }
        if total == 0.0 {
            return Self::default();
        }
        let pivot = (sum / total) as f32;
        let between = cells.iter().map(|c| c.weight * (c.mean - pivot).powi(2)).sum::<f32>() / total as f32;
        let within = cells.iter().map(|c| c.weight * c.variance).sum::<f32>() / total as f32;
        // Second differences reject smooth ramps even when their endpoints
        // are far apart. Require visible support in all three cells.
        let mut curvature = 0.0;
        for row in 1..rows - 1 {
            for col in 1..cols - 1 {
                let i = row * cols + col;
                for step in [1, cols] {
                    let [a, b, c] = [cells[i - step], cells[i], cells[i + step]];
                    let weight = a.weight.min(b.weight).min(c.weight);
                    curvature += weight * (a.mean - 2.0 * b.mean + c.mean).powi(2);
                }
            }
        }
        let structure = ((curvature / total as f32 - 0.001) / 0.02).clamp(0.0, 1.0);
        let texture = ((within - (noise / max as f32).powi(2)) / 0.0008).clamp(0.0, 1.0);
        let separation = between / (between + within + 0.0025);
        let strength = structure * texture * separation.powi(3) * ((between.sqrt() - 0.07) / 0.16).clamp(0.0, 1.0);
        Self { cells, cols, rows, x_scale: cols as f32 / width as f32, y_scale: rows as f32 / height as f32, pivot, strength }
    }

    pub(super) fn gain(&self, x: usize, y: usize, gray: f32) -> f32 {
        if self.strength == 0.0 {
            return 1.0;
        }
        // Cubic B-splines keep the field smooth across cell boundaries.
        // Downweight cells whose tonal range excludes the current pixel.
        let axis = |i: usize, scale: f32, count: usize| {
            let p = (i as f32 + 0.5) * scale + 1.5;
            let t = p.fract();
            let u = 1.0 - t;
            let weights = [u.powi(3), 4.0 - 6.0 * t * t + 3.0 * t.powi(3), 4.0 - 6.0 * u * u + 3.0 * u.powi(3), t.powi(3)];
            weights.into_iter().enumerate().map(move |(k, w)| ((p as usize + k).saturating_sub(3).min(count - 1), w))
        };
        let mut sum = 0.0;
        let mut total = 0.0;
        for (row, wy) in axis(y, self.y_scale, self.rows) {
            for (col, wx) in axis(x, self.x_scale, self.cols) {
                let c = self.cells[row * self.cols + col];
                let distance = (gray - c.mean).powi(2) / (0.025 + 2.0 * c.variance);
                let weight = wx * wy * c.weight / (1.0 + distance).powi(2);
                sum += weight * c.mean;
                total += weight;
            }
        }
        let delta = (self.pivot - sum / total.max(f32::EPSILON)).clamp(-0.32, 0.32);
        (5.8 * self.strength * delta).exp2()
    }
}
