//! Cross-check the color of bright surfaces against common edge colors.

use super::{Frame, Sample, coverage, percentile_bin};

impl<T: Sample> Frame<'_, T> {
    pub(super) fn illuminant(&self, neutral: [f32; 3]) -> [f32; 3] {
        let height = self.data.len() / self.channels / self.width;
        if self.channels < 3 || self.width < 8 || height < 8 {
            return neutral;
        }
        let rgb = |i: usize| {
            let p = &self.data[i * self.channels..][..self.channels];
            (coverage(p, self.maximum, self.key) == self.maximum).then(|| [p[0], p[1], p[2]].map(|v| f32::from(v.into()) / f32::from(self.maximum)))
        };
        let mut highlights = [[0_u32; 256]; 3];
        let mut ratios = [[0_u32; 256]; 2];
        let mut samples = 0_u64;
        let mut edges = 0_u64;
        for y in (0..height - 1).step_by(height.div_ceil(384)) {
            for x in (0..self.width - 1).step_by(self.width.div_ceil(384)) {
                let i = y * self.width + x;
                let Some(a) = rgb(i) else { continue };
                samples += 1;
                for (hist, v) in highlights.iter_mut().zip(a) {
                    hist[(v * 255.0).round() as usize] += 1;
                }
                for j in [i + 1, i + self.width] {
                    let Some(b) = rgb(j) else { continue };
                    if a.into_iter().chain(b).any(|v| !(0.01..0.99).contains(&v)) {
                        continue;
                    }
                    let green = a[1] - b[1];
                    if green.abs() < 0.04 {
                        continue;
                    }
                    let pair = [0, 2].map(|k| (a[k] - b[k]) / green);
                    if pair.iter().all(|r| (0.5..2.0).contains(r)) {
                        for (hist, ratio) in ratios.iter_mut().zip(pair) {
                            hist[(ratio * 128.0) as usize] += 1;
                        }
                        edges += 1;
                    }
                }
            }
        }
        if edges < 128 || samples < 512 {
            return neutral;
        }
        let [r, g, b] = highlights.map(|hist| percentile_bin(hist.into_iter().enumerate().rev(), samples / 500) / 255.0);
        if r.min(g).min(b) < 0.6 {
            return neutral;
        }
        let [red, blue] = ratios.map(|hist| percentile_bin(hist.into_iter().enumerate(), edges / 2) / 128.0);
        // Agreement between two independent estimates helps reject scenes
        // dominated by a single object color, such as foliage.
        let cast = |r: f32, g: f32, b: f32| {
            let gray = 0.299 * r + 0.587 * g + 0.114 * b;
            [r, g, b].map(|v| v / gray - 1.0)
        };
        let white = cast(r, g, b);
        let edge = cast(red, 1.0, blue);
        let agreement = white.iter().zip(edge).map(|(x, y)| 2.0 * x * y).sum::<f32>();
        let energy = white.iter().chain(&edge).map(|v| v * v).sum::<f32>();
        let confidence = (agreement / (energy + 0.003)).clamp(0.0, 1.0);
        let scale = (0.32 / energy.max(0.001).sqrt()).min(1.0);
        std::array::from_fn(|i| neutral[i] * (1.0 - confidence) - 0.45 * confidence * scale * (white[i] + edge[i]))
    }
}
