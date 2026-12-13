use super::{Frame, Sample, coverage};

#[derive(Clone, Copy, Default)]
pub(super) struct Local {
    pub smooth: f32,
    pub detail: f32,
    pub color: [f32; 3],
}

pub(super) struct Noise {
    pub global: [f32; 3],
    bands: [[f32; 3]; 4],
}

impl Noise {
    fn at(&self, gray: f32) -> [f32; 3] {
        let position = (gray * 4.0 - 0.5).clamp(0.0, 3.0);
        let a = self.bands[position as usize];
        let b = self.bands[position.ceil() as usize];
        std::array::from_fn(|i| a[i] + position.fract() * (b[i] - a[i]))
    }
}

type Histogram = [[u32; 64]; 3];

fn estimate(bins: &Histogram, unit: f32, fallback: [f32; 3]) -> [f32; 3] {
    let count = bins[0].iter().sum::<u32>();
    if count < 16 {
        return fallback;
    }
    let confidence = (count as f32 / 128.0).min(1.0);
    std::array::from_fn(|k| {
        let mut cumulative = 0;
        for (i, weight) in bins[k].iter().enumerate() {
            cumulative += weight;
            if cumulative * 2 >= count {
                let sigma = (1.48 * i as f32).min(64.0) * unit;
                return fallback[k] + confidence * (sigma - fallback[k]);
            }
        }
        fallback[k]
    })
}

impl<T: Sample> Frame<'_, T> {
    // Luma and two opponent channels, all in native sample units.
    fn opaque(&self, index: usize) -> Option<[f32; 3]> {
        let pixel = &self.data[index * self.channels..][..self.channels];
        if coverage(pixel, self.maximum, self.key) != self.maximum {
            return None;
        }
        let r = f32::from(pixel[0].into());
        if self.channels < 3 {
            return Some([r, 0.0, 0.0]);
        }
        let g = f32::from(pixel[1].into());
        let b = f32::from(pixel[2].into());
        Some([0.299 * r + 0.587 * g + 0.114 * b, r - g, b - g])
    }

    pub(super) fn noise(&self) -> Noise {
        let height = self.data.len() / self.channels / self.width;
        let mut bins = [[0_u32; 64]; 3];
        let mut bands = [bins; 4];
        let unit = f32::from(self.maximum) / 1024.0;
        for y in (0..height - 1).step_by(height.div_ceil(256)) {
            for x in (0..self.width - 1).step_by(self.width.div_ceil(256)) {
                let i = y * self.width + x;
                let [Some(a), Some(b), Some(c), Some(d)] = [i, i + 1, i + self.width, i + self.width + 1].map(|p| self.opaque(p)) else {
                    continue;
                };
                if a[0].max(b[0]).max(c[0]).max(d[0]) - a[0].min(b[0]).min(c[0]).min(d[0]) > 128.0 * unit {
                    continue;
                }
                // Diagonal differences cancel linear gradients.
                let band = ((a[0] + b[0] + c[0] + d[0]) / f32::from(self.maximum)) as usize;
                for (k, histogram) in bins.iter_mut().enumerate() {
                    let residual = ((a[k] - b[k]) - (c[k] - d[k])).abs() * 0.5;
                    let bin = ((residual / unit).round() as usize).min(63);
                    histogram[bin] += 1;
                    bands[band.min(3)][k][bin] += 1;
                }
            }
        }
        let global = estimate(&bins, unit, [0.0; 3]);
        Noise { global, bands: bands.map(|hist| estimate(&hist, unit, global)) }
    }

    pub(super) fn local(&self, index: usize, profile: &Noise) -> Local {
        let w = self.width;
        let x = index % w;
        let y = index / w;
        let height = self.data.len() / self.channels / w;
        let margin = x.min(w - 1 - x).min(y).min(height - 1 - y);
        let Some(center) = self.opaque(index) else { return Local::default() };
        if margin == 0 || [index - 1, index + 1, index - w, index + w].into_iter().any(|i| self.opaque(i).is_none()) {
            return Local::default();
        }
        let max = f32::from(self.maximum);
        let noise = profile.at(center[0] / max);
        let mut result = Local::default();
        if noise != [0.0; 3] {
            // Joint bilateral weights prevent color bleeding across isoluminant edges.
            let radius = margin.min(2);
            let limits = noise.map(|s| (5.0 * s).max(0.025 * max));
            let mut sum = [0.0; 3];
            let mut total = 0.0;
            for row in y - radius..=y + radius {
                for col in x - radius..=x + radius {
                    let Some(p) = self.opaque(row * w + col) else { continue };
                    let delta = [p[0] - center[0], p[1] - center[1], p[2] - center[2]];
                    let distance = (delta[0] / limits[0]).powi(2) + 0.5 * ((delta[1] / limits[1]).powi(2) + (delta[2] / limits[2]).powi(2));
                    let weight = (1.0 - distance).max(0.0).powi(2);
                    for k in 0..3 {
                        sum[k] += weight * delta[k];
                    }
                    total += weight;
                }
            }
            let correction = |k: usize| sum[k] / total * (noise[k] * 512.0 / max).min(1.0);
            if center[0] > 0.0 && center[0] < max {
                result.smooth = 0.88 * correction(0);
            }
            if center[1] != 0.0 || center[2] != 0.0 {
                let red = correction(1);
                let blue = correction(2);
                let green = -0.299 * red - 0.114 * blue;
                result.color = [green + red, green, green + blue];
            }
        }
        // Symmetric pairs cancel ramps. Stop each direction at hard edges
        // or missing samples so broader scales cannot sharpen across them.
        let mut weights = [1.0_f32; 4];
        for radius in 1..=margin.min(16) {
            let mut residual = 0.0;
            for (weight, step) in weights.iter_mut().zip([1, w, w - 1, w + 1]) {
                if *weight == 0.0 {
                    continue;
                }
                let offset = step * radius;
                let (Some(a), Some(b)) = (self.opaque(index - offset), self.opaque(index + offset)) else {
                    *weight = 0.0;
                    continue;
                };
                let edge = (center[0] - a[0]).abs().max((center[0] - b[0]).abs());
                *weight = weight.min((2.0 - edge / (0.075 * max)).max(0.0));
                residual += *weight * (center[0] - 0.5 * (a[0] + b[0]));
            }
            if weights == [0.0; 4] {
                break;
            }
            residual *= 0.25;
            let signal = (residual.abs() - 2.3 * noise[0] - max / 1024.0).max(0.0);
            // Give each octave comparable influence, tapering the widest.
            let gain = if radius == 1 { 0.38 } else { 0.30 / radius as f32 - 0.01 };
            result.detail += gain * signal.copysign(residual);
        }
        result
    }
}
