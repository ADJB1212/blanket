//! Histogram-driven black and white points and an adaptive tone curve.

pub(super) const BINS: usize = 4096;
/// Resolution of the density estimate and the sampled tone curve.
pub(super) const KNOTS: usize = 256;
/// Fraction of channel extremes allowed beyond the black and white points.
pub(super) const OUTLIERS: f64 = 0.005;
/// Margin kept at both ends of the range for detail beyond the points.
const MARGIN: f32 = 0.02;
/// Largest contrast gain from stretching a narrow range.
const MAX_STRETCH: f32 = 3.0;
/// Mean lightness of a standard exposure and the share of the distance to
/// it that is corrected.
const KEY: (f32, f32) = (0.46, 0.85);
/// Exposure errors within this distance of the standard are left alone.
const TOLERANCE: f32 = 0.04;
/// Largest midtone gain in either direction.
const MAX_GAIN: f32 = 2.5;
/// Share of histogram equalization blended into the tone curve.
const EQUALIZE: f32 = 0.3;
/// Slope limits keep the curve from flattening or exaggerating any range.
const SLOPES: (f32, f32) = (0.6, 1.8);
/// Deviation of the Gaussian that smooths the density, in knots.
const SMOOTHING: f32 = 16.0;

#[derive(Debug)]
pub(super) struct Histogram {
    bins: Vec<f64>,
    total: f64,
}

impl Histogram {
    pub(super) fn new() -> Self {
        Self { bins: vec![0.0; BINS], total: 0.0 }
    }

    /// Histogram from `BINS` accumulated weights.
    pub(super) fn from_bins(bins: Vec<f64>) -> Self {
        debug_assert_eq!(bins.len(), BINS);
        let total = bins.iter().sum();
        Self { bins, total }
    }

    pub(super) fn bins(&self) -> &[f64] {
        &self.bins
    }

    pub(super) fn add(&mut self, value: f32, weight: f32) {
        self.bins[(value.clamp(0.0, 1.0) * (BINS - 1) as f32).round() as usize] += f64::from(weight);
        self.total += f64::from(weight);
    }

    /// Value below which `fraction` of the weight lies.
    pub(super) fn quantile(&self, fraction: f64) -> f32 {
        let mut remaining = self.total * fraction;
        let bin = self.bins.iter().position(|&weight| {
            remaining -= weight;
            remaining < 0.0
        });
        bin.unwrap_or(BINS - 1) as f32 / (BINS - 1) as f32
    }
}

/// Share of an unused tonal gap to close. A small gap may be intended. A
/// large one is a fault.
pub(super) fn confidence(gap: f32) -> f32 {
    0.3 + 0.7 * (gap / 0.2).min(1.0)
}

/// Linear stretch between the black and white points. Rational tails keep
/// the interior slope at the points and still reach exact black and white.
#[derive(Clone, Copy, Debug)]
pub(super) struct Levels {
    black: f32,
    white: f32,
    offset: f32,
    pub slope: f32,
    toe: f32,
    shoulder: f32,
}

impl Levels {
    pub(super) const IDENTITY: Self = Self { black: 0.0, white: 1.0, offset: 0.0, slope: 1.0, toe: 0.0, shoulder: 0.0 };

    /// `low` and `high` hold the darkest and brightest channel of each pixel,
    /// so saturated colors keep their headroom.
    pub(super) fn measure(low: &Histogram, high: &Histogram, noise: f32) -> Self {
        let black = low.quantile(OUTLIERS);
        let white = high.quantile(1.0 - OUTLIERS);
        let span = white - black;
        if span <= 0.0 {
            return Self::IDENTITY;
        }
        // A narrow range may be mostly noise.
        let signal = (1.0 - 5.0 * noise / span).clamp(0.0, 1.0);
        let amount = |gap: f32| confidence(gap) * signal;
        let left = (black - MARGIN).max(0.0);
        let right = (1.0 - MARGIN - white).max(0.0);
        let mut expansion = [amount(left) * left, amount(right) * right];
        let limit = (MAX_STRETCH - 1.0) * span / (expansion[0] + expansion[1]).max(f32::EPSILON);
        expansion = expansion.map(|v| v * limit.min(1.0));
        let slope = 1.0 + (expansion[0] + expansion[1]) / span;
        let offset = black - expansion[0];
        let bend = |gap: f32, remaining: f32| if gap > 0.0 { (slope / remaining - 1.0 / gap).max(0.0) } else { 0.0 };
        Self { black, white, offset, slope, toe: bend(black, offset), shoulder: bend(1.0 - white, 1.0 - white - expansion[1]) }
    }

    /// Black, white, offset, slope, toe, and shoulder, in that order.
    pub(super) fn parameters(&self) -> [f32; 6] {
        [self.black, self.white, self.offset, self.slope, self.toe, self.shoulder]
    }

    pub(super) fn map(&self, value: f32) -> f32 {
        let anchor = value.clamp(self.black, self.white);
        let base = self.offset + self.slope * (anchor - self.black);
        let tail = value - anchor;
        let bend = if tail < 0.0 { self.toe } else { self.shoulder };
        if tail == 0.0 { base } else { base + self.slope * tail / (1.0 + bend * tail.abs()) }
    }
}

/// Scale midtones by `gain` while black and white stay fixed.
fn expose(value: f32, gain: f32) -> f32 {
    value * gain / ((1.0 - value) + value * gain)
}

/// Monotonic tone curve sampled at evenly spaced knots.
#[derive(Debug)]
pub(super) struct Curve {
    knots: Vec<f32>,
}

impl Curve {
    /// Move the mean toward a standard exposure, then blend the identity with
    /// histogram equalization: crowded tonal ranges gain contrast and sparse
    /// ones give it up, within fixed slope limits.
    pub(super) fn measure(histogram: &Histogram, noise: f32) -> Self {
        // Clipped tones hold no detail worth allocating contrast to.
        let clip = BINS / 100;
        let bins =
            || histogram.bins.iter().enumerate().take(BINS - clip).skip(clip).map(|(bin, &weight)| (bin as f32 / (BINS - 1) as f32, weight as f32));
        let total = bins().map(|(_, weight)| weight).sum::<f32>();
        if total <= 0.0 {
            return Self { knots: (0..=KNOTS).map(|knot| knot as f32 / KNOTS as f32).collect() };
        }
        let mean = (bins().map(|(value, weight)| value * weight).sum::<f32>() / total).clamp(0.01, 0.99);
        let error = KEY.0 - mean;
        let target = mean + KEY.1 * (error.abs() - TOLERANCE).max(0.0).copysign(error);
        let gain = (target * (1.0 - mean) / (mean * (1.0 - target))).clamp(1.0 / MAX_GAIN, MAX_GAIN);
        let mut density = vec![0.0_f32; KNOTS];
        for (value, weight) in bins() {
            density[((expose(value, gain) * KNOTS as f32) as usize).min(KNOTS - 1)] += weight;
        }
        let smoothing = SMOOTHING;
        let radius = (3.0 * smoothing) as isize;
        let kernel: Vec<f32> = (-radius..=radius).map(|offset| (-0.5 * (offset as f32 / smoothing).powi(2)).exp()).collect();
        // Amplify noise less than signal.
        let high = SLOPES.1;
        let limit = high - (high - 1.0) * (40.0 * noise).min(1.0);
        let mut sum = 0.0;
        let mut equalized = vec![0.0];
        for knot in 0..KNOTS as isize {
            let mut smooth = 0.0;
            let mut mass = 0.0;
            for (offset, weight) in (-radius..=radius).zip(&kernel) {
                if let Some(value) = density.get((knot + offset) as usize) {
                    smooth += weight * value;
                    mass += weight;
                }
            }
            let relative = smooth / mass * KNOTS as f32 / total;
            sum += (1.0 + EQUALIZE * (relative - 1.0)).clamp(SLOPES.0, limit);
            equalized.push(sum);
        }
        let knots = (0..=KNOTS)
            .map(|knot| {
                let position = expose(knot as f32 / KNOTS as f32, gain) * KNOTS as f32;
                let index = (position as usize).min(KNOTS - 1);
                (equalized[index] + (position - index as f32) * (equalized[index + 1] - equalized[index])) / sum
            })
            .collect();
        Self { knots }
    }

    /// Curve through `KNOTS + 1` evenly spaced samples.
    pub(super) fn from_knots(knots: Vec<f32>) -> Option<Self> {
        (knots.len() == KNOTS + 1).then_some(Self { knots })
    }

    pub(super) fn knots(&self) -> &[f32] {
        &self.knots
    }

    pub(super) fn map(&self, value: f32) -> f32 {
        let position = value.clamp(0.0, 1.0) * KNOTS as f32;
        let index = (position as usize).min(KNOTS - 1);
        self.knots[index] + (position - index as f32) * (self.knots[index + 1] - self.knots[index])
    }
}
