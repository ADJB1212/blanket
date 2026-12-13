//! Controls for GPU auto enhancement. GPU kernels reduce each stage to
//! histograms or small tables; these functions turn them into kernel controls
//! with the decisions of the CPU path.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use super::illuminant::{self, Rgb};
use super::noise::{BANDS, Noise};
use super::plane::Size;
use super::tone::{self, BINS, Curve, Histogram, Levels};
use super::{OVERSHOOT, bend, continuous, laplacian, residue, shaping, veils, vibrance};

/// Most reference intensities a log-tone range can need.
const MAX_REFERENCES: usize = 1024;

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(_gpu_auto_strength, module)?)?;
    module.add_function(wrap_pyfunction!(_gpu_auto_veils, module)?)?;
    module.add_function(wrap_pyfunction!(_gpu_auto_thumbnail, module)?)?;
    module.add_function(wrap_pyfunction!(_gpu_auto_gains, module)?)?;
    module.add_function(wrap_pyfunction!(_gpu_auto_noise, module)?)?;
    module.add_function(wrap_pyfunction!(_gpu_auto_levels, module)?)?;
    module.add_function(wrap_pyfunction!(_gpu_auto_curve, module)?)?;
    module.add_function(wrap_pyfunction!(_gpu_auto_references, module)?)?;
    module.add_function(wrap_pyfunction!(_gpu_auto_contain, module)?)?;
    module.add_function(wrap_pyfunction!(_gpu_auto_vibrance, module)?)?;
    Ok(())
}

fn invalid(what: &str) -> PyErr {
    PyValueError::new_err(format!("invalid GPU auto {what}"))
}

fn floats(data: &[u8]) -> impl Iterator<Item = f32> + '_ {
    data.as_chunks::<4>().0.iter().map(|bytes| f32::from_le_bytes(*bytes))
}

/// `N` consecutive float32 histograms of `BINS` weights each.
fn histograms<const N: usize>(data: &[u8]) -> PyResult<[Histogram; N]> {
    if data.len() != N * BINS * size_of::<f32>() {
        return Err(invalid("histogram"));
    }
    let bins: Vec<f64> = floats(data).map(f64::from).collect();
    Ok(std::array::from_fn(|i| Histogram::from_bins(bins[i * BINS..(i + 1) * BINS].to_vec())))
}

/// Correction strength after fading out flat graphics.
#[pyfunction]
fn _gpu_auto_strength(strength: f32, flat: f32, total: f32) -> f32 {
    strength * continuous(flat, total)
}

/// Colored veils from the weighted red, green, and blue histograms.
#[pyfunction]
fn _gpu_auto_veils(data: &[u8]) -> PyResult<[f32; 3]> {
    let blacks = histograms::<3>(data)?.map(|histogram| histogram.quantile(tone::OUTLIERS));
    Ok(veils(blacks))
}

/// Cell side and thumbnail width and height for the illuminant estimate.
#[pyfunction]
fn _gpu_auto_thumbnail(width: usize, height: usize) -> (usize, usize, usize) {
    let (factor, size) = illuminant::thumbnail(Size { width, height });
    (factor, size.width, size.height)
}

/// Gains from RGBA cells holding mean visible colors and visible counts.
#[pyfunction]
fn _gpu_auto_gains(data: &[u8], factor: usize, width: usize, height: usize) -> PyResult<Rgb> {
    if factor == 0 || data.len() != width * height * 4 * size_of::<f32>() {
        return Err(invalid("thumbnail"));
    }
    let values: Vec<f32> = floats(data).collect();
    let cells: Vec<Option<Rgb>> = values
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&[r, g, b, count]| {
            let color = [r, g, b];
            illuminant::valid(count as usize, factor, color).then_some(color)
        })
        .collect();
    Ok(illuminant::estimate(&cells, width, height))
}

/// Noise bands and the denoising patch radius from (mean, variance) block
/// pairs. Blocks with hidden pixels carry a negative mean.
#[pyfunction]
fn _gpu_auto_noise(data: &[u8], maximum: f32) -> PyResult<([f32; BANDS], usize)> {
    if !data.len().is_multiple_of(2 * size_of::<f32>()) || maximum.is_nan() || maximum <= 0.0 {
        return Err(invalid("noise blocks"));
    }
    let values: Vec<f32> = floats(data).collect();
    let mut blocks: [Vec<f32>; BANDS] = Default::default();
    for &[mean, variance] in values.as_chunks::<2>().0 {
        if let Some(band) = Noise::band(mean) {
            blocks[band].push(variance);
        }
    }
    let noise = Noise::estimate(blocks, 1.0 / maximum);
    Ok((noise.bands(), noise.patch()))
}

/// Levels parameters and the residual noise after the stretch. Empty data
/// marks uniform luma, which keeps the identity.
#[pyfunction]
fn _gpu_auto_levels(data: &[u8], noise: f32) -> PyResult<([f32; 6], f32)> {
    let levels = if data.is_empty() {
        Levels::IDENTITY
    } else {
        let [low, high] = histograms::<2>(data)?;
        Levels::measure(&low, &high, noise)
    };
    Ok((levels.parameters(), residue(noise, levels.slope)))
}

/// Tone curve knots from the detail-weighted tone histogram.
#[pyfunction]
fn _gpu_auto_curve(data: &[u8], residue: f32) -> PyResult<Vec<f32>> {
    let [histogram] = histograms::<1>(data)?;
    Ok(Curve::measure(&histogram, residue).knots().to_vec())
}

/// Reference, restore, and core controls of the local Laplacian filter for
/// the log-tone range from `low` to `high`.
#[pyfunction]
fn _gpu_auto_references(low: f32, high: f32, knots: Vec<f32>, residue: f32) -> PyResult<Vec<[f32; 3]>> {
    let curve = Curve::from_knots(knots).ok_or_else(|| invalid("tone curve"))?;
    if !low.is_finite() || !high.is_finite() || low > high || (high - low) / laplacian::STEP > MAX_REFERENCES as f32 {
        return Err(invalid("tone range"));
    }
    Ok(laplacian::references(low, high)
        .map(|reference| {
            let (restore, core) = shaping(&curve, residue, reference);
            [reference, restore, core]
        })
        .collect())
}

/// Whether and how strongly to compress tones above white and below black.
/// The histograms hold `0.5 + 0.5 e / (1 + e)` for each excess `e > 0` and
/// zero otherwise, over `count` pixels.
#[pyfunction]
fn _gpu_auto_contain(data: &[u8], count: usize) -> PyResult<[f32; 4]> {
    let rank = (count as f32 * OVERSHOOT) as f64;
    let side = |histogram: &Histogram| {
        let bins = histogram.bins();
        let beyond: f64 = bins[BINS / 2..].iter().sum();
        if beyond <= rank {
            return [0.0, 0.0];
        }
        let mut seen = 0.0;
        let bin = (BINS / 2..BINS).rev().find(|&bin| {
            seen += bins[bin];
            seen > rank
        });
        // The top bin also holds unbounded excess; read it below its end.
        let position = (bin.unwrap_or(BINS / 2) as f32).min(BINS as f32 - 1.25) / (BINS - 1) as f32;
        let excess = (2.0 * position - 1.0) / (2.0 - 2.0 * position);
        [1.0, bend(1.0 + excess)]
    };
    let [upper, lower] = histograms::<2>(data)?;
    let ([a, b], [c, d]) = (side(&upper), side(&lower));
    Ok([a, b, c, d])
}

/// Saturation gain from the stretch slope and the weighted chroma sum.
#[pyfunction]
fn _gpu_auto_vibrance(slope: f32, chroma: f64, weight: f64) -> f32 {
    vibrance(slope * (chroma / weight) as f32)
}
