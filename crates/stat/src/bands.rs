use blanket_core::parallel::{min_parallel_bytes, should_parallel};
use blanket_core::raster::integer_value;
use blanket_core::{Image, PixelMode};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

type BandStatistics = (usize, Option<(f64, f64)>, Option<f64>, Option<f64>);

#[pyfunction]
#[pyo3(signature = (image, mask=None))]
pub(crate) fn stat_band(py: Python<'_>, image: &Image, mask: Option<&Image>) -> PyResult<BandStatistics> {
    py.detach(|| statistics(image, mask))
}

#[pyfunction]
#[pyo3(signature = (images, mask=None))]
pub(crate) fn stat_bands(py: Python<'_>, images: Vec<PyRef<'_, Image>>, mask: Option<&Image>) -> PyResult<Vec<BandStatistics>> {
    let bands: Vec<&Image> = images.iter().map(|band| &**band).collect();
    py.detach(|| {
        let work = bands.first().map_or(0, |band| (band.width() as usize).saturating_mul(band.height() as usize));
        let compute = |&band: &&Image| statistics(band, mask);
        if bands.len() > 1 && should_parallel(work.saturating_mul(bands.len()), work, min_parallel_bytes()) {
            bands.par_iter().map(compute).collect()
        } else {
            bands.iter().map(compute).collect()
        }
    })
}

fn statistics(image: &Image, mask: Option<&Image>) -> PyResult<BandStatistics> {
    let mode = image.pixel_mode();
    if mode.channels() != 1 {
        return Err(PyValueError::new_err("statistics require a single-band image"));
    }
    let mask = mask
        .map(|mask| {
            if !matches!(mask.pixel_mode(), PixelMode::One | PixelMode::L) || mask.bit_depth() != 8 || mask.size() != image.size() {
                return Err(PyValueError::new_err("bad mask mode or size"));
            }
            mask.pixel_data()
        })
        .transpose()?;
    let source = image.raw_data()?;
    Ok(match mode {
        PixelMode::F => moments(source.as_chunks::<4>().0.iter().map(|&bytes| f64::from(f32::from_le_bytes(bytes))), mask),
        mode if mode.is_integer() => moments(source.chunks_exact(mode.sample_bytes()).map(|bytes| integer_value(mode, bytes) as f64), mask),
        _ if image.bit_depth() > 8 => moments(source.as_chunks::<2>().0.iter().map(|&bytes| f64::from(u16::from_le_bytes(bytes))), mask),
        _ => moments(source.iter().copied().map(f64::from), mask),
    })
}

fn moments(values: impl Iterator<Item = f64>, mask: Option<&[u8]>) -> BandStatistics {
    let mut count = 0;
    let mut minimum = f64::INFINITY;
    let mut maximum = f64::NEG_INFINITY;
    let mut mean = 0.0;
    let mut squared_deviations = 0.0;
    let mut add = |value: f64| {
        if value.is_finite() {
            count += 1;
            minimum = minimum.min(value);
            maximum = maximum.max(value);
            // Welford's update avoids subtracting large squared sample sums.
            let delta = value - mean;
            mean += delta / count as f64;
            squared_deviations += delta * (value - mean);
        }
    };
    if let Some(mask) = mask {
        for (value, &selected) in values.zip(mask) {
            if selected != 0 {
                add(value);
            }
        }
    } else {
        values.for_each(add);
    }
    if count == 0 {
        return (0, None, None, None);
    }
    (count, Some((minimum, maximum)), Some(mean), Some(squared_deviations / count as f64))
}
