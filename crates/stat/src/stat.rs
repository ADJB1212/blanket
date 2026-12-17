//! Native histogram reductions and moments for `ImageStat`.

use std::simd::Simd;
use std::simd::cmp::SimdPartialOrd;
use std::simd::num::SimdUint;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyList;

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    crate::scopes::register(module)?;
    module.add_class::<StatHistogram>()?;
    module.add_function(wrap_pyfunction!(stat_snapshot, module)?)?;
    module.add_function(wrap_pyfunction!(stat_histogram, module)?)?;
    module.add_function(wrap_pyfunction!(stat_count, module)?)?;
    module.add_function(wrap_pyfunction!(stat_extrema, module)?)?;
    module.add_function(wrap_pyfunction!(stat_sum, module)?)?;
    module.add_function(wrap_pyfunction!(stat_variance, module)?)?;
    module.add_function(wrap_pyfunction!(stat_median, module)?)?;
    module.add_function(wrap_pyfunction!(stat_normalize, module)?)?;
    module.add_function(wrap_pyfunction!(stat_sqrt, module)?)?;
    module.add_function(wrap_pyfunction!(crate::bands::stat_band, module)?)?;
    module.add_function(wrap_pyfunction!(crate::bands::stat_bands, module)?)?;
    Ok(())
}

#[pyclass(name = "_StatHistogram", module = "blanket._blanket", frozen)]
struct StatHistogram {
    values: Vec<u64>,
}

#[pymethods]
impl StatHistogram {
    fn tolist<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        PyList::new(py, self.values.iter().copied())
    }

    fn __len__(&self) -> usize {
        self.values.len()
    }
}

#[derive(FromPyObject)]
enum Histogram<'py> {
    Native(PyRef<'py, StatHistogram>),
    List(Vec<u64>),
}

impl AsRef<[u64]> for Histogram<'_> {
    fn as_ref(&self) -> &[u64] {
        match self {
            Self::Native(histogram) => &histogram.values,
            Self::List(values) => values,
        }
    }
}

#[pyfunction]
#[pyo3(signature = (image, mask=None))]
fn stat_snapshot(py: Python<'_>, image: &blanket_core::Image, mask: Option<&blanket_core::Image>) -> PyResult<StatHistogram> {
    let values = if blanket_core::samples::supported(image) {
        stat_histogram(py, image, mask)?
    } else if matches!(image.pixel_mode(), blanket_core::PixelMode::I | blanket_core::PixelMode::F) {
        if mask.is_some() {
            return Err(PyValueError::new_err("image has wrong mode"));
        }
        blanket_histogram::wide_histogram(py, image, None, None)?
    } else {
        blanket_histogram::ops_histogram(py, image, mask)?
    };
    Ok(StatHistogram { values })
}

#[pyfunction]
#[pyo3(signature = (image, mask=None))]
fn stat_histogram(py: Python<'_>, image: &blanket_core::Image, mask: Option<&blanket_core::Image>) -> PyResult<Vec<u64>> {
    use blanket_core::{PixelMode, samples};
    if !samples::supported(image) {
        return Err(PyValueError::new_err("unsigned high-depth image required"));
    }
    let source = image.raw_data()?;
    let mask = mask
        .map(|mask| {
            if !matches!(mask.pixel_mode(), PixelMode::One | PixelMode::L)
                || mask.bit_depth() != 8
                || (mask.width(), mask.height()) != (image.width(), image.height())
            {
                return Err(PyValueError::new_err("bad mask mode or size"));
            }
            mask.pixel_data()
        })
        .transpose()?;
    let bins = usize::from(samples::maximum(image)) + 1;
    Ok(py.detach(|| match image.pixel_mode() {
        PixelMode::Rgb => sample_counts::<3, false>(source, mask, bins),
        PixelMode::Rgba => sample_counts::<4, false>(source, mask, bins),
        mode if mode.is_big_endian() => sample_counts::<1, true>(source, mask, bins),
        _ => sample_counts::<1, false>(source, mask, bins),
    }))
}

fn sample_counts<const C: usize, const BIG_ENDIAN: bool>(source: &[u8], mask: Option<&[u8]>, bins: usize) -> Vec<u64> {
    use blanket_core::parallel::{chunks_mut_above, should_parallel};

    let pixels = source.as_chunks::<2>().0.as_chunks::<C>().0;
    let mut histogram = vec![0; bins * C];
    // Amortize merging wide histograms and limit scratch space to 8 MiB for RGBA16.
    let minimum = (bins * 4).max(64 * 1024);
    let parts = (pixels.len() / minimum).clamp(1, 8);
    let chunk = pixels.len().div_ceil(parts);
    if chunk > u32::MAX as usize || !should_parallel(pixels.len(), minimum, minimum * 2) {
        count_samples::<C, BIG_ENDIAN, _>(pixels, mask, bins, &mut histogram);
        return histogram;
    }
    let mut partials = vec![0_u32; histogram.len() * parts];
    chunks_mut_above(&mut partials, histogram.len(), 0, |index, counts| {
        let start = index * chunk;
        let end = (start + chunk).min(pixels.len());
        count_samples::<C, BIG_ENDIAN, _>(&pixels[start..end], mask.map(|m| &m[start..end]), bins, counts);
    });
    for counts in partials.chunks_exact(histogram.len()) {
        for (total, &count) in histogram.iter_mut().zip(counts) {
            *total += u64::from(count);
        }
    }
    histogram
}

fn count_samples<const C: usize, const BIG_ENDIAN: bool, T: std::ops::AddAssign + From<u8>>(
    pixels: &[[[u8; 2]; C]], mask: Option<&[u8]>, bins: usize, histogram: &mut [T],
) {
    let mut add = |pixel: &[[u8; 2]; C]| {
        for (channel, &sample) in pixel.iter().enumerate() {
            let value = if BIG_ENDIAN { u16::from_be_bytes(sample) } else { u16::from_le_bytes(sample) };
            histogram[channel * bins + usize::from(value)] += T::from(1);
        }
    };
    if let Some(mask) = mask {
        for (pixel, &selected) in pixels.iter().zip(mask) {
            if selected != 0 {
                add(pixel);
            }
        }
    } else {
        pixels.iter().for_each(add);
    }
}

fn sample_bands(histogram: &[u64], bins: usize) -> PyResult<std::slice::ChunksExact<'_, u64>> {
    if !matches!(bins, 256 | 1024 | 4096 | 65536) || !histogram.len().is_multiple_of(bins) {
        if bins == 256 {
            return Err(PyValueError::new_err("histogram must contain 256 bins per band"));
        }
        return Err(PyValueError::new_err("histogram has wrong number of bins per band"));
    }
    Ok(histogram.chunks_exact(bins))
}

fn bands(histogram: &[u64]) -> PyResult<&[[u64; 256]]> {
    let (bands, remainder) = histogram.as_chunks::<256>();
    if !remainder.is_empty() {
        return Err(PyValueError::new_err("histogram must contain 256 bins per band"));
    }
    Ok(bands)
}

fn list_count(histogram: &Bound<'_, PyList>, index: usize) -> PyResult<u64> {
    histogram.get_item(index)?.extract()
}

fn exact_bands<T: Copy>(histogram: &Bound<'_, PyList>, initial: T, update: impl Fn(&mut T, u8, u64)) -> PyResult<Option<Vec<T>>> {
    pyo3::sync::critical_section::with_critical_section(histogram, || {
        let length = histogram.len();
        if !length.is_multiple_of(256) {
            return Err(PyValueError::new_err("histogram must contain 256 bins per band"));
        }
        let mut result = Vec::with_capacity(length / 256);
        for band in 0..length / 256 {
            let mut value = initial;
            for bin in 0..256 {
                // SAFETY: the list is locked and the index is in bounds. Exact
                // integer conversion cannot invoke Python or release the lock
                // on success; errors exit without accessing the list again.
                let count = unsafe {
                    let value = pyo3::ffi::PyList_GET_ITEM(histogram.as_ptr(), (band * 256 + bin) as pyo3::ffi::Py_ssize_t);
                    if pyo3::ffi::PyLong_CheckExact(value) == 0 {
                        return Ok(None);
                    }
                    let count = pyo3::ffi::PyLong_AsUnsignedLongLong(value);
                    if count == u64::MAX && !pyo3::ffi::PyErr_Occurred().is_null() {
                        return Err(PyErr::fetch(histogram.py()));
                    }
                    count
                };
                update(&mut value, bin as u8, count);
            }
            result.push(value);
        }
        Ok(Some(result))
    })
}

#[pyfunction]
#[pyo3(signature = (histogram, bins=256))]
fn stat_count(histogram: &Bound<'_, PyAny>, bins: usize) -> PyResult<Vec<u128>> {
    if let Ok(native) = histogram.extract::<PyRef<'_, StatHistogram>>() {
        return Ok(sample_bands(&native.values, bins)?.map(blanket_core::pixels::histogram_count).collect());
    }
    let histogram = histogram.cast::<PyList>()?;
    if bins != 256 {
        let values = histogram.extract::<Vec<u64>>()?;
        return Ok(sample_bands(&values, bins)?.map(blanket_core::pixels::histogram_count).collect());
    }
    if !histogram.is_exact_instance_of::<PyList>() {
        let values = histogram.extract::<Vec<u64>>()?;
        return Ok(bands(&values)?.iter().map(|band| blanket_core::pixels::histogram_count(band)).collect());
    }
    if let Some(counts) = exact_bands(histogram, 0_u128, |total, _, count| *total += u128::from(count))? {
        return Ok(counts);
    }
    if !histogram.len().is_multiple_of(256) {
        return Err(PyValueError::new_err("histogram must contain 256 bins per band"));
    }
    let mut counts = vec![0_u128; histogram.len() / 256];
    // Access list entries directly: materializing a Vec through Python's
    // iterator costs more than these small reductions themselves.
    for (i, count) in counts.iter_mut().enumerate() {
        for bin in 0..256 {
            *count += u128::from(list_count(histogram, i * 256 + bin)?);
        }
    }
    Ok(counts)
}

#[pyfunction]
#[pyo3(signature = (histogram, bins=256))]
fn stat_extrema<'py>(histogram: &Bound<'py, PyAny>, bins: usize) -> PyResult<Bound<'py, PyList>> {
    if let Ok(native) = histogram.extract::<PyRef<'_, StatHistogram>>() {
        return PyList::new(
            histogram.py(),
            sample_bands(&native.values, bins)?.map(|band| blanket_core::pixels::histogram_bounds(band).unwrap_or((bins - 1, 0))),
        );
    }
    let histogram = histogram.cast::<PyList>()?;
    if bins != 256 {
        let values = histogram.extract::<Vec<u64>>()?;
        return PyList::new(
            histogram.py(),
            sample_bands(&values, bins)?.map(|band| blanket_core::pixels::histogram_bounds(band).unwrap_or((bins - 1, 0))),
        );
    }
    if !histogram.is_exact_instance_of::<PyList>() {
        let values = histogram.extract::<Vec<u64>>()?;
        return PyList::new(
            histogram.py(),
            bands(&values)?.iter().map(|band| {
                let (a, b) = blanket_core::pixels::histogram_bounds(band).unwrap_or((255, 0));
                (a as u8, b as u8)
            }),
        );
    }
    if let Some(result) = exact_bands(histogram, (255_u8, 0_u8), |(minimum, maximum), bin, count| {
        if count != 0 {
            *minimum = (*minimum).min(bin);
            *maximum = bin;
        }
    })? {
        return PyList::new(histogram.py(), result);
    }
    if !histogram.len().is_multiple_of(256) {
        return Err(PyValueError::new_err("histogram must contain 256 bins per band"));
    }
    let result = PyList::empty(histogram.py());
    for i in 0..histogram.len() / 256 {
        let mut counts = [0; 256];
        // Validate the full band before finding its occupied endpoints.
        for (bin, count) in counts.iter_mut().enumerate() {
            *count = list_count(histogram, i * 256 + bin)?;
        }
        let (minimum, maximum) = blanket_core::pixels::histogram_bounds(&counts).unwrap_or((255, 0));
        result.append((minimum as u8, maximum as u8))?;
    }
    Ok(result)
}

fn occupied_blocks(histogram: &[u64]) -> std::ops::Range<usize> {
    if histogram.len() <= 256 {
        return 0..histogram.len() / 8 * 8;
    }
    match blanket_core::pixels::histogram_bounds(histogram) {
        Some((first, last)) => first / 8 * 8..(last + 1).next_multiple_of(8).min(histogram.len() / 8 * 8),
        None => 0..0,
    }
}

fn weighted_sum(histogram: &[u64], squared: bool) -> f64 {
    let mut result = 0.0;
    let end = if histogram.len() > 256 { histogram.len() / 8 * 8 } else { 0 };
    let blocks = if end == 0 { 0..0 } else { occupied_blocks(histogram) };
    for i in blocks.step_by(8) {
        let counts = Simd::<u64, 8>::from_slice(&histogram[i..]);
        let indices = Simd::<u64, 8>::from_array(std::array::from_fn(|lane| (i + lane) as u64));
        if !squared && counts.simd_gt(Simd::splat(u64::MAX / 65535)).any() {
            for (lane, &count) in histogram[i..i + 8].iter().enumerate() {
                result += ((i + lane) as u128 * u128::from(count)) as f64;
            }
        } else {
            let terms = if squared { (indices * indices).cast::<f64>() * counts.cast::<f64>() } else { (indices * counts).cast::<f64>() };
            for term in terms.to_array() {
                result += term;
            }
        }
    }
    for (i, &count) in histogram[end..].iter().enumerate() {
        let value = end + i;
        // Match Pillow's accumulation order and conversion to floating point.
        result += if squared { (value * value) as f64 * count as f64 } else { (value as u128 * u128::from(count)) as f64 };
    }
    result
}

#[pyfunction]
#[pyo3(signature = (histogram, squared, bins=256))]
fn stat_sum(py: Python<'_>, histogram: Histogram<'_>, squared: bool, bins: usize) -> PyResult<Py<PyAny>> {
    let bands = sample_bands(histogram.as_ref(), bins)?;
    if bins == 256 {
        let sums: Vec<u128> = py.detach(|| {
            bands
                .map(|band| {
                    band.iter()
                        .enumerate()
                        .map(|(i, &count)| {
                            let weight = if squared { i * i } else { i };
                            weight as u128 * u128::from(count)
                        })
                        .sum()
                })
                .collect()
        });
        return Ok(sums.into_pyobject(py)?.into_any().unbind());
    }
    let sums: Vec<f64> = py.detach(|| bands.map(|band| weighted_sum(band, squared)).collect());
    Ok(sums.into_pyobject(py)?.into_any().unbind())
}

fn median(histogram: &[u64], count: u128) -> u16 {
    let mut cumulative = 0_u128;
    for (index, block) in histogram.chunks(256).enumerate() {
        if histogram.len() > 256 {
            let next = cumulative + blanket_core::pixels::histogram_count(block);
            if next <= count / 2 {
                cumulative = next;
                continue;
            }
        }
        for (value, &frequency) in block.iter().enumerate() {
            cumulative += u128::from(frequency);
            if cumulative > count / 2 {
                return (index * 256 + value) as u16;
            }
        }
    }
    // Select the upper middle sample, or the sample maximum for empty bands.
    (histogram.len() - 1) as u16
}

#[pyfunction]
#[pyo3(signature = (histogram, counts, bins=256))]
fn stat_median(py: Python<'_>, histogram: Histogram<'_>, counts: Vec<u128>, bins: usize) -> PyResult<Vec<u16>> {
    let bands = sample_bands(histogram.as_ref(), bins)?;
    if bands.len() != counts.len() {
        return Err(PyValueError::new_err("band counts do not match histogram"));
    }
    // PyO3 converts Vec<u8> to bytes, while the public API requires a list.
    Ok(py.detach(|| bands.zip(counts).map(|(band, count)| median(band, count)).collect()))
}

#[pyfunction]
fn stat_variance(py: Python<'_>, histogram: Histogram<'_>, counts: Vec<u128>, sums: Vec<f64>, bins: usize) -> PyResult<Vec<f64>> {
    let bands = sample_bands(histogram.as_ref(), bins)?;
    if bands.len() != counts.len() || bands.len() != sums.len() {
        return Err(PyValueError::new_err("statistics have different band counts"));
    }
    Ok(py.detach(|| {
        bands
            .zip(counts)
            .zip(sums)
            .map(|((band, count), sum)| {
                if count == 0 {
                    return 0.0;
                }
                let mean = sum / count as f64;
                centered_sum(band, mean) / count as f64
            })
            .collect()
    }))
}

fn centered_sum(histogram: &[u64], mean: f64) -> f64 {
    let end = histogram.len() / 8 * 8;
    let mut sum = 0.0;
    for i in occupied_blocks(histogram).step_by(8) {
        let counts = Simd::<u64, 8>::from_slice(&histogram[i..]);
        let positions = Simd::<f64, 8>::from_array(std::array::from_fn(|lane| (i + lane) as f64));
        let difference = positions - Simd::splat(mean);
        let terms = (difference * difference * counts.cast::<f64>()).to_array();
        for (lane, term) in terms.into_iter().enumerate() {
            if histogram[i + lane] != 0 {
                sum += term;
            }
        }
    }
    for (i, &frequency) in histogram[end..].iter().enumerate() {
        if frequency != 0 {
            sum += ((end + i) as f64 - mean).powi(2) * frequency as f64;
        }
    }
    sum
}

/// Normalize sums (or squared sums) by count, optionally subtracting the mean
/// contribution first to compute population variance in Pillow's order.
#[pyfunction]
#[pyo3(signature = (values, counts, sums=None))]
fn stat_normalize(values: Vec<Bound<'_, PyAny>>, counts: Vec<u128>, sums: Option<Vec<Bound<'_, PyAny>>>) -> PyResult<Vec<f64>> {
    if values.len() != counts.len() || sums.as_ref().is_some_and(|sums| sums.len() != values.len()) {
        return Err(PyValueError::new_err("statistics have different band counts"));
    }
    values
        .iter()
        .zip(&counts)
        .enumerate()
        .map(|(i, (value, &count))| {
            if count == 0 {
                Ok(0.0)
            } else if let Some(sums) = &sums {
                let contribution = sums[i].call_method1("__pow__", (2,))?.call_method1("__truediv__", (count,))?.extract::<f64>()?;
                Ok((value.extract::<f64>()? - contribution) / count as f64)
            } else {
                value.call_method1("__truediv__", (count,))?.extract::<f64>()
            }
        })
        .collect()
}

#[pyfunction]
fn stat_sqrt(py: Python<'_>, values: Vec<f64>) -> PyResult<Vec<f64>> {
    py.detach(|| {
        values.into_iter().map(|value| if value < 0.0 { Err(PyValueError::new_err("math domain error")) } else { Ok(value.sqrt()) }).collect()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn high_depth_histograms_match_serial_counts_across_partitions() {
        fn check<const C: usize, const BIG: bool>(bins: usize) {
            let length = 524_301;
            let mut bytes = vec![0x7f];
            for i in 0..length * C {
                let sample = ((i * 73 + i / 11) % bins) as u16;
                bytes.extend(if BIG { sample.to_be_bytes() } else { sample.to_le_bytes() });
            }
            let mask: Vec<_> = (0..length).map(|i| (i % 3) as u8).collect();
            for selected in [None, Some(mask.as_slice())] {
                let mut expected = vec![0_u64; bins * C];
                for i in 0..length * C {
                    if selected.is_none_or(|m| m[i / C] != 0) {
                        expected[(i % C) * bins + (i * 73 + i / 11) % bins] += 1;
                    }
                }
                assert_eq!(sample_counts::<C, BIG>(&bytes[1..], selected, bins), expected);
            }
        }
        check::<1, true>(65536);
        check::<3, false>(1024);
        check::<4, false>(4096);
        check::<4, false>(65536);
    }

    #[test]
    fn median_uses_upper_middle_and_empty_sentinel() {
        let mut histogram = [0; 256];
        assert_eq!(median(&histogram, 0), 255);
        histogram[10] = 2;
        histogram[200] = 2;
        assert_eq!(median(&histogram, 4), 200);
        histogram[10] += 1;
        assert_eq!(median(&histogram, 5), 10);
    }

    #[test]
    fn wide_median_crosses_blocks_without_wrapping() {
        let mut values = vec![0; 65536];
        for i in [0, 8, 255, 256, 257, 65535] {
            values[i] = u64::MAX;
        }
        assert_eq!(median(&values, 6 * u128::from(u64::MAX)), 256);
        assert_eq!(median(&values, 12 * u128::from(u64::MAX)), 65535);
    }

    #[test]
    fn weighted_sums_do_not_overflow_integer_intermediates() {
        let mut histogram = [0; 256];
        histogram[255] = u64::MAX;
        assert_eq!(weighted_sum(&histogram, false), (255 * u128::from(u64::MAX)) as f64);
        assert_eq!(weighted_sum(&histogram, true), 65025.0 * u64::MAX as f64);
    }

    #[test]
    fn high_depth_moments_preserve_scalar_accumulation_and_large_counts() {
        for count in [1024, 4096, 65536] {
            let mut backing: Vec<_> = (0..count + 1).map(|i| (i as u64 * 719) % 10001).collect();
            for i in [1, count / 2, count] {
                backing[i] = u64::MAX;
            }
            let histogram = &backing[1..];
            let mut sum = 0.0;
            let mut sum2 = 0.0;
            let mut variance = 0.0;
            let mean = 619.25;
            for (value, &frequency) in histogram.iter().enumerate() {
                sum += (value as u128 * u128::from(frequency)) as f64;
                sum2 += (value * value) as f64 * frequency as f64;
                if frequency != 0 {
                    variance += (value as f64 - mean).powi(2) * frequency as f64;
                }
            }
            assert_eq!(weighted_sum(histogram, false), sum);
            assert_eq!(weighted_sum(histogram, true), sum2);
            assert_eq!(centered_sum(histogram, mean), variance);
        }
    }
}
