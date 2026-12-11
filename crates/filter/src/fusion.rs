use blanket_core::Image;
use blanket_core::buffers::{copy, output, reserved};
use blanket_core::parallel::{CHUNK_PIXELS, MIN_PARALLEL_BYTES, chunks_mut_above};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::working::{Color, Grid, Raster, luma, mean, zeros};

const GAUSSIAN: [f64; 5] = [1.0 / 16.0, 4.0 / 16.0, 6.0 / 16.0, 4.0 / 16.0, 1.0 / 16.0];

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(filter_focus_stack, module)?)?;
    module.add_function(wrap_pyfunction!(filter_exposure_fusion, module)?)
}

type AxisFilter = fn(usize, usize) -> ([usize; 5], [f64; 5]);

fn reduce_taps(index: usize, len: usize) -> ([usize; 5], [f64; 5]) {
    let center = 2 * index;
    (std::array::from_fn(|tap| (center + tap).saturating_sub(2).min(len - 1)), GAUSSIAN)
}

fn expand_taps(index: usize, len: usize) -> ([usize; 5], [f64; 5]) {
    let center = index / 2;
    let next = (center + 1).min(len - 1);
    if index.is_multiple_of(2) {
        ([center.saturating_sub(1), center, next, next, next], [0.125, 0.75, 0.125, 0.0, 0.0])
    } else {
        ([center, next, next, next, next], [0.5, 0.5, 0.0, 0.0, 0.0])
    }
}

fn resample<const N: usize>(source: &[[f64; N]], grid: Grid, target: Grid, taps: AxisFilter) -> PyResult<Vec<[f64; N]>>
where [f64; N]: Default {
    let mut horizontal: Vec<[f64; N]> = zeros(target.width * grid.height)?;
    let mut result: Vec<[f64; N]> = zeros(target.len())?;
    let mut columns = reserved(target.width)?;
    columns.extend((0..target.width).map(|x| taps(x, grid.width)));
    chunks_mut_above(&mut horizontal, CHUNK_PIXELS, MIN_PARALLEL_BYTES, |chunk, pixels| {
        for (j, output) in pixels.iter_mut().enumerate() {
            let i = chunk * CHUNK_PIXELS + j;
            let (x, row) = (i % target.width, i / target.width * grid.width);
            let (indices, weights) = columns[x];
            for (x, weight) in indices.into_iter().zip(weights) {
                for (value, sample) in output.iter_mut().zip(source[row + x]) {
                    *value += sample * weight;
                }
            }
        }
    });
    chunks_mut_above(&mut result, CHUNK_PIXELS, MIN_PARALLEL_BYTES, |chunk, pixels| {
        for (j, output) in pixels.iter_mut().enumerate() {
            let (x, y) = target.xy(chunk * CHUNK_PIXELS + j);
            let (indices, weights) = taps(y, grid.height);
            for (y, weight) in indices.into_iter().zip(weights) {
                for (value, sample) in output.iter_mut().zip(horizontal[target.index(x, y)]) {
                    *value += sample * weight;
                }
            }
        }
    });
    Ok(result)
}

#[derive(Clone, Copy)]
enum Blend {
    Focus(usize),
    Exposure([f64; 3]),
}

impl Blend {
    fn weights(self, grid: Grid, pixels: &[Color], channels: usize) -> PyResult<Vec<[f64; 1]>> {
        let mut gray = reserved(grid.len())?;
        gray.extend(pixels.iter().map(|&color| luma(color, channels)));
        let mut weights = zeros(grid.len())?;
        chunks_mut_above(&mut weights, CHUNK_PIXELS, MIN_PARALLEL_BYTES, |chunk, weights| {
            for (j, weight) in weights.iter_mut().enumerate() {
                let i = chunk * CHUNK_PIXELS + j;
                let (x, y) = grid.xy(i);
                let horizontal = 2.0 * gray[i] - gray[grid.index(x.saturating_sub(1), y)] - gray[grid.index((x + 1).min(grid.width - 1), y)];
                let vertical = 2.0 * gray[i] - gray[grid.index(x, y.saturating_sub(1))] - gray[grid.index(x, (y + 1).min(grid.height - 1))];
                *weight = [match self {
                    Self::Focus(_) => horizontal.abs() + vertical.abs(),
                    Self::Exposure([contrast, saturation, exposure]) => {
                        let color = &pixels[i][..channels];
                        let average = color.iter().sum::<f64>() / channels as f64;
                        let deviation = (color.iter().map(|v| (v - average).powi(2)).sum::<f64>() / channels as f64).sqrt();
                        let well_exposed = (-color.iter().map(|v| (v - 0.5).powi(2)).sum::<f64>() / (2.0 * 0.2_f64.powi(2))).exp();
                        ((horizontal + vertical).abs().max(1e-12)).powf(contrast)
                            * (if channels == 1 { 1.0 } else { deviation.max(1e-12) }).powf(saturation)
                            * well_exposed.powf(exposure)
                    }
                }];
            }
        });
        if let Self::Focus(radius) = self {
            if radius > 0 {
                mean(grid, &mut weights, radius)?;
            }
            for [value] in &mut weights {
                *value = (*value + 1e-4).powi(4);
            }
        }
        Ok(weights)
    }
}

#[derive(Clone, Copy)]
struct Overlap {
    grid: Grid,
    origin: (usize, usize),
}

impl Overlap {
    fn new(grid: Grid, offsets: &[(f64, f64)]) -> PyResult<Self> {
        let (mut left, mut top) = (0.0_f64, 0.0_f64);
        let (mut right, mut bottom) = ((grid.width - 1) as f64, (grid.height - 1) as f64);
        for &(dx, dy) in offsets {
            if !dx.is_finite() || !dy.is_finite() {
                return Err(PyValueError::new_err("bracket alignment shifts must be finite"));
            }
            left = left.max(dx.ceil());
            top = top.max(dy.ceil());
            right = right.min((grid.width as f64 - 1.0 + dx).floor());
            bottom = bottom.min((grid.height as f64 - 1.0 + dy).floor());
        }
        if left > right || top > bottom {
            return Err(PyValueError::new_err("aligned frames have no common overlap"));
        }
        Ok(Self { grid: Grid { width: (right - left + 1.0) as usize, height: (bottom - top + 1.0) as usize }, origin: (left as usize, top as usize) })
    }

    fn read(self, source: &Raster<'_>, (dx, dy): (f64, f64)) -> PyResult<Vec<Color>> {
        let pixels = source.read()?;
        if self.grid == source.grid && dx == 0.0 && dy == 0.0 {
            return Ok(pixels);
        }
        let mut result = zeros(self.grid.len())?;
        chunks_mut_above(&mut result, CHUNK_PIXELS, MIN_PARALLEL_BYTES, |chunk, colors| {
            for (j, output) in colors.iter_mut().enumerate() {
                let (x, y) = self.grid.xy(chunk * CHUNK_PIXELS + j);
                *output = source.grid.bilinear((x + self.origin.0) as f64 - dx, (y + self.origin.1) as f64 - dy, |i| pixels[i]);
            }
        });
        Ok(result)
    }
}

fn add_pyramid(levels: &mut [(Grid, Vec<Color>)], mut colors: Vec<Color>, mut weights: Vec<[f64; 1]>) -> PyResult<()> {
    for level in 0..levels.len() {
        let grid = levels[level].0;
        let next = levels.get(level + 1).map(|(next, _)| *next);
        let (reduced, expanded) = if let Some(next) = next {
            let reduced = resample(&colors, grid, next, reduce_taps)?;
            let expanded = resample(&reduced, next, grid, expand_taps)?;
            (reduced, expanded)
        } else {
            (Vec::new(), Vec::new())
        };
        chunks_mut_above(&mut levels[level].1, CHUNK_PIXELS, MIN_PARALLEL_BYTES, |chunk, output| {
            for (j, output) in output.iter_mut().enumerate() {
                let i = chunk * CHUNK_PIXELS + j;
                let low = expanded.get(i).copied().unwrap_or([0.0; 3]);
                for ((value, high), low) in output.iter_mut().zip(colors[i]).zip(low) {
                    *value += (high - low) * weights[i][0];
                }
            }
        });
        let Some(next) = next else { break };
        colors = reduced;
        weights = resample(&weights, grid, next, reduce_taps)?;
    }
    Ok(())
}

fn fuse(images: &[&Image], offsets: &[(f64, f64)], levels: Option<usize>, blend: Blend) -> PyResult<Image> {
    let Some(&first) = images.first() else {
        return Err(PyValueError::new_err("the bracket must contain at least one image"));
    };
    if images.iter().any(|image| image.size() != first.size() || image.pixel_mode() != first.pixel_mode() || image.bit_depth() != first.bit_depth()) {
        return Err(PyValueError::new_err("bracket frames must have the same size, mode, and bit depth"));
    }
    if offsets.len() != images.len() || offsets[0] != (0.0, 0.0) || levels == Some(0) {
        return Err(PyValueError::new_err("one shift per frame, a zero reference shift, and positive levels are required"));
    }
    let reference = Raster::new(first)?;
    if images.len() == 1 {
        reference.read()?;
        return output(first, first.size(), copy(first.raw_data()?)?);
    }
    let overlap = Overlap::new(reference.grid, offsets)?;
    let mut totals: Vec<[f64; 1]> = zeros(overlap.grid.len())?;
    for (&image, &offset) in images.iter().zip(offsets) {
        let colors = overlap.read(&Raster::new(image)?, offset)?;
        let weights = blend.weights(overlap.grid, &colors, reference.colors)?;
        for ([total], [weight]) in totals.iter_mut().zip(&weights) {
            *total += weight;
        }
    }
    let mut pyramid = Vec::new();
    let mut grid = overlap.grid;
    loop {
        pyramid.push((grid, zeros(grid.len())?));
        if grid.len() == 1 || levels == Some(pyramid.len()) {
            break;
        }
        grid = Grid { width: grid.width.div_ceil(2), height: grid.height.div_ceil(2) };
    }
    for (&image, &offset) in images.iter().zip(offsets) {
        let colors = overlap.read(&Raster::new(image)?, offset)?;
        let mut weights = blend.weights(overlap.grid, &colors, reference.colors)?;
        for ([weight], [total]) in weights.iter_mut().zip(&totals) {
            *weight /= total;
        }
        add_pyramid(&mut pyramid, colors, weights)?;
    }
    let (mut grid, mut colors) = pyramid.pop().expect("at least one level");
    while let Some((target, mut laplacian)) = pyramid.pop() {
        let expanded = resample(&colors, grid, target, expand_taps)?;
        for (pixel, coarse) in laplacian.iter_mut().zip(expanded) {
            for (value, coarse) in pixel.iter_mut().zip(coarse) {
                *value += coarse;
            }
        }
        (grid, colors) = (target, laplacian);
    }
    reference.write_region((grid.width as u32, grid.height as u32), &colors, Some(overlap.origin))
}

#[pyfunction]
fn filter_focus_stack(
    py: Python<'_>, images: Vec<PyRef<'_, Image>>, offsets: Vec<(f64, f64)>, focus_radius: i64, levels: Option<usize>,
) -> PyResult<Image> {
    let radius = usize::try_from(focus_radius).map_err(|_| PyValueError::new_err("focus_radius must be nonnegative"))?;
    let images: Vec<&Image> = images.iter().map(|image| &**image).collect();
    py.detach(|| fuse(&images, &offsets, levels, Blend::Focus(radius)))
}

#[pyfunction]
fn filter_exposure_fusion(py: Python<'_>, images: Vec<PyRef<'_, Image>>, weights: [f64; 3], levels: Option<usize>) -> PyResult<Image> {
    if weights.iter().any(|weight| !(0.0..=8.0).contains(weight)) {
        return Err(PyValueError::new_err("exposure fusion weight exponents must be in [0, 8]"));
    }
    let images: Vec<&Image> = images.iter().map(|image| &**image).collect();
    let offsets = vec![(0.0, 0.0); images.len()];
    py.detach(|| fuse(&images, &offsets, levels, Blend::Exposure(weights)))
}
