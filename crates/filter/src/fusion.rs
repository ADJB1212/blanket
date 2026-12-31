use std::simd::StdFloat;
use std::simd::num::SimdFloat;

use blanket_core::Image;
use blanket_core::buffers::{copy, output, reserved};
use blanket_core::parallel::{CHUNK_PIXELS, chunks_mut_above, min_parallel_bytes};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::simd::{F64, LANES, bands, exp_negative, pixels};
use crate::working::{Color, Grid, Raster, luma, mean, update_sum, zeros};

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
    let rows = (CHUNK_PIXELS / target.width).max(1);
    let chunk_size = rows * target.width;
    chunks_mut_above(&mut horizontal, chunk_size, min_parallel_bytes(), |chunk, pixels| {
        for (y, row) in pixels.chunks_exact_mut(target.width).enumerate() {
            let start = (chunk * rows + y) * grid.width;
            let input = &source[start..start + grid.width];
            for (output, &(indices, weights)) in row.iter_mut().zip(&columns) {
                for (x, weight) in indices.into_iter().zip(weights) {
                    for (value, sample) in output.iter_mut().zip(input[x]) {
                        *value += sample * weight;
                    }
                }
            }
        }
    });
    chunks_mut_above(&mut result, chunk_size, min_parallel_bytes(), |chunk, pixels| {
        for (y, row) in pixels.chunks_exact_mut(target.width).enumerate() {
            let (indices, weights) = taps(chunk * rows + y, grid.height);
            let output = row.as_flattened_mut();
            for (y, weight) in indices.into_iter().zip(weights) {
                let start = y * target.width;
                let input = horizontal[start..start + target.width].as_flattened();
                let (outputs, tail) = output.as_chunks_mut::<LANES>();
                let (inputs, last) = input.as_chunks::<LANES>();
                for (output, &input) in outputs.iter_mut().zip(inputs) {
                    *output = (F64::from_array(*output) + F64::from_array(input) * F64::splat(weight)).to_array();
                }
                for (output, &input) in tail.iter_mut().zip(last) {
                    *output += input * weight;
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

fn power(value: F64, exponent: f64) -> F64 {
    match exponent {
        0.0 => F64::splat(1.0),
        1.0 => value,
        _ => F64::from_array(value.to_array().map(|v| v.powf(exponent))),
    }
}

impl Blend {
    fn vector_weights(self, horizontal: F64, vertical: F64, pixels: &[Color; LANES], channels: usize) -> F64 {
        match self {
            Self::Focus(_) => horizontal.abs() + vertical.abs(),
            Self::Exposure([contrast, saturation, exposure]) => {
                let [r, g, b] = bands(pixels);
                let middle = F64::splat(0.5);
                let (dr, dg, db) = (r - middle, g - middle, b - middle);
                let mut exposures = dr * dr;
                let minimum = F64::splat(1e-12);
                let mut chroma = F64::splat(1.0);
                if channels == 3 {
                    exposures += dg * dg;
                    exposures += db * db;
                    if saturation != 0.0 {
                        let average = (r + g + b) / F64::splat(3.0);
                        let (r, g, b) = (r - average, g - average, b - average);
                        let deviation = ((r * r + g * g + b * b) / F64::splat(3.0)).sqrt();
                        chroma = power(deviation.simd_max(minimum), saturation);
                    }
                }
                let well_exposed =
                    if exposure == 0.0 { F64::splat(1.0) } else { power(exp_negative(-exposures / F64::splat(2.0 * 0.2_f64.powi(2))), exposure) };
                power((horizontal + vertical).abs().simd_max(minimum), contrast) * chroma * well_exposed
            }
        }
    }

    fn scalar_weight(self, horizontal: f64, vertical: f64, color: &[f64]) -> f64 {
        match self {
            Self::Focus(_) => horizontal.abs() + vertical.abs(),
            Self::Exposure([contrast, saturation, exposure]) => {
                let average = color.iter().sum::<f64>() / color.len() as f64;
                let deviation = (color.iter().map(|v| (v - average).powi(2)).sum::<f64>() / color.len() as f64).sqrt();
                let well_exposed = (-color.iter().map(|v| (v - 0.5).powi(2)).sum::<f64>() / (2.0 * 0.2_f64.powi(2))).exp();
                (horizontal + vertical).abs().max(1e-12).powf(contrast)
                    * (if color.len() == 1 { 1.0 } else { deviation.max(1e-12) }).powf(saturation)
                    * well_exposed.powf(exposure)
            }
        }
    }

    fn weights(self, grid: Grid, pixels: &[Color], channels: usize) -> PyResult<Vec<[f64; 1]>> {
        let mut gray = reserved(grid.len())?;
        let (blocks, tail) = pixels.as_chunks::<LANES>();
        for block in blocks {
            let [r, g, b] = bands(block);
            let luminance = if channels == 1 { r } else { r * F64::splat(0.299) + g * F64::splat(0.587) + b * F64::splat(0.114) };
            gray.extend_from_slice(&luminance.to_array());
        }
        gray.extend(tail.iter().map(|&color| luma(color, channels)));
        let mut weights: Vec<[f64; 1]> = zeros(grid.len())?;
        let width = grid.width;
        let rows = (CHUNK_PIXELS / width).max(1);
        chunks_mut_above(&mut weights, rows * width, min_parallel_bytes(), |chunk, weights| {
            for (y, output) in weights.chunks_exact_mut(width).enumerate() {
                let y = chunk * rows + y;
                let start = y * width;
                let row = &gray[start..start + width];
                let above = &gray[y.saturating_sub(1) * width..];
                let below = &gray[(y + 1).min(grid.height - 1) * width..];
                let scalar = |x: usize| {
                    let center = 2.0 * row[x];
                    let horizontal = center - row[x.saturating_sub(1)] - row[(x + 1).min(width - 1)];
                    let vertical = center - above[x] - below[x];
                    self.scalar_weight(horizontal, vertical, &pixels[start + x][..channels])
                };
                output[0][0] = scalar(0);
                let mut x = 1;
                while x + LANES < width {
                    let center = F64::from_slice(&row[x..]) * F64::splat(2.0);
                    let horizontal = center - F64::from_slice(&row[x - 1..]) - F64::from_slice(&row[x + 1..]);
                    let vertical = center - F64::from_slice(&above[x..]) - F64::from_slice(&below[x..]);
                    let samples = pixels[start + x..].first_chunk().unwrap();
                    let out = self.vector_weights(horizontal, vertical, samples, channels);
                    out.copy_to_slice(output[x..x + LANES].as_flattened_mut());
                    x += LANES;
                }
                for (j, [weight]) in output[x..].iter_mut().enumerate() {
                    *weight = scalar(x + j);
                }
            }
        });
        if let Self::Focus(radius) = self {
            if radius > 0 {
                mean(grid, &mut weights, radius)?;
            }
            let (blocks, tail) = weights.as_flattened_mut().as_chunks_mut::<LANES>();
            for block in blocks {
                let value = F64::from_array(*block) + F64::splat(1e-4);
                let square = value * value;
                *block = (square * square).to_array();
            }
            for value in tail {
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
        chunks_mut_above(&mut result, CHUNK_PIXELS, min_parallel_bytes(), |chunk, colors| {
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
        chunks_mut_above(&mut levels[level].1, CHUNK_PIXELS, min_parallel_bytes(), |chunk, output| {
            let start = chunk * CHUNK_PIXELS;
            let (blocks, tail) = output.as_chunks_mut::<LANES>();
            for (j, block) in blocks.iter_mut().enumerate() {
                let i = start + j * LANES;
                let current = bands(block);
                let high = bands(colors[i..].first_chunk().unwrap());
                let low = expanded.get(i..).and_then(<[_]>::first_chunk).map_or([F64::splat(0.0); 3], bands);
                let w = F64::from_slice(weights.as_flattened().get(i..).unwrap());
                *block = pixels(std::array::from_fn(|c| current[c] + (high[c] - low[c]) * w));
            }
            for (j, output) in tail.iter_mut().enumerate() {
                let i = start + blocks.len() * LANES + j;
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
        reference.validate()?;
        return output(first, first.size(), copy(first.raw_data()?)?);
    }
    let overlap = Overlap::new(reference.grid, offsets)?;
    let mut totals: Vec<[f64; 1]> = zeros(overlap.grid.len())?;
    for (&image, &offset) in images.iter().zip(offsets) {
        let colors = overlap.read(&Raster::new(image)?, offset)?;
        let weights = blend.weights(overlap.grid, &colors, reference.colors)?;
        update_sum::<false>(totals.as_flattened_mut(), weights.as_flattened());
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
        let (blocks, tail) = weights.as_flattened_mut().as_chunks_mut::<LANES>();
        let (divisors, last) = totals.as_flattened().as_chunks::<LANES>();
        for (weight, &total) in blocks.iter_mut().zip(divisors) {
            *weight = (F64::from_array(*weight) / F64::from_array(total)).to_array();
        }
        for (weight, &total) in tail.iter_mut().zip(last) {
            *weight /= total;
        }
        add_pyramid(&mut pyramid, colors, weights)?;
    }
    let (mut grid, mut colors) = pyramid.pop().expect("at least one level");
    while let Some((target, mut laplacian)) = pyramid.pop() {
        let expanded = resample(&colors, grid, target, expand_taps)?;
        update_sum::<false>(laplacian.as_flattened_mut(), expanded.as_flattened());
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
