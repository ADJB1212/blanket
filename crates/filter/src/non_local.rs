use std::simd::StdFloat;
use std::simd::num::SimdFloat;

use blanket_core::Image;
use blanket_core::buffers::{copy, output, reserved};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::simd::{F64, LANES, bands, exp_negative, pixels};
use crate::working::{Color, Grid, Raster, box_mean, luma, zeros};

const MAX_PATCH_RADIUS: i32 = 16;
const MAX_SEARCH_RADIUS: i32 = 32;
const MAX_PATCH_WORK: usize = 500_000_000;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(filter_non_local_means, module)?)
}

fn reflected(index: isize, len: usize) -> usize {
    let period = 2 * len as isize;
    let index = index.rem_euclid(period);
    index.min(period - 1 - index) as usize
}

fn squared_distance(a: Color, b: Color) -> [f64; 2] {
    let [y, cb, cr] = std::array::from_fn(|i| a[i] - b[i]);
    [y * y, (cb * cb + cr * cr) * 0.5]
}

fn weight(distance: f64, strength: f64) -> f64 {
    if strength == 0.0 { 0.0 } else { (-(distance.max(0.0).sqrt() / strength).powi(2)).exp() }
}

fn distance_row(output: &mut [[f64; 2]], a: &[Color], b: &[Color], columns: &[(usize, usize)], start: usize, end: usize) {
    let (head, interior) = output.split_at_mut(start);
    let (interior, tail) = interior.split_at_mut(end - start);
    let mut x = start;
    let (blocks, last) = interior.as_chunks_mut::<LANES>();
    for block in blocks {
        let (a_start, b_start) = columns[x];
        let left = bands(a[a_start..].first_chunk().unwrap());
        let right = bands(b[b_start..].first_chunk().unwrap());
        let [y, cb, cr]: [F64; 3] = std::array::from_fn(|c| left[c] - right[c]);
        *block = pixels([y * y, (cb * cb + cr * cr) * F64::splat(0.5)]);
        x += LANES;
    }
    for (output, &(left, right)) in head.iter_mut().zip(columns) {
        *output = squared_distance(a[left], b[right]);
    }
    for (output, &(left, right)) in last.iter_mut().chain(tail).zip(&columns[x..]) {
        *output = squared_distance(a[left], b[right]);
    }
}

fn weights(distance: F64, strength: f64) -> F64 {
    if strength == 0.0 {
        return F64::splat(0.0);
    }
    let scaled = distance.simd_max(F64::splat(0.0)).sqrt() / F64::splat(strength);
    exp_negative(-(scaled * scaled))
}

struct Average {
    color: Color,
    luma_weight: f64,
    chroma_weight: f64,
}

impl Average {
    fn add(&mut self, [y, cb, cr]: Color, luma: f64, chroma: f64) {
        self.color[0] += y * luma;
        self.color[1] += cb * chroma;
        self.color[2] += cr * chroma;
        self.luma_weight += luma;
        self.chroma_weight += chroma;
    }

    fn color(&self, channels: usize) -> Color {
        let [y, cb, cr] = self.color;
        let y = y / self.luma_weight;
        if channels == 1 {
            return [y, 0.0, 0.0];
        }
        let r = y + 1.402 * cr / self.chroma_weight;
        let b = y + 1.772 * cb / self.chroma_weight;
        [r, (y - 0.299 * r - 0.114 * b) / 0.587, b]
    }
}

#[pyfunction]
fn filter_non_local_means(
    py: Python<'_>, image: &Image, patch_radius: i32, search_radius: i32, strength: f64, chroma_strength: f64,
) -> PyResult<Image> {
    if !(0..=MAX_PATCH_RADIUS).contains(&patch_radius) || !(0..=MAX_SEARCH_RADIUS).contains(&search_radius) {
        return Err(PyValueError::new_err(format!("patch_radius must be in [0, {MAX_PATCH_RADIUS}] and search_radius in [0, {MAX_SEARCH_RADIUS}]")));
    }
    if !strength.is_finite() || strength < 0.0 || !chroma_strength.is_finite() || chroma_strength < 0.0 {
        return Err(PyValueError::new_err("strength and chroma_strength must be finite and nonnegative"));
    }
    py.detach(|| {
        let raster = Raster::new(image)?;
        let grid = raster.grid;
        let radius = patch_radius as usize;
        let horizontal = (search_radius as usize).min(grid.width - 1);
        let vertical = (search_radius as usize).min(grid.height - 1);
        let offsets = horizontal + vertical * (2 * horizontal + 1);
        if offsets == 0 || strength == 0.0 && (raster.colors == 1 || chroma_strength == 0.0) {
            raster.validate()?;
            return output(image, image.size(), copy(image.raw_data()?)?);
        }
        let padded = Grid { width: grid.width + 2 * radius, height: grid.height + 2 * radius };
        if padded.width.saturating_mul(padded.height).saturating_mul(offsets) > MAX_PATCH_WORK {
            raster.validate()?;
            return Err(PyValueError::new_err("non-local means exceeds the patch search work limit"));
        }
        let mut colors = raster.read()?;
        if raster.colors == 3 {
            for color in &mut colors {
                let y = luma(*color, 3);
                *color = [y, (color[2] - y) / 1.772, (color[0] - y) / 1.402];
            }
        }
        let mut sums = reserved(grid.len())?;
        sums.extend(colors.iter().map(|&color| Average { color, luma_weight: 1.0, chroma_weight: 1.0 }));
        let mut distances = zeros(padded.len())?;
        let mut scratch = crate::working::mean_scratch(padded, radius)?;
        let mut columns = reserved(padded.width)?;
        let horizontal = horizontal as isize;
        for dy in 0..=vertical {
            let first_dx = if dy == 0 { 1 } else { -horizontal };
            for dx in first_dx..=horizontal {
                columns.clear();
                columns.extend((0..padded.width).map(|x| {
                    let x = x as isize - radius as isize;
                    (reflected(x, grid.width), reflected(x + dx, grid.width))
                }));
                let x_start = (-dx).max(0) as usize;
                let x_end = grid.width - dx.max(0) as usize;
                for (y, row) in distances.chunks_exact_mut(padded.width).enumerate() {
                    let y = y as isize - radius as isize;
                    let a = reflected(y, grid.height) * grid.width;
                    let b = reflected(y + dy as isize, grid.height) * grid.width;
                    distance_row(row, &colors[a..a + grid.width], &colors[b..b + grid.width], &columns, x_start + radius, x_end + radius);
                }
                box_mean(padded, &mut distances, &mut scratch, radius);
                for y in 0..grid.height - dy {
                    let start = padded.index(x_start + radius, y + radius);
                    let distances = &distances[start..start + x_end - x_start];
                    let (blocks, tail) = distances.as_chunks::<LANES>();
                    let mut a = grid.index(x_start, y);
                    let mut b = grid.index(x_start.wrapping_add_signed(dx), y + dy);
                    let mut add_pair = |luminance, chroma| {
                        sums[a].add(colors[b], luminance, chroma);
                        sums[b].add(colors[a], luminance, chroma);
                        a += 1;
                        b += 1;
                    };
                    for block in blocks {
                        let [dl, dc] = bands(block);
                        let luminance = weights(dl, strength);
                        let chroma = if raster.colors == 3 { weights(dl + dc, chroma_strength) } else { F64::splat(0.0) };
                        for (luminance, chroma) in luminance.to_array().into_iter().zip(chroma.to_array()) {
                            add_pair(luminance, chroma);
                        }
                    }
                    for &[dl, dc] in tail {
                        let luminance = weight(dl, strength);
                        let chroma = if raster.colors == 3 { weight(dl + dc, chroma_strength) } else { 0.0 };
                        add_pair(luminance, chroma);
                    }
                }
            }
        }
        drop((distances, scratch, columns));
        for (color, average) in colors.iter_mut().zip(sums) {
            *color = average.color(raster.colors);
        }
        raster.write(image.size(), &colors)
    })
}
