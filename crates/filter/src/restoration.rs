use blanket_core::buffers::{self, reserved};
use blanket_core::parallel::{CHUNK_PIXELS, chunks_mut_above};
use blanket_core::{Image, PixelMode, samples};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

const HISTOGRAM_BINS: usize = 256;
const MAX_TILE_COUNT: i32 = 64;
const MAX_RADIUS: i32 = 32;

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(filter_bilateral, module)?)?;
    module.add_function(wrap_pyfunction!(filter_clahe, module)?)
}

#[derive(Clone, Copy)]
enum Border {
    Clamp,
    Reflect,
    Wrap,
}

impl Border {
    fn index(self, coordinate: i64, length: usize) -> usize {
        let length = length as i64;
        if (0..length).contains(&coordinate) {
            return coordinate as usize;
        }
        match self {
            Self::Clamp => coordinate.clamp(0, length - 1) as usize,
            Self::Reflect => {
                let period = 2 * length;
                let reflected = coordinate.rem_euclid(period);
                reflected.min(period - 1 - reflected) as usize
            }
            Self::Wrap => coordinate.rem_euclid(length) as usize,
        }
    }
}

struct Raster<'a> {
    image: &'a Image,
    source: &'a [u8],
    width: usize,
    height: usize,
    color_channels: usize,
    sample_bytes: usize,
    pixel_bytes: usize,
    maximum: u16,
    big_endian: bool,
}

impl<'a> Raster<'a> {
    fn new(image: &'a Image) -> PyResult<Self> {
        let mode = image.pixel_mode();
        let (width, height) = (image.width() as usize, image.height() as usize);
        if width == 0 || height == 0 {
            return Err(PyValueError::new_err("restoration filters require a nonempty image"));
        }
        let supported =
            samples::supported(image) || image.bit_depth() == 8 && matches!(mode, PixelMode::L | PixelMode::La | PixelMode::Rgb | PixelMode::Rgba);
        if image.palette().is_some() || !supported {
            return Err(PyValueError::new_err("restoration filters require unsigned L, LA, RGB, RGBA, or I;16 pixels; convert explicitly"));
        }
        let pixel_bytes = image.raw_bytes_per_pixel();
        Ok(Self {
            image,
            source: image.raw_data()?,
            width,
            height,
            color_channels: if mode.channels() < 3 { 1 } else { 3 },
            sample_bytes: pixel_bytes / mode.channels(),
            pixel_bytes,
            maximum: samples::maximum(image),
            big_endian: mode.is_big_endian(),
        })
    }

    fn color(&self, index: usize) -> [u16; 3] {
        let pixel = &self.source[index * self.pixel_bytes..];
        let mut color = [0; 3];
        for (channel, value) in color.iter_mut().enumerate().take(self.color_channels) {
            *value = match self.sample_bytes {
                1 => u16::from(pixel[channel]),
                _ => {
                    let bytes = [pixel[2 * channel], pixel[2 * channel + 1]];
                    if self.big_endian { u16::from_be_bytes(bytes) } else { u16::from_le_bytes(bytes) }
                }
            };
        }
        color
    }

    fn write_color(&self, pixel: &mut [u8], color: [f64; 3]) {
        for (sample, value) in pixel.chunks_exact_mut(self.sample_bytes).zip(color).take(self.color_channels) {
            let value = value.round().clamp(0.0, f64::from(self.maximum)) as u16;
            if self.sample_bytes == 1 {
                sample[0] = value as u8;
            } else {
                let bytes = if self.big_endian { value.to_be_bytes() } else { value.to_le_bytes() };
                sample.copy_from_slice(&bytes);
            }
        }
    }

    fn process(&self, chunk_pixels: usize, filter: impl Fn(usize, [u16; 3]) -> [f64; 3] + Sync) -> PyResult<Image> {
        let mut output = buffers::copy(self.source)?;
        let chunk_size = chunk_pixels * self.pixel_bytes;
        chunks_mut_above(&mut output, chunk_size, chunk_size * 2, |chunk, pixels| {
            for (offset, pixel) in pixels.chunks_exact_mut(self.pixel_bytes).enumerate() {
                let index = chunk * chunk_pixels + offset;
                self.write_color(pixel, filter(index, self.color(index)));
            }
        });
        buffers::output(self.image, self.image.size(), output)
    }
}

fn gaussian(distance_squared: f64, sigma: f64) -> f64 {
    (-0.5 * (distance_squared.sqrt() / sigma).powi(2)).exp()
}

#[pyfunction]
fn filter_bilateral(py: Python<'_>, image: &Image, radius: i32, range_sigma: f64, spatial_sigma: Option<f64>, border: &str) -> PyResult<Image> {
    if !(0..=MAX_RADIUS).contains(&radius) {
        return Err(PyValueError::new_err(format!("radius must be in [0, {MAX_RADIUS}]")));
    }
    let spatial_sigma = spatial_sigma.unwrap_or_else(|| (f64::from(radius) / 2.0).max(1.0));
    if !range_sigma.is_finite() || range_sigma <= 0.0 || !spatial_sigma.is_finite() || spatial_sigma <= 0.0 {
        return Err(PyValueError::new_err("range_sigma and spatial_sigma must be finite and positive"));
    }
    let border = match border {
        "clamp" => Border::Clamp,
        "reflect" => Border::Reflect,
        "wrap" => Border::Wrap,
        _ => return Err(PyValueError::new_err("border must be 'clamp', 'reflect', or 'wrap'")),
    };
    if radius == 0 {
        py.detach(|| Raster::new(image))?;
        return image.copy(py);
    }
    py.detach(|| {
        let raster = Raster::new(image)?;
        let mut taps = Vec::new();
        for dy in -radius..=radius {
            for dx in -radius..=radius {
                let weight = gaussian(f64::from(dx * dx + dy * dy), spatial_sigma);
                if weight > 0.0 {
                    taps.push((i64::from(dx), i64::from(dy), weight));
                }
            }
        }
        let range_scale = range_sigma * f64::from(raster.maximum);
        // Balance work by neighborhood visits, including on small single-band images.
        let chunk_pixels = CHUNK_PIXELS.div_ceil(taps.len()).max(256);
        if raster.color_channels == 1 && raster.sample_bytes == 1 && (raster.width * raster.height).saturating_mul(taps.len()) >= 256 {
            let weights: [f64; 256] = std::array::from_fn(|delta| gaussian((delta * delta) as f64, range_scale));
            return raster.process(chunk_pixels, |index, center| {
                let (x, y) = ((index % raster.width) as i64, (index / raster.width) as i64);
                let mut sum = 0.0;
                let mut weight_sum = 0.0;
                for &(dx, dy, spatial_weight) in &taps {
                    let nx = border.index(x + dx, raster.width);
                    let ny = border.index(y + dy, raster.height);
                    let sample = raster.source[(ny * raster.width + nx) * raster.pixel_bytes];
                    let weight = spatial_weight * weights[usize::from(sample.abs_diff(center[0] as u8))];
                    sum += f64::from(sample) * weight;
                    weight_sum += weight;
                }
                [sum / weight_sum, 0.0, 0.0]
            });
        }
        raster.process(chunk_pixels, |index, center| {
            let (x, y) = ((index % raster.width) as i64, (index / raster.width) as i64);
            let center = center.map(f64::from);
            let mut sum = [0.0; 3];
            let mut weight_sum = 0.0;
            for &(dx, dy, spatial_weight) in &taps {
                let nx = border.index(x + dx, raster.width);
                let ny = border.index(y + dy, raster.height);
                let color = raster.color(ny * raster.width + nx).map(f64::from);
                let [r, g, b] = std::array::from_fn(|c| color[c] - center[c]);
                let weight = spatial_weight * gaussian(r * r + g * g + b * b, range_scale);
                for (sum, value) in sum.iter_mut().zip(color) {
                    *sum += value * weight;
                }
                weight_sum += weight;
            }
            sum.map(|value| value / weight_sum)
        })
    })
}

struct Tiles {
    bounds: Vec<usize>,
    centers: Vec<f64>,
}

impl Tiles {
    fn new(length: usize, count: usize) -> Self {
        let bounds: Vec<_> = (0..=count).map(|i| (i as u64 * length as u64 / count as u64) as usize).collect();
        let centers = bounds.windows(2).map(|tile| (tile[0] as f64 + tile[1] as f64 - 1.0) * 0.5).collect();
        Self { bounds, centers }
    }

    fn blend(&self, coordinate: usize) -> (usize, usize, f64) {
        let coordinate = coordinate as f64;
        let upper = self.centers.partition_point(|&center| center <= coordinate);
        let lo = upper.saturating_sub(1);
        let hi = upper.min(self.centers.len() - 1);
        let weight = if lo == hi { 0.0 } else { (coordinate - self.centers[lo]) / (self.centers[hi] - self.centers[lo]) };
        (lo, hi, weight)
    }

    fn weights(&self, length: usize, repeats: usize) -> impl Fn(usize) -> (usize, usize, f64) {
        // Bound scratch space for very long, narrow images.
        let cache = if repeats > 1 && length <= CHUNK_PIXELS { (0..length).map(|i| self.blend(i)).collect::<Vec<_>>() } else { Vec::new() };
        move |i| cache.get(i).copied().unwrap_or_else(|| self.blend(i))
    }
}

type TileMap = Option<[f64; HISTOGRAM_BINS]>;

fn histogram_map(mut histogram: [usize; HISTOGRAM_BINS], count: usize, clip_limit: f64) -> [f64; HISTOGRAM_BINS] {
    if clip_limit > 0.0 {
        let limit = ((clip_limit / HISTOGRAM_BINS as f64 * count as f64) as usize).max(1);
        let mut excess = 0;
        for bin in &mut histogram {
            excess += bin.saturating_sub(limit);
            *bin = (*bin).min(limit);
        }
        for bin in &mut histogram {
            *bin += excess / HISTOGRAM_BINS;
        }
        let remainder = excess % HISTOGRAM_BINS;
        for i in 0..remainder {
            histogram[(i * HISTOGRAM_BINS + HISTOGRAM_BINS / 2) / remainder] += 1;
        }
    }
    let mut cumulative = 0;
    histogram.map(|bin| {
        cumulative += bin;
        cumulative as f64 / count as f64
    })
}

fn tile_map(raster: &Raster<'_>, x: &[usize], y: &[usize], bin_width: usize, clip_limit: f64) -> TileMap {
    let first = raster.color(y[0] * raster.width + x[0]).into_iter().max().unwrap();
    let mut varied = false;
    let mut histogram = [0; HISTOGRAM_BINS];
    for row in y[0]..y[1] {
        for column in x[0]..x[1] {
            let value = raster.color(row * raster.width + column).into_iter().max().unwrap();
            varied |= value != first;
            histogram[usize::from(value) / bin_width] += 1;
        }
    }
    varied.then(|| histogram_map(histogram, (x[1] - x[0]) * (y[1] - y[0]), clip_limit))
}

#[pyfunction]
fn filter_clahe(py: Python<'_>, image: &Image, tiles: (i32, i32), clip_limit: f64) -> PyResult<Image> {
    if !(1..=MAX_TILE_COUNT).contains(&tiles.0) || !(1..=MAX_TILE_COUNT).contains(&tiles.1) {
        return Err(PyValueError::new_err(format!("tile counts must be in [1, {MAX_TILE_COUNT}]")));
    }
    if !clip_limit.is_finite() || clip_limit < 0.0 {
        return Err(PyValueError::new_err("clip_limit must be finite and nonnegative"));
    }
    py.detach(|| {
        let raster = Raster::new(image)?;
        let (columns, rows) = ((tiles.0 as usize).min(raster.width), (tiles.1 as usize).min(raster.height));
        let x = Tiles::new(raster.width, columns);
        let y = Tiles::new(raster.height, rows);
        let maximum = f64::from(raster.maximum);
        let bin_width = (usize::from(raster.maximum) + 1) / HISTOGRAM_BINS;
        let count = columns * rows;
        let tile_pixels = raster.width * raster.height / count;
        let chunk_tiles = CHUNK_PIXELS.div_ceil(tile_pixels);
        let mut maps = reserved(count)?;
        maps.resize_with(count, || None);
        chunks_mut_above(&mut maps, chunk_tiles, 2 * chunk_tiles * size_of::<TileMap>(), |chunk, group| {
            for (i, map) in group.iter_mut().enumerate() {
                let index = chunk * chunk_tiles + i;
                let (column, row) = (index % columns, index / columns);
                *map = tile_map(&raster, &x.bounds[column..=column + 1], &y.bounds[row..=row + 1], bin_width, clip_limit);
            }
        });
        let horizontal = x.weights(raster.width, raster.height);
        let vertical = y.weights(raster.height, raster.width);
        raster.process(CHUNK_PIXELS, |index, color| {
            let value = usize::from(color.into_iter().max().unwrap());
            let bin = value / bin_width;
            let fraction = (value % bin_width + 1) as f64 / bin_width as f64;
            let blend = |a: f64, b: f64, t| a + (b - a) * t;
            let lookup = |column: usize, row: usize| {
                maps[row * columns + column].as_ref().map_or(value as f64, |map| {
                    let before = bin.checked_sub(1).map_or(0.0, |i| map[i]);
                    blend(before, map[bin], fraction) * maximum
                })
            };
            let (left, right, tx) = horizontal(index % raster.width);
            let (top, bottom, ty) = vertical(index / raster.width);
            let mapped = blend(blend(lookup(left, top), lookup(right, top), tx), blend(lookup(left, bottom), lookup(right, bottom), tx), ty);
            if value == 0 { [mapped; 3] } else { color.map(|sample| f64::from(sample) * (mapped / value as f64)) }
        })
    })
}
