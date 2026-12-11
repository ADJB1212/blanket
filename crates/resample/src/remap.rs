use std::ops::Range;
use std::simd::num::{SimdFloat, SimdUint};
use std::simd::{Simd, StdFloat};

use blanket_core::buffers::{buffer, output};
use blanket_core::pixels::{load, store};
use blanket_core::{Image, PixelMode};
use blanket_kernels::parallel::chunks_mut;
use blanket_kernels::projective::Projection;
use blanket_resample_kernels::remap::{Accumulator, lens_map};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::lens::{Calibration, Vignetting};

#[derive(Clone, Copy)]
enum Border {
    Constant,
    Clamp,
    Reflect,
    Wrap,
}

impl Border {
    fn index(self, coordinate: i64, length: usize) -> Option<usize> {
        let length = length as i64;
        match self {
            Self::Constant => (0..length).contains(&coordinate).then_some(coordinate as usize),
            Self::Clamp => Some(coordinate.clamp(0, length - 1) as usize),
            Self::Wrap => Some(coordinate.rem_euclid(length) as usize),
            Self::Reflect => {
                let value = coordinate.rem_euclid(2 * length);
                Some(if value < length { value } else { 2 * length - 1 - value } as usize)
            }
        }
    }

    fn coordinate(self, value: f64, length: usize) -> f64 {
        match self {
            Self::Constant | Self::Clamp => value.clamp(-3.0, length as f64 + 3.0),
            Self::Wrap => value.rem_euclid(length as f64),
            Self::Reflect => value.rem_euclid(2.0 * length as f64),
        }
    }
}

struct Sampler<'a> {
    source: &'a [u8],
    width: usize,
    height: usize,
    channels: usize,
    sample_bytes: usize,
    mode: PixelMode,
    maximum: f64,
    border: Border,
    fill: &'a [f64],
    vignetting: Option<Vignetting>,
}

impl Sampler<'_> {
    fn read(&self, pixel: &[u8], channel: usize) -> f64 {
        let value = &pixel[channel * self.sample_bytes..(channel + 1) * self.sample_bytes];
        if self.mode.is_float() {
            f64::from(f32::from_le_bytes(value.try_into().unwrap()))
        } else if self.sample_bytes == 1 {
            f64::from(value[0])
        } else if self.mode.is_big_endian() {
            f64::from(u16::from_be_bytes(value.try_into().unwrap()))
        } else {
            f64::from(u16::from_le_bytes(value.try_into().unwrap()))
        }
    }

    fn position(&self, x: i64, y: i64) -> Option<(usize, usize)> {
        Some((self.border.index(x, self.width)?, self.border.index(y, self.height)?))
    }

    fn at(&self, x: usize, y: usize) -> &[u8] {
        let offset = (y * self.width + x) * self.channels * self.sample_bytes;
        &self.source[offset..offset + self.channels * self.sample_bytes]
    }

    fn pixel(&self, x: i64, y: i64) -> Option<&[u8]> {
        let (x, y) = self.position(x, y)?;
        Some(self.at(x, y))
    }

    fn color_channels(&self) -> usize {
        if self.channels < 3 { 1 } else { 3 }
    }

    fn sample_exact(&self, x: i64, y: i64, destination: &mut [u8]) {
        if let Some((x, y)) = self.position(x, y) {
            let pixel = self.at(x, y);
            destination.copy_from_slice(pixel);
            if let Some(model) = self.vignetting {
                let response = model.response_at(x, y);
                let values: [f64; 3] = std::array::from_fn(|c| if c < self.color_channels() { self.read(pixel, c) / response } else { 0.0 });
                self.write(&values[..self.color_channels()], destination);
            }
        } else {
            self.write(self.fill, destination);
        }
    }

    fn write(&self, values: &[f64], destination: &mut [u8]) {
        for (&value, sample) in values.iter().zip(destination.chunks_exact_mut(self.sample_bytes)) {
            if self.mode.is_float() {
                sample.copy_from_slice(&(value as f32).to_le_bytes());
            } else if self.sample_bytes == 1 {
                sample[0] = value.round().clamp(0.0, self.maximum) as u8;
            } else {
                let value = value.round().clamp(0.0, self.maximum) as u16;
                sample.copy_from_slice(&if self.mode.is_big_endian() { value.to_be_bytes() } else { value.to_le_bytes() });
            }
        }
    }

    fn sample(&self, x: f64, y: f64, method: u8, premultiply: bool, destination: &mut [u8]) {
        if !x.is_finite() || !y.is_finite() {
            self.write(self.fill, destination);
            return;
        }
        let x = self.border.coordinate(x, self.width);
        let y = self.border.coordinate(y, self.height);
        let (ix, iy) = (x.floor() as i64, y.floor() as i64);
        if method == 0 {
            self.sample_exact(ix, iy, destination);
            return;
        }
        let (x, y) = (x - 0.5, y - 0.5);
        let (ix, iy) = (x.floor() as i64, y.floor() as i64);
        let (tx, ty) = (x - x.floor(), y - y.floor());
        // Preserve exact samples, including hidden color and float bit patterns.
        if tx == 0.0 && ty == 0.0 {
            self.sample_exact(ix, iy, destination);
            return;
        }
        let alpha = self.channels - 1;
        let premultiply = premultiply && matches!(self.mode, PixelMode::La | PixelMode::Rgba | PixelMode::RgbaF);
        let mut accumulator = Accumulator::new(premultiply.then_some(alpha), self.maximum);
        let offsets = if method == 2 { 0..2 } else { -1..3 };
        for dy in offsets.clone() {
            for dx in offsets.clone() {
                let weight = if method == 2 {
                    (if dx == 0 { 1.0 - tx } else { tx }) * (if dy == 0 { 1.0 - ty } else { ty })
                } else {
                    super::kernel(tx - f64::from(dx), 3) * super::kernel(ty - f64::from(dy), 3)
                };
                if weight == 0.0 {
                    continue;
                }
                let (x, y) = (ix + i64::from(dx), iy + i64::from(dy));
                let samples = if let Some(model) = self.vignetting
                    && let Some((x, y)) = self.position(x, y)
                {
                    let pixel = self.at(x, y);
                    let response = model.response_at(x, y);
                    std::array::from_fn(|c| {
                        if c < self.color_channels() {
                            self.read(pixel, c) / response
                        } else if c < self.channels {
                            self.read(pixel, c)
                        } else {
                            0.0
                        }
                    })
                } else {
                    let pixel = self.pixel(x, y);
                    let get = |channel| pixel.map_or(self.fill[channel], |pixel| self.read(pixel, channel));
                    std::array::from_fn(|channel| if channel < self.channels { get(channel) } else { 0.0 })
                };
                accumulator.add(samples, weight);
            }
        }
        let values = accumulator.finish();
        self.write(&values[..self.channels], destination);
    }
}

fn sampler<'a>(image: &'a Image, method: u8, border: Border, fill: &'a [f64]) -> PyResult<Sampler<'a>> {
    let mode = image.pixel_mode();
    if image.palette().is_some()
        || !matches!(
            mode,
            PixelMode::L
                | PixelMode::La
                | PixelMode::Rgb
                | PixelMode::Rgba
                | PixelMode::F
                | PixelMode::RgbF
                | PixelMode::RgbaF
                | PixelMode::I16
                | PixelMode::I16L
                | PixelMode::I16B
                | PixelMode::I16N
        )
    {
        return Err(PyValueError::new_err("remap requires L, LA, RGB, RGBA, F, RGB;F, RGBA;F, or I;16 pixels; convert explicitly"));
    }
    if image.width() == 0 || image.height() == 0 {
        return Err(PyValueError::new_err("remap requires positive source dimensions"));
    }
    if ![0, 2, 3].contains(&method) {
        return Err(PyValueError::new_err("remap supports NEAREST, BILINEAR, and BICUBIC"));
    }
    let channels = mode.channels();
    let maximum = if mode.is_float() { 1.0 } else { f64::from((1_u32 << image.bit_depth()) - 1) };
    if fill.len() != channels || fill.iter().any(|v| !v.is_finite() || (!mode.is_float() && !(0.0..=maximum).contains(v))) {
        return Err(PyValueError::new_err("fillcolor must contain finite samples within the image depth range"));
    }
    let stride = image.raw_bytes_per_pixel();
    Ok(Sampler {
        source: image.raw_data()?,
        width: image.width() as usize,
        height: image.height() as usize,
        channels,
        sample_bytes: stride / channels,
        mode,
        maximum,
        border,
        fill,
        vignetting: None,
    })
}

#[pyfunction(signature = (image, coordinates, method, border, fill, premultiply_alpha, calibration=None))]
pub(crate) fn ops_remap(
    py: Python<'_>, image: &Image, coordinates: &Image, method: u8, border: &str, fill: Vec<f64>, premultiply_alpha: bool,
    calibration: Option<Calibration>,
) -> PyResult<Image> {
    if coordinates.pixel_mode() != PixelMode::RgbF {
        return Err(PyValueError::new_err("coordinate maps require RGB;F mode"));
    }
    let border = match border {
        "constant" => Border::Constant,
        "clamp" => Border::Clamp,
        "reflect" => Border::Reflect,
        "wrap" => Border::Wrap,
        _ => return Err(PyValueError::new_err("border must be constant, clamp, reflect, or wrap")),
    };
    let mut sampler = sampler(image, method, border, &fill)?;
    let mut chromatic = (1.0, 1.0);
    let mut center = (0.0, 0.0);
    if let Some((origin, focal, scales, coefficients)) = calibration {
        if !<[f64; 2]>::from(scales).into_iter().all(|v| v.is_finite() && v > 0.0) || scales != (1.0, 1.0) && sampler.channels < 3 {
            return Err(PyValueError::new_err("chromatic scales must be finite and positive and require an RGB image"));
        }
        if coefficients != (0.0, 0.0) {
            sampler.vignetting = Some(Vignetting::new(image.size(), origin, focal, coefficients)?);
        }
        chromatic = scales;
        center = origin;
    }
    let stride = image.raw_bytes_per_pixel();
    let map = coordinates.raw_data()?;
    let mut pixels = buffer(coordinates.size(), stride)?;
    py.detach(|| {
        chunks_mut(&mut pixels, stride * 4096, |chunk, destination| {
            for (i, pixel) in destination.chunks_exact_mut(stride).enumerate() {
                let offset = (chunk * 4096 + i) * 12;
                let x = f32::from_le_bytes(map[offset..offset + 4].try_into().unwrap());
                let y = f32::from_le_bytes(map[offset + 4..offset + 8].try_into().unwrap());
                let (x, y) = (f64::from(x), f64::from(y));
                sampler.sample(x, y, method, premultiply_alpha, pixel);
                if chromatic != (1.0, 1.0) {
                    let mut shifted = [0; 16];
                    for (c, scale) in [(0, chromatic.0), (2, chromatic.1)] {
                        if scale != 1.0 {
                            let sx = center.0 + (x - center.0) * scale;
                            let sy = center.1 + (y - center.1) * scale;
                            sampler.sample(sx, sy, method, premultiply_alpha, &mut shifted[..stride]);
                            let sample = c * sampler.sample_bytes..(c + 1) * sampler.sample_bytes;
                            pixel[sample.clone()].copy_from_slice(&shifted[sample]);
                        }
                    }
                }
            }
        });
        output(image, coordinates.size(), pixels)
    })
}

fn projected(matrix: [f64; 9], x: f64, y: f64) -> (f64, f64) {
    let [a, b, c, d, e, f, g, h, i] = matrix;
    let w = g * x + h * y + i;
    ((a * x + b * y + c) / w, (d * x + e * y + f) / w)
}

struct ProjectedRaster {
    width: usize,
    origin: (f64, f64),
    matrix: [f64; 9],
    projection: Projection,
}

impl ProjectedRaster {
    fn new(width: u32, origin: (f64, f64), matrix: [f64; 9]) -> Self {
        Self { width: width as usize, origin, matrix, projection: Projection::from(matrix) }
    }

    fn points(&self, start: usize, destination: &mut [u8], stride: usize, mut sample: impl FnMut((f64, f64), (f64, f64), &mut [u8])) {
        let positions = |index| ((index % self.width) as f64 + self.origin.0 + 0.5, (index / self.width) as f64 + self.origin.1 + 0.5);
        let end = destination.len() / (stride * 4) * stride * 4;
        for (i, pixels) in destination[..end].chunks_exact_mut(stride * 4).enumerate() {
            let index = start + i * 4;
            let column = index % self.width;
            let row = index / self.width;
            let (x, y) = if column + 4 <= self.width {
                (
                    Simd::from_array([0.0, 1.0, 2.0, 3.0]) + Simd::splat(column as f64) + Simd::splat(self.origin.0) + Simd::splat(0.5),
                    Simd::splat(row as f64 + self.origin.1 + 0.5),
                )
            } else {
                let points: [(f64, f64); 4] = std::array::from_fn(|lane| positions(index + lane));
                (Simd::from_array(points.map(|p| p.0)), Simd::from_array(points.map(|p| p.1)))
            };
            let (u, v) = self.projection.project(x, y);
            for (lane, pixel) in pixels.chunks_exact_mut(stride).enumerate() {
                sample((x[lane], y[lane]), (u[lane], v[lane]), pixel);
            }
        }
        for (i, pixel) in destination[end..].chunks_exact_mut(stride).enumerate() {
            let (x, y) = positions(start + end / stride + i);
            sample((x, y), projected(self.matrix, x, y), pixel);
        }
    }
}

fn check_projection(size: (u32, u32), matrix: [f64; 9]) -> PyResult<()> {
    if size.0 == 0 || size.1 == 0 || u64::from(size.0) * u64::from(size.1) > 67_108_864 || matrix.iter().any(|v| !v.is_finite()) {
        return Err(PyValueError::new_err("projective warp requires finite coefficients and a positive canvas of at most 67108864 pixels"));
    }
    Ok(())
}

#[pyfunction]
pub(crate) fn ops_projective_warp(py: Python<'_>, image: &Image, size: (u32, u32), matrix: [f64; 9], method: u8, fill: Vec<f64>) -> PyResult<Image> {
    check_projection(size, matrix)?;
    let sampler = sampler(image, method, Border::Constant, &fill)?;
    let stride = image.raw_bytes_per_pixel();
    let mut pixels = buffer(size, stride)?;
    let raster = ProjectedRaster::new(size.0, (0.0, 0.0), matrix);
    py.detach(|| {
        chunks_mut(&mut pixels, stride * 4096, |chunk, destination| {
            raster.points(chunk * 4096, destination, stride, |_, (x, y), pixel| sampler.sample(x, y, method, true, pixel));
        });
        output(image, size, pixels)
    })
}

fn edge_distance(sampler: &Sampler<'_>, x: f64, y: f64) -> f64 {
    x.min(y).min(sampler.width as f64 - x).min(sampler.height as f64 - y)
}

fn placed_row<'a>(image: &Sampler<'a>, width: usize, x: i64, y: i64) -> Option<(Range<usize>, &'a [u8])> {
    if !(0..image.height as i64).contains(&y) {
        return None;
    }
    let first = (-x).clamp(0, width as i64) as usize;
    let last = (image.width as i64 - x).clamp(first as i64, width as i64) as usize;
    if first == last {
        return None;
    }
    let offset = (y as usize * image.width + (first as i64 + x) as usize) * image.channels;
    Some((first..last, &image.source[offset..offset + (last - first) * image.channels]))
}

fn stitch_translated<const C: usize>(
    destination: &mut [u8], width: usize, reference: &Sampler<'_>, moving: &Sampler<'_>, origin: (i64, i64), offset: (i64, i64), feather: f64,
) {
    let position = |x: usize, shift: i64| (x as i64 + shift) as f64 + 0.5;
    chunks_mut(destination, width * C, |row, output| {
        let ay = origin.1 + row as i64;
        let by = ay + offset.1;
        let ax = origin.0;
        let bx = ax + offset.0;
        let first = placed_row(reference, width, ax, ay);
        let second = placed_row(moving, width, bx, by);
        if let Some((range, source)) = &first {
            output[range.start * C..range.end * C].copy_from_slice(source);
        }
        if let Some((range, source)) = &second {
            output[range.start * C..range.end * C].copy_from_slice(source);
        }
        let (Some((ar, first)), Some((br, second))) = (first, second) else { return };
        let left = ar.start.max(br.start);
        let right = ar.end.min(br.end);
        if left >= right {
            return;
        }
        let end = left + (right - left) / 16 * 16;
        let ay = ay as f64 + 0.5;
        let by = by as f64 + 0.5;
        let weights = |x: Simd<f64, 16>, y: f64, image: &Sampler<'_>| {
            x.simd_min(Simd::splat(image.width as f64) - x)
                .simd_min(Simd::splat(y.min(image.height as f64 - y)))
                .simd_max(Simd::splat(0.5))
                .simd_min(Simd::splat(feather))
        };
        let offsets = Simd::from_array(std::array::from_fn(|i| i as f64));
        for (i, dst) in output[left * C..end * C].chunks_exact_mut(16 * C).enumerate() {
            let x = left + i * 16;
            let wa = weights(Simd::splat(position(x, ax)) + offsets, ay, reference);
            let wb = weights(Simd::splat(position(x, bx)) + offsets, by, moving);
            let a = load::<C>(&first[(x - ar.start) * C..]);
            let b = load::<C>(&second[(x - br.start) * C..]);
            let values = std::array::from_fn(|channel| ((a[channel].cast::<f64>() * wa + b[channel].cast::<f64>() * wb) / (wa + wb)).round().cast());
            store::<C>(dst, values);
        }
        for (i, dst) in output[end * C..right * C].as_chunks_mut::<C>().0.iter_mut().enumerate() {
            let x = end + i;
            let wa = edge_distance(reference, position(x, ax), ay).max(0.5).min(feather);
            let wb = edge_distance(moving, position(x, bx), by).max(0.5).min(feather);
            for (channel, value) in dst.iter_mut().enumerate() {
                let a = f64::from(first[(x - ar.start) * C + channel]);
                let b = f64::from(second[(x - br.start) * C + channel]);
                *value = ((a * wa + b * wb) / (wa + wb)).round() as u8;
            }
        }
    });
}

type Canvas = ((u32, u32), (f64, f64), [f64; 9]);

#[pyfunction]
pub(crate) fn ops_stitch(py: Python<'_>, reference: &Image, moving: &Image, canvas: Canvas, method: u8, feather: f64) -> PyResult<Image> {
    let (size, origin, matrix) = canvas;
    check_projection(size, matrix)?;
    if reference.pixel_mode() != moving.pixel_mode() || reference.bit_depth() != moving.bit_depth() {
        return Err(PyValueError::new_err("stitch requires matching image modes and sample depths"));
    }
    if !origin.0.is_finite() || !origin.1.is_finite() || !feather.is_finite() || feather <= 0.0 {
        return Err(PyValueError::new_err("panorama origin must be finite and feather must be finite and positive"));
    }
    let fill = [0.0; 4];
    let channels = reference.pixel_mode().channels();
    let a = sampler(reference, method, Border::Clamp, &fill[..channels])?;
    let b = sampler(moving, method, Border::Clamp, &fill[..channels])?;
    let alpha = matches!(a.mode, PixelMode::La | PixelMode::Rgba | PixelMode::RgbaF).then(|| channels - 1);
    let stride = reference.raw_bytes_per_pixel();
    let mut pixels = buffer(size, stride)?;
    let [a11, a12, dx, a21, a22, dy, p, q, scale] = matrix;
    let translated_bytes = matches!(a.mode, PixelMode::L | PixelMode::Rgb)
        && a.sample_bytes == 1
        && [a11, a12, a21, a22, p, q, scale] == [1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0]
        && [origin.0, origin.1, dx, dy].into_iter().all(|v| v.fract() == 0.0 && v.abs() <= f64::from(u32::MAX));
    let raster = ProjectedRaster::new(size.0, origin, matrix);
    py.detach(|| {
        if translated_bytes {
            let origin = (origin.0 as i64, origin.1 as i64);
            let offset = (dx as i64, dy as i64);
            if channels == 1 {
                stitch_translated::<1>(&mut pixels, size.0 as usize, &a, &b, origin, offset, feather);
            } else {
                stitch_translated::<3>(&mut pixels, size.0 as usize, &a, &b, origin, offset, feather);
            }
            return output(reference, size, pixels);
        }
        chunks_mut(&mut pixels, stride * 4096, |chunk, destination| {
            raster.points(chunk * 4096, destination, stride, |(x, y), (u, v), pixel| {
                let inside = |image: &Sampler<'_>, x, y| (0.0..image.width as f64).contains(&x) && (0.0..image.height as f64).contains(&y);
                let first = inside(&a, x, y).then(|| a.pixel(x.floor() as i64, y.floor() as i64).unwrap());
                let mut second = [0; 16];
                let second = &mut second[..stride];
                let second = inside(&b, u, v).then(|| {
                    b.sample(u, v, method, true, second);
                    &*second
                });
                let (first, second) = match (first, second) {
                    (Some(first), Some(second)) => (first, second),
                    (Some(source), None) | (None, Some(source)) => {
                        pixel.copy_from_slice(source);
                        return;
                    }
                    (None, None) => return,
                };
                let opacity = |sampler: &Sampler<'_>, source: &[u8]| {
                    alpha.map_or(1.0, |c| {
                        let value = sampler.read(source, c) / sampler.maximum;
                        if value.is_finite() { value.clamp(0.0, 1.0) } else { 0.0 }
                    })
                };
                let opacity_a = opacity(&a, first);
                let opacity_b = opacity(&b, second);
                if opacity_a == 0.0 || opacity_b == 0.0 {
                    pixel.copy_from_slice(if opacity_a > 0.0 { first } else { second });
                    return;
                }
                let weight_a = edge_distance(&a, x, y).max(0.5).min(feather);
                let weight_b = edge_distance(&b, u, v).max(0.5).min(feather);
                if channels == 1 {
                    let value = (a.read(first, 0) * weight_a + b.read(second, 0) * weight_b) / (weight_a + weight_b);
                    a.write(&[value], pixel);
                    return;
                }
                let first_values = Simd::<f64, 4>::from_array(std::array::from_fn(|c| if c < channels { a.read(first, c) } else { 0.0 }));
                let second_values = Simd::<f64, 4>::from_array(std::array::from_fn(|c| if c < channels { b.read(second, c) } else { 0.0 }));
                let first_weight = weight_a * opacity_a;
                let second_weight = weight_b * opacity_b;
                let mut values = ((first_values * Simd::splat(first_weight) + second_values * Simd::splat(second_weight))
                    / Simd::splat(first_weight + second_weight))
                .to_array();
                if let Some(c) = alpha {
                    values[c] = (first_values[c] * weight_a + second_values[c] * weight_b) / (weight_a + weight_b);
                }
                a.write(&values[..channels], pixel);
            });
        });
        output(reference, size, pixels)
    })
}

#[pyfunction]
pub(crate) fn ops_polar_map(py: Python<'_>, size: (u32, u32), center: (f64, f64), radius: f64, scaling: &str) -> PyResult<Image> {
    if size.0 == 0 || size.1 == 0 || !center.0.is_finite() || !center.1.is_finite() || !radius.is_finite() || radius <= 0.0 {
        return Err(PyValueError::new_err("polar maps require positive dimensions and radius, and finite parameters"));
    }
    let radial: fn(f64, f64) -> f64 = match scaling {
        "linear" => |t, radius| t * radius,
        "log" => |t, radius| (t * radius.ln_1p()).exp_m1(),
        _ => return Err(PyValueError::new_err("scaling must be linear or log")),
    };
    let mut pixels = buffer(size, 12)?;
    py.detach(|| {
        chunks_mut(&mut pixels, 12 * 4096, |chunk, destination| {
            for (i, pixel) in destination.as_chunks_mut::<12>().0.iter_mut().enumerate() {
                let index = chunk * 4096 + i;
                let x = index % size.0 as usize;
                let y = index / size.0 as usize;
                let r = radial((x as f64 + 0.5) / f64::from(size.0), radius);
                let theta = std::f64::consts::TAU * (y as f64 + 0.5) / f64::from(size.1);
                let (sin, cos) = theta.sin_cos();
                pixel[..4].copy_from_slice(&((center.0 + r * cos) as f32).to_le_bytes());
                pixel[4..8].copy_from_slice(&((center.1 + r * sin) as f32).to_le_bytes());
                pixel[8..].copy_from_slice(&0_f32.to_le_bytes());
            }
        });
        Image::from_color_float_bytes(size.0, size.1, PixelMode::RgbF, pixels)
    })
}

#[pyfunction]
pub(crate) fn ops_lens_map(py: Python<'_>, size: (u32, u32), coefficients: [f64; 3], center: (f64, f64), focal: (f64, f64)) -> PyResult<Image> {
    if size.0 == 0
        || size.1 == 0
        || coefficients.iter().chain([&center.0, &center.1, &focal.0, &focal.1]).any(|v| !v.is_finite())
        || focal.0 <= 0.0
        || focal.1 <= 0.0
    {
        return Err(PyValueError::new_err("lens maps require positive dimensions and focal lengths, and finite parameters"));
    }
    let mut pixels = buffer(size, 12)?;
    py.detach(|| {
        chunks_mut(&mut pixels, 12 * 4096, |chunk, destination| {
            lens_map(destination, size.0 as usize, chunk * 4096, coefficients, center, focal);
        });
        Image::from_color_float_bytes(size.0, size.1, PixelMode::RgbF, pixels)
    })
}
