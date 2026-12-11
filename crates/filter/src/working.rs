use blanket_core::buffers::{copy, output, reserved, reserved_buffer};
use blanket_core::parallel::{CHUNK_PIXELS, chunks_mut};
use blanket_core::samples::{self, SampleReader};
use blanket_core::{Image, PixelMode};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

pub(super) type Color = [f64; 3];

pub(super) fn zeros<T: Default + Clone>(len: usize) -> PyResult<Vec<T>> {
    let mut values = reserved(len)?;
    values.resize(len, T::default());
    Ok(values)
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct Grid {
    pub(super) width: usize,
    pub(super) height: usize,
}

impl Grid {
    pub(super) fn new(size: (u32, u32)) -> Self {
        Self { width: size.0 as usize, height: size.1 as usize }
    }

    pub(super) fn len(self) -> usize {
        self.width * self.height
    }

    pub(super) fn xy(self, i: usize) -> (usize, usize) {
        (i % self.width, i / self.width)
    }

    pub(super) fn index(self, x: usize, y: usize) -> usize {
        y * self.width + x
    }

    pub(super) fn clamp(self, x: isize, y: isize) -> usize {
        self.index(x.clamp(0, self.width as isize - 1) as usize, y.clamp(0, self.height as isize - 1) as usize)
    }

    pub(super) fn source_coords(self, output: Self, i: usize) -> (f64, f64) {
        let (x, y) = output.xy(i);
        ((x as f64 + 0.5) * self.width as f64 / output.width as f64 - 0.5, (y as f64 + 0.5) * self.height as f64 / output.height as f64 - 0.5)
    }

    pub(super) fn bilinear<const N: usize>(self, x: f64, y: f64, read: impl Fn(usize) -> [f64; N]) -> [f64; N] {
        let (left, top) = (x.floor() as isize, y.floor() as isize);
        let (tx, ty) = (x - x.floor(), y - y.floor());
        let row = |y| {
            let a = read(self.clamp(left, y));
            if tx == 0.0 {
                return a;
            }
            let b = read(self.clamp(left + 1, y));
            std::array::from_fn(|i| a[i] * (1.0 - tx) + b[i] * tx)
        };
        let top_row = row(top);
        if ty == 0.0 {
            return top_row;
        }
        let bottom_row = row(top + 1);
        std::array::from_fn(|i| top_row[i] * (1.0 - ty) + bottom_row[i] * ty)
    }
}

pub(super) struct Raster<'a> {
    image: &'a Image,
    reader: SampleReader<'a>,
    pub(super) grid: Grid,
    pub(super) colors: usize,
    channels: usize,
    maximum: f64,
}

impl<'a> Raster<'a> {
    pub(super) fn new(image: &'a Image) -> PyResult<Self> {
        let grid = Grid::new(image.size());
        if grid.width == 0 || grid.height == 0 {
            return Err(PyValueError::new_err("restoration requires nonempty images"));
        }
        let mode = image.pixel_mode();
        if image.palette().is_some()
            || !matches!(
                mode,
                PixelMode::L
                    | PixelMode::La
                    | PixelMode::Rgb
                    | PixelMode::Rgba
                    | PixelMode::I16
                    | PixelMode::I16L
                    | PixelMode::I16B
                    | PixelMode::I16N
                    | PixelMode::F
                    | PixelMode::RgbF
                    | PixelMode::RgbaF
            )
        {
            return Err(PyValueError::new_err("restoration requires L, LA, RGB, RGBA, I;16, F, RGB;F, or RGBA;F samples"));
        }
        let channels = mode.channels();
        Ok(Self {
            image,
            reader: SampleReader::new(image)?,
            grid,
            colors: if channels < 3 { 1 } else { 3 },
            channels,
            maximum: if mode.is_float() { 1.0 } else { f64::from(samples::maximum(image)) },
        })
    }

    pub(super) fn read(&self) -> PyResult<Vec<Color>> {
        let mut result = reserved(self.grid.len())?;
        for i in 0..self.grid.len() {
            let mut color = [0.0; 3];
            for (c, sample) in color[..self.colors].iter_mut().enumerate() {
                *sample = self.reader.get_f64(i * self.channels + c) / self.maximum;
                if !(0.0..=1.0).contains(sample) {
                    return Err(PyValueError::new_err("restoration requires finite float color samples in [0, 1]"));
                }
            }
            result.push(color);
        }
        Ok(result)
    }

    pub(super) fn write(&self, size: (u32, u32), colors: &[Color]) -> PyResult<Image> {
        self.write_region(size, colors, None)
    }

    pub(super) fn write_region(&self, size: (u32, u32), colors: &[Color], origin: Option<(usize, usize)>) -> PyResult<Image> {
        let mode = self.image.pixel_mode();
        let stride = self.image.raw_bytes_per_pixel();
        let same_size = size == self.image.size();
        let grid = Grid::new(size);
        let mut bytes = if same_size {
            copy(self.reader.bytes())?
        } else {
            let mut bytes = reserved_buffer(size, stride)?;
            bytes.resize(grid.len() * stride, 0);
            bytes
        };
        let sample_bytes = stride / self.channels;
        let write = |data: &mut [u8], sample: f64| match sample_bytes {
            1 => data[0] = sample.round() as u8,
            2 => {
                let sample = sample.round() as u16;
                data.copy_from_slice(&if mode.is_big_endian() { sample.to_be_bytes() } else { sample.to_le_bytes() });
            }
            _ => data.copy_from_slice(&(sample as f32).to_le_bytes()),
        };
        chunks_mut(&mut bytes, CHUNK_PIXELS * stride, |chunk, pixels| {
            for (j, pixel) in pixels.chunks_exact_mut(stride).enumerate() {
                let i = chunk * CHUNK_PIXELS + j;
                for (data, sample) in pixel.chunks_exact_mut(sample_bytes).zip(&colors[i][..self.colors]) {
                    write(data, sample.clamp(0.0, 1.0) * self.maximum);
                }
                if !same_size && self.colors < self.channels {
                    let alpha = &mut pixel[self.colors * sample_bytes..];
                    if let Some((ox, oy)) = origin {
                        let (x, y) = grid.xy(i);
                        let start = self.grid.index(x + ox, y + oy) * stride + self.colors * sample_bytes;
                        alpha.copy_from_slice(&self.reader.bytes()[start..start + sample_bytes]);
                    } else {
                        let (x, y) = self.grid.source_coords(grid, i);
                        let [sample] = self.grid.bilinear(x, y, |j| [self.reader.get_f64(j * self.channels + self.colors)]);
                        write(alpha, sample);
                    }
                }
            }
        });
        output(self.image, size, bytes)
    }
}

pub(super) fn luma([r, g, b]: Color, colors: usize) -> f64 {
    if colors == 1 { r } else { 0.299 * r + 0.587 * g + 0.114 * b }
}

fn sliding_mean<const N: usize>(source: &[[f64; N]], target: &mut [[f64; N]], start: usize, stride: usize, len: usize, radius: usize) {
    let mut begin = 0;
    let mut end = 0;
    let mut sum = [0.0; N];
    for i in 0..len {
        let limit = i.saturating_add(radius).saturating_add(1).min(len);
        while end < limit {
            for (total, value) in sum.iter_mut().zip(source[start + end * stride]) {
                *total += value;
            }
            end += 1;
        }
        let left = i.saturating_sub(radius);
        while begin < left {
            for (total, value) in sum.iter_mut().zip(source[start + begin * stride]) {
                *total -= value;
            }
            begin += 1;
        }
        target[start + i * stride] = sum.map(|v| v / (end - begin) as f64);
    }
}

pub(super) fn box_mean<const N: usize>(grid: Grid, values: &mut [[f64; N]], scratch: &mut [[f64; N]], radius: usize) {
    if radius == 0 {
        return;
    }
    for y in 0..grid.height {
        sliding_mean(values, scratch, y * grid.width, 1, grid.width, radius);
    }
    for x in 0..grid.width {
        sliding_mean(scratch, values, x, grid.width, grid.height, radius);
    }
}

pub(super) fn mean<const N: usize>(grid: Grid, values: &mut [[f64; N]], radius: usize) -> PyResult<()>
where [f64; N]: Default {
    let mut scratch = zeros(grid.len())?;
    box_mean(grid, values, &mut scratch, radius);
    Ok(())
}
