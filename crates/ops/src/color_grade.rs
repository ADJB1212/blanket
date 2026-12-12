//! Linear-light grading for unsigned RGB and RGBA images.

use blanket_convert_kernels::float::transfer as srgb_transfer;
use blanket_core::buffers::{copy, output};
use blanket_core::parallel::{CHUNK_PIXELS, chunks_mut};
use blanket_core::{Image, PixelMode, samples};
use pyo3::exceptions::PyValueError;
use pyo3::marker::Ungil;
use pyo3::prelude::*;

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(ops_color_wheels, module)?)?;
    module.add_function(wrap_pyfunction!(ops_split_tone, module)?)
}

#[pyfunction]
fn ops_color_wheels(py: Python<'_>, image: &Image, lift: [f64; 3], gamma: [f64; 3], gain: [f64; 3], transfer: &str) -> PyResult<Image> {
    validate_offsets("lift", lift)?;
    if gamma.iter().any(|&value| !value.is_finite() || value <= 0.0) {
        return Err(PyValueError::new_err("gamma components must be finite and positive"));
    }
    if gain.iter().any(|&value| !value.is_finite() || value < 0.0) {
        return Err(PyValueError::new_err("gain components must be finite and nonnegative"));
    }
    let power = gamma.map(f64::recip);
    grade(py, image, transfer, |rgb| {
        std::array::from_fn(|c| {
            let lifted = (rgb[c] + (1.0 - rgb[c]) * lift[c]).clamp(0.0, 1.0);
            lifted.powf(power[c]) * gain[c]
        })
    })
}

#[pyfunction]
fn ops_split_tone(py: Python<'_>, image: &Image, shadows: [f64; 3], highlights: [f64; 3], pivot: f64, transfer: &str) -> PyResult<Image> {
    validate_offsets("shadows", shadows)?;
    validate_offsets("highlights", highlights)?;
    if !(0.0 < pivot && pivot < 1.0) {
        return Err(PyValueError::new_err("pivot must be strictly between 0 and 1"));
    }
    grade(py, image, transfer, |rgb| {
        let [r, g, b] = rgb;
        // Rec.709 luminance, with exact luminance for neutral RGB triples.
        let luma = g + (r - g) * 0.2126 + (b - g) * 0.0722;
        let (t, tint) = if luma < pivot { ((pivot - luma) / pivot, shadows) } else { ((luma - pivot) / (1.0 - pivot), highlights) };
        let weight = t * t * (3.0 - 2.0 * t);
        std::array::from_fn(|c| rgb[c] + tint[c] * weight)
    })
}

fn validate_offsets(name: &str, offsets: [f64; 3]) -> PyResult<()> {
    if offsets.iter().any(|value| !(-1.0..=1.0).contains(value)) {
        return Err(PyValueError::new_err(format!("{name} components must be in [-1, 1]")));
    }
    Ok(())
}

pub(super) fn grade(py: Python<'_>, image: &Image, transfer: &str, adjust: impl Fn([f64; 3]) -> [f64; 3] + Sync + Ungil) -> PyResult<Image> {
    let encoding = GradeEncoding::new(image, transfer)?;
    grade_chunks(py, image, |chunk| encoding.adjust_pixels(chunk, image.raw_bytes_per_pixel(), &adjust))
}

pub(super) fn grade_chunks(py: Python<'_>, image: &Image, process: impl Fn(&mut [u8]) + Sync + Ungil) -> PyResult<Image> {
    py.detach(|| {
        let mut pixels = copy(image.raw_data()?)?;
        chunks_mut(&mut pixels, CHUNK_PIXELS * image.raw_bytes_per_pixel(), |_, chunk| process(chunk));
        output(image, image.size(), pixels)
    })
}

pub(super) struct GradeEncoding {
    pub(super) srgb: bool,
    pub(super) sample_bytes: usize,
    pub(super) maximum: f64,
}

impl GradeEncoding {
    pub(super) fn adjust_pixels(&self, pixels: &mut [u8], stride: usize, adjust: impl Fn([f64; 3]) -> [f64; 3]) {
        for pixel in pixels.chunks_exact_mut(stride) {
            let (color, alpha) = pixel.split_at_mut(3 * self.sample_bytes);
            if !alpha.is_empty() && alpha.iter().all(|&byte| byte == 0) {
                continue;
            }
            self.write_rgb(color, adjust(self.read_rgb(color)));
        }
    }

    pub(super) fn new(image: &Image, transfer: &str) -> PyResult<Self> {
        let srgb = match transfer {
            "srgb" => true,
            "linear" => false,
            _ => return Err(PyValueError::new_err("transfer must be 'srgb' or 'linear'")),
        };
        if !matches!(image.pixel_mode(), PixelMode::Rgb | PixelMode::Rgba) {
            return Err(PyValueError::new_err("color grading requires unsigned RGB or RGBA images"));
        }
        Ok(Self { srgb, sample_bytes: image.raw_bytes_per_pixel() / image.pixel_mode().channels(), maximum: f64::from(samples::maximum(image)) })
    }

    pub(super) fn read_sample(&self, sample: &[u8]) -> f64 {
        let value = if self.sample_bytes == 1 { u16::from(sample[0]) } else { u16::from_le_bytes([sample[0], sample[1]]) };
        f64::from(value)
    }

    pub(super) fn write_sample(&self, sample: &mut [u8], value: f64) {
        let mapped = value.round() as u16;
        sample.copy_from_slice(&mapped.to_le_bytes()[..self.sample_bytes]);
    }

    pub(super) fn linearize(&self, sample: f64) -> f64 {
        let value = sample / self.maximum;
        if self.srgb { f64::from(srgb_transfer(value as f32, true)) } else { value }
    }

    pub(super) fn read_rgb(&self, color: &[u8]) -> [f64; 3] {
        std::array::from_fn(|i| self.linearize(self.read_sample(&color[i * self.sample_bytes..])))
    }

    pub(super) fn write_rgb(&self, color: &mut [u8], rgb: [f64; 3]) {
        for (sample, value) in color.chunks_exact_mut(self.sample_bytes).zip(rgb) {
            let clipped = value.clamp(0.0, 1.0);
            let encoded = if self.srgb { f64::from(srgb_transfer(clipped as f32, false)) } else { clipped };
            self.write_sample(sample, encoded * self.maximum);
        }
    }
}
