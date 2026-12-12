//! ISO 21496-1 gain reconstruction and full-resolution RGB gain generation.

use blanket_core::parallel::{CHUNK_PIXELS, chunks_mut};
use blanket_core::samples::{SampleReader, export_divisor};
use blanket_core::{Image, PixelMode, buffers};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

const OFFSET: f32 = 1.0 / 64.0;

#[pyfunction]
pub(crate) fn hdr_encode_gain(py: Python<'_>, hdr: &Image, base: &Image) -> PyResult<(Image, f32, f32, f32)> {
    if hdr.pixel_mode() != PixelMode::RgbF || base.pixel_mode() != PixelMode::Rgb || base.bit_depth() != 8 || hdr.size() != base.size() {
        return Err(PyValueError::new_err("expected matching linear RGB;F and SDR RGB images"));
    }
    let source = SampleReader::new(hdr)?;
    let decoded = base.pixel_data()?;
    py.detach(|| {
        let table: [f32; 256] = std::array::from_fn(|i| crate::hdr::linearize(i as f64 / 255.0, "srgb", 1.0) as f32 + OFFSET);
        let ratio = |i: usize| (source.get(i) + OFFSET) / table[usize::from(decoded[i])];
        let (mut low, mut high, mut peak) = (1.0_f32, 1.0_f32, 1.0_f32);
        for i in 0..decoded.len() {
            let value = ratio(i);
            low = low.min(value);
            high = high.max(value);
            peak = peak.max(source.get(i));
        }
        // Outward rounding keeps the quantizer and serialized endpoints identical.
        let min = (low.log2() * 65536.0).floor() / 65536.0;
        let max = (high.log2() * 65536.0).ceil().max(1.0) / 65536.0;
        let mut output = buffers::buffer(hdr.size(), 3)?;
        chunks_mut(&mut output, CHUNK_PIXELS * 3, |chunk, dst| {
            for (i, sample) in dst.iter_mut().enumerate() {
                let gain = ratio(chunk * CHUNK_PIXELS * 3 + i).log2();
                *sample = ((gain - min) * (255.0 / (max - min))).round() as u8;
            }
        });
        let map = Image::from_pixels(hdr.width(), hdr.height(), PixelMode::Rgb, output, None)?;
        Ok((map, min, max, peak.log2().max(1.0 / 65536.0)))
    })
}

fn axis(index: usize, input: usize, output: usize) -> (usize, usize, f32) {
    let x = ((index as f64 + 0.5) * input as f64 / output as f64 - 0.5).clamp(0.0, (input - 1) as f64);
    let left = x as usize;
    (left, (left + 1).min(input - 1), x.fract() as f32)
}

#[pyfunction]
pub(crate) fn hdr_apply_gain(py: Python<'_>, base: &Image, map: &Image, parameters: [[f32; 5]; 3], weight: f32) -> PyResult<Image> {
    if !matches!(base.pixel_mode(), PixelMode::L | PixelMode::Rgb)
        || !matches!(map.pixel_mode(), PixelMode::L | PixelMode::Rgb)
        || map.width() == 0
        || map.height() == 0
        || !(0.0..=1.0).contains(&weight)
    {
        return Err(PyValueError::new_err("invalid SDR base, gain map or display weight"));
    }
    for [min, max, gamma, a, b] in parameters {
        if ![min, max, gamma, a, b].into_iter().all(f32::is_finite) || gamma <= 0.0 || min > max || min < -126.0 || max > 126.0 {
            return Err(PyValueError::new_err("invalid ISO gain map parameters"));
        }
    }
    let source = SampleReader::new(base)?;
    let bands = base.pixel_mode().channels();
    let gain = SampleReader::new(map)?;
    let channels = map.pixel_mode().channels();
    let divisor = export_divisor(map);
    let (w, h) = (base.width() as usize, base.height() as usize);
    let (mw, mh) = (map.width() as usize, map.height() as usize);
    py.detach(|| {
        let maximum = export_divisor(base) as usize;
        let linear: Vec<_> = (0..=maximum).map(|i| crate::hdr::linearize(i as f64 / maximum as f64, "srgb", 1.0) as f32).collect();
        let mut output = buffers::buffer(base.size(), 12)?;
        chunks_mut(&mut output, CHUNK_PIXELS * 12, |chunk, dst| {
            for (i, pixel) in dst.as_chunks_mut::<12>().0.iter_mut().enumerate() {
                let index = chunk * CHUNK_PIXELS + i;
                let (x0, x1, fx) = axis(index % w, mw, w);
                let (y0, y1, fy) = axis(index / w, mh, h);
                for (c, bytes) in pixel.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                    let sample = |x, y| gain.get((y * mw + x) * channels + if channels == 1 { 0 } else { c });
                    let row = |y| sample(x0, y) * (1.0 - fx) + sample(x1, y) * fx;
                    let encoded = if mw == w && mh == h {
                        gain.get(index * channels + if channels == 1 { 0 } else { c }) / divisor
                    } else {
                        ((row(y0) * (1.0 - fy) + row(y1) * fy) / divisor).clamp(0.0, 1.0)
                    };
                    let [min, max, gamma, base_offset, alt_offset] = parameters[c];
                    let stops = min + (max - min) * if gamma == 1.0 { encoded } else { encoded.powf(gamma.recip()) };
                    let base_value = linear[source.get(index * bands + if bands == 1 { 0 } else { c }) as usize];
                    let value = if weight == 0.0 { base_value } else { (base_value + base_offset) * (stops * weight).exp2() - alt_offset };
                    bytes.copy_from_slice(&value.clamp(0.0, f32::MAX).to_le_bytes());
                }
            }
        });
        Image::from_color_float_bytes(base.width(), base.height(), PixelMode::RgbF, output)
    })
}
