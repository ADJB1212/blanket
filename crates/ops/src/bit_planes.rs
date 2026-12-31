//! Bit-plane visualization and explicit payload access in unsigned rasters.

use std::simd::Select;
use std::simd::cmp::SimdPartialEq;

use blanket_core::buffers::{copy, output};
use blanket_core::parallel::{CHUNK_PIXELS, chunks_mut, chunks_mut_above, min_parallel_bytes};
use blanket_core::pixels::{Bytes, load};
use blanket_core::raster::alloc_pixels;
use blanket_core::{Image, PixelMode};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(ops_bit_plane, module)?)?;
    module.add_function(wrap_pyfunction!(ops_extract_lsb, module)?)?;
    module.add_function(wrap_pyfunction!(ops_embed_lsb, module)?)?;
    Ok(())
}

struct SampleBit {
    stride: usize,
    offset: usize,
    mask: u8,
}

impl SampleBit {
    fn new(image: &Image, channel: usize, bit: u8) -> PyResult<Self> {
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
            )
        {
            return Err(PyValueError::new_err("bit planes require L, LA, RGB, RGBA, or an I;16 mode"));
        }
        let channels = mode.channels();
        if channel >= channels {
            return Err(PyValueError::new_err("band index out of range"));
        }
        if bit >= image.bit_depth() {
            return Err(PyValueError::new_err("bit index out of range for image depth"));
        }
        let stride = image.raw_bytes_per_pixel();
        let sample_bytes = stride / channels;
        let byte = usize::from(bit / 8);
        let byte = if mode.is_big_endian() { sample_bytes - 1 - byte } else { byte };
        Ok(Self { stride, offset: channel * sample_bytes + byte, mask: 1 << (bit % 8) })
    }

    fn payload_stride(&self) -> usize {
        self.stride * 8
    }

    fn plane(&self, source: &[u8], output: &mut [u8]) {
        match self.stride {
            1 => self.plane_rows::<1>(source, output),
            2 => self.plane_rows::<2>(source, output),
            3 => self.plane_rows::<3>(source, output),
            4 => self.plane_rows::<4>(source, output),
            6 => self.plane_rows::<6>(source, output),
            8 => self.plane_rows::<8>(source, output),
            _ => unreachable!(),
        }
    }

    fn plane_rows<const S: usize>(&self, source: &[u8], output: &mut [u8]) {
        let mask = Bytes::splat(self.mask);
        chunks_mut(output, CHUNK_PIXELS, |i, chunk| {
            let source = &source[i * CHUNK_PIXELS * S..];
            let (blocks, tail) = chunk.as_chunks_mut::<16>();
            for (dst, src) in blocks.iter_mut().zip(source.chunks_exact(16 * S)) {
                let values = load::<S>(src)[self.offset];
                *dst = (values & mask).simd_ne(Bytes::splat(0)).select(Bytes::splat(255), Bytes::splat(0)).to_array();
            }
            for (dst, pixel) in tail.iter_mut().zip(source[blocks.len() * 16 * S..].as_chunks::<S>().0) {
                *dst = if pixel[self.offset] & self.mask == 0 { 0 } else { 255 };
            }
        });
    }

    fn extract<const S: usize>(&self, source: &[u8], output: &mut [u8]) {
        let (pairs, tail) = output.as_chunks_mut::<2>();
        for (pair, block) in pairs.iter_mut().zip(source.chunks_exact(16 * S)) {
            let values = load::<S>(block)[self.offset];
            let bits = (values & Bytes::splat(1)).simd_ne(Bytes::splat(0)).to_bitmask() as u16;
            *pair = bits.reverse_bits().to_be_bytes();
        }
        if let [last] = tail {
            let group = &source[pairs.len() * 16 * S..];
            *last = (0..8).fold(0, |value, bit| (value << 1) | (group[bit * S + self.offset] & 1));
        }
    }

    fn embed<const S: usize>(&self, pixels: &mut [u8], payload: &[u8]) {
        let offset = self.offset;
        assert!(offset < S);
        for (group, &value) in pixels.as_chunks_mut::<S>().0.as_chunks_mut::<8>().0.iter_mut().zip(payload) {
            for (bit, pixel) in group.iter_mut().enumerate() {
                pixel[offset] = (pixel[offset] & !1) | ((value >> (7 - bit)) & 1);
            }
        }
    }

    fn check_capacity(&self, source: &[u8], length: usize) -> PyResult<()> {
        if length > source.len() / self.payload_stride() {
            return Err(PyValueError::new_err("payload exceeds the selected band's capacity"));
        }
        Ok(())
    }
}

#[pyfunction]
fn ops_bit_plane(py: Python<'_>, image: &Image, channel: usize, bit: u8) -> PyResult<Image> {
    let sample = SampleBit::new(image, channel, bit)?;
    let source = image.raw_data()?;
    py.detach(|| {
        let mut pixels = alloc_pixels(source.len() / sample.stride)?;
        sample.plane(source, &mut pixels);
        Image::from_pixels(image.width(), image.height(), PixelMode::L, pixels, None)
    })
}

#[test]
fn plane_checks_unaligned_blocks_tails_and_guards() {
    for stride in [1, 2, 3, 4, 6, 8] {
        for n in [0, 1, 15, 16, 17, 2 * CHUNK_PIXELS + 3, 16 * CHUNK_PIXELS + 1] {
            let source: Vec<_> = (0..=n * stride).map(|i| i.wrapping_mul(79) as u8).collect();
            for offset in 0..stride {
                let sample = SampleBit { stride, offset, mask: 1 << offset };
                let mut output = vec![42; n + 2];
                sample.plane(&source[1..], &mut output[1..=n]);
                assert_eq!((output[0], output[n + 1]), (42, 42));
                for (i, &value) in output[1..=n].iter().enumerate() {
                    assert_eq!(value, if source[1 + i * stride + offset] & sample.mask == 0 { 0 } else { 255 });
                }
            }
        }
    }
}

#[pyfunction]
fn ops_extract_lsb<'py>(py: Python<'py>, image: &Image, channel: usize, length: usize) -> PyResult<Bound<'py, PyBytes>> {
    let sample = SampleBit::new(image, channel, 0)?;
    let source = image.raw_data()?;
    sample.check_capacity(source, length)?;
    PyBytes::new_with(py, length, |payload| {
        py.detach(|| {
            const CHUNK: usize = CHUNK_PIXELS / 8;
            let stride = sample.payload_stride();
            chunks_mut_above(payload, CHUNK, min_parallel_bytes() / 8, |i, chunk| {
                let src = &source[i * CHUNK * stride..];
                match sample.stride {
                    1 => sample.extract::<1>(src, chunk),
                    2 => sample.extract::<2>(src, chunk),
                    3 => sample.extract::<3>(src, chunk),
                    4 => sample.extract::<4>(src, chunk),
                    6 => sample.extract::<6>(src, chunk),
                    8 => sample.extract::<8>(src, chunk),
                    _ => unreachable!(),
                }
            });
        });
        Ok(())
    })
}

#[test]
fn extract_preserves_guard_bytes_and_bit_order() {
    fn check<const S: usize>() {
        for n in [0, 1, 2, 3, 15, 16, 17, 2049] {
            let source: Vec<_> = (0..=n * 8 * S).map(|i| (i * 79 + i / 17) as u8).collect();
            for offset in 0..S {
                let sample = SampleBit { stride: S, offset, mask: 1 };
                let mut output = vec![42; n + 2];
                sample.extract::<S>(&source[1..], &mut output[1..=n]);
                assert_eq!((output[0], output[n + 1]), (42, 42));
                for i in 0..n * 8 {
                    assert_eq!((output[1 + i / 8] >> (7 - i % 8)) & 1, source[1 + i * S + offset] & 1);
                }
            }
        }
    }
    check::<1>();
    check::<2>();
    check::<3>();
    check::<4>();
    check::<6>();
    check::<8>();
}

#[pyfunction]
fn ops_embed_lsb(py: Python<'_>, image: &Image, channel: usize, payload: &[u8]) -> PyResult<Image> {
    let sample = SampleBit::new(image, channel, 0)?;
    let source = image.raw_data()?;
    sample.check_capacity(source, payload.len())?;
    if payload.is_empty() {
        return image.copy(py);
    }
    py.detach(|| {
        let mut pixels = copy(source)?;
        let stride = sample.payload_stride();
        let prefix = &mut pixels[..payload.len() * stride];
        chunks_mut(prefix, CHUNK_PIXELS * sample.stride, |i, chunk| {
            let bytes = &payload[i * (CHUNK_PIXELS / 8)..];
            match sample.stride {
                1 => sample.embed::<1>(chunk, bytes),
                2 => sample.embed::<2>(chunk, bytes),
                3 => sample.embed::<3>(chunk, bytes),
                4 => sample.embed::<4>(chunk, bytes),
                6 => sample.embed::<6>(chunk, bytes),
                8 => sample.embed::<8>(chunk, bytes),
                _ => unreachable!(),
            }
        });
        output(image, image.size(), pixels)
    })
}
