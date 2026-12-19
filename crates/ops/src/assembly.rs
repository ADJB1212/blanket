//! Grid and next-fit decreasing-height shelf layouts.

use std::cmp::Reverse;

use blanket_core::Image;
use blanket_core::parallel::chunks_mut_above;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::ops::{canvas_fill, ops_canvas};

type Size = (u32, u32);
type Rect = (u32, u32, u32, u32);

fn too_large() -> PyErr {
    PyValueError::new_err("sheet dimensions are too large")
}

fn grid(sizes: &[Size], columns: Option<u32>, padding: u32) -> PyResult<(Size, Vec<Rect>)> {
    let count = u32::try_from(sizes.len()).map_err(|_| too_large())?;
    let columns = columns.unwrap_or_else(|| (count - 1).isqrt() + 1).min(count);
    if columns == 0 {
        return Err(PyValueError::new_err("columns must be positive"));
    }
    let rows = count.div_ceil(columns);
    let (w, h) = sizes.iter().fold((0, 0), |(w, h), &(x, y)| (w.max(x), h.max(y)));
    let extent = |cells: u32, side: u32| {
        let gaps = (cells - 1).checked_mul(padding).ok_or_else(too_large)?;
        cells.checked_mul(side).and_then(|n| n.checked_add(gaps)).ok_or_else(too_large)
    };
    let size = (extent(columns, w)?, extent(rows, h)?);
    let boxes = sizes
        .iter()
        .zip(0..count)
        .map(|(&(width, height), i)| {
            let col = i % columns;
            let row = i / columns;
            let x = col * w + col * padding;
            let y = row * h + row * padding;
            (x, y, x + width, y + height)
        })
        .collect();
    Ok((size, boxes))
}

fn shelves(sizes: &[Size], max_width: Option<u32>, padding: u32) -> PyResult<(Size, Vec<Rect>)> {
    let widest = sizes.iter().map(|size| size.0).max().unwrap_or_default();
    let limit = max_width.unwrap_or_else(|| {
        let gap = u128::from(padding);
        let area: u128 = sizes.iter().map(|&(w, h)| (u128::from(w) + gap) * (u128::from(h) + gap)).sum();
        u32::try_from((area - 1).isqrt() + 1 - gap).unwrap_or(u32::MAX).max(widest)
    });
    if limit < widest {
        return Err(PyValueError::new_err("max_width must fit the widest sprite"));
    }
    let mut order = Vec::new();
    if !sizes.is_sorted_by(|left, right| left.1 >= right.1) {
        order.extend(0..sizes.len());
        order.sort_by_key(|&i| Reverse(sizes[i].1));
    }
    let mut boxes = vec![(0, 0, 0, 0); sizes.len()];
    let (mut width, mut height) = (0_u32, 0_u32);
    let (mut x, mut y) = (0_u32, 0_u32);
    for position in 0..sizes.len() {
        let i = order.get(position).copied().unwrap_or(position);
        let (w, h) = sizes[i];
        if w > limit - x {
            x = 0;
            y = height.checked_add(padding).ok_or_else(too_large)?;
        }
        let right = x + w;
        let bottom = y.checked_add(h).ok_or_else(too_large)?;
        boxes[i] = (x, y, right, bottom);
        width = width.max(right);
        height = height.max(bottom);
        x = right.saturating_add(padding).min(limit);
    }
    Ok(((width, height), boxes))
}

fn packed_grid(first: &Image, size: Size, sources: &[&[u8]]) -> PyResult<Image> {
    let stride = first.raw_bytes_per_pixel();
    let pitch = size.0 as usize * stride;
    let tile_bytes = first.width() as usize * stride;
    let height = first.height() as usize;
    let columns = pitch / tile_bytes;
    let len = pitch.checked_mul(size.1 as usize).ok_or_else(too_large)?;
    let mut pixels = blanket_core::raster::alloc_pixels(len)?;
    chunks_mut_above(&mut pixels, pitch.saturating_mul(32), 4 << 20, |band, rows| {
        for (i, row) in rows.chunks_exact_mut(pitch).enumerate() {
            let y = band * 32 + i;
            let start = y % height * tile_bytes;
            let tiles = &sources[y / height * columns..][..columns];
            for (dst, tile) in row.chunks_exact_mut(tile_bytes).zip(tiles) {
                dst.copy_from_slice(&tile[start..start + tile_bytes]);
            }
        }
    });
    blanket_core::buffers::output(first, size, pixels)
}

#[pyfunction]
pub(crate) fn ops_assemble(
    py: Python<'_>, images: Vec<PyRef<'_, Image>>, fill: Vec<i64>, padding: u32, max_pixels: usize, layout: &str, extent: Option<u32>,
) -> PyResult<(Image, Vec<Rect>)> {
    let first: &Image = images.first().ok_or_else(|| PyValueError::new_err("at least one image is required"))?;
    let mut sizes = Vec::with_capacity(images.len());
    for image in &images {
        if image.width() == 0 || image.height() == 0 {
            return Err(PyValueError::new_err("cannot place an empty image"));
        }
        if image.palette().is_some() || image.pixel_mode() != first.pixel_mode() || image.bit_depth() != first.bit_depth() {
            return Err(PyValueError::new_err("sheet images must have matching direct modes and sample depths"));
        }
        sizes.push(image.size());
    }
    let compute = || match layout {
        "grid" => grid(&sizes, extent, padding),
        "shelf" => shelves(&sizes, extent, padding),
        _ => Err(PyValueError::new_err("unknown sheet layout")),
    };
    let (size, boxes) = if sizes.len() >= 256 { py.detach(compute) } else { compute() }?;
    drop(sizes);
    if size.0 as usize > max_pixels / size.1 as usize {
        return Err(PyValueError::new_err("sheet exceeds the image pixel limit"));
    }
    if layout == "grid"
        && padding == 0
        && images.len() > 1
        && images.iter().all(|image| image.size() == first.size())
        && images.len().is_multiple_of((size.0 / first.width()) as usize)
    {
        canvas_fill(first, fill)?;
        let sources = images.iter().map(|image| image.raw_data()).collect::<PyResult<Vec<_>>>()?;
        let sheet = py.detach(|| packed_grid(first, size, &sources))?;
        return Ok((sheet, boxes));
    }
    let mut sheet = ops_canvas(py, first, size, (boxes[0].0.into(), boxes[0].1.into()), fill)?;
    if images.len() == 1 {
        return Ok((sheet, boxes));
    }
    let stride = first.raw_bytes_per_pixel();
    let pitch = size.0 as usize * stride;
    let sources = images.iter().skip(1).map(|image| image.raw_data()).collect::<PyResult<Vec<_>>>()?;
    py.detach(|| -> PyResult<()> {
        let pixels = sheet.pixels_mut()?;
        for (source, &(left, top, right, bottom)) in sources.iter().zip(&boxes[1..]) {
            let rows = &mut pixels[top as usize * pitch..bottom as usize * pitch];
            let row_bytes = (right - left) as usize * stride;
            let offset = left as usize * stride;
            let threshold = if source.len() < 4 << 20 { usize::MAX } else { 4 << 20 };
            chunks_mut_above(rows, pitch.saturating_mul(32), threshold, |band, rows| {
                for (i, row) in rows.chunks_exact_mut(pitch).enumerate() {
                    let start = (band * 32 + i) * row_bytes;
                    row[offset..offset + row_bytes].copy_from_slice(&source[start..start + row_bytes]);
                }
            });
        }
        Ok(())
    })?;
    Ok((sheet, boxes))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grid_ignores_trailing_gaps() {
        let single = [(3, 4)];
        assert_eq!(grid(&single, Some(8), u32::MAX).unwrap(), ((3, 4), vec![(0, 0, 3, 4)]));
        let sizes = [(1, 2), (3, 1), (2, 4)];
        assert_eq!(grid(&sizes, None, 1).unwrap(), ((7, 9), vec![(0, 0, 1, 2), (4, 0, 7, 1), (0, 5, 2, 9)]));
    }

    #[test]
    fn shelves_fit_every_sprite_once_with_requested_spacing() {
        let sizes: Vec<_> = (0..47).map(|i| (i * 7 % 13 + 1, i * 5 % 11 + 1)).collect();
        for limit in [None, Some(13), Some(23), Some(500)] {
            for padding in [0, 1, 7] {
                let ((width, height), boxes) = shelves(&sizes, limit, padding).unwrap();
                assert!(width <= limit.unwrap_or(u32::MAX));
                assert_eq!(boxes.len(), sizes.len());
                assert_eq!(boxes.iter().map(|b| b.2).max(), Some(width));
                assert_eq!(boxes.iter().map(|b| b.3).max(), Some(height));
                for (i, &(x, y, r, b)) in boxes.iter().enumerate() {
                    assert_eq!((r - x, b - y), sizes[i]);
                    for &(left, top, right, bottom) in &boxes[..i] {
                        assert!(r + padding <= left || right + padding <= x || b + padding <= top || bottom + padding <= y);
                    }
                }
            }
        }
    }
}
