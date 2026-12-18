//! Subpixel paths from gradients and sampled scalar fields.

mod corners;

use std::num::NonZeroUsize;
use std::simd::Simd;
use std::simd::cmp::SimdPartialOrd;

use blanket_core::buffers::reserved;
use blanket_core::{Image, PixelMode};
pub use corners::filter_corners;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use smallvec::SmallVec;

use crate::edges::{self, CannyResponse};

type Point = (f64, f64);
type Polylines = Vec<Vec<Point>>;

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(filter_edge_paths, module)?)?;
    module.add_function(wrap_pyfunction!(filter_isolines, module)?)?;
    module.add_function(wrap_pyfunction!(corners::filter_corners, module)?)?;
    Ok(())
}

#[derive(Clone, Copy)]
struct Link {
    target: usize,
    segment: usize,
}

struct Vertex {
    point: Point,
    links: SmallVec<[Link; 2]>,
}

#[derive(Default)]
struct Graph {
    vertices: Vec<Vertex>,
    segments: usize,
}

impl Graph {
    fn vertex(&mut self, point: Point) -> usize {
        let index = self.vertices.len();
        self.vertices.push(Vertex { point, links: SmallVec::new() });
        index
    }

    fn connect(&mut self, a: usize, b: usize) {
        for (index, target) in [(a, b), (b, a)] {
            self.vertices[index].links.push(Link { target, segment: self.segments });
        }
        self.segments += 1;
    }

    fn trace(&self, start: usize, mut next: Link, visited: &mut [bool]) -> Vec<Point> {
        let mut path = Vec::with_capacity(4);
        path.push(self.vertices[start].point);
        while !visited[next.segment] {
            visited[next.segment] = true;
            let vertex = &self.vertices[next.target];
            path.push(vertex.point);
            let [a, b] = vertex.links.as_slice() else {
                break;
            };
            next = if a.segment == next.segment { *b } else { *a };
        }
        path
    }

    fn paths(self) -> Polylines {
        let mut visited = vec![false; self.segments];
        let mut paths = Vec::new();
        // Trace open paths from endpoints and junctions before tracing cycles.
        for cycles in [false, true] {
            for (index, vertex) in self.vertices.iter().enumerate() {
                if (vertex.links.len() == 2) != cycles {
                    continue;
                }
                if vertex.links.is_empty() {
                    paths.push(vec![vertex.point]);
                }
                for &link in &vertex.links {
                    if !visited[link.segment] {
                        paths.push(self.trace(index, link, &mut visited));
                    }
                }
            }
        }
        paths
    }
}

fn peak_offset(before: f64, center: f64, after: f64) -> f64 {
    let curvature = (before - center) + (after - center);
    if curvature < 0.0 { (0.5 * (before - after) / curvature).clamp(-0.5, 0.5) } else { 0.0 }
}

fn edge_paths(response: CannyResponse, width: usize) -> Polylines {
    let mut graph = Graph::default();
    if !response.mask.contains(&255) {
        return Vec::new();
    }
    // Suppression clears the border, so every neighbor is in one of these two rows.
    let mut vertices = vec![0; width * 2];
    for (y, row) in response.mask.chunks_exact(width).enumerate() {
        let current = (y & 1) * width;
        let previous = width - current;
        for (x, &edge) in row.iter().enumerate() {
            if edge == 0 {
                continue;
            }
            let index = y * width + x;
            let (dx, dy) = edges::suppression_direction(response.gx[index], response.gy[index]);
            let step = (dy * width as isize + dx) as usize;
            let magnitude = |i: usize| f64::from(response.magnitude[i]);
            let shift = peak_offset(magnitude(index - step), magnitude(index), magnitude(index + step));
            let vertex = graph.vertex((x as f64 + shift * dx as f64, y as f64 + shift * dy as f64));
            vertices[current + x] = vertex;

            let above = index - width;
            for (neighbor, slot) in
                [(index - 1, current + x - 1), (above, previous + x), (above - 1, previous + x - 1), (above + 1, previous + x + 1)]
            {
                if response.mask[neighbor] != 0 {
                    let other = vertices[slot];
                    // An orthogonal connection takes precedence over a diagonal shortcut.
                    let diagonal_shortcut =
                        (neighbor == above - 1 || neighbor == above + 1) && (response.mask[above] != 0 || response.mask[neighbor + width] != 0);
                    if !diagonal_shortcut {
                        graph.connect(vertex, other);
                    }
                }
            }
        }
    }
    drop((response, vertices));
    graph.paths()
}

#[pyfunction]
pub fn filter_edge_paths(py: Python<'_>, image: &Image, low: f64, high: f64, sigma: f64) -> PyResult<Polylines> {
    edges::validate_canny(low, high, sigma)?;
    py.detach(|| {
        let width = image.width() as usize;
        let source = edges::luminance(image)?;
        let response = edges::canny(source, width, image.height() as usize, low, high, sigma as f32)?;
        Ok(edge_paths(response, width))
    })
}

fn scalar_field(image: &Image) -> PyResult<Vec<f32>> {
    if image.width() == 0 || image.height() == 0 {
        return Err(PyValueError::new_err("isolines require a nonempty image"));
    }
    if !matches!(image.pixel_mode(), PixelMode::F | PixelMode::One) {
        return edges::luminance(image);
    }
    let source = image.raw_data()?;
    if image.pixel_mode() == PixelMode::One {
        let mut field = reserved(source.len())?;
        field.extend(source.iter().map(|&value| f32::from(u8::from(value != 0))));
        return Ok(field);
    }
    let samples = source.as_chunks::<4>().0;
    let mut field = reserved(samples.len())?;
    for &sample in samples {
        let value = f32::from_le_bytes(sample);
        if !value.is_finite() {
            return Err(PyValueError::new_err("isolines require finite scalar samples"));
        }
        field.push(value);
    }
    Ok(field)
}

fn isolines<const VECTOR: bool>(field: &[f32], width: usize, height: usize, level: f64) -> Polylines {
    if width < 2 || height < 2 {
        return Vec::new();
    }
    const LANES: usize = 16;
    let rounded = level as f32;
    // Round up so f32 comparisons agree with a level between adjacent samples.
    let threshold = Simd::<f32, LANES>::splat(if f64::from(rounded) < level { rounded.next_up() } else { rounded });
    let mut graph = Graph::default();
    let mut horizontal = vec![None::<NonZeroUsize>; width - 1];
    let mut emit = |index, above: &mut Option<NonZeroUsize>, left: &mut Option<usize>| {
        let indices = [index, index + 1, index + width + 1, index + width];
        let values = indices.map(|i| f64::from(field[i]) - level);
        let high = values.map(|value| value >= 0.0);
        if high.iter().all(|&value| value == high[0]) {
            return;
        }
        let mut sides = [above.take().map(|slot| slot.get() - 1), None, None, left.take()];
        let mut crossings = [0; 4];
        let mut count = 0;
        for (side, (a, b, vertical)) in sides.iter_mut().zip([(0, 1, false), (1, 2, true), (3, 2, false), (0, 3, true)]) {
            if high[a] == high[b] {
                continue;
            }
            let start = indices[a];
            crossings[count] = *side.get_or_insert_with(|| {
                let t = values[a] / (values[a] - values[b]);
                let origin = ((start % width) as f64, (start / width) as f64);
                let point = if vertical { (origin.0, origin.1 + t) } else { (origin.0 + t, origin.1) };
                graph.vertex(point)
            });
            count += 1;
        }
        *above = sides[2].and_then(|index| NonZeroUsize::new(index + 1));
        *left = sides[1];
        if count == 2 {
            graph.connect(crossings[0], crossings[1]);
        } else if values[0] * values[2] >= values[1] * values[3] {
            // The bilinear saddle connects the top-left and bottom-right regions.
            graph.connect(crossings[0], crossings[1]);
            graph.connect(crossings[2], crossings[3]);
        } else {
            graph.connect(crossings[0], crossings[3]);
            graph.connect(crossings[1], crossings[2]);
        }
    };
    for y in 0..height - 1 {
        let row = y * width;
        // A crossing on a shared side guarantees that both cells are visited.
        let mut left = None;
        let mut x = 0;
        while VECTOR && x + LANES < width {
            let index = row + x;
            let above = &field[index..];
            let below = &field[index + width..];
            let high = |samples| Simd::<f32, LANES>::from_slice(samples).simd_ge(threshold);
            let top_left = high(above);
            let mixed = (top_left ^ high(&above[1..])) | (top_left ^ high(below)) | (top_left ^ high(&below[1..]));
            let mut active = mixed.to_bitmask();
            while active != 0 {
                let lane = active.trailing_zeros() as usize;
                emit(index + lane, &mut horizontal[x + lane], &mut left);
                active &= active - 1;
            }
            x += LANES;
        }
        for (x, above) in horizontal.iter_mut().enumerate().skip(x) {
            emit(row + x, above, &mut left);
        }
    }
    let mut paths = graph.paths();
    for path in &mut paths {
        path.dedup();
    }
    paths.retain(|path| path.len() > 1);
    paths
}

#[pyfunction]
pub fn filter_isolines(py: Python<'_>, image: &Image, level: f64) -> PyResult<Polylines> {
    if !level.is_finite() {
        return Err(PyValueError::new_err("level must be finite"));
    }
    py.detach(|| {
        let field = scalar_field(image)?;
        Ok(isolines::<true>(&field, image.width() as usize, image.height() as usize, level))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vector_isolines_match_scalar_paths_and_order() {
        let base = 0.5_f32;
        let between = (f64::from(base) + f64::from(base.next_up())) / 2.0;
        let values = [-f32::MAX, -0.25, -0.0, 0.25, base, base.next_up(), 1.0, f32::MAX];
        for width in [1, 2, 15, 16, 17, 18, 31, 32, 33, 35] {
            for height in [1, 2, 9] {
                let count = width * height;
                let input: Vec<_> = (0..count + 2).map(|i| values[(i * 37 + i / 3) % values.len()]).collect();
                let field = &input[1..=count];
                for level in [-f64::MAX, -0.25, 0.0, f64::MIN_POSITIVE, f64::from(base), between, 1.0, f64::MAX] {
                    assert_eq!(isolines::<true>(field, width, height, level), isolines::<false>(field, width, height, level));
                }
            }
        }
    }
}
