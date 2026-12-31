//! Color palette generation and mapping. All pixel work runs without the GIL.
// Quantization follows Pillow's Quant.c and QuantOctree.c; see licenses/Pillow-*LICENSE.
#[cfg(test)]
use std::cmp::Reverse;

use blanket_core::parallel::{CHUNK_PIXELS, chunks_mut, min_parallel_bytes, should_parallel};
use blanket_core::raster::{Image, PixelMode};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};

use crate::quantize_simd::PaletteSearch;

type Color = [u8; 4];
type Histogram = Vec<(Color, u64)>;

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(quantize, module)?)?;
    module.add_function(wrap_pyfunction!(_shared_palette, module)?)?;
    Ok(())
}

#[pyfunction]
fn _shared_palette(py: Python<'_>, images: Vec<PyRef<'_, Image>>, colors: usize, alpha_threshold: Option<u8>) -> PyResult<Vec<Image>> {
    if images.is_empty() || !(1..=256).contains(&colors) || alpha_threshold == Some(0) {
        return Err(PyValueError::new_err("expected frames, 1 to 256 colors, and an optional alpha threshold from 1 to 255"));
    }
    let frames: Vec<&Image> = images.iter().map(|image| &**image).collect();
    let sources = frames
        .iter()
        .map(|image| {
            if image.pixel_mode() != PixelMode::Rgba || image.bit_depth() != 8 || image.width() == 0 || image.height() == 0 {
                return Err(PyValueError::new_err("shared palettes require nonempty 8-bit RGBA frames"));
            }
            Ok(image.pixel_data()?.as_chunks::<4>().0)
        })
        .collect::<PyResult<Vec<_>>>()?;
    py.detach(|| {
        let threshold = alpha_threshold.unwrap_or(1);
        let mut counts = FxHashMap::<u32, u64>::default();
        let mut transparent = false;
        for &[r, g, b, a] in sources.iter().flat_map(|pixels| pixels.iter()) {
            if alpha_threshold.is_none() && a != 0 && a != 255 {
                return Err(PyValueError::new_err("partial alpha requires an explicit alpha_threshold"));
            }
            if a < threshold {
                transparent = true;
            } else {
                *counts.entry(key([r, g, b, 255])).or_default() += 1;
            }
        }
        let opaque_colors = colors - usize::from(transparent);
        if opaque_colors == 0 && !counts.is_empty() {
            return Err(PyValueError::new_err("the palette needs room for both opaque and transparent colors"));
        }
        let mut histogram: Histogram = counts.into_iter().map(|(color, count)| (color.to_ne_bytes(), count)).collect();
        histogram.sort_unstable_by_key(|(color, _)| *color);
        let mut entries = if histogram.is_empty() { Vec::new() } else { median_cut(&mut histogram, opaque_colors, &mut Vec::new()) };
        let search = PaletteSearch::new(&entries);
        let lookup: FxHashMap<_, _> =
            histogram.iter().map(|&(color, _)| (key(color), (search.nearest(color) + usize::from(transparent)) as u8)).collect();
        if transparent {
            entries.insert(0, [0; 4]);
        }
        frames
            .iter()
            .zip(sources)
            .map(|(image, pixels)| {
                let mut indices = blanket_core::buffers::reserved(pixels.len())?;
                indices.extend(pixels.iter().map(|&[r, g, b, a]| if a < threshold { 0 } else { lookup[&key([r, g, b, 255])] }));
                let mut result = Image::from_pixels(image.width(), image.height(), PixelMode::L, indices, None)?;
                let mode = if transparent { PixelMode::Rgba } else { PixelMode::Rgb };
                result.set_palette_data(Some((mode, entries.iter().flat_map(|entry| entry[..mode.channels()].iter().copied()).collect())))?;
                Ok(result)
            })
            .collect()
    })
}

fn key(color: Color) -> u32 {
    u32::from_ne_bytes(color)
}

/// Expand an L, RGB, or RGBA pixel to the RGBA color used for palette work.
#[inline(always)]
fn color_of<const C: usize>(pixel: &[u8; C]) -> Color {
    std::array::from_fn(|c| if c == 3 { pixel.get(3).copied().unwrap_or(255) } else { pixel[c.min(C - 1)] })
}

fn distance(a: Color, b: Color) -> u32 {
    a.iter().zip(b).map(|(&a, b)| (i32::from(a) - i32::from(b)).unsigned_abs().pow(2)).sum()
}

fn average(histogram: &[(Color, u64)]) -> Color {
    let count: u64 = histogram.iter().map(|(_, n)| n).sum();
    std::array::from_fn(|c| {
        let sum: u64 = histogram.iter().map(|(color, n)| u64::from(color[c]) * n).sum();
        ((sum + count / 2) / count.max(1)) as u8
    })
}

// Pillow's supplied-palette converter searches on a six-bit RGB grid.
fn palette_nearest(color: Color, palette: &PaletteSearch<'_>, cache: &mut [u16]) -> usize {
    let key = ((color[0] as usize >> 2) << 12) | ((color[1] as usize >> 2) << 6) | (color[2] as usize >> 2);
    // One-based indices let the allocator supply zero-filled cache pages lazily.
    if cache[key] == 0 {
        cache[key] = palette.nearest([color[0] & 252, color[1] & 252, color[2] & 252, 255]) as u16 + 1;
    }
    usize::from(cache[key] - 1)
}

fn color_histogram<const C: usize>(source: &[u8]) -> Histogram {
    if C == 1 {
        return grayscale_histogram(source);
    }
    let pixels = source.as_chunks::<C>().0;
    let count = |pixels: &[[u8; C]]| {
        let mut counts = FxHashMap::<u32, u64>::default();
        // Neighboring pixels usually repeat; count a run with one lookup.
        let mut run: Option<(u32, u64)> = None;
        for pixel in pixels {
            let color = key(color_of(pixel));
            match &mut run {
                Some((current, n)) if *current == color => *n += 1,
                _ => {
                    if let Some((current, n)) = run {
                        *counts.entry(current).or_insert(0) += n;
                    }
                    run = Some((color, 1));
                }
            }
        }
        if let Some((current, n)) = run {
            *counts.entry(current).or_insert(0) += n;
        }
        counts
    };
    let counts = if should_parallel(pixels.len(), CHUNK_PIXELS * 4, min_parallel_bytes()) {
        pixels.par_chunks(CHUNK_PIXELS * 4).map(count).reduce(FxHashMap::default, |mut a, mut b| {
            if a.len() < b.len() {
                std::mem::swap(&mut a, &mut b);
            }
            for (color, n) in b {
                *a.entry(color).or_default() += n;
            }
            a
        })
    } else {
        count(pixels)
    };
    let mut histogram: Histogram = counts.into_iter().map(|(color, n)| (color.to_ne_bytes(), n)).collect();
    // Tree ordering is part of the existing palette selection/tie behavior.
    histogram.sort_unstable_by_key(|(color, _)| *color);
    histogram
}

fn grayscale_histogram(source: &[u8]) -> Histogram {
    let count = |source: &[u8]| {
        let mut counts = Box::new([0_u64; 256]);
        let mut run: Option<(u8, u64)> = None;
        for &value in source {
            match &mut run {
                Some((current, n)) if *current == value => *n += 1,
                _ => {
                    if let Some((current, n)) = run {
                        counts[usize::from(current)] += n;
                    }
                    run = Some((value, 1));
                }
            }
        }
        if let Some((current, n)) = run {
            counts[usize::from(current)] += n;
        }
        counts
    };
    let counts = if should_parallel(source.len(), CHUNK_PIXELS * 4, min_parallel_bytes()) {
        source.par_chunks(CHUNK_PIXELS * 4).map(count).reduce(
            || Box::new([0; 256]),
            |mut a, b| {
                for (a, &b) in a.iter_mut().zip(b.iter()) {
                    *a += b;
                }
                a
            },
        )
    } else {
        count(source)
    };
    counts
        .iter()
        .copied()
        .enumerate()
        .filter(|&(_, count)| count != 0)
        .map(|(value, count)| ([value as u8, value as u8, value as u8, 255], count))
        .collect()
}

/// Map every pixel through the exact color table built from the histogram.
fn map_colors<const C: usize>(source: &[u8], lookup: &FxHashMap<u32, u8>, indices: &mut [u8]) {
    let pixels = source.as_chunks::<C>().0;
    chunks_mut(indices, CHUNK_PIXELS, |chunk, out| {
        let start = chunk * CHUNK_PIXELS;
        let mut last: Option<(u32, u8)> = None;
        for (index, pixel) in out.iter_mut().zip(&pixels[start..]) {
            let color = key(color_of(pixel));
            *index = match last {
                Some((current, index)) if current == color => index,
                _ => {
                    let index = lookup[&color];
                    last = Some((color, index));
                    index
                }
            };
        }
    });
}

fn fixed_palette(image: &Image, source: &[u8], reference: &Image, dither: i32) -> PyResult<Image> {
    let (mode, data) = reference.palette().as_ref().ok_or_else(|| PyValueError::new_err("bad mode for palette image"))?;
    let mut entries: Vec<Color> = data.chunks_exact(mode.channels()).map(|v| [v[0], v[1], v[2], 255]).collect();
    if entries.is_empty() {
        entries.push([0, 0, 0, 255]);
    }
    let search = PaletteSearch::new(&entries);
    let mut indices = vec![0; image.width() as usize * image.height() as usize];
    if image.pixel_mode() != PixelMode::Rgb {
        return Err(PyValueError::new_err("only RGB or L mode images can be quantized to a palette"));
    } else if dither == 0 {
        // Each worker owns its cache and output. No atomics or per-pixel locks.
        let chunk_pixels = if should_parallel(indices.len(), CHUNK_PIXELS * 8, min_parallel_bytes()) {
            indices.len().div_ceil(rayon::current_num_threads()).max(CHUNK_PIXELS * 8)
        } else {
            indices.len().max(1)
        };
        // Keep one search cache per partition instead of rebuilding it every 128K pixels.
        chunks_mut(&mut indices, chunk_pixels, |chunk, out| {
            let mut cache = vec![0u16; 64 * 64 * 64];
            let start = chunk * chunk_pixels * 3;
            for (pixel, index) in source[start..start + out.len() * 3].as_chunks::<3>().0.iter().zip(out) {
                *index = palette_nearest([pixel[0], pixel[1], pixel[2], 255], &search, &mut cache) as u8;
            }
        });
    } else if !indices.is_empty() {
        // Error diffusion is ordered across rows; parallelizing it changes the
        // result. Cache and SIMD accelerate palette searches within that order.
        let width = image.width() as usize;
        let mut cache = vec![0u16; 64 * 64 * 64];
        // Like Pillow, keep one error row: entry x + 1 still holds the previous
        // row's contribution to this pixel while entry x receives the next
        // row's. Same-row error stays in registers instead of memory.
        let mut errors = vec![[0i32; 3]; width + 1];
        for (row, out) in source.chunks_exact(width * 3).zip(indices.chunks_exact_mut(width)) {
            let (mut right, mut below, mut below_right) = ([0i32; 3], [0i32; 3], [0i32; 3]);
            for (x, (pixel, index)) in row.as_chunks::<3>().0.iter().zip(out.iter_mut()).enumerate() {
                let mut adjusted = [0, 0, 0, 255];
                for c in 0..3 {
                    adjusted[c] = (i32::from(pixel[c]) + (right[c] + errors[x + 1][c]) / 16).clamp(0, 255) as u8;
                }
                let i = palette_nearest(adjusted, &search, &mut cache);
                *index = i as u8;
                for c in 0..3 {
                    let error = i32::from(adjusted[c]) - i32::from(entries[i][c]);
                    errors[x][c] = 3 * error + below[c];
                    below[c] = 5 * error + below_right[c];
                    below_right[c] = error;
                    right[c] = 7 * error;
                }
            }
            // Pillow seeds the row end with its blue accumulators for all bands.
            errors[width] = [below[2], below_right[2], below_right[2]];
        }
    }
    let mut result = Image::from_pixels(image.width(), image.height(), PixelMode::L, indices, None)?;
    result.copy_palette_from(reference);
    Ok(result)
}

fn sort_channel(histogram: &mut [(Color, u64)], channel: usize, scratch: &mut Histogram) {
    if histogram.len() < 256 {
        histogram.sort_by_key(|(color, _)| color[channel]);
        return;
    }
    let mut offsets = [0; 256];
    for (color, _) in histogram.iter() {
        offsets[color[channel] as usize] += 1;
    }
    let mut start = 0;
    for offset in &mut offsets {
        let count = *offset;
        *offset = start;
        start += count;
    }
    scratch.resize(histogram.len(), ([0; 4], 0));
    for &entry in histogram.iter() {
        let offset = &mut offsets[entry.0[channel] as usize];
        scratch[*offset] = entry;
        *offset += 1;
    }
    histogram.copy_from_slice(scratch);
}

fn median_cut(histogram: &mut [(Color, u64)], colors: usize, preferred: &mut Vec<u8>) -> Vec<Color> {
    struct Node {
        start: usize,
        end: usize,
        population: u64,
        children: Option<(usize, usize)>,
    }
    fn push(heap: &mut Vec<usize>, nodes: &[Node], value: usize) {
        let mut index = heap.len();
        heap.push(value);
        while index > 0 {
            let parent = (index - 1) / 2;
            if nodes[value].population <= nodes[heap[parent]].population {
                break;
            }
            heap[index] = heap[parent];
            index = parent;
        }
        heap[index] = value;
    }
    fn pop(heap: &mut Vec<usize>, nodes: &[Node]) -> Option<usize> {
        let first = *heap.first()?;
        let value = heap.pop().unwrap();
        if !heap.is_empty() {
            let mut index = 0;
            while index * 2 + 1 < heap.len() {
                let mut child = index * 2 + 1;
                if child + 1 < heap.len() && nodes[heap[child]].population < nodes[heap[child + 1]].population {
                    child += 1;
                }
                if nodes[value].population > nodes[heap[child]].population {
                    break;
                }
                heap[index] = heap[child];
                index = child;
            }
            heap[index] = value;
        }
        Some(first)
    }
    let mut scale = 0;
    while histogram.len() > 65536 && scale < 8 {
        let mut cells = FxHashSet::default();
        for (color, _) in histogram.iter() {
            cells.insert([color[0] >> scale, color[1] >> scale, color[2] >> scale]);
            if cells.len() > 65536 {
                break;
            }
        }
        if cells.len() <= 65536 {
            break;
        }
        scale += 1;
    }
    let mut nodes = vec![Node { start: 0, end: histogram.len(), population: histogram.iter().map(|(_, n)| n).sum(), children: None }];
    let mut heap = vec![0];
    let mut scratch = Vec::new();
    let mut leaves = 1;
    while leaves < colors {
        let Some(index) = pop(&mut heap, &nodes) else { break };
        let node = &nodes[index];
        let (start, end, population) = (node.start, node.end, node.population);
        let data = &mut histogram[start..end];
        let mut low = [255; 3];
        let mut high = [0; 3];
        for (color, _) in data.iter() {
            for channel in 0..3 {
                low[channel] = low[channel].min(color[channel] >> scale);
                high[channel] = high[channel].max(color[channel] >> scale);
            }
        }
        if low == high {
            continue;
        }
        let channel = (0..3).max_by_key(|&c| (u32::from(high[c] - low[c]) * [77, 150, 29][c], 3 - c)).unwrap();
        sort_channel(data, channel, &mut scratch);
        data.reverse();
        let mut count = 0;
        let mut split = 0;
        while split < data.len() {
            count += data[split].1;
            split += 1;
            if count * 2 > population {
                break;
            }
        }
        while split < data.len() && data[split].0[channel] >> scale == data[split - 1].0[channel] >> scale {
            count += data[split].1;
            split += 1;
        }
        if split == data.len() {
            let value = data.last().unwrap().0[channel] >> scale;
            while split > 0 && data[split - 1].0[channel] >> scale == value {
                split -= 1;
                count -= data[split].1;
            }
        }
        let left = nodes.len();
        nodes.push(Node { start, end: start + split, population: count, children: None });
        nodes.push(Node { start: start + split, end, population: population - count, children: None });
        nodes[index].children = Some((left, left + 1));
        push(&mut heap, &nodes, left);
        push(&mut heap, &nodes, left + 1);
        leaves += 1;
    }
    preferred.resize(histogram.len(), 0);
    let mut entries = Vec::new();
    let mut stack = vec![0];
    while let Some(index) = stack.pop() {
        let node = &nodes[index];
        if let Some((left, right)) = node.children {
            stack.push(right);
            stack.push(left);
        } else {
            preferred[node.start..node.end].fill(entries.len() as u8);
            entries.push(average(&histogram[node.start..node.end]));
        }
    }
    entries
}

fn maximum_coverage(histogram: &Histogram, colors: usize) -> Vec<Color> {
    let mean = average(histogram);
    let first = histogram.iter().max_by_key(|(color, _)| distance(*color, mean)).unwrap().0;
    let mut palette = vec![first];
    let mut distances = vec![u32::MAX; histogram.len()];
    while palette.len() < colors.min(histogram.len()) {
        let last = *palette.last().unwrap();
        // Ties select the last maximum, matching a serial scan.
        let farthest = |offset: usize, distances: &mut [u32], entries: &[(Color, u64)]| {
            let mut best = (0, 0);
            for (i, (d, (color, _))) in distances.iter_mut().zip(entries).enumerate() {
                *d = (*d).min(distance(*color, last));
                if *d >= best.0 {
                    best = (*d, offset + i);
                }
            }
            best
        };
        let later = |a: (u32, usize), b: (u32, usize)| if b.0 > a.0 || (b.0 == a.0 && b.1 > a.1) { b } else { a };
        let (d, i) = if should_parallel(histogram.len(), CHUNK_PIXELS, CHUNK_PIXELS) {
            distances
                .par_chunks_mut(CHUNK_PIXELS)
                .zip(histogram.par_chunks(CHUNK_PIXELS))
                .enumerate()
                .map(|(chunk, (distances, entries))| farthest(chunk * CHUNK_PIXELS, distances, entries))
                .reduce(|| (0, 0), later)
        } else {
            farthest(0, &mut distances, histogram)
        };
        if d == 0 {
            break;
        }
        palette.push(histogram[i].0);
    }
    palette
}

/// Pillow's FASTOCTREE: accumulate colors into a fixed fine cube, keep the
/// used coarse cells plus the most populous fine cells, then map every pixel
/// through a lookup cube. Both passes are one indexed access per pixel.
#[derive(Clone, Copy, Default)]
#[repr(C)]
struct Bucket {
    count: u64,
    sums: [u64; 4],
}

impl Bucket {
    fn add(&mut self, other: &Bucket) {
        self.count += other.count;
        for (sum, other) in self.sums.iter_mut().zip(other.sums) {
            *sum += other;
        }
    }

    fn subtract(&mut self, other: &Bucket) {
        self.count = self.count.saturating_sub(other.count);
        for (sum, other) in self.sums.iter_mut().zip(other.sums) {
            *sum = sum.saturating_sub(other);
        }
    }

    fn average(&self) -> Color {
        if self.count == 0 {
            return [0; 4];
        }
        self.sums.map(|sum| (sum as f32 / self.count as f32) as u8)
    }
}

struct Cube {
    bits: [u32; 4],
    buckets: Vec<Bucket>,
}

#[inline(always)]
fn cube_offset(bits: [u32; 4], coordinates: [u32; 4]) -> usize {
    let [_, g, b, a] = bits;
    ((coordinates[0] << (g + b + a)) | (coordinates[1] << (b + a)) | (coordinates[2] << a) | coordinates[3]) as usize
}

#[inline(always)]
fn cube_index(bits: [u32; 4], color: Color) -> usize {
    cube_offset(bits, std::array::from_fn(|c| u32::from(color[c]) >> (8 - bits[c])))
}

impl Cube {
    fn new(bits: [u32; 4]) -> Self {
        Self { bits, buckets: vec![Bucket::default(); 1 << bits.iter().sum::<u32>()] }
    }

    #[inline(always)]
    fn offset(&self, coordinates: [u32; 4]) -> usize {
        cube_offset(self.bits, coordinates)
    }

    #[inline(always)]
    fn index(&self, color: Color) -> usize {
        cube_index(self.bits, color)
    }

    fn used(&self) -> usize {
        self.buckets.iter().filter(|bucket| bucket.count > 0).count()
    }

    /// Shrink or expand to another resolution, summing or replicating cells.
    fn resized(&self, bits: [u32; 4]) -> Cube {
        let mut result = Cube::new(bits);
        let source_shift: [u32; 4] = std::array::from_fn(|c| bits[c].saturating_sub(self.bits[c]));
        let target_shift: [u32; 4] = std::array::from_fn(|c| self.bits[c].saturating_sub(bits[c]));
        let width: [u32; 4] = std::array::from_fn(|c| 1 << self.bits[c].max(bits[c]));
        for r in 0..width[0] {
            for g in 0..width[1] {
                for b in 0..width[2] {
                    for a in 0..width[3] {
                        let position = [r, g, b, a];
                        let source = self.offset(std::array::from_fn(|c| position[c] >> source_shift[c]));
                        let target = result.offset(std::array::from_fn(|c| position[c] >> target_shift[c]));
                        result.buckets[target].add(&self.buckets[source]);
                    }
                }
            }
        }
        result
    }

    /// Match the host C runtime's ordering of equal-population cells.
    fn sorted(&self, limit: usize) -> Vec<Bucket> {
        unsafe extern "C" {
            fn qsort(
                base: *mut std::ffi::c_void, count: usize, size: usize,
                compare: unsafe extern "C" fn(*const std::ffi::c_void, *const std::ffi::c_void) -> i32,
            );
        }
        unsafe extern "C" fn compare(left: *const std::ffi::c_void, right: *const std::ffi::c_void) -> i32 {
            // SAFETY: qsort passes aligned elements from the Bucket slice below.
            let (left, right) = unsafe { (&*left.cast::<Bucket>(), &*right.cast::<Bucket>()) };
            right.count.cmp(&left.count) as i32
        }
        let mut buckets = self.buckets.clone();
        // SAFETY: the allocation contains exactly len initialized Bucket values;
        // the callback reads them without retaining pointers or unwinding.
        unsafe { qsort(buckets.as_mut_ptr().cast(), buckets.len(), size_of::<Bucket>(), compare) };
        buckets.truncate(limit);
        buckets
    }

    fn subtract(&mut self, buckets: &[Bucket]) {
        for bucket in buckets.iter().filter(|bucket| bucket.count > 0) {
            let index = self.index(bucket.average());
            self.buckets[index].subtract(bucket);
        }
    }
}

fn palette_lookup(fine_bits: [u32; 4], coarse_bits: [u32; 4], palette: &[Bucket], coarse_count: usize) -> Vec<u8> {
    let mut coarse = vec![0_u8; 1 << coarse_bits.iter().sum::<u32>()];
    for (i, bucket) in palette[..coarse_count].iter().enumerate().rev() {
        coarse[cube_index(coarse_bits, bucket.average())] = i as u8;
    }
    let shifts: [u32; 4] = std::array::from_fn(|c| fine_bits[c] - coarse_bits[c]);
    let mut table = Vec::with_capacity(1 << fine_bits.iter().sum::<u32>());
    for r in 0..1 << fine_bits[0] {
        for g in 0..1 << fine_bits[1] {
            for b in 0..1 << fine_bits[2] {
                for a in 0..1 << fine_bits[3] {
                    let position = [r, g, b, a];
                    let index = cube_offset(coarse_bits, std::array::from_fn(|c| position[c] >> shifts[c]));
                    table.push(coarse[index]);
                }
            }
        }
    }
    for (i, bucket) in palette.iter().enumerate().skip(coarse_count).rev() {
        table[cube_index(fine_bits, bucket.average())] = i as u8;
    }
    table
}

fn octree<const C: usize>(source: &[u8], colors: usize, alpha: bool) -> (Vec<Color>, Vec<u8>) {
    let (fine_bits, coarse_bits) = if alpha { ([3, 4, 3, 3], [2, 2, 2, 2]) } else { ([4, 4, 4, 0], [2, 2, 2, 0]) };
    let pixels = source.as_chunks::<C>().0;
    let transparent = pixels.iter().map(color_of).find(|color| color[3] == 0).unwrap_or([0; 4]);
    let color_of = |pixel: &[u8; C]| {
        let color = color_of(pixel);
        if alpha && color[3] == 0 { transparent } else { color }
    };
    let accumulate = |pixels: &[[u8; C]]| {
        let mut cube = Cube::new(fine_bits);
        for pixel in pixels {
            let color = color_of(pixel);
            let index = cube.index(color);
            let bucket = &mut cube.buckets[index];
            bucket.count += 1;
            for (sum, value) in bucket.sums.iter_mut().zip(color) {
                *sum += u64::from(value);
            }
        }
        cube
    };
    let fine = if should_parallel(pixels.len(), CHUNK_PIXELS * 16, min_parallel_bytes()) {
        pixels.par_chunks(CHUNK_PIXELS * 16).map(accumulate).reduce(
            || Cube::new(fine_bits),
            |mut a, b| {
                for (a, b) in a.buckets.iter_mut().zip(&b.buckets) {
                    a.add(b);
                }
                a
            },
        )
    } else {
        accumulate(pixels)
    };

    let mut coarse = fine.resized(coarse_bits);
    let mut coarse_count = coarse.used().min(colors);
    let mut fine_count = colors - coarse_count;
    let fine_palette = fine.sorted(colors);
    // Fine cells replace their share of the coarse cells. Cleared coarse
    // cells free palette slots for further fine cells.
    coarse.subtract(&fine_palette[..fine_count]);
    while coarse_count > coarse.used() {
        let subtracted = fine_count;
        coarse_count = coarse.used();
        fine_count = colors - coarse_count;
        coarse.subtract(&fine_palette[subtracted..fine_count]);
    }
    let coarse_palette = coarse.sorted(coarse_count);
    let palette: Vec<Bucket> = coarse_palette[..coarse_count].iter().chain(&fine_palette[..fine_count]).copied().collect();

    // Coarse entries claim whole coarse cells; fine entries then override
    // their own cell. Lower indices win ties, as in Pillow's reverse loop.
    let table = palette_lookup(fine_bits, coarse_bits, &palette, coarse_count);
    drop(fine);
    drop(coarse);

    let mut indices = vec![0; pixels.len()];
    chunks_mut(&mut indices, CHUNK_PIXELS, |chunk, out| {
        let start = chunk * CHUNK_PIXELS;
        for (index, pixel) in out.iter_mut().zip(&pixels[start..]) {
            *index = table[cube_index(fine_bits, color_of(pixel))];
        }
    });
    (palette.iter().map(Bucket::average).collect(), indices)
}

fn refine(histogram: &Histogram, palette: &mut [Color], threshold: u64) {
    let mut previous = vec![u16::MAX; histogram.len()];
    loop {
        let search = PaletteSearch::new(palette);
        let empty = || (vec![[0_u64; 5]; palette.len()], 0_u64);
        let accumulate = |(mut sums, mut changed): (Vec<[u64; 5]>, u64), (old, (color, count)): (&mut u16, &(Color, u64))| {
            let i = search.nearest(*color);
            if i as u16 != *old {
                changed += count;
                *old = i as u16;
            }
            sums[i][4] += count;
            for (sum, &value) in sums[i][..4].iter_mut().zip(color) {
                *sum += u64::from(value) * count;
            }
            (sums, changed)
        };
        let (sums, changed) = if should_parallel(histogram.len(), 1, CHUNK_PIXELS) {
            previous.par_iter_mut().zip(histogram.par_iter()).with_min_len(CHUNK_PIXELS).fold(empty, accumulate).reduce(
                empty,
                |(mut a, changed_a), (b, changed_b)| {
                    for (a, b) in a.iter_mut().zip(b) {
                        for (a, b) in a.iter_mut().zip(b) {
                            *a += b;
                        }
                    }
                    (a, changed_a + changed_b)
                },
            )
        } else {
            previous.iter_mut().zip(histogram).fold(empty(), accumulate)
        };
        for (entry, sums) in palette.iter_mut().zip(sums) {
            if sums[4] != 0 {
                *entry = std::array::from_fn(|c| ((sums[c] + sums[4] / 2) / sums[4]) as u8);
            }
        }
        if changed <= threshold {
            break;
        }
    }
}

/// Median cut and maximum coverage work on the exact color histogram.
fn exact<const C: usize>(source: &[u8], colors: usize, method: u8, kmeans: u64) -> (Vec<Color>, Vec<u8>) {
    let mut histogram = color_histogram::<C>(source);
    let mut preferred = Vec::new();
    let mut entries = match method {
        0 => median_cut(&mut histogram, colors, &mut preferred),
        1 => maximum_coverage(&histogram, colors),
        _ => unreachable!(),
    };
    if kmeans > 0 {
        refine(&histogram, &mut entries, kmeans);
    }
    let search = PaletteSearch::new(&entries);
    let exact_entries = entries.len() == histogram.len()
        && histogram.iter().enumerate().all(|(i, (color, _))| preferred.get(i).is_some_and(|&own| entries[usize::from(own)] == *color));
    let neighbors: Vec<Vec<usize>> = if preferred.is_empty() || exact_entries {
        Vec::new()
    } else {
        entries
            .iter()
            .map(|&origin| {
                let mut row: Vec<_> = (0..entries.len()).collect();
                row.sort_by_key(|&index| (distance(origin, entries[index]), index));
                row
            })
            .collect()
    };
    let nearest = |position: usize, color: Color| {
        if let Some(&own) = preferred.get(position) {
            let own = usize::from(own);
            if exact_entries {
                return own;
            }
            let mut best = own;
            let mut best_distance = distance(color, entries[own]);
            let limit = best_distance * 4;
            for &candidate in &neighbors[own] {
                if distance(entries[own], entries[candidate]) > limit {
                    break;
                }
                let value = distance(color, entries[candidate]);
                if value < best_distance {
                    best_distance = value;
                    best = candidate;
                }
            }
            best
        } else {
            search.nearest(color)
        }
    };
    if C == 1 {
        let mut lookup = [0_u8; 256];
        for (position, (color, _)) in histogram.iter().enumerate() {
            lookup[usize::from(color[0])] = nearest(position, *color) as u8;
        }
        let mut indices = vec![0; source.len()];
        chunks_mut(&mut indices, CHUNK_PIXELS, |chunk, out| {
            for (index, &value) in out.iter_mut().zip(&source[chunk * CHUNK_PIXELS..]) {
                *index = lookup[usize::from(value)];
            }
        });
        return (entries, indices);
    }
    let entry = |(position, (color, _)): (usize, &(Color, u64))| (key(*color), nearest(position, *color) as u8);
    let lookup: FxHashMap<u32, u8> = if should_parallel(histogram.len(), 1, CHUNK_PIXELS) {
        histogram.par_iter().enumerate().map(entry).collect()
    } else {
        histogram.iter().enumerate().map(entry).collect()
    };
    let mut indices = vec![0; source.len() / C];
    map_colors::<C>(source, &lookup, &mut indices);
    (entries, indices)
}

#[pyfunction]
#[pyo3(signature = (image, colors, method, kmeans, palette=None, dither=3))]
fn quantize(py: Python<'_>, image: &Image, colors: usize, method: u8, kmeans: u64, palette: Option<&Image>, dither: i32) -> PyResult<Image> {
    if matches!(image.pixel_mode(), PixelMode::Cmyk | PixelMode::YCbCr | PixelMode::Lab) {
        return Err(PyValueError::new_err("image has wrong mode"));
    }
    let source = image.pixel_data()?;
    if !(1..=256).contains(&colors) {
        return Err(PyValueError::new_err("bad number of colors"));
    }
    if method > 3 {
        return Err(PyValueError::new_err("quantization error"));
    }
    if method == 3 && palette.is_none() {
        return Err(PyRuntimeError::new_err("dependency required by this method was not enabled at compile time"));
    }
    if image.pixel_mode() == PixelMode::Rgba && method < 2 {
        return Err(PyValueError::new_err("only FASTOCTREE and LIBIMAGEQUANT support RGBA"));
    }
    if let Some(palette) = palette {
        palette.pixel_data()?;
        if image.pixel_mode() == PixelMode::L {
            if palette.palette().is_none() {
                return Err(PyValueError::new_err("bad mode for palette image"));
            }
            // L samples already are the fixed palette indices.
            let mut result = image.copy(py)?;
            result.copy_palette_from(palette);
            return Ok(result);
        }
    }
    py.detach(|| {
        if let Some(reference) = palette {
            return fixed_palette(image, source, reference, dither);
        }
        let palette_mode = if image.pixel_mode() == PixelMode::Rgba { PixelMode::Rgba } else { PixelMode::Rgb };
        let (entries, indices) = if source.is_empty() {
            (Vec::new(), Vec::new())
        } else if method == 2 {
            match image.pixel_mode() {
                PixelMode::L => octree::<1>(source, colors, false),
                PixelMode::Rgb => octree::<3>(source, colors, false),
                PixelMode::Rgba => octree::<4>(source, colors, true),
                _ => return Err(PyValueError::new_err("unsupported mode for quantization")),
            }
        } else {
            match image.pixel_mode() {
                PixelMode::L => exact::<1>(source, colors, method, kmeans),
                PixelMode::Rgb => exact::<3>(source, colors, method, kmeans),
                PixelMode::Rgba => exact::<4>(source, colors, method, kmeans),
                _ => return Err(PyValueError::new_err("unsupported mode for quantization")),
            }
        };
        let mut result = Image::from_pixels(image.width(), image.height(), PixelMode::L, indices, None)?;
        result.set_palette_data(Some((palette_mode, entries.iter().flat_map(|v| v[..palette_mode.channels()].iter().copied()).collect())))?;
        Ok(result)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn colors_expand_from_every_mode() {
        assert_eq!(color_of(&[7]), [7, 7, 7, 255]);
        assert_eq!(color_of(&[1, 2, 3]), [1, 2, 3, 255]);
        assert_eq!(color_of(&[1, 2, 3, 4]), [1, 2, 3, 4]);
    }

    #[test]
    fn histogram_counts_runs_and_sorts_by_color() {
        let source = [5, 5, 5, 1, 1, 5, 2];
        let histogram = color_histogram::<1>(&source);
        assert_eq!(histogram, vec![([1, 1, 1, 255], 2), ([2, 2, 2, 255], 1), ([5, 5, 5, 255], 4)]);
        assert!(color_histogram::<3>(&[]).is_empty());
        assert!(color_histogram::<1>(&[]).is_empty());
    }

    #[test]
    fn grayscale_tables_preserve_exact_rgb_quantization() {
        for threads in [1, 4] {
            rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap().install(|| {
                for length in [1, 257, CHUNK_PIXELS * 8 + 17] {
                    let source: Vec<u8> = (0..length).map(|i| (i * 73 + i / 4096) as u8).collect();
                    let rgb: Vec<u8> = source.iter().flat_map(|&value| [value; 3]).collect();
                    assert_eq!(color_histogram::<1>(&source), color_histogram::<3>(&rgb));
                    for colors in [1, 16, 256] {
                        for method in [0, 1] {
                            for kmeans in [0, 1] {
                                assert_eq!(exact::<1>(&source, colors, method, kmeans), exact::<3>(&rgb, colors, method, kmeans));
                            }
                        }
                    }
                }
            });
        }
    }

    #[test]
    fn byte_lookup_preserves_cube_expansion_and_palette_ties() {
        let palette: Vec<Bucket> = (0..256)
            .map(|i| {
                let color = [i as u8, (i * 31) as u8, (i * 137) as u8, (i * 17) as u8];
                if i % 11 == 0 { Bucket::default() } else { Bucket { count: 1, sums: color.map(u64::from) } }
            })
            .collect();
        for (fine_bits, coarse_bits) in [([4, 4, 4, 0], [2, 2, 2, 0]), ([3, 4, 3, 3], [2, 2, 2, 2])] {
            for coarse_count in [0, 1, 16, 64, 256] {
                let mut coarse = Cube::new(coarse_bits);
                for (i, bucket) in palette[..coarse_count].iter().enumerate().rev() {
                    let index = coarse.index(bucket.average());
                    coarse.buckets[index].count = i as u64;
                }
                let mut expected = coarse.resized(fine_bits);
                for (i, bucket) in palette.iter().enumerate().skip(coarse_count).rev() {
                    let index = expected.index(bucket.average());
                    expected.buckets[index].count = i as u64;
                }
                let expected: Vec<u8> = expected.buckets.iter().map(|bucket| bucket.count as u8).collect();
                assert_eq!(palette_lookup(fine_bits, coarse_bits, &palette, coarse_count), expected);
            }
        }
    }

    #[test]
    fn octree_keeps_distinct_coarse_colors_exactly() {
        let source = [255, 0, 0, 0, 255, 0, 255, 0, 0, 0, 0, 255];
        let (palette, indices) = octree::<3>(&source, 3, false);
        assert_eq!(palette.len(), 3);
        for (pixel, &index) in source.as_chunks::<3>().0.iter().zip(&indices) {
            assert_eq!(&palette[usize::from(index)][..3], pixel);
        }
        // Population order: red appears twice and sorts first.
        assert_eq!(palette[0], [255, 0, 0, 255]);
    }

    #[test]
    fn octree_fills_unused_entries_and_alpha_cells() {
        let source = [10, 20, 30, 40, 10, 20, 30, 40, 200, 100, 50, 255];
        let (palette, indices) = octree::<4>(&source, 4, true);
        assert_eq!(palette.len(), 4);
        assert_eq!(indices, [0, 0, 1]);
        assert_eq!(palette[0], [10, 20, 30, 40]);
        assert_eq!(palette[1], [200, 100, 50, 255]);
        assert_eq!(palette[2..], [[0; 4], [0; 4]]);
    }

    #[test]
    fn cube_resizing_sums_and_replicates() {
        let mut fine = Cube::new([4, 4, 4, 0]);
        for color in [[0, 0, 0, 255], [15, 15, 15, 255], [16, 16, 16, 255]] {
            let index = fine.index(color);
            fine.buckets[index].count += 1;
        }
        let coarse = fine.resized([2, 2, 2, 0]);
        assert_eq!(coarse.used(), 1);
        assert_eq!(coarse.buckets[0].count, 3);
        // Expansion replicates the coarse cell into every nested fine cell.
        let expanded = coarse.resized([4, 4, 4, 0]);
        for (offset, count) in [(0x000, 3), (0x111, 3), (0x333, 3), (0x444, 0), (0x00F, 0)] {
            assert_eq!(expanded.buckets[offset].count, count);
        }
    }

    #[test]
    fn cube_selection_orders_populations_and_preserves_entries() {
        let mut cube = Cube::new([3, 4, 3, 3]);
        for (i, bucket) in cube.buckets.iter_mut().enumerate() {
            bucket.count = (i % 17) as u64;
            bucket.sums = [i as u64; 4];
        }
        let mut expected = cube.buckets.clone();
        expected.sort_by_key(|bucket| Reverse(bucket.count));
        for limit in [0, 1, 16, 256, cube.buckets.len(), cube.buckets.len() + 1] {
            let actual = cube.sorted(limit);
            assert_eq!(actual.len(), limit.min(expected.len()));
            for (actual, expected) in actual.iter().zip(&expected) {
                assert_eq!(actual.count, expected.count);
                let source = actual.sums[0] as usize;
                assert_eq!(actual.sums, cube.buckets[source].sums);
                assert_eq!(actual.count, cube.buckets[source].count);
            }
        }
    }

    #[test]
    fn channel_sort_preserves_ties_and_reuses_scratch() {
        let mut scratch = Vec::new();
        for len in [4097, 256, 257, 255, 1, 0, 8193] {
            for channel in 0..3 {
                let mut histogram: Histogram = (0..len).map(|i| ([(i * 73) as u8, (i * 31) as u8, (i % 7) as u8, 255], i as u64 + 1)).collect();
                let mut expected = histogram.clone();
                expected.sort_by_key(|(color, _)| color[channel]);
                sort_channel(&mut histogram, channel, &mut scratch);
                assert_eq!(histogram, expected);
            }
        }
    }

    #[test]
    fn median_cut_retains_histogram_and_assigns_every_color() {
        for len in [1, 17, 255, 256, 4097] {
            let histogram: Histogram = (0..len).map(|i| ([(i * 73) as u8, (i / 256) as u8, (i * 31) as u8, 255], (i % 13 + 1) as u64)).collect();
            for colors in [1, 2, 16, 256] {
                let mut actual = histogram.clone();
                let mut preferred = Vec::new();
                let palette = median_cut(&mut actual, colors, &mut preferred);
                assert_eq!(preferred.len(), len);
                assert!(palette.len() <= colors);
                assert!(preferred.iter().all(|&entry| usize::from(entry) < palette.len()));
                actual.sort_unstable();
                let mut expected = histogram.clone();
                expected.sort_unstable();
                assert_eq!(actual, expected);
            }
        }
    }

    #[test]
    fn median_cut_and_coverage_split_populations() {
        let histogram: Histogram = vec![([0, 0, 0, 255], 4), ([255, 0, 0, 255], 1), ([0, 255, 0, 255], 1), ([0, 0, 255, 255], 1)];
        assert_eq!(median_cut(&mut histogram.clone(), 1, &mut Vec::new()), vec![[36, 36, 36, 255]]);
        let two = median_cut(&mut histogram.clone(), 2, &mut Vec::new());
        assert_eq!(two.len(), 2);
        let coverage = maximum_coverage(&histogram, 4);
        assert_eq!(coverage.len(), 4);
        assert!(coverage.iter().all(|color| histogram.iter().any(|(c, _)| c == color)));
    }

    #[test]
    fn refinement_reuses_buffers_across_assignment_changes() {
        for repetitions in [1, CHUNK_PIXELS / 6 + 1] {
            let histogram: Histogram = (0..repetitions).flat_map(|_| [0, 2, 3, 8, 9, 10].map(|v| ([v, v, v, 255], 1))).collect();
            let mut palette = [[0, 0, 0, 255], [2, 2, 2, 255]];
            refine(&histogram, &mut palette, 1);
            assert_eq!(palette, [[2, 2, 2, 255], [9, 9, 9, 255]]);
        }
    }

    #[test]
    fn refinement_preserves_weighted_results_across_worker_counts() {
        let histogram: Histogram =
            (0..CHUNK_PIXELS * 2 + 17).map(|i| ([i as u8, (i / 256) as u8, (i * 73) as u8, 255], (i % 7 + 1) as u64)).collect();
        for colors in [1, 16, 256] {
            let initial: Vec<Color> = (0..colors).map(|i| [i as u8, (i * 31) as u8, (i * 17) as u8, 255]).collect();
            for threshold in [1, histogram.iter().map(|(_, count)| count).sum()] {
                let mut expected = initial.clone();
                let mut previous = vec![usize::MAX; histogram.len()];
                loop {
                    let search = PaletteSearch::new(&expected);
                    let mut sums = vec![[0_u64; 5]; colors];
                    let mut changed = 0;
                    for ((color, count), old) in histogram.iter().zip(&mut previous) {
                        let i = search.nearest(*color);
                        if i != *old {
                            changed += count;
                            *old = i;
                        }
                        sums[i][4] += count;
                        for c in 0..4 {
                            sums[i][c] += u64::from(color[c]) * count;
                        }
                    }
                    for (color, sums) in expected.iter_mut().zip(sums) {
                        if sums[4] != 0 {
                            *color = std::array::from_fn(|c| ((sums[c] + sums[4] / 2) / sums[4]) as u8);
                        }
                    }
                    if changed <= threshold {
                        break;
                    }
                }
                for threads in [1, 4] {
                    let mut actual = initial.clone();
                    rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap().install(|| {
                        refine(&histogram, &mut actual, threshold);
                    });
                    assert_eq!(actual, expected, "colors={colors}, threshold={threshold}, threads={threads}");
                }
            }
        }
    }
}
