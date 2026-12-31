//! Float planes: row scheduling, Gaussian pyramid steps, and hole filling.

use std::simd::Simd;

use blanket_core::parallel::{CHUNK_PIXELS, chunks_mut_above, min_parallel_bytes};

pub(super) const LANES: usize = 8;
pub(super) type Floats = Simd<f32, LANES>;

/// Each lane updates one pixel. Keep the order of taps and channels within it.
#[inline]
pub(super) fn apply<const N: usize>(
    output: &mut [f32], inputs: [&[f32]; N], vector: impl Fn(Floats, [Floats; N]) -> Floats, scalar: impl Fn(f32, [f32; N]) -> f32,
) {
    let (blocks, tail) = output.as_chunks_mut::<LANES>();
    for (i, block) in blocks.iter_mut().enumerate() {
        let values = inputs.map(|input| Floats::from_slice(&input[i * LANES..]));
        *block = vector(Floats::from_array(*block), values).to_array();
    }
    for (i, value) in tail.iter_mut().enumerate() {
        *value = scalar(*value, inputs.map(|input| input[blocks.len() * LANES + i]));
    }
}

pub(super) fn add(output: &mut [f32], input: &[f32]) {
    apply(output, [input], |v, [x]| v + x, |v, [x]| v + x);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Size {
    pub width: usize,
    pub height: usize,
}

impl Size {
    pub(super) fn area(self) -> usize {
        self.width * self.height
    }

    pub(super) fn half(self) -> Self {
        Self { width: self.width.div_ceil(2), height: self.height.div_ceil(2) }
    }
}

/// Run `operation` on bands of `band` rows. Each call receives its first row.
pub(super) fn bands<T: Send>(output: &mut [T], stride: usize, band: usize, operation: impl Fn(usize, &mut [T]) + Sync + Send) {
    chunks_mut_above(output, band * stride, 0, |index, chunk| operation(index * band, chunk));
}

/// Run `operation` on every row, in parallel for large planes.
pub(super) fn rows<T: Send>(output: &mut [T], stride: usize, operation: impl Fn(usize, &mut [T]) + Sync + Send) {
    let band = (CHUNK_PIXELS / stride).max(1);
    chunks_mut_above(output, band * stride, min_parallel_bytes(), |index, chunk| {
        for (offset, row) in chunk.chunks_mut(stride).enumerate() {
            operation(index * band + offset, row);
        }
    });
}

fn clamped(row: &[f32], index: isize) -> f32 {
    row[index.clamp(0, row.len() as isize - 1) as usize]
}

fn clamped_row(plane: &[f32], width: usize, index: isize) -> &[f32] {
    let row = index.clamp(0, (plane.len() / width) as isize - 1) as usize;
    &plane[row * width..][..width]
}

/// Halve a plane with the 5-tap binomial kernel and replicated borders.
pub(super) fn downsample(source: &[f32], size: Size) -> Vec<f32> {
    let half = size.half();
    let mut wide = vec![0.0; half.width * size.height];
    rows(&mut wide, half.width, |y, output| {
        let row = &source[y * size.width..][..size.width];
        let border = |x: usize| {
            let at = |offset: isize| clamped(row, 2 * x as isize + offset);
            (at(-2) + at(2) + 4.0 * (at(-1) + at(1)) + 6.0 * at(0)) / 16.0
        };
        output[0] = border(0);
        let mut x = 1;
        while 2 * (x + LANES) < row.len() {
            let start = 2 * x - 2;
            let load = |i: usize| Floats::from_slice(&row[start + i..]);
            let (a, b) = load(0).deinterleave(load(LANES));
            let (d, e) = load(3).deinterleave(load(3 + LANES));
            let c = load(2).deinterleave(load(2 + LANES)).0;
            let sum = a + e + Floats::splat(4.0) * (b + d) + Floats::splat(6.0) * c;
            (sum / Floats::splat(16.0)).copy_to_slice(&mut output[x..]);
            x += LANES;
        }
        for (i, value) in output.iter_mut().enumerate().skip(x) {
            *value = border(i);
        }
    });
    let mut output = vec![0.0; half.area()];
    rows(&mut output, half.width, |y, output| {
        let [a, b, c, d, e] = [-2, -1, 0, 1, 2].map(|offset| clamped_row(&wide, half.width, 2 * y as isize + offset));
        apply(
            output,
            [a, b, c, d, e],
            |_, [a, b, c, d, e]| (a + e + Floats::splat(4.0) * (b + d) + Floats::splat(6.0) * c) / Floats::splat(16.0),
            |_, [a, b, c, d, e]| (a + e + 4.0 * (b + d) + 6.0 * c) / 16.0,
        );
    });
    output
}

/// Double a plane to `size` with the kernel matching [`downsample`].
pub(super) fn upsample(source: &[f32], size: Size) -> Vec<f32> {
    let half = size.half();
    let mut wide = vec![0.0; size.width * half.height];
    rows(&mut wide, size.width, |y, output| {
        let row = &source[y * half.width..][..half.width];
        let mut x = 0;
        while x / 2 + LANES < row.len() {
            let i = x / 2;
            let b = Floats::from_slice(&row[i..]);
            let a = if i == 0 { b.shift_elements_right::<1>(row[0]) } else { Floats::from_slice(&row[i - 1..]) };
            let c = Floats::from_slice(&row[i + 1..]);
            let even = (a + Floats::splat(6.0) * b + c) / Floats::splat(8.0);
            let odd = (b + c) / Floats::splat(2.0);
            let (first, second) = even.interleave(odd);
            first.copy_to_slice(&mut output[x..]);
            second.copy_to_slice(&mut output[x + LANES..]);
            x += 2 * LANES;
        }
        for (x, value) in output.iter_mut().enumerate().skip(x) {
            let i = (x / 2) as isize;
            *value = if x % 2 == 0 {
                (clamped(row, i - 1) + 6.0 * row[x / 2] + clamped(row, i + 1)) / 8.0
            } else {
                (row[x / 2] + clamped(row, i + 1)) / 2.0
            };
        }
    });
    let mut output = vec![0.0; size.area()];
    rows(&mut output, size.width, |y, output| {
        let i = (y / 2) as isize;
        let [a, b, c] = [-1, 0, 1].map(|offset| clamped_row(&wide, size.width, i + offset));
        if y % 2 == 0 {
            apply(output, [a, b, c], |_, [a, b, c]| (a + Floats::splat(6.0) * b + c) / Floats::splat(8.0), |_, [a, b, c]| (a + 6.0 * b + c) / 8.0);
        } else {
            apply(output, [b, c], |_, [b, c]| (b + c) / Floats::splat(2.0), |_, [b, c]| (b + c) / 2.0);
        }
    });
    output
}

/// Replace unknown samples with the mean of the nearest known region, so
/// spatial filters never read hidden colors.
pub(super) fn fill(values: &mut [f32], known: &[bool], size: Size) {
    if size.area() <= 1 || !known.contains(&false) {
        return;
    }
    let half = size.half();
    let mut coarse = vec![0.0; half.area()];
    let mut coarse_known = vec![false; half.area()];
    for (i, (value, any)) in coarse.iter_mut().zip(&mut coarse_known).enumerate() {
        let (x, y) = (2 * (i % half.width), 2 * (i / half.width));
        let mut sum = 0.0;
        let mut count = 0.0;
        for row in y..(y + 2).min(size.height) {
            for col in x..(x + 2).min(size.width) {
                if known[row * size.width + col] {
                    sum += values[row * size.width + col];
                    count += 1.0;
                }
            }
        }
        if count > 0.0 {
            *value = sum / count;
            *any = true;
        }
    }
    fill(&mut coarse, &coarse_known, half);
    for (i, (value, &known)) in values.iter_mut().zip(known).enumerate() {
        if !known {
            *value = coarse[i / size.width / 2 * half.width + i % size.width / 2];
        }
    }
}
