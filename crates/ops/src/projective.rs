//! Robust projective estimation and luminance patch matching.

use std::simd::Simd;
use std::simd::cmp::SimdPartialOrd;
use std::simd::num::SimdFloat;

use blanket_core::Image;
use blanket_core::buffers::reserved;
use blanket_kernels::projective::Projection;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::alignment::luminance;

pub(super) type Point = (f64, f64);
type Matrix = [f64; 9];
type Pair = (Point, Point);
type Estimate = (Matrix, Vec<usize>, f64);
type Coords = Simd<f64, 4>;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(ops_homography, module)?)?;
    module.add_function(wrap_pyfunction!(ops_match_luminance, module)?)?;
    module.add_function(wrap_pyfunction!(ops_match_patches, module)?)?;
    module.add_function(wrap_pyfunction!(_replay_keypoints, module)?)?;
    module.add_function(wrap_pyfunction!(_homography_points, module)?)?;
    module.add_function(wrap_pyfunction!(ops_panorama_geometry, module)?)
}

fn invalid(message: &'static str) -> PyErr {
    PyValueError::new_err(message)
}

fn multiply(a: Matrix, b: Matrix) -> Matrix {
    std::array::from_fn(|i| (0..3).map(|k| a[i / 3 * 3 + k] * b[k * 3 + i % 3]).sum())
}

fn normalized(matrix: Matrix) -> Option<Matrix> {
    let pivot = matrix.into_iter().max_by(|a, b| a.abs().total_cmp(&b.abs()))?;
    if pivot == 0.0 || !pivot.is_finite() || matrix.iter().any(|v| !v.is_finite()) {
        return None;
    }
    let scale = if matrix[8].abs() > pivot.abs() * 1e-12 { matrix[8] } else { pivot };
    Some(matrix.map(|v| v / scale))
}

fn inverse([a, b, c, d, e, f, g, h, i]: Matrix) -> Option<Matrix> {
    let cofactors =
        [e * i - f * h, c * h - b * i, b * f - c * e, f * g - d * i, a * i - c * g, c * d - a * f, d * h - e * g, b * g - a * h, a * e - b * d];
    let determinant = a * cofactors[0] + b * cofactors[3] + c * cofactors[6];
    if determinant == 0.0 || !determinant.is_finite() {
        return None;
    }
    normalized(cofactors)
}

fn denominator(h: Matrix, (x, y): Point) -> f64 {
    h[6] * x + h[7] * y + h[8]
}

fn project(h: Matrix, (x, y): Point) -> Point {
    let w = denominator(h, (x, y));
    ((h[0] * x + h[1] * y + h[2]) / w, (h[3] * x + h[4] * y + h[5]) / w)
}

fn point_normalization(points: impl Iterator<Item = Point> + Clone, len: usize) -> Option<(Matrix, Matrix)> {
    let (mut x, mut y) = (0.0, 0.0);
    for (u, v) in points.clone() {
        x += u / len as f64;
        y += v / len as f64;
    }
    let distance = points.map(|(u, v)| (u - x).hypot(v - y) / len as f64).sum::<f64>();
    let scale = std::f64::consts::SQRT_2 / distance;
    if !scale.is_finite() || scale <= 0.0 {
        return None;
    }
    Some(([scale, 0.0, -scale * x, 0.0, scale, -scale * y, 0.0, 0.0, 1.0], [1.0 / scale, 0.0, x, 0.0, 1.0 / scale, y, 0.0, 0.0, 1.0]))
}

fn fit(points: impl Iterator<Item = Pair> + Clone, len: usize) -> Option<Matrix> {
    let (source, _) = point_normalization(points.clone().map(|p| p.0), len)?;
    let (target, target_inverse) = point_normalization(points.clone().map(|p| p.1), len)?;
    let points = points.map(|(from, to)| (project(source, from), project(target, to)));
    let h = fit_gauge(points.clone(), 8).or_else(|| (0..8).find_map(|gauge| fit_gauge(points.clone(), gauge)))?;
    normalized(multiply(multiply(target_inverse, h), source))
}

fn fit_gauge(points: impl Iterator<Item = Pair>, gauge: usize) -> Option<Matrix> {
    // Incremental Givens QR preserves conditioning when refining over many inliers.
    let mut qr = [[0.0_f64; 9]; 8];
    for ((x, y), (u, v)) in points {
        for mut row in [[x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y, -u], [0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y, -v]] {
            row.swap(gauge, 8);
            row[8] = -row[8];
            for (i, upper) in qr.iter_mut().enumerate() {
                let below = row[i];
                if below == 0.0 {
                    continue;
                }
                let r = upper[i].hypot(below);
                let (c, s) = (upper[i] / r, below / r);
                for (a, b) in upper[i..].iter_mut().zip(&mut row[i..]) {
                    (*a, *b) = (c * *a + s * *b, c * *b - s * *a);
                }
            }
        }
    }
    let pivot = (0..8).map(|i| qr[i][i].abs()).fold(0.0, f64::max);
    let mut h = [1.0; 9];
    for i in (0..8).rev() {
        if qr[i][i].abs() <= pivot * 1e-10 {
            return None;
        }
        let sum: f64 = qr[i][i + 1..8].iter().zip(&h[i + 1..8]).map(|(a, b)| a * b).sum();
        h[i] = (qr[i][8] - sum) / qr[i][i];
    }
    h.swap(gauge, 8);
    inverse(h)?;
    Some(h)
}

fn error(h: Matrix, (from, to): Pair) -> f64 {
    let predicted = project(h, from);
    (predicted.0 - to.0).powi(2) + (predicted.1 - to.1).powi(2)
}

struct PairBlock {
    x: Coords,
    y: Coords,
    u: Coords,
    v: Coords,
}

impl From<[Pair; 4]> for PairBlock {
    fn from(pairs: [Pair; 4]) -> Self {
        Self {
            x: Coords::from_array(pairs.map(|p| p.0.0)),
            y: Coords::from_array(pairs.map(|p| p.0.1)),
            u: Coords::from_array(pairs.map(|p| p.1.0)),
            v: Coords::from_array(pairs.map(|p| p.1.1)),
        }
    }
}

fn score(h: Matrix, blocks: &[PairBlock], tail: &[Pair], limit: f64) -> (usize, f64) {
    let projection = Projection::from(h);
    let (mut count, mut sum) = (0, 0.0);
    for block in blocks {
        let (u, v) = projection.project(block.x, block.y);
        let (dx, dy) = (u - block.u, v - block.v);
        let residuals = dx * dx + dy * dy;
        let mut included = residuals.simd_le(Coords::splat(limit)).to_bitmask();
        count += included.count_ones() as usize;
        while included != 0 {
            sum += residuals[included.trailing_zeros() as usize];
            included &= included - 1;
        }
    }
    for &pair in tail {
        let residual = error(h, pair);
        if residual <= limit {
            count += 1;
            sum += residual;
        }
    }
    (count, sum)
}

#[pyfunction]
fn ops_homography(py: Python<'_>, pairs: Vec<Pair>, threshold: f64, trials: usize) -> PyResult<Estimate> {
    if !(4..=4096).contains(&pairs.len())
        || !threshold.is_finite()
        || threshold <= 0.0
        || threshold > 1e12
        || !(1..=4096).contains(&trials)
        || pairs.iter().any(|&((x, y), (u, v))| [x, y, u, v].iter().any(|p| !p.is_finite() || p.abs() > 1e12))
    {
        return Err(invalid("homography needs 4 to 4096 finite point pairs, a positive threshold, and 1 to 4096 trials"));
    }
    py.detach(|| {
        let cutoff = threshold.powi(2);
        let (blocks, tail) = pairs.as_chunks::<4>();
        let blocks: Vec<_> = blocks.iter().copied().map(PairBlock::from).collect();
        let mut best = None;
        let mut rng = 0x96b7_3ac5_184d_2e01_u64;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            (rng % pairs.len() as u64) as usize
        };
        for _ in 0..if pairs.len() == 4 { 1 } else { trials } {
            let mut chosen = [usize::MAX; 4];
            for i in 0..4 {
                let index = if pairs.len() == 4 {
                    i
                } else {
                    let mut index = next();
                    while chosen[..i].contains(&index) {
                        index = next();
                    }
                    index
                };
                chosen[i] = index;
            }
            let Some(h) = fit(chosen.into_iter().map(|i| pairs[i]), 4) else { continue };
            let (count, sum) = score(h, &blocks, tail, cutoff);
            if count >= 4 && best.is_none_or(|(_, n, e)| count > n || count == n && sum < e) {
                best = Some((h, count, sum));
            }
            if count == pairs.len() {
                break;
            }
        }
        let Some((mut matrix, count, sum)) = best else {
            return Err(invalid("could not estimate a nondegenerate homography"));
        };
        let mut selected = Vec::with_capacity(count);
        if count == pairs.len() {
            selected.extend(0..count);
        } else {
            selected.extend(pairs.iter().enumerate().filter_map(|(i, &pair)| (error(matrix, pair) <= cutoff).then_some(i)));
        }
        // The four-point sample already used every inlier in input order.
        if pairs.len() > 4
            && let Some(refined) = fit(selected.iter().map(|&i| pairs[i]), count)
        {
            let (new_count, new_sum) = score(refined, &blocks, tail, cutoff);
            if new_count > count || new_count == count && new_sum <= sum {
                matrix = refined;
            }
        }
        selected.clear();
        let mut squared = 0.0;
        for (i, &pair) in pairs.iter().enumerate() {
            let residual = error(matrix, pair);
            if residual <= cutoff {
                selected.push(i);
                squared += residual;
            }
        }
        let rms = (squared / selected.len() as f64).sqrt();
        Ok((matrix, selected, rms))
    })
}

const PATCH: usize = 9;
type Descriptor = [f64; PATCH * PATCH];

#[pyfunction]
fn ops_match_luminance(py: Python<'_>, image: &Image) -> PyResult<Image> {
    if u64::from(image.width()) * u64::from(image.height()) > 4_194_304 {
        return Err(invalid("patch matching is limited to 4194304 pixels per image"));
    }
    py.detach(|| {
        let values = luminance(image)?;
        let (min, max) = values.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(min, max), &v| (min.min(v), max.max(v)));
        let scale = if max > min { 1.0 / (max - min) } else { 0.0 };
        let mut result = reserved(values.len() * 4)?;
        result.extend(values.iter().flat_map(|&v| (((v - min) * scale) as f32).to_le_bytes()));
        Image::from_float_bytes(image.width(), image.height(), result)
    })
}

fn descriptors(image: &Image, positions: Vec<Point>) -> PyResult<Vec<(Point, Descriptor)>> {
    let (width, height) = (image.width() as usize, image.height() as usize);
    if width.saturating_mul(height) > 4_194_304 || positions.len() > 512 {
        return Err(invalid("patch matching is limited to 4194304 pixels and 512 corners per image"));
    }
    let values = luminance(image)?;
    let radius = PATCH / 2;
    let mut output = Vec::new();
    for (x, y) in positions {
        if !x.is_finite() || !y.is_finite() || x < 0.0 || y < 0.0 || x >= width as f64 || y >= height as f64 {
            continue;
        }
        let (x, y) = (x.round() as usize, y.round() as usize);
        if x < radius || y < radius || x + radius >= width || y + radius >= height {
            continue;
        }
        let mut patch: Descriptor = std::array::from_fn(|i| values[(y - radius + i / PATCH) * width + x - radius + i % PATCH]);
        let mean = patch.iter().sum::<f64>() / patch.len() as f64;
        let norm = patch.iter().map(|v| (v - mean).powi(2)).sum::<f64>().sqrt();
        if norm > 0.0 {
            patch.iter_mut().for_each(|v| *v = (*v - mean) / norm);
            output.push(((x as f64 + 0.5, y as f64 + 0.5), patch));
        }
    }
    Ok(output)
}

#[derive(Clone, Copy)]
struct Neighbors {
    best: (usize, f64),
    second: f64,
}

impl Neighbors {
    const EMPTY: Self = Self { best: (usize::MAX, f64::INFINITY), second: f64::INFINITY };

    fn consider(&mut self, index: usize, distance: f64) {
        if distance < self.best.1 {
            self.second = self.best.1;
            self.best = (index, distance);
        } else {
            self.second = self.second.min(distance);
        }
    }

    fn distinctive(self) -> Option<(usize, f64)> {
        (self.best.1 < 0.6 && self.best.1 < self.second * 0.64).then_some(self.best)
    }
}

fn mutual_matches(left: &[(Point, Descriptor)], right: &[(Point, Descriptor)]) -> Vec<Pair> {
    let (blocks, tail) = right.as_chunks::<4>();
    let packed: Vec<[Coords; PATCH * PATCH]> =
        blocks.iter().map(|block| std::array::from_fn(|i| Coords::from_array(std::array::from_fn(|lane| block[lane].1[i])))).collect();
    let mut forward = Vec::with_capacity(left.len());
    let mut reverse = vec![Neighbors::EMPTY; right.len()];
    for (i, (_, patch)) in left.iter().enumerate() {
        let mut nearest = Neighbors::EMPTY;
        for (group, block) in packed.iter().enumerate() {
            let mut distances = Coords::splat(0.0);
            for (&a, &b) in patch.iter().zip(block) {
                let difference = Coords::splat(a) - b;
                distances += difference * difference;
            }
            for (lane, distance) in distances.to_array().into_iter().enumerate() {
                let j = group * 4 + lane;
                nearest.consider(j, distance);
                reverse[j].consider(i, distance);
            }
        }
        for (offset, (_, candidate)) in tail.iter().enumerate() {
            let j = packed.len() * 4 + offset;
            let distance = patch.iter().zip(candidate).map(|(a, b)| (a - b).powi(2)).sum::<f64>();
            nearest.consider(j, distance);
            reverse[j].consider(i, distance);
        }
        forward.push(nearest);
    }
    let mut matches = Vec::new();
    for (i, candidate) in forward.into_iter().enumerate() {
        if let Some((j, distance)) = candidate.distinctive()
            && reverse[j].distinctive().is_some_and(|(k, _)| k == i)
        {
            matches.push((distance, (left[i].0, right[j].0)));
        }
    }
    matches.sort_by(|(a, _), (b, _)| a.total_cmp(b));
    matches.into_iter().map(|(_, pair)| pair).collect()
}

#[pyfunction]
fn ops_match_patches(py: Python<'_>, source: &Image, target: &Image, points: (Vec<Point>, Vec<Point>)) -> PyResult<Vec<Pair>> {
    py.detach(|| {
        if std::ptr::eq(source, target) && points.0 == points.1 {
            let patches = descriptors(source, points.0)?;
            return Ok(mutual_matches(&patches, &patches));
        }
        let source = descriptors(source, points.0)?;
        let target = descriptors(target, points.1)?;
        Ok(mutual_matches(&source, &target))
    })
}

enum PointTransform {
    Crop([f64; 6]),
    Affine([f64; 6]),
}

impl PointTransform {
    fn block(&self, x: Coords, y: Coords) -> (Coords, Coords) {
        match self {
            Self::Crop(values) => {
                let [left, top, width, height, crop_width, crop_height] = values.map(Coords::splat);
                ((x - left) * width / crop_width, (y - top) * height / crop_height)
            }
            Self::Affine(values) => {
                let [a, b, c, d, e, f] = values.map(Coords::splat);
                (a * x + b * y + c, d * x + e * y + f)
            }
        }
    }

    fn point(&self, (x, y): Point) -> Point {
        match *self {
            Self::Crop([left, top, width, height, crop_width, crop_height]) => ((x - left) * width / crop_width, (y - top) * height / crop_height),
            Self::Affine([a, b, c, d, e, f]) => (a * x + b * y + c, d * x + e * y + f),
        }
    }
}

#[pyfunction]
fn _replay_keypoints(py: Python<'_>, mut points: Vec<Point>, steps: Vec<(u8, [f64; 6])>) -> PyResult<Vec<Point>> {
    let steps: Vec<_> = steps
        .into_iter()
        .map(|(kind, values)| match kind {
            0 => Ok(PointTransform::Crop(values)),
            1 => Ok(PointTransform::Affine(values)),
            _ => Err(invalid("unknown replay geometry")),
        })
        .collect::<PyResult<_>>()?;
    py.detach(|| {
        let (blocks, tail) = points.as_chunks_mut::<4>();
        for block in blocks {
            let mut x = Coords::from_array(block.map(|p| p.0));
            let mut y = Coords::from_array(block.map(|p| p.1));
            for step in &steps {
                (x, y) = step.block(x, y);
            }
            *block = std::array::from_fn(|lane| (x[lane], y[lane]));
        }
        for point in tail {
            for step in &steps {
                *point = step.point(*point);
            }
        }
        Ok(points)
    })
}

#[pyfunction]
fn _homography_points(py: Python<'_>, mut points: Vec<Point>, matrix: Matrix) -> PyResult<Vec<Point>> {
    py.detach(|| {
        let (blocks, tail) = points.as_chunks_mut::<4>();
        let projection = Projection::from(matrix);
        for block in blocks {
            let x = Coords::from_array(block.map(|p| p.0));
            let y = Coords::from_array(block.map(|p| p.1));
            let divisor = Coords::splat(matrix[6]) * x + Coords::splat(matrix[7]) * y + Coords::splat(matrix[8]);
            let (u, v) = projection.project(x, y);
            if !(divisor.is_finite() & u.is_finite() & v.is_finite()).all() {
                return Err(invalid("point projects to a nonfinite destination"));
            }
            *block = std::array::from_fn(|lane| (u[lane], v[lane]));
        }
        for point in tail {
            let divisor = denominator(matrix, *point);
            let (x, y) = project(matrix, *point);
            if !divisor.is_finite() || !x.is_finite() || !y.is_finite() {
                return Err(invalid("point projects to a nonfinite destination"));
            }
            *point = (x, y);
        }
        Ok(points)
    })
}

type Panorama = ((u32, u32), Point, Matrix);

#[pyfunction]
fn ops_panorama_geometry(reference: (u32, u32), moving: (u32, u32), matrix: Matrix) -> PyResult<Panorama> {
    if [reference.0, reference.1, moving.0, moving.1].contains(&0) {
        return Err(invalid("stitch requires nonempty images"));
    }
    let matrix = normalized(matrix).ok_or_else(|| invalid("homography must contain finite coefficients"))?;
    let inverse = inverse(matrix).ok_or_else(|| invalid("homography is singular"))?;
    let (width, height) = (f64::from(moving.0), f64::from(moving.1));
    let corners = [(0.0, 0.0), (width, 0.0), (width, height), (0.0, height)];
    let first = denominator(matrix, corners[0]);
    if corners.iter().any(|&p| {
        let w = denominator(matrix, p);
        w == 0.0 || w.is_sign_positive() != first.is_sign_positive()
    }) {
        return Err(invalid("homography crosses a projective horizon inside the moving image"));
    }
    let (mut left, mut top, mut right, mut bottom) = (0.0_f64, 0.0_f64, f64::from(reference.0), f64::from(reference.1));
    for corner in corners {
        let (x, y) = project(matrix, corner);
        if !x.is_finite() || !y.is_finite() {
            return Err(invalid("homography projects outside finite coordinates"));
        }
        let snap = |value: f64| if (value - value.round()).abs() < 1e-8 { value.round() } else { value };
        let (x, y) = (snap(x), snap(y));
        left = left.min(x);
        top = top.min(y);
        right = right.max(x);
        bottom = bottom.max(y);
    }
    let origin = (left.floor(), top.floor());
    let (width, height) = (right.ceil() - origin.0, bottom.ceil() - origin.1);
    if width * height > 67_108_864.0 {
        return Err(invalid("panorama exceeds 67108864 pixels"));
    }
    Ok(((width as u32, height as u32), origin, inverse))
}
