use blanket_core::raster::{Image, PixelMode};
use blanket_core::samples::scalar_values;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

const MAX_CELLS: usize = 4_194_304;
const MAX_WORK: usize = 134_217_728;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(filter_radon, module)?)?;
    module.add_function(wrap_pyfunction!(filter_hough_lines, module)?)?;
    module.add_function(wrap_pyfunction!(filter_hough_circles, module)?)
}

fn invalid(message: &'static str) -> PyErr {
    PyValueError::new_err(message)
}

fn check_work(size: usize, steps: usize, cells: usize) -> PyResult<()> {
    if cells > MAX_CELLS || size.saturating_mul(steps) > MAX_WORK {
        return Err(invalid("projection exceeds the accumulator or voting work limit"));
    }
    Ok(())
}

struct Detector {
    width: usize,
    cx: f64,
    cy: f64,
    radius: usize,
}

impl Detector {
    fn new(image: &Image) -> PyResult<Self> {
        if image.width() == 0 || image.height() == 0 {
            return Err(invalid("projection requires a nonempty image"));
        }
        let cx = f64::from(image.width() - 1) * 0.5;
        let cy = f64::from(image.height() - 1) * 0.5;
        Ok(Self { width: image.width() as usize, cx, cy, radius: cx.hypot(cy).ceil() as usize })
    }

    fn bins(&self) -> usize {
        self.radius * 2 + 1
    }

    fn position(&self, index: usize, (sin, cos): (f64, f64)) -> f64 {
        let x = (index % self.width) as f64 - self.cx;
        let y = (index / self.width) as f64 - self.cy;
        (x * cos + y * sin + self.radius as f64).clamp(0., (self.bins() - 1) as f64)
    }
}

#[pyfunction]
fn filter_radon(py: Python<'_>, image: &Image, angles: Vec<f64>) -> PyResult<Image> {
    let detector = Detector::new(image)?;
    if angles.is_empty() || angles.iter().any(|angle| !angle.is_finite()) {
        return Err(invalid("angles must be a nonempty sequence of finite degrees"));
    }
    py.detach(|| {
        let source = scalar_values(image)?;
        let bins = detector.bins();
        let cells = bins.saturating_mul(angles.len());
        check_work(source.len(), angles.len(), cells)?;
        let mut output = blanket_core::buffers::reserved::<u8>(cells * 4)?;
        let mut row = vec![0.; bins];
        for angle in &angles {
            row.fill(0.);
            let direction = angle.rem_euclid(360.).to_radians().sin_cos();
            for (index, value) in scalar_values(image)?.enumerate() {
                if value.is_finite() && value != 0. {
                    let position = detector.position(index, direction);
                    let left = position as usize;
                    let fraction = position.fract();
                    row[left] += value * (1. - fraction);
                    row[(left + 1).min(bins - 1)] += value * fraction;
                }
            }
            output.extend(row.iter().flat_map(|&value| (value as f32).to_le_bytes()));
        }
        Image::from_float_bytes(bins as u32, angles.len() as u32, output)
    })
}

fn edges(image: &Image) -> PyResult<impl Iterator<Item = usize> + '_> {
    if !matches!(image.pixel_mode(), PixelMode::One | PixelMode::L) {
        return Err(invalid("Hough detection requires a 1 or L edge mask"));
    }
    Ok(scalar_values(image)?.enumerate().filter_map(|(index, value)| (value != 0.).then_some(index)))
}

fn check_detection(min_votes: u32, max_results: usize) -> PyResult<()> {
    if min_votes == 0 || !(1..=128).contains(&max_results) {
        return Err(invalid("min_votes must be positive and max_results must be between 1 and 128"));
    }
    Ok(())
}

type Line = (f64, f64, u32, f64);

#[pyfunction]
fn filter_hough_lines(py: Python<'_>, image: &Image, angles: Option<Vec<f64>>, min_votes: u32, max_results: usize) -> PyResult<Vec<Line>> {
    check_detection(min_votes, max_results)?;
    let detector = Detector::new(image)?;
    let mut angles = angles.unwrap_or_else(|| (0..180).map(f64::from).collect());
    if angles.is_empty() || angles.iter().any(|angle| !(0.0..180.0).contains(angle)) {
        return Err(invalid("line angles must be in [0, 180) degrees"));
    }
    angles.sort_by(f64::total_cmp);
    angles.dedup();
    py.detach(|| {
        let bins = detector.bins();
        let cells = bins.saturating_mul(angles.len());
        let edge_count = edges(image)?.count();
        check_work(edge_count, angles.len(), cells)?;
        let mut votes = vec![0u32; cells];
        let directions: Vec<_> = angles.iter().map(|angle| angle.to_radians().sin_cos()).collect();
        for index in edges(image)? {
            for (angle, &direction) in directions.iter().enumerate() {
                let bin = detector.position(index, direction).round() as usize;
                votes[angle * bins + bin] += 1;
            }
        }
        let mut peaks: Vec<_> = votes.iter().enumerate().filter_map(|(i, &vote)| (vote >= min_votes).then_some(i)).collect();
        peaks.sort_unstable_by_key(|&i| (std::cmp::Reverse(votes[i]), i));
        let mut selected = Vec::<usize>::new();
        let mut result = Vec::new();
        for i in peaks {
            let (angle, bin) = (i / bins, i % bins);
            if selected.iter().any(|&peak| {
                let (other_angle, other_bin) = (peak / bins, peak % bins);
                let delta = (angles[angle] - angles[other_angle]).abs();
                (delta <= 2. && bin.abs_diff(other_bin) <= 2) || (delta >= 178. && bin.abs_diff(bins - 1 - other_bin) <= 2)
            }) {
                continue;
            }
            let direction = directions[angle];
            let (width, height) = (image.width() as usize, image.height() as usize);
            // Walk across the line's dominant axis and count exactly the pixels
            // whose nearest detector bin is the peak.
            let vertical_walk = direction.1.abs() >= direction.0.abs();
            let (major, minor, a, b, cm, cn) = if vertical_walk {
                (height, width, direction.0, direction.1, detector.cy, detector.cx)
            } else {
                (width, height, direction.1, direction.0, detector.cx, detector.cy)
            };
            let rho = bin as f64 - detector.radius as f64;
            check_work(major, max_results.saturating_mul(4), cells)?;
            let mut support = 0usize;
            for m in 0..major {
                let n = (((rho - (m as f64 - cm) * a) / b) + cn).floor() as i64;
                for n in n - 1..=n + 2 {
                    if n >= 0 && n < minor as i64 {
                        let index = if vertical_walk { m * width + n as usize } else { n as usize * width + m };
                        support += usize::from(detector.position(index, direction).round() as usize == bin);
                    }
                }
            }
            selected.push(i);
            result.push((rho, angles[angle], votes[i], f64::from(votes[i]) / support as f64));
            if result.len() == max_results {
                break;
            }
        }
        Ok(result)
    })
}

fn perimeter(radius: i32) -> Vec<(i32, i32)> {
    let (mut x, mut y, mut error) = (radius, 0, 1 - radius);
    let mut offsets = Vec::new();
    while x >= y {
        offsets.extend([(x, y), (y, x), (-x, y), (-y, x), (x, -y), (y, -x), (-x, -y), (-y, -x)]);
        y += 1;
        if error < 0 {
            error += 2 * y + 1;
        } else {
            x -= 1;
            error += 2 * (y - x) + 1;
        }
    }
    offsets.sort_unstable();
    offsets.dedup();
    offsets
}

type Circle = (u32, u32, u32, u32, f64);

#[pyfunction]
fn filter_hough_circles(py: Python<'_>, image: &Image, mut radii: Vec<i32>, min_votes: u32, max_results: usize) -> PyResult<Vec<Circle>> {
    check_detection(min_votes, max_results)?;
    if radii.is_empty() || radii.iter().any(|r| !(1..=8192).contains(r)) {
        return Err(invalid("circle radii must be between 1 and 8192"));
    }
    radii.sort_unstable();
    radii.dedup();
    let (width, height) = image.size();
    let area = (width as usize).saturating_mul(height as usize);
    if area == 0 {
        return Err(invalid("projection requires a nonempty image"));
    }
    py.detach(|| {
        let cells = area.saturating_mul(radii.len());
        check_work(area, radii.len(), cells)?;
        let edge_count = edges(image)?.count();
        if edge_count == 0 {
            return Ok(Vec::new());
        }
        let steps = radii.iter().map(|&r| r as usize * 8).sum::<usize>();
        check_work(edge_count, steps, cells)?;
        let mut votes = vec![0u32; area];
        let mut peaks = Vec::new();
        let inside = |x: i32, y: i32| 0 <= x && x < width as i32 && 0 <= y && y < height as i32;
        for (r, &radius) in radii.iter().enumerate() {
            let offsets = perimeter(radius);
            votes.fill(0);
            for index in edges(image)? {
                let (x, y) = ((index % width as usize) as i32, (index / width as usize) as i32);
                for &(dx, dy) in &offsets {
                    let (cx, cy) = (x - dx, y - dy);
                    if inside(cx, cy) {
                        votes[cy as usize * width as usize + cx as usize] += 1;
                    }
                }
            }
            peaks.extend(
                votes
                    .iter()
                    .enumerate()
                    .filter_map(|(i, &vote)| (vote >= min_votes).then_some((vote, r, (i % width as usize) as u32, (i / width as usize) as u32))),
            );
        }
        peaks.sort_unstable_by_key(|&(vote, r, x, y)| (std::cmp::Reverse(vote), r, y, x));
        let mut result = Vec::<Circle>::new();
        for (vote, r, x, y) in peaks {
            let radius = radii[r] as u32;
            if result.iter().any(|&(cx, cy, cr, _, _)| x.abs_diff(cx) <= 2 && y.abs_diff(cy) <= 2 && radius.abs_diff(cr) <= 1) {
                continue;
            }
            let support = perimeter(radii[r]).into_iter().filter(|&(dx, dy)| inside(x as i32 + dx, y as i32 + dy)).count();
            result.push((x, y, radius, vote, f64::from(vote) / support as f64));
            if result.len() == max_results {
                break;
            }
        }
        Ok(result)
    })
}
