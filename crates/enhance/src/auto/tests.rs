use super::plane::{self, Size};
use super::{Frame, enhance, laplacian, noise, tone};

/// Deterministic standard normal samples.
struct Normal(u64);

impl Normal {
    fn uniform(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 40) as f32 + 0.5) / (1_u64 << 24) as f32
    }

    fn sample(&mut self) -> f32 {
        (-2.0 * self.uniform().ln()).sqrt() * (std::f32::consts::TAU * self.uniform()).cos()
    }
}

fn run(data: &[u8], width: usize, channels: usize, key: &[u16], strength: f32) -> Vec<u8> {
    let mut pixels = data.to_vec();
    enhance(&mut pixels, Frame { data, width, channels, maximum: 255, key }, strength, |value| value as u8);
    pixels
}

/// Dim, low-contrast texture without exact repeats.
fn photo(width: usize, height: usize, channels: usize) -> Vec<u8> {
    let mut random = Normal(7);
    (0..width * height)
        .flat_map(|i| {
            let (x, y) = ((i % width) as f32, (i / width) as f32);
            let shade = 60.0 + 40.0 * (x / width as f32) + 25.0 * (0.4 * x).sin() * (0.3 * y).cos();
            let pixel: Vec<u8> = (0..channels).map(|c| (shade + 6.0 * c as f32 + 3.0 * random.sample()).clamp(0.0, 255.0) as u8).collect();
            pixel
        })
        .collect()
}

fn rms(a: &[f32], b: &[f32]) -> f32 {
    (a.iter().zip(b).map(|(a, b)| (a - b).powi(2)).sum::<f32>() / a.len() as f32).sqrt()
}

#[test]
fn pyramid_steps_reproduce_constants_at_odd_sizes() {
    for (width, height) in [(1, 1), (2, 3), (5, 4), (9, 7), (33, 18)] {
        let size = Size { width, height };
        let half = plane::downsample(&vec![0.37; size.area()], size);
        assert_eq!(half.len(), size.half().area());
        assert!(half.iter().all(|value| (value - 0.37).abs() < 1e-6));
        let full = plane::upsample(&half, size);
        assert_eq!(full.len(), size.area());
        assert!(full.iter().all(|value| (value - 0.37).abs() < 1e-6));
    }
}

#[test]
fn pyramid_matches_scalar_taps_at_every_width() {
    let down = |[a, b, c, d, e]: [f32; 5]| (a + e + 4.0 * (b + d) + 6.0 * c) / 16.0;
    let up = |[a, b, c]: [f32; 3], i: usize| if i.is_multiple_of(2) { (a + 6.0 * b + c) / 8.0 } else { (b + c) / 2.0 };
    let mut random = Normal(43);
    for width in 1..=5 * plane::LANES {
        let size = Size { width, height: 9 };
        let half = size.half();
        let source: Vec<_> = (0..=size.area()).map(|_| random.sample()).collect();
        let source = &source[1..];
        let small = plane::downsample(source, size);
        let full = plane::upsample(&small, size);
        for (i, value) in small.iter().enumerate() {
            let xs = std::array::from_fn::<_, 5, _>(|j| (2 * (i % half.width) + j).saturating_sub(2).min(width - 1));
            let ys = std::array::from_fn::<_, 5, _>(|j| (2 * (i / half.width) + j).saturating_sub(2).min(size.height - 1));
            let expected = down(ys.map(|y| down(xs.map(|x| source[y * width + x]))));
            assert_eq!(value.to_bits(), expected.to_bits(), "down {width} at {i}");
        }
        for (i, value) in full.iter().enumerate() {
            let (x, y) = (i % width, i / width);
            let xs = std::array::from_fn::<_, 3, _>(|j| (x / 2 + j).saturating_sub(1).min(half.width - 1));
            let ys = std::array::from_fn::<_, 3, _>(|j| (y / 2 + j).saturating_sub(1).min(half.height - 1));
            let expected = up(ys.map(|row| up(xs.map(|col| small[row * half.width + col]), x)), y);
            assert_eq!(value.to_bits(), expected.to_bits(), "up {width} at {i}");
        }
    }
}

#[test]
fn detail_matches_scalar_with_unaligned_inputs_and_guards() {
    let (vector, scalar) = laplacian::detail(0.72, super::CLARITY, 0.025);
    let mut random = Normal(13);
    let input: Vec<_> = (0..=3 * plane::LANES).map(|_| random.sample()).collect();
    for len in 0..input.len() {
        let mut output = vec![42.0; len + 2];
        plane::apply(&mut output[1..=len], [&input[1..]], |_, [d]| vector(d), |_, [d]| scalar(d));
        assert_eq!((output[0], output[len + 1]), (42.0, 42.0));
        for i in 1..=len {
            assert_eq!(output[i].to_bits(), scalar(input[i]).to_bits());
        }
    }
}

#[test]
fn compression_matches_scalar_tail_on_both_sides() {
    for tone in [f32::NAN, -0.5, -0.0, 0.0, 1.0 - super::KNEE, 0.5, super::KNEE, 1.0, 1.5] {
        let mut values = [tone; plane::LANES + 1];
        values[1] = -0.75;
        values[2] = 1.75;
        super::contain(&mut values);
        assert_eq!(values[0].to_bits(), values[plane::LANES].to_bits());
    }
}

#[test]
fn fill_replaces_only_unknown_samples() {
    let size = Size { width: 7, height: 5 };
    let known: Vec<bool> = (0..size.area()).map(|i| i % 7 < 2).collect();
    let original: Vec<f32> = (0..size.area()).map(|i| if known[i] { 0.25 + 0.01 * (i / 7) as f32 } else { 9.0 }).collect();
    let mut values = original.clone();
    plane::fill(&mut values, &known, size);
    for (i, (&value, &before)) in values.iter().zip(&original).enumerate() {
        if known[i] {
            assert_eq!(value, before);
        } else {
            assert!((0.25..=0.29).contains(&value), "sample {i} is {value}");
        }
    }
}

#[test]
fn noise_estimate_matches_gaussian_noise() {
    let size = Size { width: 256, height: 256 };
    let known = vec![true; size.area()];
    for sigma in [0.01, 0.03, 0.08] {
        let mut random = Normal(1);
        let planes: Vec<Vec<f32>> = (0..3).map(|_| (0..size.area()).map(|_| 0.5 + sigma * random.sample()).collect()).collect();
        let estimate = noise::Noise::measure(&planes, &known, size, 0.0).peak();
        assert!((estimate / sigma - 1.0).abs() < 0.1, "sigma {sigma} estimated as {estimate}");
    }
}

#[test]
fn noise_estimate_ignores_smooth_structure() {
    let size = Size { width: 128, height: 96 };
    let ramp: Vec<f32> = (0..size.area()).map(|i| 0.1 + 0.8 * (i % 128) as f32 / 127.0 * (i / 128) as f32 / 95.0).collect();
    let estimate = noise::Noise::measure(&[ramp], &vec![true; size.area()], size, 0.0);
    assert_eq!(estimate.peak(), 0.0);
}

#[test]
fn denoise_removes_noise_and_keeps_edges() {
    // The size leaves a ragged final band.
    let size = Size { width: 83, height: 45 };
    let sigma = 0.04;
    let clean: Vec<f32> = (0..size.area()).map(|i| if i % 83 < 40 { 0.3 } else { 0.7 }).collect();
    let mut random = Normal(3);
    let noisy: Vec<Vec<f32>> = (0..3).map(|_| clean.iter().map(|value| value + sigma * random.sample()).collect()).collect();
    let estimate = noise::Noise::measure(&noisy, &vec![true; size.area()], size, 0.0);
    let mut planes = noisy.clone();
    noise::denoise(&mut planes, size, &estimate);
    for (plane, noisy) in planes.iter().zip(&noisy) {
        assert!(rms(plane, &clean) < 0.4 * rms(noisy, &clean), "{} of {}", rms(plane, &clean), rms(noisy, &clean));
        // Both columns that touch the edge stay on their own side.
        for row in plane.as_chunks::<83>().0 {
            assert!(row[39] < 0.4 && row[40] > 0.6);
        }
    }
}

#[test]
fn laplacian_filter_without_detail_change_returns_base() {
    let size = Size { width: 37, height: 21 };
    let input: Vec<f32> = (0..size.area()).map(|i| ((i * 31 % 97) as f32 / 97.0 + 0.05).ln()).collect();
    let base: Vec<f32> = input.iter().map(|value| 0.5 * value - 0.2).collect();
    let output = laplacian::filter(&input, &base, size, |_| (|_| plane::Floats::splat(0.0), |_| 0.0));
    assert!(rms(&output, &base) < 1e-5);
    // Adding every difference again raises the deviation from the mean.
    let flat = vec![input.iter().sum::<f32>() / input.len() as f32; input.len()];
    let doubled = laplacian::filter(&input, &input, size, |_| (|d| d, |d| d));
    assert!(rms(&doubled, &flat) > 1.5 * rms(&input, &flat));
}

#[test]
fn levels_keep_a_full_range_and_stretch_a_narrow_one() {
    let histogram = |low: f32, high: f32| {
        let mut histogram = tone::Histogram::new();
        (0..=1000).for_each(|step| histogram.add(low + (high - low) * step as f32 / 1000.0, 1.0));
        histogram
    };
    let full = tone::Levels::measure(&histogram(0.0, 1.0), &histogram(0.0, 1.0), 0.0);
    for value in [0.0, 0.2, 0.5, 1.0] {
        assert!((full.map(value) - value).abs() < 1e-4);
    }
    let narrow = tone::Levels::measure(&histogram(0.3, 0.6), &histogram(0.3, 0.6), 0.0);
    assert!(narrow.slope > 1.5);
    assert!(narrow.map(0.0).abs() < 1e-4 && (narrow.map(1.0) - 1.0).abs() < 1e-4);
    let mapped: Vec<f32> = (0..=100).map(|step| narrow.map(step as f32 / 100.0)).collect();
    assert!(mapped.is_sorted());
    // Noise that fills the range is not stretched.
    let noisy = tone::Levels::measure(&histogram(0.3, 0.6), &histogram(0.3, 0.6), 0.06);
    assert!((noisy.slope - 1.0).abs() < 1e-4);
}

#[test]
fn curve_is_monotonic_and_brightens_dark_images() {
    let mut histogram = tone::Histogram::new();
    (0..=1000).for_each(|step| histogram.add(0.05 + 0.3 * step as f32 / 1000.0, 1.0));
    let curve = tone::Curve::measure(&histogram, 0.0);
    let mapped: Vec<f32> = (0..=512).map(|step| curve.map(step as f32 / 512.0)).collect();
    assert!(mapped.is_sorted());
    assert!(mapped[0].abs() < 1e-6 && (mapped[512] - 1.0).abs() < 1e-6);
    assert!(curve.map(0.2) > 0.25);
    let empty = tone::Curve::measure(&tone::Histogram::new(), 0.0);
    assert!((empty.map(0.3) - 0.3).abs() < 1e-6);
}

#[test]
fn enhancement_stretches_a_dim_photo() {
    for channels in 1..=4 {
        let data = photo(48, 32, channels);
        let output = run(&data, 48, channels, &[], 1.0);
        let colors = if channels >= 3 { 3 } else { 1 };
        let range = |pixels: &[u8]| {
            let values = pixels.chunks_exact(channels).map(|pixel| pixel[0]);
            (values.clone().min().unwrap(), values.max().unwrap())
        };
        let (before, after) = (range(&data), range(&output));
        assert!(after.1 - after.0 > before.1 - before.0 + 40, "{channels} channels: {before:?} to {after:?}");
        assert_eq!(output, run(&data, 48, channels, &[], 1.0));
        assert_eq!(run(&data, 48, channels, &[], 0.0), data);
        if channels != colors {
            assert!(output.chunks_exact(channels).zip(data.chunks_exact(channels)).all(|(after, before)| after[colors] == before[colors]));
        }
    }
}

#[test]
fn sixteen_bit_samples_match_eight_bit_tone() {
    let data = photo(48, 32, 3);
    let wide: Vec<u16> = data.iter().map(|&value| u16::from(value) * 257).collect();
    let mut output = wide.clone();
    enhance(&mut output, Frame { data: &wide, width: 48, channels: 3, maximum: u16::MAX, key: &[] }, 1.0, std::convert::identity);
    let narrow = run(&data, 48, 3, &[], 1.0);
    for (wide, narrow) in output.iter().zip(narrow) {
        assert!((f32::from(*wide) / 257.0 - f32::from(narrow)).abs() < 2.0);
    }
}

#[test]
fn hidden_pixels_keep_their_samples_and_do_not_steer_the_result() {
    let mut data = photo(48, 32, 4);
    let hidden = |i: usize| i % 48 >= 30;
    for (i, pixel) in data.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        pixel[3] = if hidden(i) { 0 } else { 255 };
    }
    let mut other = data.clone();
    for (i, pixel) in other.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        if hidden(i) {
            pixel[..3].copy_from_slice(&[255, 0, (i % 251) as u8]);
        }
    }
    let (first, second) = (run(&data, 48, 4, &[], 1.0), run(&other, 48, 4, &[], 1.0));
    assert_ne!(first, data);
    let pixels = |data: &[u8]| data.as_chunks::<4>().0.to_vec();
    let outputs = pixels(&first).into_iter().zip(pixels(&second));
    for (i, ((first, second), (before, changed))) in outputs.zip(pixels(&data).into_iter().zip(pixels(&other))).enumerate() {
        if hidden(i) {
            assert_eq!((first, second), (before, changed));
        } else {
            assert_eq!(first, second);
        }
    }
}

#[test]
fn uniform_and_flat_graphics_are_unchanged() {
    assert_eq!(run(&[90; 32 * 32 * 3], 32, 3, &[], 1.0), vec![90; 32 * 32 * 3]);
    assert_eq!(run(&[90; 3], 1, 3, &[], 1.0), vec![90; 3]);
    let graphic: Vec<u8> = (0..64 * 64).flat_map(|i| if (i % 64) / 16 % 2 == (i / 64) / 16 % 2 { [40, 90, 200] } else { [120, 120, 120] }).collect();
    assert_eq!(run(&graphic, 64, 3, &[], 1.0), graphic);
}

#[test]
fn visible_pixels_never_land_on_the_transparency_key() {
    let data = photo(48, 32, 1);
    let plain = run(&data, 48, 1, &[], 1.0);
    // Key on the most common output value that no input sample holds.
    let count = |value: u8| plain.iter().filter(|&&output| output == value).count();
    let key = (0..=255_u8).filter(|value| !data.contains(value)).max_by_key(|&value| count(value)).unwrap();
    assert!(plain.contains(&key));
    let keyed = run(&data, 48, 1, &[u16::from(key)], 1.0);
    assert!(!keyed.contains(&key));
}
