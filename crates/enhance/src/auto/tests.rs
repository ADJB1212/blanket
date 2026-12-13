use super::{Frame, Sample, apply_channels};

fn compare<T: Sample + Eq + std::fmt::Debug, const C: usize>(maximum: u16, pack: fn(u16) -> T) {
    for width in [1, 15, 16, 17, 31, 32, 33, 49, 257] {
        let height = if width == 257 { 261 } else { 9 };
        let count = width * height;
        let mut state = 42_u32;
        let mut random = || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state >> 16) as u16 & maximum
        };
        for pattern in 0..4 {
            let mut data = vec![pack(0); count * C + 2];
            let input = &mut data[1..1 + count * C];
            for (i, pixel) in input.as_chunks_mut::<C>().0.iter_mut().enumerate() {
                let base = match pattern {
                    0 => random(),
                    1 => maximum / 2 + random() / 32,
                    2 => [0, maximum, maximum / 8, maximum / 3, maximum / 4 * 3][i % 5],
                    _ if i % width < width * 2 / 3 => random() / 6,
                    _ => maximum - random() / 4,
                };
                for (band, value) in pixel.iter_mut().enumerate() {
                    *value = pack(if C.is_multiple_of(2) && band == C - 1 {
                        match (pattern, i % 13) {
                            (0, 0) => 0,
                            (0, 1) => random(),
                            _ => maximum,
                        }
                    } else if pattern == 0 {
                        random()
                    } else if pattern == 2 && band == 0 {
                        base.saturating_add(base / 10).min(maximum)
                    } else {
                        base
                    });
                }
            }
            let key = [maximum; C];
            let frame = || Frame { data: &*input, width, channels: C, maximum, key: if pattern == 2 && C % 2 == 1 { &key } else { &[] } };
            let strength = [1.0, 0.375, 0.75, 1.0][pattern];
            let mut actual = vec![pack(17); count * C + 2];
            actual[1..1 + count * C].copy_from_slice(input);
            let mut expected = actual.clone();
            apply_channels::<T, C, false>(&mut expected[1..1 + count * C], frame(), strength, pack);
            apply_channels::<T, C, true>(&mut actual[1..1 + count * C], frame(), strength, pack);
            if let Some(i) = actual.iter().zip(&expected).position(|(a, b)| a != b) {
                assert_eq!(actual[i], expected[i], "sample={i} width={width} channels={C} maximum={maximum} pattern={pattern}");
            }
        }
    }
}

#[test]
fn keyed_blocks_preserve_hidden_samples_and_avoid_new_collisions() {
    let mut data = [0_u8; 96];
    for (i, pixel) in data.as_chunks_mut::<3>().0.iter_mut().enumerate() {
        pixel.fill(20 + i as u8 % 5 * 10);
    }
    let mut reference = data;
    let source = Frame { data: &data, width: 32, channels: 3, maximum: 255, key: &[] };
    apply_channels::<_, 3, false>(&mut reference, source, 1.0, |v| v as u8);
    let key = [u16::from(reference[0]); 3];
    assert!(!data.contains(&reference[0]));
    let mut keyed = [reference[0]; 99];
    keyed[3..].copy_from_slice(&data);
    let frame = || Frame { data: &keyed, width: 33, channels: 3, maximum: 255, key: &key };
    let mut actual = keyed;
    apply_channels::<_, 3, true>(&mut actual, frame(), 1.0, |v| v as u8);
    assert_eq!(&actual[..3], &keyed[..3]);
    assert!(actual[3..].as_chunks::<3>().0.iter().all(|pixel| pixel != &keyed[..3]));
    let mut expected = keyed;
    apply_channels::<_, 3, false>(&mut expected, frame(), 1.0, |v| v as u8);
    assert_eq!(actual, expected);
}

#[test]
fn byte_blocks_match_scalar() {
    compare::<u8, 1>(255, |v| v as u8);
    compare::<u8, 2>(255, |v| v as u8);
    compare::<u8, 3>(255, |v| v as u8);
    compare::<u8, 4>(255, |v| v as u8);
}

#[test]
fn wide_blocks_match_scalar() {
    for max in [1023, 4095, 65535] {
        compare::<u16, 1>(max, std::convert::identity);
        compare::<u16, 3>(max, std::convert::identity);
        compare::<u16, 4>(max, std::convert::identity);
    }
}
