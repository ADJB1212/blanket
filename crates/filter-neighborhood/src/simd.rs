use std::simd::Simd;
use std::simd::cmp::SimdOrd;

type Bytes = Simd<u8, 16>;

fn median(mut values: [Bytes; 9]) -> Bytes {
    // A selection network leaves the median at index four of the window.
    for (a, b) in [
        (1, 2),
        (4, 5),
        (7, 8),
        (0, 1),
        (3, 4),
        (6, 7),
        (1, 2),
        (4, 5),
        (7, 8),
        (0, 3),
        (5, 8),
        (4, 7),
        (3, 6),
        (1, 4),
        (2, 5),
        (4, 7),
        (4, 2),
        (6, 4),
        (4, 2),
    ] {
        let left = values[a];
        let right = values[b];
        values[a] = left.simd_min(right);
        values[b] = left.simd_max(right);
    }
    values[4]
}

macro_rules! sorting_network {
    ($name:ident, $n:literal: $(($a:literal, $b:literal)),* $(,)?) => {
        /// Batcher's odd-even merge sort without comparators on padding lanes.
        /// Straight-line code lets constant ranks drop unused comparators.
        #[inline(always)]
        fn $name<T: Copy>(mut values: [T; $n], min: impl Fn(T, T) -> T, max: impl Fn(T, T) -> T) -> [T; $n] {
            $(
                let (left, right) = (values[$a], values[$b]);
                values[$a] = min(left, right);
                values[$b] = max(left, right);
            )*
            values
        }
    };
}

sorting_network!(sort9, 9:
    (0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (1, 2), (5, 6), (0, 4), (1, 5), (2, 6), (3, 7), (2, 4), (3, 5), (1, 2),
    (3, 4), (5, 6), (0, 8), (4, 8), (2, 4), (3, 5), (6, 8), (1, 2), (3, 4), (5, 6), (7, 8),
);

sorting_network!(sort25, 25:
    (0, 1), (2, 3), (4, 5), (6, 7), (8, 9), (10, 11), (12, 13), (14, 15), (16, 17), (18, 19), (20, 21), (22, 23), (0, 2), (1, 3), (4, 6),
    (5, 7), (8, 10), (9, 11), (12, 14), (13, 15), (16, 18), (17, 19), (20, 22), (21, 23), (1, 2), (5, 6), (9, 10), (13, 14), (17, 18),
    (21, 22), (0, 4), (1, 5), (2, 6), (3, 7), (8, 12), (9, 13), (10, 14), (11, 15), (16, 20), (17, 21), (18, 22), (19, 23), (2, 4), (3, 5),
    (10, 12), (11, 13), (18, 20), (19, 21), (1, 2), (3, 4), (5, 6), (9, 10), (11, 12), (13, 14), (17, 18), (19, 20), (21, 22), (0, 8),
    (1, 9), (2, 10), (3, 11), (4, 12), (5, 13), (6, 14), (7, 15), (16, 24), (4, 8), (5, 9), (6, 10), (7, 11), (20, 24), (2, 4), (3, 5),
    (6, 8), (7, 9), (10, 12), (11, 13), (18, 20), (19, 21), (22, 24), (1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (17, 18),
    (19, 20), (21, 22), (23, 24), (0, 16), (1, 17), (2, 18), (3, 19), (4, 20), (5, 21), (6, 22), (7, 23), (8, 24), (8, 16), (9, 17),
    (10, 18), (11, 19), (12, 20), (13, 21), (14, 22), (15, 23), (4, 8), (5, 9), (6, 10), (7, 11), (12, 16), (13, 17), (14, 18), (15, 19),
    (20, 24), (2, 4), (3, 5), (6, 8), (7, 9), (10, 12), (11, 13), (14, 16), (15, 17), (18, 20), (19, 21), (22, 24), (1, 2), (3, 4), (5, 6),
    (7, 8), (9, 10), (11, 12), (13, 14), (15, 16), (17, 18), (19, 20), (21, 22), (23, 24),
);

/// Rank parameter selecting the runtime `rank` argument of `rank_row`.
pub(crate) const DYNAMIC_RANK: usize = usize::MAX;

/// Write one row of a KxK rank filter; `R` is the rank unless it is `DYNAMIC_RANK`.
pub(crate) fn rank_row<const K: usize, const R: usize>(source: &[u8], row: &mut [u8], channels: usize, y: usize, rank: usize) {
    const { assert!(K == 3 || K == 5) };
    let rank = if R == DYNAMIC_RANK { rank } else { R };
    let last = K * K - 1;
    let stride = row.len();
    let width = stride / channels;
    let height = source.len() / stride;
    let radius = K / 2;
    let first = (radius * channels).min(stride);
    let interior = width.saturating_sub(2 * radius) * channels;
    let end = first + interior / 16 * 16;
    let sample = |x: usize, ky: usize, kx: usize| {
        let yy = (y + ky).saturating_sub(radius).min(height - 1);
        let xx = (x / channels + kx).saturating_sub(radius).min(width - 1);
        source[yy * stride + xx * channels + x % channels]
    };
    for x in (first..end).step_by(16) {
        let load = |ky: usize, kx: usize| {
            let yy = (y + ky).saturating_sub(radius).min(height - 1);
            let start = yy * stride + x + kx * channels - radius * channels;
            Bytes::from_slice(&source[start..start + 16])
        };
        let result = if K == 3 && rank == 4 {
            median(std::array::from_fn(|i| load(i / 3, i % 3)))
        } else if rank == 0 || rank == last {
            let mut result = Bytes::splat(if rank == 0 { 255 } else { 0 });
            for ky in 0..K {
                for kx in 0..K {
                    let value = load(ky, kx);
                    result = if rank == 0 { result.simd_min(value) } else { result.simd_max(value) };
                }
            }
            result
        } else if K == 3 {
            sort9(std::array::from_fn(|i| load(i / 3, i % 3)), Bytes::simd_min, Bytes::simd_max)[rank]
        } else {
            sort25(std::array::from_fn(|i| load(i / 5, i % 5)), Bytes::simd_min, Bytes::simd_max)[rank]
        };
        result.copy_to_slice(&mut row[x..x + 16]);
    }
    let mut values = [0; 25];
    for x in (0..first).chain(end..stride) {
        let values = &mut values[..K * K];
        for (i, value) in values.iter_mut().enumerate() {
            *value = sample(x, i / K, i % K);
        }
        row[x] = *values.select_nth_unstable(rank).1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn median_binary_windows() {
        for bits in 0_u16..512 {
            let values = std::array::from_fn(|i| Bytes::splat(((bits >> i) & 1) as u8));
            assert_eq!(median(values).to_array(), [u8::from(bits.count_ones() >= 5); 16]);
        }
    }

    /// A comparator network sorts every input if it sorts every 0/1 input.
    /// Each bit lane of the u64 words holds one of the 2^N binary inputs.
    fn check_sorts_binary_inputs<const N: usize>(sort: impl Fn([u64; N]) -> [u64; N]) {
        const LANES: [u64; 6] = [
            0xaaaa_aaaa_aaaa_aaaa,
            0xcccc_cccc_cccc_cccc,
            0xf0f0_f0f0_f0f0_f0f0,
            0xff00_ff00_ff00_ff00,
            0xffff_0000_ffff_0000,
            0xffff_ffff_0000_0000,
        ];
        for word in 0..1_u64 << (N - 6) {
            let input = std::array::from_fn(|i| if i < 6 { LANES[i] } else { 0_u64.wrapping_sub((word >> (i - 6)) & 1) });
            let output = sort(input);
            assert!(output.windows(2).all(|pair| pair[0] & !pair[1] == 0), "N={N} word={word}");
        }
    }

    #[test]
    fn sorting_networks_sort_all_binary_inputs() {
        check_sorts_binary_inputs(|values| sort9(values, |a, b| a & b, |a, b| a | b));
        check_sorts_binary_inputs(|values| sort25(values, |a, b| a & b, |a, b| a | b));
    }

    fn check_rows<const K: usize, const R: usize>() {
        for rank in if R == DYNAMIC_RANK { 0..K * K } else { R..R + 1 } {
            check_rank_rows::<K, R>(rank);
        }
    }

    fn check_rank_rows<const K: usize, const R: usize>(rank: usize) {
        for channels in 1..=4 {
            for width in 1..=40 {
                for height in [1, 2, 7, 17] {
                    let stride = width * channels;
                    let mut storage = vec![0; stride * height + 3];
                    for (i, value) in storage.iter_mut().enumerate() {
                        *value = ((i * 71 + i / 7 * 113) % 256) as u8;
                    }
                    let source = &storage[3..];
                    for y in 0..height {
                        let mut output = vec![93; stride + 5];
                        rank_row::<K, R>(source, &mut output[1..stride + 1], channels, y, rank);
                        assert_eq!(output[0], 93);
                        assert_eq!(&output[stride + 1..], &[93; 4]);
                        for x in 0..stride {
                            let mut values = Vec::new();
                            for ky in 0..K {
                                for kx in 0..K {
                                    let yy = (y + ky).saturating_sub(K / 2).min(height - 1);
                                    let xx = (x / channels + kx).saturating_sub(K / 2).min(width - 1);
                                    values.push(source[yy * stride + xx * channels + x % channels]);
                                }
                            }
                            values.sort_unstable();
                            assert_eq!(output[x + 1], values[rank], "K={K} rank={rank} channels={channels} size={width}x{height} x={x} y={y}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn rank_rows_match_scalar_with_unaligned_buffers_and_guards() {
        check_rows::<3, 0>();
        check_rows::<3, 4>();
        check_rows::<3, 8>();
        check_rows::<5, 0>();
        check_rows::<5, 12>();
        check_rows::<5, 24>();
        check_rows::<3, DYNAMIC_RANK>();
        check_rows::<5, DYNAMIC_RANK>();
    }
}
