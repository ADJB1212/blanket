pub use blanket_kernels::pixels::*;

pub fn alpha_is_opaque<const C: usize>(pixels: &[u8]) -> bool {
    use std::simd::Simd;
    use std::simd::cmp::SimdPartialEq;

    const { assert!(C == 2 || C == 4) };
    let mask = Simd::from_array(std::array::from_fn(|i| if i % C == C - 1 { 255 } else { 0 }));
    let (blocks, tail) = pixels.as_chunks::<64>();
    blocks.iter().all(|&block| (Simd::from_array(block) & mask).simd_eq(mask).all())
        && tail.as_chunks::<C>().0.iter().all(|pixel| pixel[C - 1] == 255)
}

#[test]
fn opacity_checks_only_alpha_in_blocks_and_tails() {
    fn check<const C: usize>() {
        for n in [0, 1, 64 / C - 1, 64 / C, 64 / C + 1, 131] {
            let mut data = vec![0; n * C + 1];
            let pixels = &mut data[1..];
            for pixel in pixels.as_chunks_mut::<C>().0 {
                pixel[C - 1] = 255;
            }
            assert!(alpha_is_opaque::<C>(pixels));
            for i in (C - 1..pixels.len()).step_by(C) {
                pixels[i] = 254;
                assert!(!alpha_is_opaque::<C>(pixels));
                pixels[i] = 255;
            }
        }
    }
    check::<2>();
    check::<4>();
}
