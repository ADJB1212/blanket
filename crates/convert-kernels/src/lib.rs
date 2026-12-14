#![feature(portable_simd)]

pub mod alpha;
pub mod float;
pub mod simd;

fn sample_bytes(depth: u8) -> usize {
    match depth {
        8 => 1,
        10 | 12 | 16 => 2,
        _ => panic!("expected 8-, 10-, 12-, or 16-bit samples"),
    }
}
