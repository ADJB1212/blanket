#![feature(portable_simd)]
mod color;
pub mod font;
mod font_simd;
pub use font::register;
