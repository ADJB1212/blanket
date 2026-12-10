#![feature(portable_simd)]
mod alignment;
mod bit_planes;
mod color_grade;
mod color_transfer;
mod geometry;
pub mod hash;
pub mod metrics;
pub use blanket_math::math;
pub mod ops;
pub mod ops_simd;
mod scientific_color;
pub mod smart_crop;
