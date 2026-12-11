#![allow(dead_code, non_camel_case_types, non_upper_case_globals, non_snake_case, missing_debug_implementations)]

use std::ffi::{c_char, c_int, c_uint, c_void};

pub type de265_error = c_uint;
pub const DE265_OK: de265_error = 0;
pub const DE265_ERROR_IMAGE_BUFFER_FULL: de265_error = 9;
pub const DE265_ERROR_WAITING_FOR_INPUT_DATA: de265_error = 13;
pub const DE265_ERROR_IMAGE_SIZE_EXCEEDS_SECURITY_LIMIT: de265_error = 19;
pub const DE265_ERROR_NAL_SIZE_EXCEEDS_SECURITY_LIMIT: de265_error = 20;

pub type de265_chroma = c_uint;
pub const de265_chroma_mono: de265_chroma = 0;
pub const de265_chroma_420: de265_chroma = 1;
pub const de265_chroma_422: de265_chroma = 2;
pub const de265_chroma_444: de265_chroma = 3;

pub type de265_param = c_uint;
pub const DE265_DECODER_PARAM_SUPPRESS_FAULTY_PICTURES: de265_param = 6;

pub type de265_PTS = i64;
pub type de265_decoder_context = c_void;

#[repr(C)]
pub struct de265_image {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct de265_security_limits {
    pub version: u8,
    pub max_image_size_pixels: u32,
    pub max_NAL_size_bytes: u32,
    pub max_SEI_messages: u32,
}

unsafe extern "C" {
    pub fn de265_get_error_text(err: de265_error) -> *const c_char;
    pub fn de265_isOK(err: de265_error) -> c_int;
    pub fn de265_set_verbosity(level: c_int);
    pub fn de265_get_image_width(img: *const de265_image, channel: c_int) -> c_int;
    pub fn de265_get_image_height(img: *const de265_image, channel: c_int) -> c_int;
    pub fn de265_get_chroma_format(img: *const de265_image) -> de265_chroma;
    pub fn de265_get_bits_per_pixel(img: *const de265_image, channel: c_int) -> c_int;
    pub fn de265_get_image_plane(img: *const de265_image, channel: c_int, out_stride: *mut c_int) -> *const u8;
    pub fn de265_get_image_full_range_flag(img: *const de265_image) -> c_int;
    pub fn de265_get_image_colour_primaries(img: *const de265_image) -> c_int;
    pub fn de265_get_image_transfer_characteristics(img: *const de265_image) -> c_int;
    pub fn de265_get_image_matrix_coefficients(img: *const de265_image) -> c_int;
    pub fn de265_new_decoder() -> *mut de265_decoder_context;
    pub fn de265_start_worker_threads(ctx: *mut de265_decoder_context, number_of_threads: c_int) -> de265_error;
    pub fn de265_free_decoder(ctx: *mut de265_decoder_context) -> de265_error;
    pub fn de265_push_NAL(ctx: *mut de265_decoder_context, data: *const c_void, length: c_int, pts: de265_PTS, user_data: *mut c_void)
    -> de265_error;
    pub fn de265_flush_data(ctx: *mut de265_decoder_context) -> de265_error;
    pub fn de265_decode(ctx: *mut de265_decoder_context, more: *mut c_int) -> de265_error;
    pub fn de265_peek_next_picture(ctx: *mut de265_decoder_context) -> *const de265_image;
    pub fn de265_release_next_picture(ctx: *mut de265_decoder_context);
    pub fn de265_set_parameter_bool(ctx: *mut de265_decoder_context, param: de265_param, value: c_int);
    pub fn de265_get_security_limits(ctx: *mut de265_decoder_context) -> *mut de265_security_limits;
}
