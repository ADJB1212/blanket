#![allow(dead_code, non_camel_case_types, non_upper_case_globals, non_snake_case, missing_debug_implementations)]

use std::ffi::{c_char, c_int, c_long, c_uchar, c_uint, c_ulong, c_void};
use std::mem::{align_of, offset_of, size_of};
use std::option::Option;

pub const AOM_IMAGE_ABI_VERSION: u32 = 9;
pub const AOM_IMG_FMT_PLANAR: u32 = 256;
pub const AOM_IMG_FMT_UV_FLIP: u32 = 512;
pub const AOM_IMG_FMT_HIGHBITDEPTH: u32 = 2048;
pub const AOM_HAVE_IMG_FMT_NV12: u32 = 1;
pub const AOM_PLANE_PACKED: u32 = 0;
pub const AOM_PLANE_Y: u32 = 0;
pub const AOM_PLANE_U: u32 = 1;
pub const AOM_PLANE_V: u32 = 2;
pub const AOM_CODEC_ABI_VERSION: u32 = 16;
pub const AOM_CODEC_CAP_DECODER: u32 = 1;
pub const AOM_CODEC_CAP_ENCODER: u32 = 2;
pub const AOM_CODEC_USE_EXPERIMENTAL: u32 = 1;
pub const AOM_FRAME_IS_KEY: u32 = 1;
pub const AOM_FRAME_IS_DROPPABLE: u32 = 2;
pub const AOM_FRAME_IS_INTRAONLY: u32 = 16;
pub const AOM_FRAME_IS_SWITCH: u32 = 32;
pub const AOM_FRAME_IS_ERROR_RESILIENT: u32 = 64;
pub const AOM_FRAME_IS_DELAYED_RANDOM_ACCESS_POINT: u32 = 128;
pub const AOM_MAXIMUM_WORK_BUFFERS: u32 = 8;
pub const AOM_MAXIMUM_REF_BUFFERS: u32 = 8;
pub const AOM_DECODER_ABI_VERSION: u32 = 22;
pub const AOM_CODEC_CAP_EXTERNAL_FRAME_BUFFER: u32 = 2097152;
pub const AOM_EXT_PART_ABI_VERSION: u32 = 8;
pub const AOM_EXT_PART_SIZE_DIRECT_SPLIT: u32 = 17;
pub const AOM_EXT_PART_SIZE_PRUNE_PART: u32 = 25;
pub const AOM_EXT_PART_SIZE_PRUNE_NONE: u32 = 4;
pub const AOM_EXT_PART_SIZE_TERM_NONE: u32 = 28;
pub const AOM_EXT_PART_SIZE_TERM_SPLIT: u32 = 31;
pub const AOM_EXT_PART_SIZE_PRUNE_RECT: u32 = 9;
pub const AOM_EXT_PART_SIZE_PRUNE_AB: u32 = 10;
pub const AOM_EXT_PART_SIZE_PRUNE_4_WAY: u32 = 18;
pub const AOM_ENCODER_ABI_VERSION: u32 = 29;
pub const AOM_CODEC_CAP_PSNR: u32 = 65536;
pub const AOM_CODEC_CAP_HIGHBITDEPTH: u32 = 262144;
pub const AOM_CODEC_USE_PSNR: u32 = 65536;
pub const AOM_CODEC_USE_HIGHBITDEPTH: u32 = 262144;
pub const AOM_ERROR_RESILIENT_DEFAULT: u32 = 1;
pub const AOM_EFLAG_FORCE_KF: u32 = 1;
pub const AOM_EFLAG_CALCULATE_PSNR: u32 = 2;
pub const AOM_EFLAG_FREEZE_INTERNAL_STATE: u32 = 4;
pub const AOM_USAGE_GOOD_QUALITY: u32 = 0;
pub const AOM_USAGE_REALTIME: u32 = 1;
pub const AOM_USAGE_ALL_INTRA: u32 = 2;
pub const AOM_TPL_ABI_VERSION: u32 = 1;
pub const AOM_RC_INTER_REFS_PER_FRAME: u32 = 7;
pub const AOM_EXT_RATECTRL_ABI_VERSION: u32 = 3;
pub const AOM_RC_MAX_STATIC_GF_GROUP_LENGTH: u32 = 250;
pub const AOM_RC_MAX_REF_FRAMES: u32 = 8;
pub const AOM_RC_MAX_ARF_LAYERS: u32 = 6;
pub const AOM_DEFAULT_Q: i32 = -1;
pub const AOM_DEFAULT_RDMULT: i32 = -1;
pub const AOM_EFLAG_NO_REF_LAST: u32 = 65536;
pub const AOM_EFLAG_NO_REF_LAST2: u32 = 131072;
pub const AOM_EFLAG_NO_REF_LAST3: u32 = 262144;
pub const AOM_EFLAG_NO_REF_GF: u32 = 524288;
pub const AOM_EFLAG_NO_REF_ARF: u32 = 1048576;
pub const AOM_EFLAG_NO_REF_BWD: u32 = 2097152;
pub const AOM_EFLAG_NO_REF_ARF2: u32 = 4194304;
pub const AOM_EFLAG_NO_UPD_LAST: u32 = 8388608;
pub const AOM_EFLAG_NO_UPD_GF: u32 = 16777216;
pub const AOM_EFLAG_NO_UPD_ARF: u32 = 33554432;
pub const AOM_EFLAG_NO_UPD_ENTROPY: u32 = 67108864;
pub const AOM_EFLAG_NO_REF_FRAME_MVS: u32 = 134217728;
pub const AOM_EFLAG_ERROR_RESILIENT: u32 = 268435456;
pub const AOM_EFLAG_SET_S_FRAME: u32 = 536870912;
pub const AOM_EFLAG_SET_PRIMARY_REF_NONE: u32 = 1073741824;
pub const AOM_MAX_SEGMENTS: u32 = 8;
pub const AOM_HAVE_TUNE_IQ: u32 = 1;
pub const AOM_HAVE_TUNE_SSIMULACRA2: u32 = 1;
pub const AOM_MAX_LAYERS: u32 = 32;
pub const AOM_MAX_SS_LAYERS: u32 = 4;
pub const AOM_MAX_TS_LAYERS: u32 = 8;
pub const AOM_MAX_TILE_COLS: u32 = 64;
pub const AOM_MAX_TILE_ROWS: u32 = 64;
unsafe extern "C" {
    pub fn aom_uleb_size_in_bytes(value: u64) -> usize;
}
unsafe extern "C" {
    pub fn aom_uleb_decode(buffer: *const u8, available: usize, value: *mut u64, length: *mut usize) -> c_int;
}
unsafe extern "C" {
    pub fn aom_uleb_encode(value: u64, available: usize, coded_value: *mut u8, coded_size: *mut usize) -> c_int;
}
unsafe extern "C" {
    pub fn aom_uleb_encode_fixed_size(value: u64, available: usize, pad_to_size: usize, coded_value: *mut u8, coded_size: *mut usize) -> c_int;
}
pub const aom_img_fmt_AOM_IMG_FMT_NONE: aom_img_fmt = 0;
pub const aom_img_fmt_AOM_IMG_FMT_YV12: aom_img_fmt = 769;
pub const aom_img_fmt_AOM_IMG_FMT_I420: aom_img_fmt = 258;
pub const aom_img_fmt_AOM_IMG_FMT_AOMYV12: aom_img_fmt = 771;
pub const aom_img_fmt_AOM_IMG_FMT_AOMI420: aom_img_fmt = 260;
pub const aom_img_fmt_AOM_IMG_FMT_I422: aom_img_fmt = 261;
pub const aom_img_fmt_AOM_IMG_FMT_I444: aom_img_fmt = 262;
pub const aom_img_fmt_AOM_IMG_FMT_NV12: aom_img_fmt = 263;
pub const aom_img_fmt_AOM_IMG_FMT_I42016: aom_img_fmt = 2306;
pub const aom_img_fmt_AOM_IMG_FMT_YV1216: aom_img_fmt = 2817;
pub const aom_img_fmt_AOM_IMG_FMT_I42216: aom_img_fmt = 2309;
pub const aom_img_fmt_AOM_IMG_FMT_I44416: aom_img_fmt = 2310;
pub type aom_img_fmt = c_uint;
pub use self::aom_img_fmt as aom_img_fmt_t;
pub const aom_color_primaries_AOM_CICP_CP_RESERVED_0: aom_color_primaries = 0;
pub const aom_color_primaries_AOM_CICP_CP_BT_709: aom_color_primaries = 1;
pub const aom_color_primaries_AOM_CICP_CP_UNSPECIFIED: aom_color_primaries = 2;
pub const aom_color_primaries_AOM_CICP_CP_RESERVED_3: aom_color_primaries = 3;
pub const aom_color_primaries_AOM_CICP_CP_BT_470_M: aom_color_primaries = 4;
pub const aom_color_primaries_AOM_CICP_CP_BT_470_B_G: aom_color_primaries = 5;
pub const aom_color_primaries_AOM_CICP_CP_BT_601: aom_color_primaries = 6;
pub const aom_color_primaries_AOM_CICP_CP_SMPTE_240: aom_color_primaries = 7;
pub const aom_color_primaries_AOM_CICP_CP_GENERIC_FILM: aom_color_primaries = 8;
pub const aom_color_primaries_AOM_CICP_CP_BT_2020: aom_color_primaries = 9;
pub const aom_color_primaries_AOM_CICP_CP_XYZ: aom_color_primaries = 10;
pub const aom_color_primaries_AOM_CICP_CP_SMPTE_431: aom_color_primaries = 11;
pub const aom_color_primaries_AOM_CICP_CP_SMPTE_432: aom_color_primaries = 12;
pub const aom_color_primaries_AOM_CICP_CP_RESERVED_13: aom_color_primaries = 13;
pub const aom_color_primaries_AOM_CICP_CP_EBU_3213: aom_color_primaries = 22;
pub const aom_color_primaries_AOM_CICP_CP_RESERVED_23: aom_color_primaries = 23;
pub type aom_color_primaries = c_uint;
pub use self::aom_color_primaries as aom_color_primaries_t;
pub const aom_transfer_characteristics_AOM_CICP_TC_RESERVED_0: aom_transfer_characteristics = 0;
pub const aom_transfer_characteristics_AOM_CICP_TC_BT_709: aom_transfer_characteristics = 1;
pub const aom_transfer_characteristics_AOM_CICP_TC_UNSPECIFIED: aom_transfer_characteristics = 2;
pub const aom_transfer_characteristics_AOM_CICP_TC_RESERVED_3: aom_transfer_characteristics = 3;
pub const aom_transfer_characteristics_AOM_CICP_TC_BT_470_M: aom_transfer_characteristics = 4;
pub const aom_transfer_characteristics_AOM_CICP_TC_BT_470_B_G: aom_transfer_characteristics = 5;
pub const aom_transfer_characteristics_AOM_CICP_TC_BT_601: aom_transfer_characteristics = 6;
pub const aom_transfer_characteristics_AOM_CICP_TC_SMPTE_240: aom_transfer_characteristics = 7;
pub const aom_transfer_characteristics_AOM_CICP_TC_LINEAR: aom_transfer_characteristics = 8;
pub const aom_transfer_characteristics_AOM_CICP_TC_LOG_100: aom_transfer_characteristics = 9;
pub const aom_transfer_characteristics_AOM_CICP_TC_LOG_100_SQRT10: aom_transfer_characteristics = 10;
pub const aom_transfer_characteristics_AOM_CICP_TC_IEC_61966: aom_transfer_characteristics = 11;
pub const aom_transfer_characteristics_AOM_CICP_TC_BT_1361: aom_transfer_characteristics = 12;
pub const aom_transfer_characteristics_AOM_CICP_TC_SRGB: aom_transfer_characteristics = 13;
pub const aom_transfer_characteristics_AOM_CICP_TC_BT_2020_10_BIT: aom_transfer_characteristics = 14;
pub const aom_transfer_characteristics_AOM_CICP_TC_BT_2020_12_BIT: aom_transfer_characteristics = 15;
pub const aom_transfer_characteristics_AOM_CICP_TC_SMPTE_2084: aom_transfer_characteristics = 16;
pub const aom_transfer_characteristics_AOM_CICP_TC_SMPTE_428: aom_transfer_characteristics = 17;
pub const aom_transfer_characteristics_AOM_CICP_TC_HLG: aom_transfer_characteristics = 18;
pub const aom_transfer_characteristics_AOM_CICP_TC_RESERVED_19: aom_transfer_characteristics = 19;
pub type aom_transfer_characteristics = c_uint;
pub use self::aom_transfer_characteristics as aom_transfer_characteristics_t;
pub const aom_matrix_coefficients_AOM_CICP_MC_IDENTITY: aom_matrix_coefficients = 0;
pub const aom_matrix_coefficients_AOM_CICP_MC_BT_709: aom_matrix_coefficients = 1;
pub const aom_matrix_coefficients_AOM_CICP_MC_UNSPECIFIED: aom_matrix_coefficients = 2;
pub const aom_matrix_coefficients_AOM_CICP_MC_RESERVED_3: aom_matrix_coefficients = 3;
pub const aom_matrix_coefficients_AOM_CICP_MC_FCC: aom_matrix_coefficients = 4;
pub const aom_matrix_coefficients_AOM_CICP_MC_BT_470_B_G: aom_matrix_coefficients = 5;
pub const aom_matrix_coefficients_AOM_CICP_MC_BT_601: aom_matrix_coefficients = 6;
pub const aom_matrix_coefficients_AOM_CICP_MC_SMPTE_240: aom_matrix_coefficients = 7;
pub const aom_matrix_coefficients_AOM_CICP_MC_SMPTE_YCGCO: aom_matrix_coefficients = 8;
pub const aom_matrix_coefficients_AOM_CICP_MC_BT_2020_NCL: aom_matrix_coefficients = 9;
pub const aom_matrix_coefficients_AOM_CICP_MC_BT_2020_CL: aom_matrix_coefficients = 10;
pub const aom_matrix_coefficients_AOM_CICP_MC_SMPTE_2085: aom_matrix_coefficients = 11;
pub const aom_matrix_coefficients_AOM_CICP_MC_CHROMAT_NCL: aom_matrix_coefficients = 12;
pub const aom_matrix_coefficients_AOM_CICP_MC_CHROMAT_CL: aom_matrix_coefficients = 13;
pub const aom_matrix_coefficients_AOM_CICP_MC_ICTCP: aom_matrix_coefficients = 14;
pub const aom_matrix_coefficients_AOM_CICP_MC_RESERVED_15: aom_matrix_coefficients = 15;
pub const aom_matrix_coefficients_AOM_CICP_MC_IPT_C2: aom_matrix_coefficients = 15;
pub const aom_matrix_coefficients_AOM_CICP_MC_YCGCO_RE: aom_matrix_coefficients = 16;
pub const aom_matrix_coefficients_AOM_CICP_MC_YCGCO_RO: aom_matrix_coefficients = 17;
pub type aom_matrix_coefficients = c_uint;
pub use self::aom_matrix_coefficients as aom_matrix_coefficients_t;
pub const aom_color_range_AOM_CR_STUDIO_RANGE: aom_color_range = 0;
pub const aom_color_range_AOM_CR_FULL_RANGE: aom_color_range = 1;
pub type aom_color_range = c_uint;
pub use self::aom_color_range as aom_color_range_t;
pub const aom_chroma_sample_position_AOM_CSP_UNKNOWN: aom_chroma_sample_position = 0;
pub const aom_chroma_sample_position_AOM_CSP_VERTICAL: aom_chroma_sample_position = 1;
pub const aom_chroma_sample_position_AOM_CSP_COLOCATED: aom_chroma_sample_position = 2;
pub const aom_chroma_sample_position_AOM_CSP_RESERVED: aom_chroma_sample_position = 3;
pub type aom_chroma_sample_position = c_uint;
pub use self::aom_chroma_sample_position as aom_chroma_sample_position_t;
pub const aom_metadata_insert_flags_AOM_MIF_NON_KEY_FRAME: aom_metadata_insert_flags = 0;
pub const aom_metadata_insert_flags_AOM_MIF_KEY_FRAME: aom_metadata_insert_flags = 1;
pub const aom_metadata_insert_flags_AOM_MIF_ANY_FRAME: aom_metadata_insert_flags = 2;
pub const aom_metadata_insert_flags_AOM_MIF_NON_KEY_FRAME_LAYER_SPECIFIC: aom_metadata_insert_flags = 16;
pub const aom_metadata_insert_flags_AOM_MIF_KEY_FRAME_LAYER_SPECIFIC: aom_metadata_insert_flags = 17;
pub const aom_metadata_insert_flags_AOM_MIF_ANY_FRAME_LAYER_SPECIFIC: aom_metadata_insert_flags = 18;
pub type aom_metadata_insert_flags = c_uint;
pub use self::aom_metadata_insert_flags as aom_metadata_insert_flags_t;
#[repr(C)]
#[derive(Debug)]
pub struct aom_metadata_array {
    _unused: [u8; 0],
}
pub type aom_metadata_array_t = aom_metadata_array;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct aom_metadata {
    pub type_: u32,
    pub payload: *mut u8,
    pub sz: usize,
    pub insert_flag: aom_metadata_insert_flags_t,
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of aom_metadata"][size_of::<aom_metadata>() - 32usize];
    ["Alignment of aom_metadata"][align_of::<aom_metadata>() - 8usize];
    ["Offset of field: aom_metadata::type_"][offset_of!(aom_metadata, type_) - 0usize];
    ["Offset of field: aom_metadata::payload"][offset_of!(aom_metadata, payload) - 8usize];
    ["Offset of field: aom_metadata::sz"][offset_of!(aom_metadata, sz) - 16usize];
    ["Offset of field: aom_metadata::insert_flag"][offset_of!(aom_metadata, insert_flag) - 24usize];
};
pub type aom_metadata_t = aom_metadata;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct aom_image {
    pub fmt: aom_img_fmt_t,
    pub cp: aom_color_primaries_t,
    pub tc: aom_transfer_characteristics_t,
    pub mc: aom_matrix_coefficients_t,
    pub monochrome: c_int,
    pub csp: aom_chroma_sample_position_t,
    pub range: aom_color_range_t,
    pub w: c_uint,
    pub h: c_uint,
    pub bit_depth: c_uint,
    pub d_w: c_uint,
    pub d_h: c_uint,
    pub r_w: c_uint,
    pub r_h: c_uint,
    pub x_chroma_shift: c_uint,
    pub y_chroma_shift: c_uint,
    pub planes: [*mut c_uchar; 3usize],
    pub stride: [c_int; 3usize],
    pub sz: usize,
    pub bps: c_int,
    pub temporal_id: c_int,
    pub spatial_id: c_int,
    pub user_priv: *mut c_void,
    pub img_data: *mut c_uchar,
    pub img_data_owner: c_int,
    pub self_allocd: c_int,
    pub metadata: *mut aom_metadata_array_t,
    pub fb_priv: *mut c_void,
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of aom_image"][size_of::<aom_image>() - 168usize];
    ["Alignment of aom_image"][align_of::<aom_image>() - 8usize];
    ["Offset of field: aom_image::fmt"][offset_of!(aom_image, fmt) - 0usize];
    ["Offset of field: aom_image::cp"][offset_of!(aom_image, cp) - 4usize];
    ["Offset of field: aom_image::tc"][offset_of!(aom_image, tc) - 8usize];
    ["Offset of field: aom_image::mc"][offset_of!(aom_image, mc) - 12usize];
    ["Offset of field: aom_image::monochrome"][offset_of!(aom_image, monochrome) - 16usize];
    ["Offset of field: aom_image::csp"][offset_of!(aom_image, csp) - 20usize];
    ["Offset of field: aom_image::range"][offset_of!(aom_image, range) - 24usize];
    ["Offset of field: aom_image::w"][offset_of!(aom_image, w) - 28usize];
    ["Offset of field: aom_image::h"][offset_of!(aom_image, h) - 32usize];
    ["Offset of field: aom_image::bit_depth"][offset_of!(aom_image, bit_depth) - 36usize];
    ["Offset of field: aom_image::d_w"][offset_of!(aom_image, d_w) - 40usize];
    ["Offset of field: aom_image::d_h"][offset_of!(aom_image, d_h) - 44usize];
    ["Offset of field: aom_image::r_w"][offset_of!(aom_image, r_w) - 48usize];
    ["Offset of field: aom_image::r_h"][offset_of!(aom_image, r_h) - 52usize];
    ["Offset of field: aom_image::x_chroma_shift"][offset_of!(aom_image, x_chroma_shift) - 56usize];
    ["Offset of field: aom_image::y_chroma_shift"][offset_of!(aom_image, y_chroma_shift) - 60usize];
    ["Offset of field: aom_image::planes"][offset_of!(aom_image, planes) - 64usize];
    ["Offset of field: aom_image::stride"][offset_of!(aom_image, stride) - 88usize];
    ["Offset of field: aom_image::sz"][offset_of!(aom_image, sz) - 104usize];
    ["Offset of field: aom_image::bps"][offset_of!(aom_image, bps) - 112usize];
    ["Offset of field: aom_image::temporal_id"][offset_of!(aom_image, temporal_id) - 116usize];
    ["Offset of field: aom_image::spatial_id"][offset_of!(aom_image, spatial_id) - 120usize];
    ["Offset of field: aom_image::user_priv"][offset_of!(aom_image, user_priv) - 128usize];
    ["Offset of field: aom_image::img_data"][offset_of!(aom_image, img_data) - 136usize];
    ["Offset of field: aom_image::img_data_owner"][offset_of!(aom_image, img_data_owner) - 144usize];
    ["Offset of field: aom_image::self_allocd"][offset_of!(aom_image, self_allocd) - 148usize];
    ["Offset of field: aom_image::metadata"][offset_of!(aom_image, metadata) - 152usize];
    ["Offset of field: aom_image::fb_priv"][offset_of!(aom_image, fb_priv) - 160usize];
};
pub type aom_image_t = aom_image;
unsafe extern "C" {
    pub fn aom_img_alloc(img: *mut aom_image_t, fmt: aom_img_fmt_t, d_w: c_uint, d_h: c_uint, align: c_uint) -> *mut aom_image_t;
}
unsafe extern "C" {
    pub fn aom_img_wrap(
        img: *mut aom_image_t, fmt: aom_img_fmt_t, d_w: c_uint, d_h: c_uint, stride_align: c_uint, img_data: *mut c_uchar,
    ) -> *mut aom_image_t;
}
unsafe extern "C" {
    pub fn aom_img_alloc_with_border(
        img: *mut aom_image_t, fmt: aom_img_fmt_t, d_w: c_uint, d_h: c_uint, align: c_uint, size_align: c_uint, border: c_uint,
    ) -> *mut aom_image_t;
}
unsafe extern "C" {
    pub fn aom_img_set_rect(img: *mut aom_image_t, x: c_uint, y: c_uint, w: c_uint, h: c_uint, border: c_uint) -> c_int;
}
unsafe extern "C" {
    pub fn aom_img_flip(img: *mut aom_image_t);
}
unsafe extern "C" {
    pub fn aom_img_free(img: *mut aom_image_t);
}
unsafe extern "C" {
    pub fn aom_img_plane_width(img: *const aom_image_t, plane: c_int) -> c_int;
}
unsafe extern "C" {
    pub fn aom_img_plane_height(img: *const aom_image_t, plane: c_int) -> c_int;
}
unsafe extern "C" {
    pub fn aom_img_add_metadata(img: *mut aom_image_t, type_: u32, data: *const u8, sz: usize, insert_flag: aom_metadata_insert_flags_t) -> c_int;
}
unsafe extern "C" {
    pub fn aom_img_get_metadata(img: *const aom_image_t, index: usize) -> *const aom_metadata_t;
}
unsafe extern "C" {
    pub fn aom_img_num_metadata(img: *const aom_image_t) -> usize;
}
unsafe extern "C" {
    pub fn aom_img_remove_metadata(img: *mut aom_image_t);
}
unsafe extern "C" {
    pub fn aom_img_metadata_alloc(type_: u32, data: *const u8, sz: usize, insert_flag: aom_metadata_insert_flags_t) -> *mut aom_metadata_t;
}
unsafe extern "C" {
    pub fn aom_img_metadata_free(metadata: *mut aom_metadata_t);
}
pub const aom_codec_err_t_AOM_CODEC_OK: aom_codec_err_t = 0;
pub const aom_codec_err_t_AOM_CODEC_ERROR: aom_codec_err_t = 1;
pub const aom_codec_err_t_AOM_CODEC_MEM_ERROR: aom_codec_err_t = 2;
pub const aom_codec_err_t_AOM_CODEC_ABI_MISMATCH: aom_codec_err_t = 3;
pub const aom_codec_err_t_AOM_CODEC_INCAPABLE: aom_codec_err_t = 4;
pub const aom_codec_err_t_AOM_CODEC_UNSUP_BITSTREAM: aom_codec_err_t = 5;
pub const aom_codec_err_t_AOM_CODEC_UNSUP_FEATURE: aom_codec_err_t = 6;
pub const aom_codec_err_t_AOM_CODEC_CORRUPT_FRAME: aom_codec_err_t = 7;
pub const aom_codec_err_t_AOM_CODEC_INVALID_PARAM: aom_codec_err_t = 8;
pub const aom_codec_err_t_AOM_CODEC_LIST_END: aom_codec_err_t = 9;
pub type aom_codec_err_t = c_uint;
pub type aom_codec_caps_t = c_long;
pub type aom_codec_flags_t = c_long;
pub type aom_codec_pts_t = i64;
#[repr(C)]
#[derive(Debug)]
pub struct aom_codec_iface {
    _unused: [u8; 0],
}
pub type aom_codec_iface_t = aom_codec_iface;
#[repr(C)]
#[derive(Debug)]
pub struct aom_codec_priv {
    _unused: [u8; 0],
}
pub type aom_codec_priv_t = aom_codec_priv;
pub type aom_codec_frame_flags_t = u32;
pub type aom_codec_iter_t = *const c_void;
#[repr(C)]
#[derive(Copy, Clone)]
pub struct aom_codec_ctx {
    pub name: *const c_char,
    pub iface: *const aom_codec_iface,
    pub err: aom_codec_err_t,
    pub err_detail: *const c_char,
    pub init_flags: aom_codec_flags_t,
    pub config: aom_codec_ctx__bindgen_ty_1,
    pub priv_: *mut aom_codec_priv_t,
}
#[repr(C)]
#[derive(Copy, Clone)]
pub union aom_codec_ctx__bindgen_ty_1 {
    pub dec: *const aom_codec_dec_cfg,
    pub enc: *const aom_codec_enc_cfg,
    pub raw: *const c_void,
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of aom_codec_ctx__bindgen_ty_1"][size_of::<aom_codec_ctx__bindgen_ty_1>() - 8usize];
    ["Alignment of aom_codec_ctx__bindgen_ty_1"][align_of::<aom_codec_ctx__bindgen_ty_1>() - 8usize];
    ["Offset of field: aom_codec_ctx__bindgen_ty_1::dec"][offset_of!(aom_codec_ctx__bindgen_ty_1, dec) - 0usize];
    ["Offset of field: aom_codec_ctx__bindgen_ty_1::enc"][offset_of!(aom_codec_ctx__bindgen_ty_1, enc) - 0usize];
    ["Offset of field: aom_codec_ctx__bindgen_ty_1::raw"][offset_of!(aom_codec_ctx__bindgen_ty_1, raw) - 0usize];
};
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of aom_codec_ctx"][size_of::<aom_codec_ctx>() - 56usize];
    ["Alignment of aom_codec_ctx"][align_of::<aom_codec_ctx>() - 8usize];
    ["Offset of field: aom_codec_ctx::name"][offset_of!(aom_codec_ctx, name) - 0usize];
    ["Offset of field: aom_codec_ctx::iface"][offset_of!(aom_codec_ctx, iface) - 8usize];
    ["Offset of field: aom_codec_ctx::err"][offset_of!(aom_codec_ctx, err) - 16usize];
    ["Offset of field: aom_codec_ctx::err_detail"][offset_of!(aom_codec_ctx, err_detail) - 24usize];
    ["Offset of field: aom_codec_ctx::init_flags"][offset_of!(aom_codec_ctx, init_flags) - 32usize];
    ["Offset of field: aom_codec_ctx::config"][offset_of!(aom_codec_ctx, config) - 40usize];
    ["Offset of field: aom_codec_ctx::priv_"][offset_of!(aom_codec_ctx, priv_) - 48usize];
};
pub type aom_codec_ctx_t = aom_codec_ctx;
pub const aom_bit_depth_AOM_BITS_8: aom_bit_depth = 8;
pub const aom_bit_depth_AOM_BITS_10: aom_bit_depth = 10;
pub const aom_bit_depth_AOM_BITS_12: aom_bit_depth = 12;
pub type aom_bit_depth = c_uint;
pub use self::aom_bit_depth as aom_bit_depth_t;
pub const aom_superblock_size_AOM_SUPERBLOCK_SIZE_64X64: aom_superblock_size = 0;
pub const aom_superblock_size_AOM_SUPERBLOCK_SIZE_128X128: aom_superblock_size = 1;
pub const aom_superblock_size_AOM_SUPERBLOCK_SIZE_DYNAMIC: aom_superblock_size = 2;
pub type aom_superblock_size = c_uint;
pub use self::aom_superblock_size as aom_superblock_size_t;
unsafe extern "C" {
    pub fn aom_codec_version() -> c_int;
}
unsafe extern "C" {
    pub fn aom_codec_version_str() -> *const c_char;
}
unsafe extern "C" {
    pub fn aom_codec_version_extra_str() -> *const c_char;
}
unsafe extern "C" {
    pub fn aom_codec_build_config() -> *const c_char;
}
unsafe extern "C" {
    pub fn aom_codec_iface_name(iface: *const aom_codec_iface) -> *const c_char;
}
unsafe extern "C" {
    pub fn aom_codec_err_to_string(err: aom_codec_err_t) -> *const c_char;
}
unsafe extern "C" {
    pub fn aom_codec_error(ctx: *const aom_codec_ctx_t) -> *const c_char;
}
unsafe extern "C" {
    pub fn aom_codec_error_detail(ctx: *const aom_codec_ctx_t) -> *const c_char;
}
unsafe extern "C" {
    pub fn aom_codec_destroy(ctx: *mut aom_codec_ctx_t) -> aom_codec_err_t;
}
unsafe extern "C" {
    pub fn aom_codec_get_caps(iface: *const aom_codec_iface) -> aom_codec_caps_t;
}
unsafe extern "C" {
    pub fn aom_codec_control(ctx: *mut aom_codec_ctx_t, ctrl_id: c_int, ...) -> aom_codec_err_t;
}
unsafe extern "C" {
    pub fn aom_codec_set_option(ctx: *mut aom_codec_ctx_t, name: *const c_char, value: *const c_char) -> aom_codec_err_t;
}
pub const OBU_TYPE_OBU_SEQUENCE_HEADER: OBU_TYPE = 1;
pub const OBU_TYPE_OBU_TEMPORAL_DELIMITER: OBU_TYPE = 2;
pub const OBU_TYPE_OBU_FRAME_HEADER: OBU_TYPE = 3;
pub const OBU_TYPE_OBU_TILE_GROUP: OBU_TYPE = 4;
pub const OBU_TYPE_OBU_METADATA: OBU_TYPE = 5;
pub const OBU_TYPE_OBU_FRAME: OBU_TYPE = 6;
pub const OBU_TYPE_OBU_REDUNDANT_FRAME_HEADER: OBU_TYPE = 7;
pub const OBU_TYPE_OBU_TILE_LIST: OBU_TYPE = 8;
pub const OBU_TYPE_OBU_PADDING: OBU_TYPE = 15;
pub type OBU_TYPE = c_uchar;
unsafe extern "C" {
    pub fn aom_obu_type_to_string(type_: OBU_TYPE) -> *const c_char;
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct aom_codec_frame_buffer {
    pub data: *mut u8,
    pub size: usize,
    pub priv_: *mut c_void,
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of aom_codec_frame_buffer"][size_of::<aom_codec_frame_buffer>() - 24usize];
    ["Alignment of aom_codec_frame_buffer"][align_of::<aom_codec_frame_buffer>() - 8usize];
    ["Offset of field: aom_codec_frame_buffer::data"][offset_of!(aom_codec_frame_buffer, data) - 0usize];
    ["Offset of field: aom_codec_frame_buffer::size"][offset_of!(aom_codec_frame_buffer, size) - 8usize];
    ["Offset of field: aom_codec_frame_buffer::priv_"][offset_of!(aom_codec_frame_buffer, priv_) - 16usize];
};
pub type aom_codec_frame_buffer_t = aom_codec_frame_buffer;
pub type aom_get_frame_buffer_cb_fn_t = Option<unsafe extern "C" fn(priv_: *mut c_void, min_size: usize, fb: *mut aom_codec_frame_buffer_t) -> c_int>;
pub type aom_release_frame_buffer_cb_fn_t = Option<unsafe extern "C" fn(priv_: *mut c_void, fb: *mut aom_codec_frame_buffer_t) -> c_int>;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct aom_codec_stream_info {
    pub w: c_uint,
    pub h: c_uint,
    pub is_kf: c_uint,
    pub number_spatial_layers: c_uint,
    pub number_temporal_layers: c_uint,
    pub is_annexb: c_uint,
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of aom_codec_stream_info"][size_of::<aom_codec_stream_info>() - 24usize];
    ["Alignment of aom_codec_stream_info"][align_of::<aom_codec_stream_info>() - 4usize];
    ["Offset of field: aom_codec_stream_info::w"][offset_of!(aom_codec_stream_info, w) - 0usize];
    ["Offset of field: aom_codec_stream_info::h"][offset_of!(aom_codec_stream_info, h) - 4usize];
    ["Offset of field: aom_codec_stream_info::is_kf"][offset_of!(aom_codec_stream_info, is_kf) - 8usize];
    ["Offset of field: aom_codec_stream_info::number_spatial_layers"][offset_of!(aom_codec_stream_info, number_spatial_layers) - 12usize];
    ["Offset of field: aom_codec_stream_info::number_temporal_layers"][offset_of!(aom_codec_stream_info, number_temporal_layers) - 16usize];
    ["Offset of field: aom_codec_stream_info::is_annexb"][offset_of!(aom_codec_stream_info, is_annexb) - 20usize];
};
pub type aom_codec_stream_info_t = aom_codec_stream_info;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct aom_codec_dec_cfg {
    pub threads: c_uint,
    pub w: c_uint,
    pub h: c_uint,
    pub allow_lowbitdepth: c_uint,
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of aom_codec_dec_cfg"][size_of::<aom_codec_dec_cfg>() - 16usize];
    ["Alignment of aom_codec_dec_cfg"][align_of::<aom_codec_dec_cfg>() - 4usize];
    ["Offset of field: aom_codec_dec_cfg::threads"][offset_of!(aom_codec_dec_cfg, threads) - 0usize];
    ["Offset of field: aom_codec_dec_cfg::w"][offset_of!(aom_codec_dec_cfg, w) - 4usize];
    ["Offset of field: aom_codec_dec_cfg::h"][offset_of!(aom_codec_dec_cfg, h) - 8usize];
    ["Offset of field: aom_codec_dec_cfg::allow_lowbitdepth"][offset_of!(aom_codec_dec_cfg, allow_lowbitdepth) - 12usize];
};
pub type aom_codec_dec_cfg_t = aom_codec_dec_cfg;
unsafe extern "C" {
    pub fn aom_codec_dec_init_ver(
        ctx: *mut aom_codec_ctx_t, iface: *const aom_codec_iface, cfg: *const aom_codec_dec_cfg_t, flags: aom_codec_flags_t, ver: c_int,
    ) -> aom_codec_err_t;
}
unsafe extern "C" {
    pub fn aom_codec_peek_stream_info(
        iface: *const aom_codec_iface, data: *const u8, data_sz: usize, si: *mut aom_codec_stream_info_t,
    ) -> aom_codec_err_t;
}
unsafe extern "C" {
    pub fn aom_codec_get_stream_info(ctx: *mut aom_codec_ctx_t, si: *mut aom_codec_stream_info_t) -> aom_codec_err_t;
}
unsafe extern "C" {
    pub fn aom_codec_decode(ctx: *mut aom_codec_ctx_t, data: *const u8, data_sz: usize, user_priv: *mut c_void) -> aom_codec_err_t;
}
unsafe extern "C" {
    pub fn aom_codec_get_frame(ctx: *mut aom_codec_ctx_t, iter: *mut aom_codec_iter_t) -> *mut aom_image_t;
}
unsafe extern "C" {
    pub fn aom_codec_set_frame_buffer_functions(
        ctx: *mut aom_codec_ctx_t, cb_get: aom_get_frame_buffer_cb_fn_t, cb_release: aom_release_frame_buffer_cb_fn_t, cb_priv: *mut c_void,
    ) -> aom_codec_err_t;
}
pub type aom_ext_part_model_t = *mut c_void;
pub const aom_ext_part_decision_mode_AOM_EXT_PART_WHOLE_TREE: aom_ext_part_decision_mode = 0;
pub const aom_ext_part_decision_mode_AOM_EXT_PART_RECURSIVE: aom_ext_part_decision_mode = 1;
pub type aom_ext_part_decision_mode = c_uint;
pub use self::aom_ext_part_decision_mode as aom_ext_part_decision_mode_t;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct aom_ext_part_config {
    pub superblock_size: c_int,
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of aom_ext_part_config"][size_of::<aom_ext_part_config>() - 4usize];
    ["Alignment of aom_ext_part_config"][align_of::<aom_ext_part_config>() - 4usize];
    ["Offset of field: aom_ext_part_config::superblock_size"][offset_of!(aom_ext_part_config, superblock_size) - 0usize];
};
pub type aom_ext_part_config_t = aom_ext_part_config;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct aom_partition_features_before_none {
    pub f: [f32; 17usize],
    pub f_part2: [f32; 25usize],
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of aom_partition_features_before_none"][size_of::<aom_partition_features_before_none>() - 168usize];
    ["Alignment of aom_partition_features_before_none"][align_of::<aom_partition_features_before_none>() - 4usize];
    ["Offset of field: aom_partition_features_before_none::f"][offset_of!(aom_partition_features_before_none, f) - 0usize];
    ["Offset of field: aom_partition_features_before_none::f_part2"][offset_of!(aom_partition_features_before_none, f_part2) - 68usize];
};
pub type aom_partition_features_before_none_t = aom_partition_features_before_none;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct aom_partition_features_none {
    pub f: [f32; 4usize],
    pub f_terminate: [f32; 28usize],
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of aom_partition_features_none"][size_of::<aom_partition_features_none>() - 128usize];
    ["Alignment of aom_partition_features_none"][align_of::<aom_partition_features_none>() - 4usize];
    ["Offset of field: aom_partition_features_none::f"][offset_of!(aom_partition_features_none, f) - 0usize];
    ["Offset of field: aom_partition_features_none::f_terminate"][offset_of!(aom_partition_features_none, f_terminate) - 16usize];
};
pub type aom_partition_features_none_t = aom_partition_features_none;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct aom_partition_features_split {
    pub f_terminate: [f32; 31usize],
    pub f_prune_rect: [f32; 9usize],
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of aom_partition_features_split"][size_of::<aom_partition_features_split>() - 160usize];
    ["Alignment of aom_partition_features_split"][align_of::<aom_partition_features_split>() - 4usize];
    ["Offset of field: aom_partition_features_split::f_terminate"][offset_of!(aom_partition_features_split, f_terminate) - 0usize];
    ["Offset of field: aom_partition_features_split::f_prune_rect"][offset_of!(aom_partition_features_split, f_prune_rect) - 124usize];
};
pub type aom_partition_features_split_t = aom_partition_features_split;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct aom_partition_features_rect {
    pub f: [f32; 10usize],
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of aom_partition_features_rect"][size_of::<aom_partition_features_rect>() - 40usize];
    ["Alignment of aom_partition_features_rect"][align_of::<aom_partition_features_rect>() - 4usize];
    ["Offset of field: aom_partition_features_rect::f"][offset_of!(aom_partition_features_rect, f) - 0usize];
};
pub type aom_partition_features_rect_t = aom_partition_features_rect;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct aom_partition_features_ab {
    pub f: [f32; 18usize],
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of aom_partition_features_ab"][size_of::<aom_partition_features_ab>() - 72usize];
    ["Alignment of aom_partition_features_ab"][align_of::<aom_partition_features_ab>() - 4usize];
    ["Offset of field: aom_partition_features_ab::f"][offset_of!(aom_partition_features_ab, f) - 0usize];
};
pub type aom_partition_features_ab_t = aom_partition_features_ab;
pub const AOM_EXT_PART_FEATURE_ID_AOM_EXT_PART_FEATURE_BEFORE_NONE: AOM_EXT_PART_FEATURE_ID = 0;
pub const AOM_EXT_PART_FEATURE_ID_AOM_EXT_PART_FEATURE_BEFORE_NONE_PART2: AOM_EXT_PART_FEATURE_ID = 1;
pub const AOM_EXT_PART_FEATURE_ID_AOM_EXT_PART_FEATURE_AFTER_NONE: AOM_EXT_PART_FEATURE_ID = 2;
pub const AOM_EXT_PART_FEATURE_ID_AOM_EXT_PART_FEATURE_AFTER_NONE_PART2: AOM_EXT_PART_FEATURE_ID = 3;
pub const AOM_EXT_PART_FEATURE_ID_AOM_EXT_PART_FEATURE_AFTER_SPLIT: AOM_EXT_PART_FEATURE_ID = 4;
pub const AOM_EXT_PART_FEATURE_ID_AOM_EXT_PART_FEATURE_AFTER_SPLIT_PART2: AOM_EXT_PART_FEATURE_ID = 5;
pub const AOM_EXT_PART_FEATURE_ID_AOM_EXT_PART_FEATURE_AFTER_RECT: AOM_EXT_PART_FEATURE_ID = 6;
pub const AOM_EXT_PART_FEATURE_ID_AOM_EXT_PART_FEATURE_AFTER_AB: AOM_EXT_PART_FEATURE_ID = 7;
pub type AOM_EXT_PART_FEATURE_ID = c_uint;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct aom_sb_tpl_features {
    pub available: c_int,
    pub tpl_unit_length: c_int,
    pub num_units: c_int,
    pub intra_cost: [i64; 64usize],
    pub inter_cost: [i64; 64usize],
    pub mc_dep_cost: [i64; 64usize],
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of aom_sb_tpl_features"][size_of::<aom_sb_tpl_features>() - 1552usize];
    ["Alignment of aom_sb_tpl_features"][align_of::<aom_sb_tpl_features>() - 8usize];
    ["Offset of field: aom_sb_tpl_features::available"][offset_of!(aom_sb_tpl_features, available) - 0usize];
    ["Offset of field: aom_sb_tpl_features::tpl_unit_length"][offset_of!(aom_sb_tpl_features, tpl_unit_length) - 4usize];
    ["Offset of field: aom_sb_tpl_features::num_units"][offset_of!(aom_sb_tpl_features, num_units) - 8usize];
    ["Offset of field: aom_sb_tpl_features::intra_cost"][offset_of!(aom_sb_tpl_features, intra_cost) - 16usize];
    ["Offset of field: aom_sb_tpl_features::inter_cost"][offset_of!(aom_sb_tpl_features, inter_cost) - 528usize];
    ["Offset of field: aom_sb_tpl_features::mc_dep_cost"][offset_of!(aom_sb_tpl_features, mc_dep_cost) - 1040usize];
};
pub type aom_sb_tpl_features_t = aom_sb_tpl_features;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct aom_sb_simple_motion_features {
    pub unit_length: c_int,
    pub num_units: c_int,
    pub block_sse: [c_int; 64usize],
    pub block_var: [c_int; 64usize],
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of aom_sb_simple_motion_features"][size_of::<aom_sb_simple_motion_features>() - 520usize];
    ["Alignment of aom_sb_simple_motion_features"][align_of::<aom_sb_simple_motion_features>() - 4usize];
    ["Offset of field: aom_sb_simple_motion_features::unit_length"][offset_of!(aom_sb_simple_motion_features, unit_length) - 0usize];
    ["Offset of field: aom_sb_simple_motion_features::num_units"][offset_of!(aom_sb_simple_motion_features, num_units) - 4usize];
    ["Offset of field: aom_sb_simple_motion_features::block_sse"][offset_of!(aom_sb_simple_motion_features, block_sse) - 8usize];
    ["Offset of field: aom_sb_simple_motion_features::block_var"][offset_of!(aom_sb_simple_motion_features, block_var) - 264usize];
};
pub type aom_sb_simple_motion_features_t = aom_sb_simple_motion_features;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct aom_sb_features {
    pub motion_features: aom_sb_simple_motion_features_t,
    pub tpl_features: aom_sb_tpl_features_t,
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of aom_sb_features"][size_of::<aom_sb_features>() - 2072usize];
    ["Alignment of aom_sb_features"][align_of::<aom_sb_features>() - 8usize];
    ["Offset of field: aom_sb_features::motion_features"][offset_of!(aom_sb_features, motion_features) - 0usize];
    ["Offset of field: aom_sb_features::tpl_features"][offset_of!(aom_sb_features, tpl_features) - 520usize];
};
pub type aom_sb_features_t = aom_sb_features;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct aom_partition_features {
    pub id: AOM_EXT_PART_FEATURE_ID,
    pub before_part_none: aom_partition_features_before_none_t,
    pub after_part_none: aom_partition_features_none_t,
    pub after_part_split: aom_partition_features_split_t,
    pub after_part_rect: aom_partition_features_rect_t,
    pub after_part_ab: aom_partition_features_ab_t,
    pub sb_features: aom_sb_features_t,
    pub mi_row: c_int,
    pub mi_col: c_int,
    pub frame_width: c_int,
    pub frame_height: c_int,
    pub block_size: c_int,
    pub valid_partition_types: c_int,
    pub update_type: c_int,
    pub qindex: c_int,
    pub rdmult: c_int,
    pub pyramid_level: c_int,
    pub has_above_block: c_int,
    pub above_block_width: c_int,
    pub above_block_height: c_int,
    pub has_left_block: c_int,
    pub left_block_width: c_int,
    pub left_block_height: c_int,
    pub block_sse: c_uint,
    pub block_var: c_uint,
    pub sub_block_sse: [c_uint; 4usize],
    pub sub_block_var: [c_uint; 4usize],
    pub horz_block_sse: [c_uint; 2usize],
    pub horz_block_var: [c_uint; 2usize],
    pub vert_block_sse: [c_uint; 2usize],
    pub vert_block_var: [c_uint; 2usize],
    pub tpl_intra_cost: i64,
    pub tpl_inter_cost: i64,
    pub tpl_mc_dep_cost: i64,
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of aom_partition_features"][size_of::<aom_partition_features>() - 2808usize];
    ["Alignment of aom_partition_features"][align_of::<aom_partition_features>() - 8usize];
    ["Offset of field: aom_partition_features::id"][offset_of!(aom_partition_features, id) - 0usize];
    ["Offset of field: aom_partition_features::before_part_none"][offset_of!(aom_partition_features, before_part_none) - 4usize];
    ["Offset of field: aom_partition_features::after_part_none"][offset_of!(aom_partition_features, after_part_none) - 172usize];
    ["Offset of field: aom_partition_features::after_part_split"][offset_of!(aom_partition_features, after_part_split) - 300usize];
    ["Offset of field: aom_partition_features::after_part_rect"][offset_of!(aom_partition_features, after_part_rect) - 460usize];
    ["Offset of field: aom_partition_features::after_part_ab"][offset_of!(aom_partition_features, after_part_ab) - 500usize];
    ["Offset of field: aom_partition_features::sb_features"][offset_of!(aom_partition_features, sb_features) - 576usize];
    ["Offset of field: aom_partition_features::mi_row"][offset_of!(aom_partition_features, mi_row) - 2648usize];
    ["Offset of field: aom_partition_features::mi_col"][offset_of!(aom_partition_features, mi_col) - 2652usize];
    ["Offset of field: aom_partition_features::frame_width"][offset_of!(aom_partition_features, frame_width) - 2656usize];
    ["Offset of field: aom_partition_features::frame_height"][offset_of!(aom_partition_features, frame_height) - 2660usize];
    ["Offset of field: aom_partition_features::block_size"][offset_of!(aom_partition_features, block_size) - 2664usize];
    ["Offset of field: aom_partition_features::valid_partition_types"][offset_of!(aom_partition_features, valid_partition_types) - 2668usize];
    ["Offset of field: aom_partition_features::update_type"][offset_of!(aom_partition_features, update_type) - 2672usize];
    ["Offset of field: aom_partition_features::qindex"][offset_of!(aom_partition_features, qindex) - 2676usize];
    ["Offset of field: aom_partition_features::rdmult"][offset_of!(aom_partition_features, rdmult) - 2680usize];
    ["Offset of field: aom_partition_features::pyramid_level"][offset_of!(aom_partition_features, pyramid_level) - 2684usize];
    ["Offset of field: aom_partition_features::has_above_block"][offset_of!(aom_partition_features, has_above_block) - 2688usize];
    ["Offset of field: aom_partition_features::above_block_width"][offset_of!(aom_partition_features, above_block_width) - 2692usize];
    ["Offset of field: aom_partition_features::above_block_height"][offset_of!(aom_partition_features, above_block_height) - 2696usize];
    ["Offset of field: aom_partition_features::has_left_block"][offset_of!(aom_partition_features, has_left_block) - 2700usize];
    ["Offset of field: aom_partition_features::left_block_width"][offset_of!(aom_partition_features, left_block_width) - 2704usize];
    ["Offset of field: aom_partition_features::left_block_height"][offset_of!(aom_partition_features, left_block_height) - 2708usize];
    ["Offset of field: aom_partition_features::block_sse"][offset_of!(aom_partition_features, block_sse) - 2712usize];
    ["Offset of field: aom_partition_features::block_var"][offset_of!(aom_partition_features, block_var) - 2716usize];
    ["Offset of field: aom_partition_features::sub_block_sse"][offset_of!(aom_partition_features, sub_block_sse) - 2720usize];
    ["Offset of field: aom_partition_features::sub_block_var"][offset_of!(aom_partition_features, sub_block_var) - 2736usize];
    ["Offset of field: aom_partition_features::horz_block_sse"][offset_of!(aom_partition_features, horz_block_sse) - 2752usize];
    ["Offset of field: aom_partition_features::horz_block_var"][offset_of!(aom_partition_features, horz_block_var) - 2760usize];
    ["Offset of field: aom_partition_features::vert_block_sse"][offset_of!(aom_partition_features, vert_block_sse) - 2768usize];
    ["Offset of field: aom_partition_features::vert_block_var"][offset_of!(aom_partition_features, vert_block_var) - 2776usize];
    ["Offset of field: aom_partition_features::tpl_intra_cost"][offset_of!(aom_partition_features, tpl_intra_cost) - 2784usize];
    ["Offset of field: aom_partition_features::tpl_inter_cost"][offset_of!(aom_partition_features, tpl_inter_cost) - 2792usize];
    ["Offset of field: aom_partition_features::tpl_mc_dep_cost"][offset_of!(aom_partition_features, tpl_mc_dep_cost) - 2800usize];
};
pub type aom_partition_features_t = aom_partition_features;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct aom_partition_decision {
    pub is_final_decision: c_int,
    pub num_nodes: c_int,
    pub partition_decision: [c_int; 2048usize],
    pub current_decision: c_int,
    pub terminate_partition_search: c_int,
    pub partition_none_allowed: c_int,
    pub partition_rect_allowed: [c_int; 2usize],
    pub do_rectangular_split: c_int,
    pub do_square_split: c_int,
    pub prune_rect_part: [c_int; 2usize],
    pub horza_partition_allowed: c_int,
    pub horzb_partition_allowed: c_int,
    pub verta_partition_allowed: c_int,
    pub vertb_partition_allowed: c_int,
    pub partition_horz4_allowed: c_int,
    pub partition_vert4_allowed: c_int,
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of aom_partition_decision"][size_of::<aom_partition_decision>() - 8260usize];
    ["Alignment of aom_partition_decision"][align_of::<aom_partition_decision>() - 4usize];
    ["Offset of field: aom_partition_decision::is_final_decision"][offset_of!(aom_partition_decision, is_final_decision) - 0usize];
    ["Offset of field: aom_partition_decision::num_nodes"][offset_of!(aom_partition_decision, num_nodes) - 4usize];
    ["Offset of field: aom_partition_decision::partition_decision"][offset_of!(aom_partition_decision, partition_decision) - 8usize];
    ["Offset of field: aom_partition_decision::current_decision"][offset_of!(aom_partition_decision, current_decision) - 8200usize];
    ["Offset of field: aom_partition_decision::terminate_partition_search"]
        [offset_of!(aom_partition_decision, terminate_partition_search) - 8204usize];
    ["Offset of field: aom_partition_decision::partition_none_allowed"][offset_of!(aom_partition_decision, partition_none_allowed) - 8208usize];
    ["Offset of field: aom_partition_decision::partition_rect_allowed"][offset_of!(aom_partition_decision, partition_rect_allowed) - 8212usize];
    ["Offset of field: aom_partition_decision::do_rectangular_split"][offset_of!(aom_partition_decision, do_rectangular_split) - 8220usize];
    ["Offset of field: aom_partition_decision::do_square_split"][offset_of!(aom_partition_decision, do_square_split) - 8224usize];
    ["Offset of field: aom_partition_decision::prune_rect_part"][offset_of!(aom_partition_decision, prune_rect_part) - 8228usize];
    ["Offset of field: aom_partition_decision::horza_partition_allowed"][offset_of!(aom_partition_decision, horza_partition_allowed) - 8236usize];
    ["Offset of field: aom_partition_decision::horzb_partition_allowed"][offset_of!(aom_partition_decision, horzb_partition_allowed) - 8240usize];
    ["Offset of field: aom_partition_decision::verta_partition_allowed"][offset_of!(aom_partition_decision, verta_partition_allowed) - 8244usize];
    ["Offset of field: aom_partition_decision::vertb_partition_allowed"][offset_of!(aom_partition_decision, vertb_partition_allowed) - 8248usize];
    ["Offset of field: aom_partition_decision::partition_horz4_allowed"][offset_of!(aom_partition_decision, partition_horz4_allowed) - 8252usize];
    ["Offset of field: aom_partition_decision::partition_vert4_allowed"][offset_of!(aom_partition_decision, partition_vert4_allowed) - 8256usize];
};
pub type aom_partition_decision_t = aom_partition_decision;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct aom_partition_stats {
    pub rate: c_int,
    pub dist: i64,
    pub rdcost: i64,
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of aom_partition_stats"][size_of::<aom_partition_stats>() - 24usize];
    ["Alignment of aom_partition_stats"][align_of::<aom_partition_stats>() - 8usize];
    ["Offset of field: aom_partition_stats::rate"][offset_of!(aom_partition_stats, rate) - 0usize];
    ["Offset of field: aom_partition_stats::dist"][offset_of!(aom_partition_stats, dist) - 8usize];
    ["Offset of field: aom_partition_stats::rdcost"][offset_of!(aom_partition_stats, rdcost) - 16usize];
};
pub type aom_partition_stats_t = aom_partition_stats;
pub const aom_ext_part_status_AOM_EXT_PART_OK: aom_ext_part_status = 0;
pub const aom_ext_part_status_AOM_EXT_PART_ERROR: aom_ext_part_status = 1;
pub const aom_ext_part_status_AOM_EXT_PART_TEST: aom_ext_part_status = 2;
pub type aom_ext_part_status = c_uint;
pub use self::aom_ext_part_status as aom_ext_part_status_t;
pub type aom_ext_part_create_model_fn_t = Option<
    unsafe extern "C" fn(
        priv_: *mut c_void,
        part_config: *const aom_ext_part_config_t,
        ext_part_model: *mut aom_ext_part_model_t,
    ) -> aom_ext_part_status_t,
>;
pub type aom_ext_part_send_features_fn_t =
    Option<unsafe extern "C" fn(ext_part_model: aom_ext_part_model_t, part_features: *const aom_partition_features_t) -> aom_ext_part_status_t>;
pub type aom_ext_part_get_decision_fn_t =
    Option<unsafe extern "C" fn(ext_part_model: aom_ext_part_model_t, ext_part_decision: *mut aom_partition_decision_t) -> aom_ext_part_status_t>;
pub type aom_ext_part_send_partition_stats_fn_t =
    Option<unsafe extern "C" fn(ext_part_model: aom_ext_part_model_t, ext_part_stats: *const aom_partition_stats_t) -> aom_ext_part_status_t>;
pub type aom_ext_part_delete_model_fn_t = Option<unsafe extern "C" fn(ext_part_model: aom_ext_part_model_t) -> aom_ext_part_status_t>;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct aom_ext_part_funcs {
    pub create_model: aom_ext_part_create_model_fn_t,
    pub send_features: aom_ext_part_send_features_fn_t,
    pub get_partition_decision: aom_ext_part_get_decision_fn_t,
    pub send_partition_stats: aom_ext_part_send_partition_stats_fn_t,
    pub delete_model: aom_ext_part_delete_model_fn_t,
    pub decision_mode: aom_ext_part_decision_mode_t,
    pub priv_: *mut c_void,
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of aom_ext_part_funcs"][size_of::<aom_ext_part_funcs>() - 56usize];
    ["Alignment of aom_ext_part_funcs"][align_of::<aom_ext_part_funcs>() - 8usize];
    ["Offset of field: aom_ext_part_funcs::create_model"][offset_of!(aom_ext_part_funcs, create_model) - 0usize];
    ["Offset of field: aom_ext_part_funcs::send_features"][offset_of!(aom_ext_part_funcs, send_features) - 8usize];
    ["Offset of field: aom_ext_part_funcs::get_partition_decision"][offset_of!(aom_ext_part_funcs, get_partition_decision) - 16usize];
    ["Offset of field: aom_ext_part_funcs::send_partition_stats"][offset_of!(aom_ext_part_funcs, send_partition_stats) - 24usize];
    ["Offset of field: aom_ext_part_funcs::delete_model"][offset_of!(aom_ext_part_funcs, delete_model) - 32usize];
    ["Offset of field: aom_ext_part_funcs::decision_mode"][offset_of!(aom_ext_part_funcs, decision_mode) - 40usize];
    ["Offset of field: aom_ext_part_funcs::priv_"][offset_of!(aom_ext_part_funcs, priv_) - 48usize];
};
pub type aom_ext_part_funcs_t = aom_ext_part_funcs;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct aom_fixed_buf {
    pub buf: *mut c_void,
    pub sz: usize,
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of aom_fixed_buf"][size_of::<aom_fixed_buf>() - 16usize];
    ["Alignment of aom_fixed_buf"][align_of::<aom_fixed_buf>() - 8usize];
    ["Offset of field: aom_fixed_buf::buf"][offset_of!(aom_fixed_buf, buf) - 0usize];
    ["Offset of field: aom_fixed_buf::sz"][offset_of!(aom_fixed_buf, sz) - 8usize];
};
pub type aom_fixed_buf_t = aom_fixed_buf;
pub type aom_codec_er_flags_t = u32;
pub const aom_codec_cx_pkt_kind_AOM_CODEC_CX_FRAME_PKT: aom_codec_cx_pkt_kind = 0;
pub const aom_codec_cx_pkt_kind_AOM_CODEC_STATS_PKT: aom_codec_cx_pkt_kind = 1;
pub const aom_codec_cx_pkt_kind_AOM_CODEC_FPMB_STATS_PKT: aom_codec_cx_pkt_kind = 2;
pub const aom_codec_cx_pkt_kind_AOM_CODEC_PSNR_PKT: aom_codec_cx_pkt_kind = 3;
pub const aom_codec_cx_pkt_kind_AOM_CODEC_CUSTOM_PKT: aom_codec_cx_pkt_kind = 256;
pub type aom_codec_cx_pkt_kind = c_uint;
#[repr(C)]
#[derive(Copy, Clone)]
pub struct aom_codec_cx_pkt {
    pub kind: aom_codec_cx_pkt_kind,
    pub data: aom_codec_cx_pkt__bindgen_ty_1,
}
#[repr(C)]
#[derive(Copy, Clone)]
pub union aom_codec_cx_pkt__bindgen_ty_1 {
    pub frame: aom_codec_cx_pkt__bindgen_ty_1__bindgen_ty_1,
    pub twopass_stats: aom_fixed_buf_t,
    pub firstpass_mb_stats: aom_fixed_buf_t,
    pub psnr: aom_codec_cx_pkt__bindgen_ty_1_aom_psnr_pkt,
    pub raw: aom_fixed_buf_t,
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct aom_codec_cx_pkt__bindgen_ty_1__bindgen_ty_1 {
    pub buf: *mut c_void,
    pub sz: usize,
    pub pts: aom_codec_pts_t,
    pub duration: c_ulong,
    pub flags: aom_codec_frame_flags_t,
    pub partition_id: c_int,
    pub vis_frame_size: usize,
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of aom_codec_cx_pkt__bindgen_ty_1__bindgen_ty_1"][size_of::<aom_codec_cx_pkt__bindgen_ty_1__bindgen_ty_1>() - 48usize];
    ["Alignment of aom_codec_cx_pkt__bindgen_ty_1__bindgen_ty_1"][align_of::<aom_codec_cx_pkt__bindgen_ty_1__bindgen_ty_1>() - 8usize];
    ["Offset of field: aom_codec_cx_pkt__bindgen_ty_1__bindgen_ty_1::buf"][offset_of!(aom_codec_cx_pkt__bindgen_ty_1__bindgen_ty_1, buf) - 0usize];
    ["Offset of field: aom_codec_cx_pkt__bindgen_ty_1__bindgen_ty_1::sz"][offset_of!(aom_codec_cx_pkt__bindgen_ty_1__bindgen_ty_1, sz) - 8usize];
    ["Offset of field: aom_codec_cx_pkt__bindgen_ty_1__bindgen_ty_1::pts"][offset_of!(aom_codec_cx_pkt__bindgen_ty_1__bindgen_ty_1, pts) - 16usize];
    ["Offset of field: aom_codec_cx_pkt__bindgen_ty_1__bindgen_ty_1::duration"]
        [offset_of!(aom_codec_cx_pkt__bindgen_ty_1__bindgen_ty_1, duration) - 24usize];
    ["Offset of field: aom_codec_cx_pkt__bindgen_ty_1__bindgen_ty_1::flags"]
        [offset_of!(aom_codec_cx_pkt__bindgen_ty_1__bindgen_ty_1, flags) - 32usize];
    ["Offset of field: aom_codec_cx_pkt__bindgen_ty_1__bindgen_ty_1::partition_id"]
        [offset_of!(aom_codec_cx_pkt__bindgen_ty_1__bindgen_ty_1, partition_id) - 36usize];
    ["Offset of field: aom_codec_cx_pkt__bindgen_ty_1__bindgen_ty_1::vis_frame_size"]
        [offset_of!(aom_codec_cx_pkt__bindgen_ty_1__bindgen_ty_1, vis_frame_size) - 40usize];
};
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct aom_codec_cx_pkt__bindgen_ty_1_aom_psnr_pkt {
    pub samples: [c_uint; 4usize],
    pub sse: [u64; 4usize],
    pub psnr: [f64; 4usize],
    pub samples_hbd: [c_uint; 4usize],
    pub sse_hbd: [u64; 4usize],
    pub psnr_hbd: [f64; 4usize],
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of aom_codec_cx_pkt__bindgen_ty_1_aom_psnr_pkt"][size_of::<aom_codec_cx_pkt__bindgen_ty_1_aom_psnr_pkt>() - 160usize];
    ["Alignment of aom_codec_cx_pkt__bindgen_ty_1_aom_psnr_pkt"][align_of::<aom_codec_cx_pkt__bindgen_ty_1_aom_psnr_pkt>() - 8usize];
    ["Offset of field: aom_codec_cx_pkt__bindgen_ty_1_aom_psnr_pkt::samples"]
        [offset_of!(aom_codec_cx_pkt__bindgen_ty_1_aom_psnr_pkt, samples) - 0usize];
    ["Offset of field: aom_codec_cx_pkt__bindgen_ty_1_aom_psnr_pkt::sse"][offset_of!(aom_codec_cx_pkt__bindgen_ty_1_aom_psnr_pkt, sse) - 16usize];
    ["Offset of field: aom_codec_cx_pkt__bindgen_ty_1_aom_psnr_pkt::psnr"][offset_of!(aom_codec_cx_pkt__bindgen_ty_1_aom_psnr_pkt, psnr) - 48usize];
    ["Offset of field: aom_codec_cx_pkt__bindgen_ty_1_aom_psnr_pkt::samples_hbd"]
        [offset_of!(aom_codec_cx_pkt__bindgen_ty_1_aom_psnr_pkt, samples_hbd) - 80usize];
    ["Offset of field: aom_codec_cx_pkt__bindgen_ty_1_aom_psnr_pkt::sse_hbd"]
        [offset_of!(aom_codec_cx_pkt__bindgen_ty_1_aom_psnr_pkt, sse_hbd) - 96usize];
    ["Offset of field: aom_codec_cx_pkt__bindgen_ty_1_aom_psnr_pkt::psnr_hbd"]
        [offset_of!(aom_codec_cx_pkt__bindgen_ty_1_aom_psnr_pkt, psnr_hbd) - 128usize];
};
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of aom_codec_cx_pkt__bindgen_ty_1"][size_of::<aom_codec_cx_pkt__bindgen_ty_1>() - 160usize];
    ["Alignment of aom_codec_cx_pkt__bindgen_ty_1"][align_of::<aom_codec_cx_pkt__bindgen_ty_1>() - 8usize];
    ["Offset of field: aom_codec_cx_pkt__bindgen_ty_1::frame"][offset_of!(aom_codec_cx_pkt__bindgen_ty_1, frame) - 0usize];
    ["Offset of field: aom_codec_cx_pkt__bindgen_ty_1::twopass_stats"][offset_of!(aom_codec_cx_pkt__bindgen_ty_1, twopass_stats) - 0usize];
    ["Offset of field: aom_codec_cx_pkt__bindgen_ty_1::firstpass_mb_stats"][offset_of!(aom_codec_cx_pkt__bindgen_ty_1, firstpass_mb_stats) - 0usize];
    ["Offset of field: aom_codec_cx_pkt__bindgen_ty_1::psnr"][offset_of!(aom_codec_cx_pkt__bindgen_ty_1, psnr) - 0usize];
    ["Offset of field: aom_codec_cx_pkt__bindgen_ty_1::raw"][offset_of!(aom_codec_cx_pkt__bindgen_ty_1, raw) - 0usize];
};
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of aom_codec_cx_pkt"][size_of::<aom_codec_cx_pkt>() - 168usize];
    ["Alignment of aom_codec_cx_pkt"][align_of::<aom_codec_cx_pkt>() - 8usize];
    ["Offset of field: aom_codec_cx_pkt::kind"][offset_of!(aom_codec_cx_pkt, kind) - 0usize];
    ["Offset of field: aom_codec_cx_pkt::data"][offset_of!(aom_codec_cx_pkt, data) - 8usize];
};
pub type aom_codec_cx_pkt_t = aom_codec_cx_pkt;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct aom_rational {
    pub num: c_int,
    pub den: c_int,
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of aom_rational"][size_of::<aom_rational>() - 8usize];
    ["Alignment of aom_rational"][align_of::<aom_rational>() - 4usize];
    ["Offset of field: aom_rational::num"][offset_of!(aom_rational, num) - 0usize];
    ["Offset of field: aom_rational::den"][offset_of!(aom_rational, den) - 4usize];
};
pub type aom_rational_t = aom_rational;
pub const aom_enc_pass_AOM_RC_ONE_PASS: aom_enc_pass = 0;
pub const aom_enc_pass_AOM_RC_FIRST_PASS: aom_enc_pass = 1;
pub const aom_enc_pass_AOM_RC_SECOND_PASS: aom_enc_pass = 2;
pub const aom_enc_pass_AOM_RC_THIRD_PASS: aom_enc_pass = 3;
pub const aom_enc_pass_AOM_RC_LAST_PASS: aom_enc_pass = 2;
pub type aom_enc_pass = c_uint;
pub const aom_rc_mode_AOM_VBR: aom_rc_mode = 0;
pub const aom_rc_mode_AOM_CBR: aom_rc_mode = 1;
pub const aom_rc_mode_AOM_CQ: aom_rc_mode = 2;
pub const aom_rc_mode_AOM_Q: aom_rc_mode = 3;
pub type aom_rc_mode = c_uint;
pub const aom_kf_mode_AOM_KF_FIXED: aom_kf_mode = 0;
pub const aom_kf_mode_AOM_KF_AUTO: aom_kf_mode = 1;
pub const aom_kf_mode_AOM_KF_DISABLED: aom_kf_mode = 0;
pub type aom_kf_mode = c_uint;
pub const aom_superres_mode_AOM_SUPERRES_NONE: aom_superres_mode = 0;
pub const aom_superres_mode_AOM_SUPERRES_FIXED: aom_superres_mode = 1;
pub const aom_superres_mode_AOM_SUPERRES_RANDOM: aom_superres_mode = 2;
pub const aom_superres_mode_AOM_SUPERRES_QTHRESH: aom_superres_mode = 3;
pub const aom_superres_mode_AOM_SUPERRES_AUTO: aom_superres_mode = 4;
pub type aom_superres_mode = c_uint;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct cfg_options {
    pub init_by_cfg_file: c_uint,
    pub super_block_size: c_uint,
    pub max_partition_size: c_uint,
    pub min_partition_size: c_uint,
    pub disable_ab_partition_type: c_uint,
    pub disable_rect_partition_type: c_uint,
    pub disable_1to4_partition_type: c_uint,
    pub disable_flip_idtx: c_uint,
    pub disable_cdef: c_uint,
    pub disable_lr: c_uint,
    pub disable_obmc: c_uint,
    pub disable_warp_motion: c_uint,
    pub disable_global_motion: c_uint,
    pub disable_dist_wtd_comp: c_uint,
    pub disable_diff_wtd_comp: c_uint,
    pub disable_inter_intra_comp: c_uint,
    pub disable_masked_comp: c_uint,
    pub disable_one_sided_comp: c_uint,
    pub disable_palette: c_uint,
    pub disable_intrabc: c_uint,
    pub disable_cfl: c_uint,
    pub disable_smooth_intra: c_uint,
    pub disable_filter_intra: c_uint,
    pub disable_dual_filter: c_uint,
    pub disable_intra_angle_delta: c_uint,
    pub disable_intra_edge_filter: c_uint,
    pub disable_tx_64x64: c_uint,
    pub disable_smooth_inter_intra: c_uint,
    pub disable_inter_inter_wedge: c_uint,
    pub disable_inter_intra_wedge: c_uint,
    pub disable_paeth_intra: c_uint,
    pub disable_trellis_quant: c_uint,
    pub disable_ref_frame_mv: c_uint,
    pub reduced_reference_set: c_uint,
    pub reduced_tx_type_set: c_uint,
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of cfg_options"][size_of::<cfg_options>() - 140usize];
    ["Alignment of cfg_options"][align_of::<cfg_options>() - 4usize];
    ["Offset of field: cfg_options::init_by_cfg_file"][offset_of!(cfg_options, init_by_cfg_file) - 0usize];
    ["Offset of field: cfg_options::super_block_size"][offset_of!(cfg_options, super_block_size) - 4usize];
    ["Offset of field: cfg_options::max_partition_size"][offset_of!(cfg_options, max_partition_size) - 8usize];
    ["Offset of field: cfg_options::min_partition_size"][offset_of!(cfg_options, min_partition_size) - 12usize];
    ["Offset of field: cfg_options::disable_ab_partition_type"][offset_of!(cfg_options, disable_ab_partition_type) - 16usize];
    ["Offset of field: cfg_options::disable_rect_partition_type"][offset_of!(cfg_options, disable_rect_partition_type) - 20usize];
    ["Offset of field: cfg_options::disable_1to4_partition_type"][offset_of!(cfg_options, disable_1to4_partition_type) - 24usize];
    ["Offset of field: cfg_options::disable_flip_idtx"][offset_of!(cfg_options, disable_flip_idtx) - 28usize];
    ["Offset of field: cfg_options::disable_cdef"][offset_of!(cfg_options, disable_cdef) - 32usize];
    ["Offset of field: cfg_options::disable_lr"][offset_of!(cfg_options, disable_lr) - 36usize];
    ["Offset of field: cfg_options::disable_obmc"][offset_of!(cfg_options, disable_obmc) - 40usize];
    ["Offset of field: cfg_options::disable_warp_motion"][offset_of!(cfg_options, disable_warp_motion) - 44usize];
    ["Offset of field: cfg_options::disable_global_motion"][offset_of!(cfg_options, disable_global_motion) - 48usize];
    ["Offset of field: cfg_options::disable_dist_wtd_comp"][offset_of!(cfg_options, disable_dist_wtd_comp) - 52usize];
    ["Offset of field: cfg_options::disable_diff_wtd_comp"][offset_of!(cfg_options, disable_diff_wtd_comp) - 56usize];
    ["Offset of field: cfg_options::disable_inter_intra_comp"][offset_of!(cfg_options, disable_inter_intra_comp) - 60usize];
    ["Offset of field: cfg_options::disable_masked_comp"][offset_of!(cfg_options, disable_masked_comp) - 64usize];
    ["Offset of field: cfg_options::disable_one_sided_comp"][offset_of!(cfg_options, disable_one_sided_comp) - 68usize];
    ["Offset of field: cfg_options::disable_palette"][offset_of!(cfg_options, disable_palette) - 72usize];
    ["Offset of field: cfg_options::disable_intrabc"][offset_of!(cfg_options, disable_intrabc) - 76usize];
    ["Offset of field: cfg_options::disable_cfl"][offset_of!(cfg_options, disable_cfl) - 80usize];
    ["Offset of field: cfg_options::disable_smooth_intra"][offset_of!(cfg_options, disable_smooth_intra) - 84usize];
    ["Offset of field: cfg_options::disable_filter_intra"][offset_of!(cfg_options, disable_filter_intra) - 88usize];
    ["Offset of field: cfg_options::disable_dual_filter"][offset_of!(cfg_options, disable_dual_filter) - 92usize];
    ["Offset of field: cfg_options::disable_intra_angle_delta"][offset_of!(cfg_options, disable_intra_angle_delta) - 96usize];
    ["Offset of field: cfg_options::disable_intra_edge_filter"][offset_of!(cfg_options, disable_intra_edge_filter) - 100usize];
    ["Offset of field: cfg_options::disable_tx_64x64"][offset_of!(cfg_options, disable_tx_64x64) - 104usize];
    ["Offset of field: cfg_options::disable_smooth_inter_intra"][offset_of!(cfg_options, disable_smooth_inter_intra) - 108usize];
    ["Offset of field: cfg_options::disable_inter_inter_wedge"][offset_of!(cfg_options, disable_inter_inter_wedge) - 112usize];
    ["Offset of field: cfg_options::disable_inter_intra_wedge"][offset_of!(cfg_options, disable_inter_intra_wedge) - 116usize];
    ["Offset of field: cfg_options::disable_paeth_intra"][offset_of!(cfg_options, disable_paeth_intra) - 120usize];
    ["Offset of field: cfg_options::disable_trellis_quant"][offset_of!(cfg_options, disable_trellis_quant) - 124usize];
    ["Offset of field: cfg_options::disable_ref_frame_mv"][offset_of!(cfg_options, disable_ref_frame_mv) - 128usize];
    ["Offset of field: cfg_options::reduced_reference_set"][offset_of!(cfg_options, reduced_reference_set) - 132usize];
    ["Offset of field: cfg_options::reduced_tx_type_set"][offset_of!(cfg_options, reduced_tx_type_set) - 136usize];
};
pub type cfg_options_t = cfg_options;
pub type aom_enc_frame_flags_t = c_long;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct aom_codec_enc_cfg {
    pub g_usage: c_uint,
    pub g_threads: c_uint,
    pub g_profile: c_uint,
    pub g_w: c_uint,
    pub g_h: c_uint,
    pub g_limit: c_uint,
    pub g_forced_max_frame_width: c_uint,
    pub g_forced_max_frame_height: c_uint,
    pub g_bit_depth: aom_bit_depth_t,
    pub g_input_bit_depth: c_uint,
    pub g_timebase: aom_rational,
    pub g_error_resilient: aom_codec_er_flags_t,
    pub g_pass: aom_enc_pass,
    pub g_lag_in_frames: c_uint,
    pub rc_dropframe_thresh: c_uint,
    pub rc_resize_mode: c_uint,
    pub rc_resize_denominator: c_uint,
    pub rc_resize_kf_denominator: c_uint,
    pub rc_superres_mode: aom_superres_mode,
    pub rc_superres_denominator: c_uint,
    pub rc_superres_kf_denominator: c_uint,
    pub rc_superres_qthresh: c_uint,
    pub rc_superres_kf_qthresh: c_uint,
    pub rc_end_usage: aom_rc_mode,
    pub rc_twopass_stats_in: aom_fixed_buf_t,
    pub rc_firstpass_mb_stats_in: aom_fixed_buf_t,
    pub rc_target_bitrate: c_uint,
    pub rc_min_quantizer: c_uint,
    pub rc_max_quantizer: c_uint,
    pub rc_undershoot_pct: c_uint,
    pub rc_overshoot_pct: c_uint,
    pub rc_buf_sz: c_uint,
    pub rc_buf_initial_sz: c_uint,
    pub rc_buf_optimal_sz: c_uint,
    pub rc_2pass_vbr_bias_pct: c_uint,
    pub rc_2pass_vbr_minsection_pct: c_uint,
    pub rc_2pass_vbr_maxsection_pct: c_uint,
    pub fwd_kf_enabled: c_int,
    pub kf_mode: aom_kf_mode,
    pub kf_min_dist: c_uint,
    pub kf_max_dist: c_uint,
    pub sframe_dist: c_uint,
    pub sframe_mode: c_uint,
    pub large_scale_tile: c_uint,
    pub monochrome: c_uint,
    pub full_still_picture_hdr: c_uint,
    pub save_as_annexb: c_uint,
    pub tile_width_count: c_int,
    pub tile_height_count: c_int,
    pub tile_widths: [c_int; 64usize],
    pub tile_heights: [c_int; 64usize],
    pub use_fixed_qp_offsets: c_uint,
    pub fixed_qp_offsets: [c_int; 5usize],
    pub encoder_cfg: cfg_options_t,
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of aom_codec_enc_cfg"][size_of::<aom_codec_enc_cfg>() - 904usize];
    ["Alignment of aom_codec_enc_cfg"][align_of::<aom_codec_enc_cfg>() - 8usize];
    ["Offset of field: aom_codec_enc_cfg::g_usage"][offset_of!(aom_codec_enc_cfg, g_usage) - 0usize];
    ["Offset of field: aom_codec_enc_cfg::g_threads"][offset_of!(aom_codec_enc_cfg, g_threads) - 4usize];
    ["Offset of field: aom_codec_enc_cfg::g_profile"][offset_of!(aom_codec_enc_cfg, g_profile) - 8usize];
    ["Offset of field: aom_codec_enc_cfg::g_w"][offset_of!(aom_codec_enc_cfg, g_w) - 12usize];
    ["Offset of field: aom_codec_enc_cfg::g_h"][offset_of!(aom_codec_enc_cfg, g_h) - 16usize];
    ["Offset of field: aom_codec_enc_cfg::g_limit"][offset_of!(aom_codec_enc_cfg, g_limit) - 20usize];
    ["Offset of field: aom_codec_enc_cfg::g_forced_max_frame_width"][offset_of!(aom_codec_enc_cfg, g_forced_max_frame_width) - 24usize];
    ["Offset of field: aom_codec_enc_cfg::g_forced_max_frame_height"][offset_of!(aom_codec_enc_cfg, g_forced_max_frame_height) - 28usize];
    ["Offset of field: aom_codec_enc_cfg::g_bit_depth"][offset_of!(aom_codec_enc_cfg, g_bit_depth) - 32usize];
    ["Offset of field: aom_codec_enc_cfg::g_input_bit_depth"][offset_of!(aom_codec_enc_cfg, g_input_bit_depth) - 36usize];
    ["Offset of field: aom_codec_enc_cfg::g_timebase"][offset_of!(aom_codec_enc_cfg, g_timebase) - 40usize];
    ["Offset of field: aom_codec_enc_cfg::g_error_resilient"][offset_of!(aom_codec_enc_cfg, g_error_resilient) - 48usize];
    ["Offset of field: aom_codec_enc_cfg::g_pass"][offset_of!(aom_codec_enc_cfg, g_pass) - 52usize];
    ["Offset of field: aom_codec_enc_cfg::g_lag_in_frames"][offset_of!(aom_codec_enc_cfg, g_lag_in_frames) - 56usize];
    ["Offset of field: aom_codec_enc_cfg::rc_dropframe_thresh"][offset_of!(aom_codec_enc_cfg, rc_dropframe_thresh) - 60usize];
    ["Offset of field: aom_codec_enc_cfg::rc_resize_mode"][offset_of!(aom_codec_enc_cfg, rc_resize_mode) - 64usize];
    ["Offset of field: aom_codec_enc_cfg::rc_resize_denominator"][offset_of!(aom_codec_enc_cfg, rc_resize_denominator) - 68usize];
    ["Offset of field: aom_codec_enc_cfg::rc_resize_kf_denominator"][offset_of!(aom_codec_enc_cfg, rc_resize_kf_denominator) - 72usize];
    ["Offset of field: aom_codec_enc_cfg::rc_superres_mode"][offset_of!(aom_codec_enc_cfg, rc_superres_mode) - 76usize];
    ["Offset of field: aom_codec_enc_cfg::rc_superres_denominator"][offset_of!(aom_codec_enc_cfg, rc_superres_denominator) - 80usize];
    ["Offset of field: aom_codec_enc_cfg::rc_superres_kf_denominator"][offset_of!(aom_codec_enc_cfg, rc_superres_kf_denominator) - 84usize];
    ["Offset of field: aom_codec_enc_cfg::rc_superres_qthresh"][offset_of!(aom_codec_enc_cfg, rc_superres_qthresh) - 88usize];
    ["Offset of field: aom_codec_enc_cfg::rc_superres_kf_qthresh"][offset_of!(aom_codec_enc_cfg, rc_superres_kf_qthresh) - 92usize];
    ["Offset of field: aom_codec_enc_cfg::rc_end_usage"][offset_of!(aom_codec_enc_cfg, rc_end_usage) - 96usize];
    ["Offset of field: aom_codec_enc_cfg::rc_twopass_stats_in"][offset_of!(aom_codec_enc_cfg, rc_twopass_stats_in) - 104usize];
    ["Offset of field: aom_codec_enc_cfg::rc_firstpass_mb_stats_in"][offset_of!(aom_codec_enc_cfg, rc_firstpass_mb_stats_in) - 120usize];
    ["Offset of field: aom_codec_enc_cfg::rc_target_bitrate"][offset_of!(aom_codec_enc_cfg, rc_target_bitrate) - 136usize];
    ["Offset of field: aom_codec_enc_cfg::rc_min_quantizer"][offset_of!(aom_codec_enc_cfg, rc_min_quantizer) - 140usize];
    ["Offset of field: aom_codec_enc_cfg::rc_max_quantizer"][offset_of!(aom_codec_enc_cfg, rc_max_quantizer) - 144usize];
    ["Offset of field: aom_codec_enc_cfg::rc_undershoot_pct"][offset_of!(aom_codec_enc_cfg, rc_undershoot_pct) - 148usize];
    ["Offset of field: aom_codec_enc_cfg::rc_overshoot_pct"][offset_of!(aom_codec_enc_cfg, rc_overshoot_pct) - 152usize];
    ["Offset of field: aom_codec_enc_cfg::rc_buf_sz"][offset_of!(aom_codec_enc_cfg, rc_buf_sz) - 156usize];
    ["Offset of field: aom_codec_enc_cfg::rc_buf_initial_sz"][offset_of!(aom_codec_enc_cfg, rc_buf_initial_sz) - 160usize];
    ["Offset of field: aom_codec_enc_cfg::rc_buf_optimal_sz"][offset_of!(aom_codec_enc_cfg, rc_buf_optimal_sz) - 164usize];
    ["Offset of field: aom_codec_enc_cfg::rc_2pass_vbr_bias_pct"][offset_of!(aom_codec_enc_cfg, rc_2pass_vbr_bias_pct) - 168usize];
    ["Offset of field: aom_codec_enc_cfg::rc_2pass_vbr_minsection_pct"][offset_of!(aom_codec_enc_cfg, rc_2pass_vbr_minsection_pct) - 172usize];
    ["Offset of field: aom_codec_enc_cfg::rc_2pass_vbr_maxsection_pct"][offset_of!(aom_codec_enc_cfg, rc_2pass_vbr_maxsection_pct) - 176usize];
    ["Offset of field: aom_codec_enc_cfg::fwd_kf_enabled"][offset_of!(aom_codec_enc_cfg, fwd_kf_enabled) - 180usize];
    ["Offset of field: aom_codec_enc_cfg::kf_mode"][offset_of!(aom_codec_enc_cfg, kf_mode) - 184usize];
    ["Offset of field: aom_codec_enc_cfg::kf_min_dist"][offset_of!(aom_codec_enc_cfg, kf_min_dist) - 188usize];
    ["Offset of field: aom_codec_enc_cfg::kf_max_dist"][offset_of!(aom_codec_enc_cfg, kf_max_dist) - 192usize];
    ["Offset of field: aom_codec_enc_cfg::sframe_dist"][offset_of!(aom_codec_enc_cfg, sframe_dist) - 196usize];
    ["Offset of field: aom_codec_enc_cfg::sframe_mode"][offset_of!(aom_codec_enc_cfg, sframe_mode) - 200usize];
    ["Offset of field: aom_codec_enc_cfg::large_scale_tile"][offset_of!(aom_codec_enc_cfg, large_scale_tile) - 204usize];
    ["Offset of field: aom_codec_enc_cfg::monochrome"][offset_of!(aom_codec_enc_cfg, monochrome) - 208usize];
    ["Offset of field: aom_codec_enc_cfg::full_still_picture_hdr"][offset_of!(aom_codec_enc_cfg, full_still_picture_hdr) - 212usize];
    ["Offset of field: aom_codec_enc_cfg::save_as_annexb"][offset_of!(aom_codec_enc_cfg, save_as_annexb) - 216usize];
    ["Offset of field: aom_codec_enc_cfg::tile_width_count"][offset_of!(aom_codec_enc_cfg, tile_width_count) - 220usize];
    ["Offset of field: aom_codec_enc_cfg::tile_height_count"][offset_of!(aom_codec_enc_cfg, tile_height_count) - 224usize];
    ["Offset of field: aom_codec_enc_cfg::tile_widths"][offset_of!(aom_codec_enc_cfg, tile_widths) - 228usize];
    ["Offset of field: aom_codec_enc_cfg::tile_heights"][offset_of!(aom_codec_enc_cfg, tile_heights) - 484usize];
    ["Offset of field: aom_codec_enc_cfg::use_fixed_qp_offsets"][offset_of!(aom_codec_enc_cfg, use_fixed_qp_offsets) - 740usize];
    ["Offset of field: aom_codec_enc_cfg::fixed_qp_offsets"][offset_of!(aom_codec_enc_cfg, fixed_qp_offsets) - 744usize];
    ["Offset of field: aom_codec_enc_cfg::encoder_cfg"][offset_of!(aom_codec_enc_cfg, encoder_cfg) - 764usize];
};
pub type aom_codec_enc_cfg_t = aom_codec_enc_cfg;
unsafe extern "C" {
    pub fn aom_codec_enc_init_ver(
        ctx: *mut aom_codec_ctx_t, iface: *const aom_codec_iface, cfg: *const aom_codec_enc_cfg_t, flags: aom_codec_flags_t, ver: c_int,
    ) -> aom_codec_err_t;
}
unsafe extern "C" {
    pub fn aom_codec_enc_config_default(iface: *const aom_codec_iface, cfg: *mut aom_codec_enc_cfg_t, usage: c_uint) -> aom_codec_err_t;
}
unsafe extern "C" {
    pub fn aom_codec_enc_config_set(ctx: *mut aom_codec_ctx_t, cfg: *const aom_codec_enc_cfg_t) -> aom_codec_err_t;
}
unsafe extern "C" {
    pub fn aom_codec_get_global_headers(ctx: *mut aom_codec_ctx_t) -> *mut aom_fixed_buf_t;
}
unsafe extern "C" {
    pub fn aom_codec_encode(
        ctx: *mut aom_codec_ctx_t, img: *const aom_image_t, pts: aom_codec_pts_t, duration: c_ulong, flags: aom_enc_frame_flags_t,
    ) -> aom_codec_err_t;
}
unsafe extern "C" {
    pub fn aom_codec_set_cx_data_buf(
        ctx: *mut aom_codec_ctx_t, buf: *const aom_fixed_buf_t, pad_before: c_uint, pad_after: c_uint,
    ) -> aom_codec_err_t;
}
unsafe extern "C" {
    pub fn aom_codec_get_cx_data(ctx: *mut aom_codec_ctx_t, iter: *mut aom_codec_iter_t) -> *const aom_codec_cx_pkt_t;
}
unsafe extern "C" {
    pub fn aom_codec_get_preview_frame(ctx: *mut aom_codec_ctx_t) -> *const aom_image_t;
}
pub const aom_com_control_id_AV1_GET_REFERENCE: aom_com_control_id = 230;
pub const aom_com_control_id_AV1_SET_REFERENCE: aom_com_control_id = 231;
pub const aom_com_control_id_AV1_COPY_REFERENCE: aom_com_control_id = 232;
pub const aom_com_control_id_AV1_GET_NEW_FRAME_IMAGE: aom_com_control_id = 233;
pub const aom_com_control_id_AV1_COPY_NEW_FRAME_IMAGE: aom_com_control_id = 234;
pub const aom_com_control_id_AOM_DECODER_CTRL_ID_START: aom_com_control_id = 256;
pub type aom_com_control_id = c_uint;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct av1_ref_frame {
    pub idx: c_int,
    pub use_external_ref: c_int,
    pub img: aom_image_t,
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of av1_ref_frame"][size_of::<av1_ref_frame>() - 176usize];
    ["Alignment of av1_ref_frame"][align_of::<av1_ref_frame>() - 8usize];
    ["Offset of field: av1_ref_frame::idx"][offset_of!(av1_ref_frame, idx) - 0usize];
    ["Offset of field: av1_ref_frame::use_external_ref"][offset_of!(av1_ref_frame, use_external_ref) - 4usize];
    ["Offset of field: av1_ref_frame::img"][offset_of!(av1_ref_frame, img) - 8usize];
};
pub type av1_ref_frame_t = av1_ref_frame;
pub type aom_codec_control_type_AV1_GET_REFERENCE = *mut av1_ref_frame_t;
pub type aom_codec_control_type_AV1_SET_REFERENCE = *mut av1_ref_frame_t;
pub type aom_codec_control_type_AV1_COPY_REFERENCE = *mut av1_ref_frame_t;
pub type aom_codec_control_type_AV1_GET_NEW_FRAME_IMAGE = *mut aom_image_t;
pub type aom_codec_control_type_AV1_COPY_NEW_FRAME_IMAGE = *mut aom_image_t;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct aom_fullpel_mv {
    pub row: i16,
    pub col: i16,
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of aom_fullpel_mv"][size_of::<aom_fullpel_mv>() - 4usize];
    ["Alignment of aom_fullpel_mv"][align_of::<aom_fullpel_mv>() - 2usize];
    ["Offset of field: aom_fullpel_mv::row"][offset_of!(aom_fullpel_mv, row) - 0usize];
    ["Offset of field: aom_fullpel_mv::col"][offset_of!(aom_fullpel_mv, col) - 2usize];
};
pub type AOM_FULLPEL_MV = aom_fullpel_mv;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct aom_mv {
    pub row: i16,
    pub col: i16,
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of aom_mv"][size_of::<aom_mv>() - 4usize];
    ["Alignment of aom_mv"][align_of::<aom_mv>() - 2usize];
    ["Offset of field: aom_mv::row"][offset_of!(aom_mv, row) - 0usize];
    ["Offset of field: aom_mv::col"][offset_of!(aom_mv, col) - 2usize];
};
pub type AOM_MV = aom_mv;
#[repr(C)]
#[derive(Copy, Clone)]
pub union aom_int_mv {
    pub as_int: u32,
    pub as_mv: AOM_MV,
    pub as_fullmv: AOM_FULLPEL_MV,
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of aom_int_mv"][size_of::<aom_int_mv>() - 4usize];
    ["Alignment of aom_int_mv"][align_of::<aom_int_mv>() - 4usize];
    ["Offset of field: aom_int_mv::as_int"][offset_of!(aom_int_mv, as_int) - 0usize];
    ["Offset of field: aom_int_mv::as_mv"][offset_of!(aom_int_mv, as_mv) - 0usize];
    ["Offset of field: aom_int_mv::as_fullmv"][offset_of!(aom_int_mv, as_fullmv) - 0usize];
};
#[repr(C)]
#[derive(Copy, Clone)]
pub struct AomTplBlockStats {
    pub row: i16,
    pub col: i16,
    pub srcrf_sse: i64,
    pub srcrf_dist: i64,
    pub recrf_sse: i64,
    pub recrf_dist: i64,
    pub intra_sse: i64,
    pub intra_dist: i64,
    pub cmp_recrf_dist: [i64; 2usize],
    pub mc_dep_rate: i64,
    pub mc_dep_dist: i64,
    pub pred_error: [i64; 7usize],
    pub intra_cost: i32,
    pub inter_cost: i32,
    pub srcrf_rate: i32,
    pub recrf_rate: i32,
    pub intra_rate: i32,
    pub cmp_recrf_rate: [i32; 2usize],
    pub mv: [aom_int_mv; 7usize],
    pub ref_frame_index: [i8; 2usize],
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of AomTplBlockStats"][size_of::<AomTplBlockStats>() - 208usize];
    ["Alignment of AomTplBlockStats"][align_of::<AomTplBlockStats>() - 8usize];
    ["Offset of field: AomTplBlockStats::row"][offset_of!(AomTplBlockStats, row) - 0usize];
    ["Offset of field: AomTplBlockStats::col"][offset_of!(AomTplBlockStats, col) - 2usize];
    ["Offset of field: AomTplBlockStats::srcrf_sse"][offset_of!(AomTplBlockStats, srcrf_sse) - 8usize];
    ["Offset of field: AomTplBlockStats::srcrf_dist"][offset_of!(AomTplBlockStats, srcrf_dist) - 16usize];
    ["Offset of field: AomTplBlockStats::recrf_sse"][offset_of!(AomTplBlockStats, recrf_sse) - 24usize];
    ["Offset of field: AomTplBlockStats::recrf_dist"][offset_of!(AomTplBlockStats, recrf_dist) - 32usize];
    ["Offset of field: AomTplBlockStats::intra_sse"][offset_of!(AomTplBlockStats, intra_sse) - 40usize];
    ["Offset of field: AomTplBlockStats::intra_dist"][offset_of!(AomTplBlockStats, intra_dist) - 48usize];
    ["Offset of field: AomTplBlockStats::cmp_recrf_dist"][offset_of!(AomTplBlockStats, cmp_recrf_dist) - 56usize];
    ["Offset of field: AomTplBlockStats::mc_dep_rate"][offset_of!(AomTplBlockStats, mc_dep_rate) - 72usize];
    ["Offset of field: AomTplBlockStats::mc_dep_dist"][offset_of!(AomTplBlockStats, mc_dep_dist) - 80usize];
    ["Offset of field: AomTplBlockStats::pred_error"][offset_of!(AomTplBlockStats, pred_error) - 88usize];
    ["Offset of field: AomTplBlockStats::intra_cost"][offset_of!(AomTplBlockStats, intra_cost) - 144usize];
    ["Offset of field: AomTplBlockStats::inter_cost"][offset_of!(AomTplBlockStats, inter_cost) - 148usize];
    ["Offset of field: AomTplBlockStats::srcrf_rate"][offset_of!(AomTplBlockStats, srcrf_rate) - 152usize];
    ["Offset of field: AomTplBlockStats::recrf_rate"][offset_of!(AomTplBlockStats, recrf_rate) - 156usize];
    ["Offset of field: AomTplBlockStats::intra_rate"][offset_of!(AomTplBlockStats, intra_rate) - 160usize];
    ["Offset of field: AomTplBlockStats::cmp_recrf_rate"][offset_of!(AomTplBlockStats, cmp_recrf_rate) - 164usize];
    ["Offset of field: AomTplBlockStats::mv"][offset_of!(AomTplBlockStats, mv) - 172usize];
    ["Offset of field: AomTplBlockStats::ref_frame_index"][offset_of!(AomTplBlockStats, ref_frame_index) - 200usize];
};
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct AomTplFrameStats {
    pub frame_width: c_int,
    pub frame_height: c_int,
    pub num_blocks: c_int,
    pub block_stats_list: *mut AomTplBlockStats,
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of AomTplFrameStats"][size_of::<AomTplFrameStats>() - 24usize];
    ["Alignment of AomTplFrameStats"][align_of::<AomTplFrameStats>() - 8usize];
    ["Offset of field: AomTplFrameStats::frame_width"][offset_of!(AomTplFrameStats, frame_width) - 0usize];
    ["Offset of field: AomTplFrameStats::frame_height"][offset_of!(AomTplFrameStats, frame_height) - 4usize];
    ["Offset of field: AomTplFrameStats::num_blocks"][offset_of!(AomTplFrameStats, num_blocks) - 8usize];
    ["Offset of field: AomTplFrameStats::block_stats_list"][offset_of!(AomTplFrameStats, block_stats_list) - 16usize];
};
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct AomTplGopStats {
    pub size: c_int,
    pub frame_stats_list: *mut AomTplFrameStats,
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of AomTplGopStats"][size_of::<AomTplGopStats>() - 16usize];
    ["Alignment of AomTplGopStats"][align_of::<AomTplGopStats>() - 8usize];
    ["Offset of field: AomTplGopStats::size"][offset_of!(AomTplGopStats, size) - 0usize];
    ["Offset of field: AomTplGopStats::frame_stats_list"][offset_of!(AomTplGopStats, frame_stats_list) - 8usize];
};
pub const aom_rc_type_AOM_RC_NONE: aom_rc_type = 0;
pub const aom_rc_type_AOM_RC_QP: aom_rc_type = 1;
pub const aom_rc_type_AOM_RC_GOP: aom_rc_type = 2;
pub const aom_rc_type_AOM_RC_RDMULT: aom_rc_type = 4;
pub const aom_rc_type_AOM_RC_GOP_QP: aom_rc_type = 3;
pub const aom_rc_type_AOM_RC_GOP_QP_RDMULT: aom_rc_type = 7;
pub type aom_rc_type = c_uint;
pub use self::aom_rc_type as aom_rc_type_t;
pub const aom_ext_rc_mode_AOM_RC_QMODE: aom_ext_rc_mode = 0;
pub const aom_ext_rc_mode_AOM_RC_VBR: aom_ext_rc_mode = 1;
pub const aom_ext_rc_mode_AOM_RC_CQ: aom_ext_rc_mode = 2;
pub type aom_ext_rc_mode = c_uint;
pub use self::aom_ext_rc_mode as aom_ext_rc_mode_t;
pub const aom_rc_frame_update_type_AOM_RC_INVALID_UPDATE_TYPE: aom_rc_frame_update_type = -1;
pub const aom_rc_frame_update_type_AOM_RC_KF_UPDATE: aom_rc_frame_update_type = 0;
pub const aom_rc_frame_update_type_AOM_RC_LF_UPDATE: aom_rc_frame_update_type = 1;
pub const aom_rc_frame_update_type_AOM_RC_GF_UPDATE: aom_rc_frame_update_type = 2;
pub const aom_rc_frame_update_type_AOM_RC_ARF_UPDATE: aom_rc_frame_update_type = 3;
pub const aom_rc_frame_update_type_AOM_RC_OVERLAY_UPDATE: aom_rc_frame_update_type = 4;
pub const aom_rc_frame_update_type_AOM_RC_INTNL_OVERLAY_UPDATE: aom_rc_frame_update_type = 5;
pub const aom_rc_frame_update_type_AOM_RC_INTNL_ARF_UPDATE: aom_rc_frame_update_type = 6;
pub type aom_rc_frame_update_type = c_int;
pub use self::aom_rc_frame_update_type as aom_rc_frame_update_type_t;
pub const aom_rc_ref_name_AOM_RC_INVALID_REF_FRAME: aom_rc_ref_name = -1;
pub const aom_rc_ref_name_AOM_RC_INTRA_FRAME: aom_rc_ref_name = 0;
pub const aom_rc_ref_name_AOM_RC_LAST_FRAME: aom_rc_ref_name = 1;
pub const aom_rc_ref_name_AOM_RC_LAST2_FRAME: aom_rc_ref_name = 2;
pub const aom_rc_ref_name_AOM_RC_LAST3_FRAME: aom_rc_ref_name = 3;
pub const aom_rc_ref_name_AOM_RC_GOLDEN_FRAME: aom_rc_ref_name = 4;
pub const aom_rc_ref_name_AOM_RC_BWDREF_FRAME: aom_rc_ref_name = 5;
pub const aom_rc_ref_name_AOM_RC_ALTREF2_FRAME: aom_rc_ref_name = 6;
pub const aom_rc_ref_name_AOM_RC_ALTREF_FRAME: aom_rc_ref_name = 7;
pub type aom_rc_ref_name = c_int;
pub use self::aom_rc_ref_name as aom_rc_ref_name_t;
pub type aom_rc_model_t = *mut c_void;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct aom_sb_parameters {
    pub q_index: c_int,
    pub rdmult: c_int,
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of aom_sb_parameters"][size_of::<aom_sb_parameters>() - 8usize];
    ["Alignment of aom_sb_parameters"][align_of::<aom_sb_parameters>() - 4usize];
    ["Offset of field: aom_sb_parameters::q_index"][offset_of!(aom_sb_parameters, q_index) - 0usize];
    ["Offset of field: aom_sb_parameters::rdmult"][offset_of!(aom_sb_parameters, rdmult) - 4usize];
};
pub type aom_sb_params = aom_sb_parameters;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct aom_rc_encodeframe_decision {
    pub q_index: c_int,
    pub rdmult: c_int,
    pub use_delta_q: *mut c_int,
    pub sb_params_list: *mut aom_sb_params,
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of aom_rc_encodeframe_decision"][size_of::<aom_rc_encodeframe_decision>() - 24usize];
    ["Alignment of aom_rc_encodeframe_decision"][align_of::<aom_rc_encodeframe_decision>() - 8usize];
    ["Offset of field: aom_rc_encodeframe_decision::q_index"][offset_of!(aom_rc_encodeframe_decision, q_index) - 0usize];
    ["Offset of field: aom_rc_encodeframe_decision::rdmult"][offset_of!(aom_rc_encodeframe_decision, rdmult) - 4usize];
    ["Offset of field: aom_rc_encodeframe_decision::use_delta_q"][offset_of!(aom_rc_encodeframe_decision, use_delta_q) - 8usize];
    ["Offset of field: aom_rc_encodeframe_decision::sb_params_list"][offset_of!(aom_rc_encodeframe_decision, sb_params_list) - 16usize];
};
pub type aom_rc_encodeframe_decision_t = aom_rc_encodeframe_decision;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct aom_rc_encodeframe_info {
    pub frame_type: c_int,
    pub show_index: c_int,
    pub coding_index: c_int,
    pub gop_index: c_int,
    pub ref_frame_coding_indexes: [c_int; 8usize],
    pub ref_frame_valid_list: [c_int; 8usize],
    pub gop_size: c_int,
    pub use_alt_ref: c_int,
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of aom_rc_encodeframe_info"][size_of::<aom_rc_encodeframe_info>() - 88usize];
    ["Alignment of aom_rc_encodeframe_info"][align_of::<aom_rc_encodeframe_info>() - 4usize];
    ["Offset of field: aom_rc_encodeframe_info::frame_type"][offset_of!(aom_rc_encodeframe_info, frame_type) - 0usize];
    ["Offset of field: aom_rc_encodeframe_info::show_index"][offset_of!(aom_rc_encodeframe_info, show_index) - 4usize];
    ["Offset of field: aom_rc_encodeframe_info::coding_index"][offset_of!(aom_rc_encodeframe_info, coding_index) - 8usize];
    ["Offset of field: aom_rc_encodeframe_info::gop_index"][offset_of!(aom_rc_encodeframe_info, gop_index) - 12usize];
    ["Offset of field: aom_rc_encodeframe_info::ref_frame_coding_indexes"][offset_of!(aom_rc_encodeframe_info, ref_frame_coding_indexes) - 16usize];
    ["Offset of field: aom_rc_encodeframe_info::ref_frame_valid_list"][offset_of!(aom_rc_encodeframe_info, ref_frame_valid_list) - 48usize];
    ["Offset of field: aom_rc_encodeframe_info::gop_size"][offset_of!(aom_rc_encodeframe_info, gop_size) - 80usize];
    ["Offset of field: aom_rc_encodeframe_info::use_alt_ref"][offset_of!(aom_rc_encodeframe_info, use_alt_ref) - 84usize];
};
pub type aom_rc_encodeframe_info_t = aom_rc_encodeframe_info;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct aom_rc_encodeframe_result {
    pub bit_count: i64,
    pub actual_encoding_qindex: c_int,
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of aom_rc_encodeframe_result"][size_of::<aom_rc_encodeframe_result>() - 16usize];
    ["Alignment of aom_rc_encodeframe_result"][align_of::<aom_rc_encodeframe_result>() - 8usize];
    ["Offset of field: aom_rc_encodeframe_result::bit_count"][offset_of!(aom_rc_encodeframe_result, bit_count) - 0usize];
    ["Offset of field: aom_rc_encodeframe_result::actual_encoding_qindex"][offset_of!(aom_rc_encodeframe_result, actual_encoding_qindex) - 8usize];
};
pub type aom_rc_encodeframe_result_t = aom_rc_encodeframe_result;
pub const aom_rc_status_AOM_RC_OK: aom_rc_status = 0;
pub const aom_rc_status_AOM_RC_ERROR: aom_rc_status = 1;
pub type aom_rc_status = c_uint;
pub use self::aom_rc_status as aom_rc_status_t;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct aom_rc_frame_stats {
    pub frame: f64,
    pub weight: f64,
    pub intra_error: f64,
    pub frame_avg_wavelet_energy: f64,
    pub coded_error: f64,
    pub sr_coded_error: f64,
    pub pcnt_inter: f64,
    pub pcnt_motion: f64,
    pub pcnt_second_ref: f64,
    pub pcnt_neutral: f64,
    pub intra_skip_pct: f64,
    pub inactive_zone_rows: f64,
    pub inactive_zone_cols: f64,
    pub MVr: f64,
    pub mvr_abs: f64,
    pub MVc: f64,
    pub mvc_abs: f64,
    pub MVrv: f64,
    pub MVcv: f64,
    pub mv_in_out_count: f64,
    pub new_mv_count: f64,
    pub duration: f64,
    pub count: f64,
    pub raw_error_stdev: f64,
    pub is_flash: i64,
    pub noise_var: f64,
    pub cor_coeff: f64,
    pub log_intra_error: f64,
    pub log_coded_error: f64,
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of aom_rc_frame_stats"][size_of::<aom_rc_frame_stats>() - 232usize];
    ["Alignment of aom_rc_frame_stats"][align_of::<aom_rc_frame_stats>() - 8usize];
    ["Offset of field: aom_rc_frame_stats::frame"][offset_of!(aom_rc_frame_stats, frame) - 0usize];
    ["Offset of field: aom_rc_frame_stats::weight"][offset_of!(aom_rc_frame_stats, weight) - 8usize];
    ["Offset of field: aom_rc_frame_stats::intra_error"][offset_of!(aom_rc_frame_stats, intra_error) - 16usize];
    ["Offset of field: aom_rc_frame_stats::frame_avg_wavelet_energy"][offset_of!(aom_rc_frame_stats, frame_avg_wavelet_energy) - 24usize];
    ["Offset of field: aom_rc_frame_stats::coded_error"][offset_of!(aom_rc_frame_stats, coded_error) - 32usize];
    ["Offset of field: aom_rc_frame_stats::sr_coded_error"][offset_of!(aom_rc_frame_stats, sr_coded_error) - 40usize];
    ["Offset of field: aom_rc_frame_stats::pcnt_inter"][offset_of!(aom_rc_frame_stats, pcnt_inter) - 48usize];
    ["Offset of field: aom_rc_frame_stats::pcnt_motion"][offset_of!(aom_rc_frame_stats, pcnt_motion) - 56usize];
    ["Offset of field: aom_rc_frame_stats::pcnt_second_ref"][offset_of!(aom_rc_frame_stats, pcnt_second_ref) - 64usize];
    ["Offset of field: aom_rc_frame_stats::pcnt_neutral"][offset_of!(aom_rc_frame_stats, pcnt_neutral) - 72usize];
    ["Offset of field: aom_rc_frame_stats::intra_skip_pct"][offset_of!(aom_rc_frame_stats, intra_skip_pct) - 80usize];
    ["Offset of field: aom_rc_frame_stats::inactive_zone_rows"][offset_of!(aom_rc_frame_stats, inactive_zone_rows) - 88usize];
    ["Offset of field: aom_rc_frame_stats::inactive_zone_cols"][offset_of!(aom_rc_frame_stats, inactive_zone_cols) - 96usize];
    ["Offset of field: aom_rc_frame_stats::MVr"][offset_of!(aom_rc_frame_stats, MVr) - 104usize];
    ["Offset of field: aom_rc_frame_stats::mvr_abs"][offset_of!(aom_rc_frame_stats, mvr_abs) - 112usize];
    ["Offset of field: aom_rc_frame_stats::MVc"][offset_of!(aom_rc_frame_stats, MVc) - 120usize];
    ["Offset of field: aom_rc_frame_stats::mvc_abs"][offset_of!(aom_rc_frame_stats, mvc_abs) - 128usize];
    ["Offset of field: aom_rc_frame_stats::MVrv"][offset_of!(aom_rc_frame_stats, MVrv) - 136usize];
    ["Offset of field: aom_rc_frame_stats::MVcv"][offset_of!(aom_rc_frame_stats, MVcv) - 144usize];
    ["Offset of field: aom_rc_frame_stats::mv_in_out_count"][offset_of!(aom_rc_frame_stats, mv_in_out_count) - 152usize];
    ["Offset of field: aom_rc_frame_stats::new_mv_count"][offset_of!(aom_rc_frame_stats, new_mv_count) - 160usize];
    ["Offset of field: aom_rc_frame_stats::duration"][offset_of!(aom_rc_frame_stats, duration) - 168usize];
    ["Offset of field: aom_rc_frame_stats::count"][offset_of!(aom_rc_frame_stats, count) - 176usize];
    ["Offset of field: aom_rc_frame_stats::raw_error_stdev"][offset_of!(aom_rc_frame_stats, raw_error_stdev) - 184usize];
    ["Offset of field: aom_rc_frame_stats::is_flash"][offset_of!(aom_rc_frame_stats, is_flash) - 192usize];
    ["Offset of field: aom_rc_frame_stats::noise_var"][offset_of!(aom_rc_frame_stats, noise_var) - 200usize];
    ["Offset of field: aom_rc_frame_stats::cor_coeff"][offset_of!(aom_rc_frame_stats, cor_coeff) - 208usize];
    ["Offset of field: aom_rc_frame_stats::log_intra_error"][offset_of!(aom_rc_frame_stats, log_intra_error) - 216usize];
    ["Offset of field: aom_rc_frame_stats::log_coded_error"][offset_of!(aom_rc_frame_stats, log_coded_error) - 224usize];
};
pub type aom_rc_frame_stats_t = aom_rc_frame_stats;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct aom_rc_firstpass_stats {
    pub frame_stats: *mut aom_rc_frame_stats_t,
    pub num_frames: c_int,
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of aom_rc_firstpass_stats"][size_of::<aom_rc_firstpass_stats>() - 16usize];
    ["Alignment of aom_rc_firstpass_stats"][align_of::<aom_rc_firstpass_stats>() - 8usize];
    ["Offset of field: aom_rc_firstpass_stats::frame_stats"][offset_of!(aom_rc_firstpass_stats, frame_stats) - 0usize];
    ["Offset of field: aom_rc_firstpass_stats::num_frames"][offset_of!(aom_rc_firstpass_stats, num_frames) - 8usize];
};
pub type aom_rc_firstpass_stats_t = aom_rc_firstpass_stats;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct aom_rc_config {
    pub frame_width: c_int,
    pub frame_height: c_int,
    pub show_frame_count: c_int,
    pub max_gf_interval: c_int,
    pub min_gf_interval: c_int,
    pub target_bitrate_kbps: c_int,
    pub frame_rate_num: c_int,
    pub frame_rate_den: c_int,
    pub rc_mode: aom_ext_rc_mode_t,
    pub overshoot_percent: c_int,
    pub undershoot_percent: c_int,
    pub min_base_q_index: c_int,
    pub max_base_q_index: c_int,
    pub base_qp: c_int,
    pub superblock_size: c_int,
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of aom_rc_config"][size_of::<aom_rc_config>() - 60usize];
    ["Alignment of aom_rc_config"][align_of::<aom_rc_config>() - 4usize];
    ["Offset of field: aom_rc_config::frame_width"][offset_of!(aom_rc_config, frame_width) - 0usize];
    ["Offset of field: aom_rc_config::frame_height"][offset_of!(aom_rc_config, frame_height) - 4usize];
    ["Offset of field: aom_rc_config::show_frame_count"][offset_of!(aom_rc_config, show_frame_count) - 8usize];
    ["Offset of field: aom_rc_config::max_gf_interval"][offset_of!(aom_rc_config, max_gf_interval) - 12usize];
    ["Offset of field: aom_rc_config::min_gf_interval"][offset_of!(aom_rc_config, min_gf_interval) - 16usize];
    ["Offset of field: aom_rc_config::target_bitrate_kbps"][offset_of!(aom_rc_config, target_bitrate_kbps) - 20usize];
    ["Offset of field: aom_rc_config::frame_rate_num"][offset_of!(aom_rc_config, frame_rate_num) - 24usize];
    ["Offset of field: aom_rc_config::frame_rate_den"][offset_of!(aom_rc_config, frame_rate_den) - 28usize];
    ["Offset of field: aom_rc_config::rc_mode"][offset_of!(aom_rc_config, rc_mode) - 32usize];
    ["Offset of field: aom_rc_config::overshoot_percent"][offset_of!(aom_rc_config, overshoot_percent) - 36usize];
    ["Offset of field: aom_rc_config::undershoot_percent"][offset_of!(aom_rc_config, undershoot_percent) - 40usize];
    ["Offset of field: aom_rc_config::min_base_q_index"][offset_of!(aom_rc_config, min_base_q_index) - 44usize];
    ["Offset of field: aom_rc_config::max_base_q_index"][offset_of!(aom_rc_config, max_base_q_index) - 48usize];
    ["Offset of field: aom_rc_config::base_qp"][offset_of!(aom_rc_config, base_qp) - 52usize];
    ["Offset of field: aom_rc_config::superblock_size"][offset_of!(aom_rc_config, superblock_size) - 56usize];
};
pub type aom_rc_config_t = aom_rc_config;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct aom_rc_ref_frame {
    pub index: [c_int; 8usize],
    pub name: [aom_rc_ref_name_t; 8usize],
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of aom_rc_ref_frame"][size_of::<aom_rc_ref_frame>() - 64usize];
    ["Alignment of aom_rc_ref_frame"][align_of::<aom_rc_ref_frame>() - 4usize];
    ["Offset of field: aom_rc_ref_frame::index"][offset_of!(aom_rc_ref_frame, index) - 0usize];
    ["Offset of field: aom_rc_ref_frame::name"][offset_of!(aom_rc_ref_frame, name) - 32usize];
};
pub type aom_rc_ref_frame_t = aom_rc_ref_frame;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct aom_rc_single_ref_frame {
    pub index: c_int,
    pub name: aom_rc_ref_name_t,
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of aom_rc_single_ref_frame"][size_of::<aom_rc_single_ref_frame>() - 8usize];
    ["Alignment of aom_rc_single_ref_frame"][align_of::<aom_rc_single_ref_frame>() - 4usize];
    ["Offset of field: aom_rc_single_ref_frame::index"][offset_of!(aom_rc_single_ref_frame, index) - 0usize];
    ["Offset of field: aom_rc_single_ref_frame::name"][offset_of!(aom_rc_single_ref_frame, name) - 4usize];
};
pub type aom_rc_single_ref_frame_t = aom_rc_single_ref_frame;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct aom_rc_gop_frame {
    pub order_idx: c_int,
    pub coding_idx: c_int,
    pub display_idx: c_int,
    pub order_hint: c_int,
    pub global_order_idx: c_int,
    pub global_coding_idx: c_int,
    pub is_key_frame: c_int,
    pub update_type: aom_rc_frame_update_type_t,
    pub colocated_ref_idx: c_int,
    pub update_ref_idx: c_int,
    pub extra_refresh_frame_flags: c_int,
    pub ref_frame_list: aom_rc_ref_frame_t,
    pub layer_depth: c_int,
    pub primary_ref_frame: aom_rc_single_ref_frame_t,
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of aom_rc_gop_frame"][size_of::<aom_rc_gop_frame>() - 120usize];
    ["Alignment of aom_rc_gop_frame"][align_of::<aom_rc_gop_frame>() - 4usize];
    ["Offset of field: aom_rc_gop_frame::order_idx"][offset_of!(aom_rc_gop_frame, order_idx) - 0usize];
    ["Offset of field: aom_rc_gop_frame::coding_idx"][offset_of!(aom_rc_gop_frame, coding_idx) - 4usize];
    ["Offset of field: aom_rc_gop_frame::display_idx"][offset_of!(aom_rc_gop_frame, display_idx) - 8usize];
    ["Offset of field: aom_rc_gop_frame::order_hint"][offset_of!(aom_rc_gop_frame, order_hint) - 12usize];
    ["Offset of field: aom_rc_gop_frame::global_order_idx"][offset_of!(aom_rc_gop_frame, global_order_idx) - 16usize];
    ["Offset of field: aom_rc_gop_frame::global_coding_idx"][offset_of!(aom_rc_gop_frame, global_coding_idx) - 20usize];
    ["Offset of field: aom_rc_gop_frame::is_key_frame"][offset_of!(aom_rc_gop_frame, is_key_frame) - 24usize];
    ["Offset of field: aom_rc_gop_frame::update_type"][offset_of!(aom_rc_gop_frame, update_type) - 28usize];
    ["Offset of field: aom_rc_gop_frame::colocated_ref_idx"][offset_of!(aom_rc_gop_frame, colocated_ref_idx) - 32usize];
    ["Offset of field: aom_rc_gop_frame::update_ref_idx"][offset_of!(aom_rc_gop_frame, update_ref_idx) - 36usize];
    ["Offset of field: aom_rc_gop_frame::extra_refresh_frame_flags"][offset_of!(aom_rc_gop_frame, extra_refresh_frame_flags) - 40usize];
    ["Offset of field: aom_rc_gop_frame::ref_frame_list"][offset_of!(aom_rc_gop_frame, ref_frame_list) - 44usize];
    ["Offset of field: aom_rc_gop_frame::layer_depth"][offset_of!(aom_rc_gop_frame, layer_depth) - 108usize];
    ["Offset of field: aom_rc_gop_frame::primary_ref_frame"][offset_of!(aom_rc_gop_frame, primary_ref_frame) - 112usize];
};
pub type aom_rc_gop_frame_t = aom_rc_gop_frame;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct aom_rc_gop_decision {
    pub show_frame_count: c_int,
    pub order_hint_offset: c_int,
    pub global_order_idx_offset: c_int,
    pub global_coding_idx_offset: c_int,
    pub is_scene_cut: c_int,
    pub base_q_ratio: f64,
    pub gop_frame_list: *mut aom_rc_gop_frame_t,
    pub gop_frame_count: c_int,
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of aom_rc_gop_decision"][size_of::<aom_rc_gop_decision>() - 48usize];
    ["Alignment of aom_rc_gop_decision"][align_of::<aom_rc_gop_decision>() - 8usize];
    ["Offset of field: aom_rc_gop_decision::show_frame_count"][offset_of!(aom_rc_gop_decision, show_frame_count) - 0usize];
    ["Offset of field: aom_rc_gop_decision::order_hint_offset"][offset_of!(aom_rc_gop_decision, order_hint_offset) - 4usize];
    ["Offset of field: aom_rc_gop_decision::global_order_idx_offset"][offset_of!(aom_rc_gop_decision, global_order_idx_offset) - 8usize];
    ["Offset of field: aom_rc_gop_decision::global_coding_idx_offset"][offset_of!(aom_rc_gop_decision, global_coding_idx_offset) - 12usize];
    ["Offset of field: aom_rc_gop_decision::is_scene_cut"][offset_of!(aom_rc_gop_decision, is_scene_cut) - 16usize];
    ["Offset of field: aom_rc_gop_decision::base_q_ratio"][offset_of!(aom_rc_gop_decision, base_q_ratio) - 24usize];
    ["Offset of field: aom_rc_gop_decision::gop_frame_list"][offset_of!(aom_rc_gop_decision, gop_frame_list) - 32usize];
    ["Offset of field: aom_rc_gop_decision::gop_frame_count"][offset_of!(aom_rc_gop_decision, gop_frame_count) - 40usize];
};
pub type aom_rc_gop_decision_t = aom_rc_gop_decision;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct aom_rc_key_frame_decision {
    pub key_frame_show_index: c_int,
    pub key_frame_group_size: c_int,
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of aom_rc_key_frame_decision"][size_of::<aom_rc_key_frame_decision>() - 8usize];
    ["Alignment of aom_rc_key_frame_decision"][align_of::<aom_rc_key_frame_decision>() - 4usize];
    ["Offset of field: aom_rc_key_frame_decision::key_frame_show_index"][offset_of!(aom_rc_key_frame_decision, key_frame_show_index) - 0usize];
    ["Offset of field: aom_rc_key_frame_decision::key_frame_group_size"][offset_of!(aom_rc_key_frame_decision, key_frame_group_size) - 4usize];
};
pub type aom_rc_key_frame_decision_t = aom_rc_key_frame_decision;
pub type aom_rc_create_model_cb_fn_t = Option<
    unsafe extern "C" fn(priv_: *mut c_void, ratectrl_config: *const aom_rc_config_t, rate_ctrl_model_ptr: *mut aom_rc_model_t) -> aom_rc_status_t,
>;
pub type aom_rc_send_firstpass_stats_cb_fn_t =
    Option<unsafe extern "C" fn(rate_ctrl_model: aom_rc_model_t, first_pass_stats: *const aom_rc_firstpass_stats_t) -> aom_rc_status_t>;
pub type aom_rc_send_tpl_gop_stats_cb_fn_t =
    Option<unsafe extern "C" fn(rate_ctrl_model: aom_rc_model_t, extrc_tpl_gop_stats: *const AomTplGopStats) -> aom_rc_status_t>;
pub type aom_rc_get_encodeframe_decision_cb_fn_t = Option<
    unsafe extern "C" fn(
        rate_ctrl_model: aom_rc_model_t,
        frame_gop_index: c_int,
        frame_decision: *mut aom_rc_encodeframe_decision_t,
    ) -> aom_rc_status_t,
>;
pub type aom_rc_update_encodeframe_result_cb_fn_t =
    Option<unsafe extern "C" fn(rate_ctrl_model: aom_rc_model_t, encode_frame_result: *const aom_rc_encodeframe_result_t) -> aom_rc_status_t>;
pub type aom_rc_get_key_frame_decision_cb_fn_t =
    Option<unsafe extern "C" fn(rate_ctrl_model: aom_rc_model_t, key_frame_decision: *mut aom_rc_key_frame_decision_t) -> aom_rc_status_t>;
pub type aom_rc_get_gop_decision_cb_fn_t =
    Option<unsafe extern "C" fn(rate_ctrl_model: aom_rc_model_t, gop_decision: *mut aom_rc_gop_decision_t) -> aom_rc_status_t>;
pub type aom_rc_get_frame_rdmult_cb_fn_t = Option<
    unsafe extern "C" fn(rate_ctrl_model: aom_rc_model_t, frame_info: *const aom_rc_encodeframe_info_t, rdmult: *mut c_int) -> aom_rc_status_t,
>;
pub type aom_rc_delete_model_cb_fn_t = Option<unsafe extern "C" fn(rate_ctrl_model: aom_rc_model_t) -> aom_rc_status_t>;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct aom_rc_funcs {
    pub rc_type: aom_rc_type_t,
    pub create_model: aom_rc_create_model_cb_fn_t,
    pub send_firstpass_stats: aom_rc_send_firstpass_stats_cb_fn_t,
    pub send_tpl_gop_stats: aom_rc_send_tpl_gop_stats_cb_fn_t,
    pub get_encodeframe_decision: aom_rc_get_encodeframe_decision_cb_fn_t,
    pub update_encodeframe_result: aom_rc_update_encodeframe_result_cb_fn_t,
    pub get_key_frame_decision: aom_rc_get_key_frame_decision_cb_fn_t,
    pub get_gop_decision: aom_rc_get_gop_decision_cb_fn_t,
    pub get_frame_rdmult: aom_rc_get_frame_rdmult_cb_fn_t,
    pub delete_model: aom_rc_delete_model_cb_fn_t,
    pub priv_: *mut c_void,
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of aom_rc_funcs"][size_of::<aom_rc_funcs>() - 88usize];
    ["Alignment of aom_rc_funcs"][align_of::<aom_rc_funcs>() - 8usize];
    ["Offset of field: aom_rc_funcs::rc_type"][offset_of!(aom_rc_funcs, rc_type) - 0usize];
    ["Offset of field: aom_rc_funcs::create_model"][offset_of!(aom_rc_funcs, create_model) - 8usize];
    ["Offset of field: aom_rc_funcs::send_firstpass_stats"][offset_of!(aom_rc_funcs, send_firstpass_stats) - 16usize];
    ["Offset of field: aom_rc_funcs::send_tpl_gop_stats"][offset_of!(aom_rc_funcs, send_tpl_gop_stats) - 24usize];
    ["Offset of field: aom_rc_funcs::get_encodeframe_decision"][offset_of!(aom_rc_funcs, get_encodeframe_decision) - 32usize];
    ["Offset of field: aom_rc_funcs::update_encodeframe_result"][offset_of!(aom_rc_funcs, update_encodeframe_result) - 40usize];
    ["Offset of field: aom_rc_funcs::get_key_frame_decision"][offset_of!(aom_rc_funcs, get_key_frame_decision) - 48usize];
    ["Offset of field: aom_rc_funcs::get_gop_decision"][offset_of!(aom_rc_funcs, get_gop_decision) - 56usize];
    ["Offset of field: aom_rc_funcs::get_frame_rdmult"][offset_of!(aom_rc_funcs, get_frame_rdmult) - 64usize];
    ["Offset of field: aom_rc_funcs::delete_model"][offset_of!(aom_rc_funcs, delete_model) - 72usize];
    ["Offset of field: aom_rc_funcs::priv_"][offset_of!(aom_rc_funcs, priv_) - 80usize];
};
pub type aom_rc_funcs_t = aom_rc_funcs;
unsafe extern "C" {
    pub static mut aom_codec_av1_cx_algo: aom_codec_iface_t;
}
unsafe extern "C" {
    pub fn aom_codec_av1_cx() -> *const aom_codec_iface;
}
pub const aom_scaling_mode_1d_AOME_NORMAL: aom_scaling_mode_1d = 0;
pub const aom_scaling_mode_1d_AOME_FOURFIVE: aom_scaling_mode_1d = 1;
pub const aom_scaling_mode_1d_AOME_THREEFIVE: aom_scaling_mode_1d = 2;
pub const aom_scaling_mode_1d_AOME_THREEFOUR: aom_scaling_mode_1d = 3;
pub const aom_scaling_mode_1d_AOME_ONEFOUR: aom_scaling_mode_1d = 4;
pub const aom_scaling_mode_1d_AOME_ONEEIGHT: aom_scaling_mode_1d = 5;
pub const aom_scaling_mode_1d_AOME_ONETWO: aom_scaling_mode_1d = 6;
pub const aom_scaling_mode_1d_AOME_TWOTHREE: aom_scaling_mode_1d = 7;
pub const aom_scaling_mode_1d_AOME_ONETHREE: aom_scaling_mode_1d = 8;
pub type aom_scaling_mode_1d = c_uint;
pub use self::aom_scaling_mode_1d as AOM_SCALING_MODE;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct aom_roi_map {
    pub enabled: u8,
    pub roi_map: *mut c_uchar,
    pub rows: c_uint,
    pub cols: c_uint,
    pub delta_q: [c_int; 8usize],
    pub delta_lf: [c_int; 8usize],
    pub skip: [c_int; 8usize],
    pub ref_frame: [c_int; 8usize],
    pub delta_qp_enabled: c_int,
    pub reference_enabled: c_int,
    pub rdmult_delta_qp: c_int,
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of aom_roi_map"][size_of::<aom_roi_map>() - 168usize];
    ["Alignment of aom_roi_map"][align_of::<aom_roi_map>() - 8usize];
    ["Offset of field: aom_roi_map::enabled"][offset_of!(aom_roi_map, enabled) - 0usize];
    ["Offset of field: aom_roi_map::roi_map"][offset_of!(aom_roi_map, roi_map) - 8usize];
    ["Offset of field: aom_roi_map::rows"][offset_of!(aom_roi_map, rows) - 16usize];
    ["Offset of field: aom_roi_map::cols"][offset_of!(aom_roi_map, cols) - 20usize];
    ["Offset of field: aom_roi_map::delta_q"][offset_of!(aom_roi_map, delta_q) - 24usize];
    ["Offset of field: aom_roi_map::delta_lf"][offset_of!(aom_roi_map, delta_lf) - 56usize];
    ["Offset of field: aom_roi_map::skip"][offset_of!(aom_roi_map, skip) - 88usize];
    ["Offset of field: aom_roi_map::ref_frame"][offset_of!(aom_roi_map, ref_frame) - 120usize];
    ["Offset of field: aom_roi_map::delta_qp_enabled"][offset_of!(aom_roi_map, delta_qp_enabled) - 152usize];
    ["Offset of field: aom_roi_map::reference_enabled"][offset_of!(aom_roi_map, reference_enabled) - 156usize];
    ["Offset of field: aom_roi_map::rdmult_delta_qp"][offset_of!(aom_roi_map, rdmult_delta_qp) - 160usize];
};
pub type aom_roi_map_t = aom_roi_map;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct aom_active_map {
    pub active_map: *mut c_uchar,
    pub rows: c_uint,
    pub cols: c_uint,
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of aom_active_map"][size_of::<aom_active_map>() - 16usize];
    ["Alignment of aom_active_map"][align_of::<aom_active_map>() - 8usize];
    ["Offset of field: aom_active_map::active_map"][offset_of!(aom_active_map, active_map) - 0usize];
    ["Offset of field: aom_active_map::rows"][offset_of!(aom_active_map, rows) - 8usize];
    ["Offset of field: aom_active_map::cols"][offset_of!(aom_active_map, cols) - 12usize];
};
pub type aom_active_map_t = aom_active_map;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct aom_scaling_mode {
    pub h_scaling_mode: AOM_SCALING_MODE,
    pub v_scaling_mode: AOM_SCALING_MODE,
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of aom_scaling_mode"][size_of::<aom_scaling_mode>() - 8usize];
    ["Alignment of aom_scaling_mode"][align_of::<aom_scaling_mode>() - 4usize];
    ["Offset of field: aom_scaling_mode::h_scaling_mode"][offset_of!(aom_scaling_mode, h_scaling_mode) - 0usize];
    ["Offset of field: aom_scaling_mode::v_scaling_mode"][offset_of!(aom_scaling_mode, v_scaling_mode) - 4usize];
};
pub type aom_scaling_mode_t = aom_scaling_mode;
pub const aom_tune_content_AOM_CONTENT_DEFAULT: aom_tune_content = 0;
pub const aom_tune_content_AOM_CONTENT_SCREEN: aom_tune_content = 1;
pub const aom_tune_content_AOM_CONTENT_FILM: aom_tune_content = 2;
pub const aom_tune_content_AOM_CONTENT_INVALID: aom_tune_content = 3;
pub type aom_tune_content = c_uint;
pub const aom_screen_detection_mode_AOM_SCREEN_DETECTION_STANDARD: aom_screen_detection_mode = 1;
pub const aom_screen_detection_mode_AOM_SCREEN_DETECTION_ANTIALIASING_AWARE: aom_screen_detection_mode = 2;
pub type aom_screen_detection_mode = c_uint;
pub const aom_timing_info_type_t_AOM_TIMING_UNSPECIFIED: aom_timing_info_type_t = 0;
pub const aom_timing_info_type_t_AOM_TIMING_EQUAL: aom_timing_info_type_t = 1;
pub const aom_timing_info_type_t_AOM_TIMING_DEC_MODEL: aom_timing_info_type_t = 2;
pub type aom_timing_info_type_t = c_uint;
pub const aom_tune_metric_AOM_TUNE_PSNR: aom_tune_metric = 0;
pub const aom_tune_metric_AOM_TUNE_SSIM: aom_tune_metric = 1;
pub const aom_tune_metric_AOM_TUNE_VMAF_WITH_PREPROCESSING: aom_tune_metric = 4;
pub const aom_tune_metric_AOM_TUNE_VMAF_WITHOUT_PREPROCESSING: aom_tune_metric = 5;
pub const aom_tune_metric_AOM_TUNE_VMAF_MAX_GAIN: aom_tune_metric = 6;
pub const aom_tune_metric_AOM_TUNE_VMAF_NEG_MAX_GAIN: aom_tune_metric = 7;
pub const aom_tune_metric_AOM_TUNE_BUTTERAUGLI: aom_tune_metric = 8;
pub const aom_tune_metric_AOM_TUNE_VMAF_SALIENCY_MAP: aom_tune_metric = 9;
pub const aom_tune_metric_AOM_TUNE_IQ: aom_tune_metric = 10;
pub const aom_tune_metric_AOM_TUNE_SSIMULACRA2: aom_tune_metric = 11;
pub type aom_tune_metric = c_uint;
pub const aom_dist_metric_AOM_DIST_METRIC_PSNR: aom_dist_metric = 0;
pub const aom_dist_metric_AOM_DIST_METRIC_QM_PSNR: aom_dist_metric = 1;
pub type aom_dist_metric = c_uint;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct aom_svc_layer_id {
    pub spatial_layer_id: c_int,
    pub temporal_layer_id: c_int,
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of aom_svc_layer_id"][size_of::<aom_svc_layer_id>() - 8usize];
    ["Alignment of aom_svc_layer_id"][align_of::<aom_svc_layer_id>() - 4usize];
    ["Offset of field: aom_svc_layer_id::spatial_layer_id"][offset_of!(aom_svc_layer_id, spatial_layer_id) - 0usize];
    ["Offset of field: aom_svc_layer_id::temporal_layer_id"][offset_of!(aom_svc_layer_id, temporal_layer_id) - 4usize];
};
pub type aom_svc_layer_id_t = aom_svc_layer_id;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct aom_svc_params {
    pub number_spatial_layers: c_int,
    pub number_temporal_layers: c_int,
    pub max_quantizers: [c_int; 32usize],
    pub min_quantizers: [c_int; 32usize],
    pub scaling_factor_num: [c_int; 4usize],
    pub scaling_factor_den: [c_int; 4usize],
    pub layer_target_bitrate: [c_int; 32usize],
    pub framerate_factor: [c_int; 8usize],
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of aom_svc_params"][size_of::<aom_svc_params>() - 456usize];
    ["Alignment of aom_svc_params"][align_of::<aom_svc_params>() - 4usize];
    ["Offset of field: aom_svc_params::number_spatial_layers"][offset_of!(aom_svc_params, number_spatial_layers) - 0usize];
    ["Offset of field: aom_svc_params::number_temporal_layers"][offset_of!(aom_svc_params, number_temporal_layers) - 4usize];
    ["Offset of field: aom_svc_params::max_quantizers"][offset_of!(aom_svc_params, max_quantizers) - 8usize];
    ["Offset of field: aom_svc_params::min_quantizers"][offset_of!(aom_svc_params, min_quantizers) - 136usize];
    ["Offset of field: aom_svc_params::scaling_factor_num"][offset_of!(aom_svc_params, scaling_factor_num) - 264usize];
    ["Offset of field: aom_svc_params::scaling_factor_den"][offset_of!(aom_svc_params, scaling_factor_den) - 280usize];
    ["Offset of field: aom_svc_params::layer_target_bitrate"][offset_of!(aom_svc_params, layer_target_bitrate) - 296usize];
    ["Offset of field: aom_svc_params::framerate_factor"][offset_of!(aom_svc_params, framerate_factor) - 424usize];
};
pub type aom_svc_params_t = aom_svc_params;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct aom_svc_ref_frame_config {
    pub reference: [c_int; 7usize],
    pub ref_idx: [c_int; 7usize],
    pub refresh: [c_int; 8usize],
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of aom_svc_ref_frame_config"][size_of::<aom_svc_ref_frame_config>() - 88usize];
    ["Alignment of aom_svc_ref_frame_config"][align_of::<aom_svc_ref_frame_config>() - 4usize];
    ["Offset of field: aom_svc_ref_frame_config::reference"][offset_of!(aom_svc_ref_frame_config, reference) - 0usize];
    ["Offset of field: aom_svc_ref_frame_config::ref_idx"][offset_of!(aom_svc_ref_frame_config, ref_idx) - 28usize];
    ["Offset of field: aom_svc_ref_frame_config::refresh"][offset_of!(aom_svc_ref_frame_config, refresh) - 56usize];
};
pub type aom_svc_ref_frame_config_t = aom_svc_ref_frame_config;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct aom_svc_ref_frame_comp_pred {
    pub use_comp_pred: [c_int; 3usize],
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of aom_svc_ref_frame_comp_pred"][size_of::<aom_svc_ref_frame_comp_pred>() - 12usize];
    ["Alignment of aom_svc_ref_frame_comp_pred"][align_of::<aom_svc_ref_frame_comp_pred>() - 4usize];
    ["Offset of field: aom_svc_ref_frame_comp_pred::use_comp_pred"][offset_of!(aom_svc_ref_frame_comp_pred, use_comp_pred) - 0usize];
};
pub type aom_svc_ref_frame_comp_pred_t = aom_svc_ref_frame_comp_pred;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct aom_gop_info {
    pub gop_size: c_int,
    pub coding_index: [c_int; 250usize],
    pub display_index: [c_int; 250usize],
    pub layer_depth: [c_int; 250usize],
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of aom_gop_info"][size_of::<aom_gop_info>() - 3004usize];
    ["Alignment of aom_gop_info"][align_of::<aom_gop_info>() - 4usize];
    ["Offset of field: aom_gop_info::gop_size"][offset_of!(aom_gop_info, gop_size) - 0usize];
    ["Offset of field: aom_gop_info::coding_index"][offset_of!(aom_gop_info, coding_index) - 4usize];
    ["Offset of field: aom_gop_info::display_index"][offset_of!(aom_gop_info, display_index) - 1004usize];
    ["Offset of field: aom_gop_info::layer_depth"][offset_of!(aom_gop_info, layer_depth) - 2004usize];
};
pub type aom_gop_info_t = aom_gop_info;
pub type aom_codec_control_type_AOME_USE_REFERENCE = c_int;
pub type aom_codec_control_type_AOME_SET_ROI_MAP = *mut aom_roi_map_t;
pub type aom_codec_control_type_AOME_SET_ACTIVEMAP = *mut aom_active_map_t;
pub type aom_codec_control_type_AOME_SET_SCALEMODE = *mut aom_scaling_mode_t;
pub type aom_codec_control_type_AOME_SET_SPATIAL_LAYER_ID = c_int;
pub type aom_codec_control_type_AOME_SET_CPUUSED = c_int;
pub type aom_codec_control_type_AOME_SET_ENABLEAUTOALTREF = c_uint;
pub type aom_codec_control_type_AOME_SET_SHARPNESS = c_uint;
pub type aom_codec_control_type_AOME_SET_STATIC_THRESHOLD = c_uint;
pub type aom_codec_control_type_AOME_GET_LAST_QUANTIZER = *mut c_int;
pub type aom_codec_control_type_AOME_GET_LAST_QUANTIZER_64 = *mut c_int;
pub type aom_codec_control_type_AOME_SET_ARNR_MAXFRAMES = c_uint;
pub type aom_codec_control_type_AOME_SET_ARNR_STRENGTH = c_uint;
pub type aom_codec_control_type_AOME_SET_TUNING = c_int;
pub type aom_codec_control_type_AOME_SET_CQ_LEVEL = c_uint;
pub type aom_codec_control_type_AOME_SET_MAX_INTRA_BITRATE_PCT = c_uint;
pub type aom_codec_control_type_AOME_SET_NUMBER_SPATIAL_LAYERS = c_int;
pub type aom_codec_control_type_AOME_SET_MAX_INTER_BITRATE_PCT = c_uint;
pub type aom_codec_control_type_AV1E_SET_GF_CBR_BOOST_PCT = c_uint;
pub type aom_codec_control_type_AV1E_SET_LOSSLESS = c_uint;
pub type aom_codec_control_type_AV1E_SET_ROW_MT = c_uint;
pub type aom_codec_control_type_AV1E_SET_TILE_COLUMNS = c_uint;
pub type aom_codec_control_type_AV1E_SET_TILE_ROWS = c_uint;
pub type aom_codec_control_type_AV1E_SET_ENABLE_TPL_MODEL = c_uint;
pub type aom_codec_control_type_AV1E_SET_ENABLE_KEYFRAME_FILTERING = c_uint;
pub type aom_codec_control_type_AV1E_SET_FRAME_PARALLEL_DECODING = c_uint;
pub type aom_codec_control_type_AV1E_SET_ERROR_RESILIENT_MODE = c_int;
pub type aom_codec_control_type_AV1E_SET_S_FRAME_MODE = c_int;
pub type aom_codec_control_type_AV1E_SET_AQ_MODE = c_uint;
pub type aom_codec_control_type_AV1E_SET_FRAME_PERIODIC_BOOST = c_uint;
pub type aom_codec_control_type_AV1E_SET_NOISE_SENSITIVITY = c_uint;
pub type aom_codec_control_type_AV1E_SET_TUNE_CONTENT = c_int;
pub type aom_codec_control_type_AV1E_SET_CDF_UPDATE_MODE = c_uint;
pub type aom_codec_control_type_AV1E_SET_COLOR_PRIMARIES = c_int;
pub type aom_codec_control_type_AV1E_SET_TRANSFER_CHARACTERISTICS = c_int;
pub type aom_codec_control_type_AV1E_SET_MATRIX_COEFFICIENTS = c_int;
pub type aom_codec_control_type_AV1E_SET_CHROMA_SAMPLE_POSITION = c_int;
pub type aom_codec_control_type_AV1E_SET_MIN_GF_INTERVAL = c_uint;
pub type aom_codec_control_type_AV1E_SET_MAX_GF_INTERVAL = c_uint;
pub type aom_codec_control_type_AV1E_GET_ACTIVEMAP = *mut aom_active_map_t;
pub type aom_codec_control_type_AV1E_SET_COLOR_RANGE = c_int;
pub type aom_codec_control_type_AV1E_SET_RENDER_SIZE = *mut c_int;
pub type aom_codec_control_type_AV1E_SET_TARGET_SEQ_LEVEL_IDX = c_int;
pub type aom_codec_control_type_AV1E_GET_SEQ_LEVEL_IDX = *mut c_int;
pub type aom_codec_control_type_AV1E_SET_SUPERBLOCK_SIZE = c_uint;
pub type aom_codec_control_type_AOME_SET_ENABLEAUTOBWDREF = c_uint;
pub type aom_codec_control_type_AV1E_SET_ENABLE_CDEF = c_uint;
pub type aom_codec_control_type_AV1E_SET_ENABLE_RESTORATION = c_uint;
pub type aom_codec_control_type_AV1E_SET_FORCE_VIDEO_MODE = c_uint;
pub type aom_codec_control_type_AV1E_SET_ENABLE_OBMC = c_uint;
pub type aom_codec_control_type_AV1E_SET_DISABLE_TRELLIS_QUANT = c_uint;
pub type aom_codec_control_type_AV1E_SET_ENABLE_QM = c_uint;
pub type aom_codec_control_type_AV1E_SET_ENABLE_DIST_8X8 = c_uint;
pub type aom_codec_control_type_AV1E_SET_QM_MIN = c_uint;
pub type aom_codec_control_type_AV1E_SET_QM_MAX = c_uint;
pub type aom_codec_control_type_AV1E_SET_QM_Y = c_uint;
pub type aom_codec_control_type_AV1E_SET_QM_U = c_uint;
pub type aom_codec_control_type_AV1E_SET_QM_V = c_uint;
pub type aom_codec_control_type_AV1E_SET_NUM_TG = c_uint;
pub type aom_codec_control_type_AV1E_SET_MTU = c_uint;
pub type aom_codec_control_type_AV1E_SET_ENABLE_RECT_PARTITIONS = c_int;
pub type aom_codec_control_type_AV1E_SET_ENABLE_AB_PARTITIONS = c_int;
pub type aom_codec_control_type_AV1E_SET_ENABLE_1TO4_PARTITIONS = c_int;
pub type aom_codec_control_type_AV1E_SET_MIN_PARTITION_SIZE = c_int;
pub type aom_codec_control_type_AV1E_SET_MAX_PARTITION_SIZE = c_int;
pub type aom_codec_control_type_AV1E_SET_ENABLE_INTRA_EDGE_FILTER = c_int;
pub type aom_codec_control_type_AV1E_SET_ENABLE_ORDER_HINT = c_int;
pub type aom_codec_control_type_AV1E_SET_ENABLE_TX64 = c_int;
pub type aom_codec_control_type_AV1E_SET_ENABLE_FLIP_IDTX = c_int;
pub type aom_codec_control_type_AV1E_SET_ENABLE_RECT_TX = c_int;
pub type aom_codec_control_type_AV1E_SET_ENABLE_DIST_WTD_COMP = c_int;
pub type aom_codec_control_type_AV1E_SET_ENABLE_REF_FRAME_MVS = c_int;
pub type aom_codec_control_type_AV1E_SET_ALLOW_REF_FRAME_MVS = c_int;
pub type aom_codec_control_type_AV1E_SET_ENABLE_DUAL_FILTER = c_int;
pub type aom_codec_control_type_AV1E_SET_ENABLE_CHROMA_DELTAQ = c_int;
pub type aom_codec_control_type_AV1E_SET_ENABLE_MASKED_COMP = c_int;
pub type aom_codec_control_type_AV1E_SET_ENABLE_ONESIDED_COMP = c_int;
pub type aom_codec_control_type_AV1E_SET_ENABLE_INTERINTRA_COMP = c_int;
pub type aom_codec_control_type_AV1E_SET_ENABLE_SMOOTH_INTERINTRA = c_int;
pub type aom_codec_control_type_AV1E_SET_ENABLE_DIFF_WTD_COMP = c_int;
pub type aom_codec_control_type_AV1E_SET_ENABLE_INTERINTER_WEDGE = c_int;
pub type aom_codec_control_type_AV1E_SET_ENABLE_INTERINTRA_WEDGE = c_int;
pub type aom_codec_control_type_AV1E_SET_ENABLE_GLOBAL_MOTION = c_int;
pub type aom_codec_control_type_AV1E_SET_ENABLE_WARPED_MOTION = c_int;
pub type aom_codec_control_type_AV1E_SET_ALLOW_WARPED_MOTION = c_int;
pub type aom_codec_control_type_AV1E_SET_ENABLE_FILTER_INTRA = c_int;
pub type aom_codec_control_type_AV1E_SET_ENABLE_SMOOTH_INTRA = c_int;
pub type aom_codec_control_type_AV1E_SET_ENABLE_PAETH_INTRA = c_int;
pub type aom_codec_control_type_AV1E_SET_ENABLE_CFL_INTRA = c_int;
pub type aom_codec_control_type_AV1E_SET_ENABLE_SUPERRES = c_int;
pub type aom_codec_control_type_AV1E_SET_ENABLE_OVERLAY = c_int;
pub type aom_codec_control_type_AV1E_SET_ENABLE_PALETTE = c_int;
pub type aom_codec_control_type_AV1E_SET_ENABLE_INTRABC = c_int;
pub type aom_codec_control_type_AV1E_SET_ENABLE_ANGLE_DELTA = c_int;
pub type aom_codec_control_type_AV1E_SET_DELTAQ_MODE = c_uint;
pub type aom_codec_control_type_AV1E_SET_DELTALF_MODE = c_uint;
pub type aom_codec_control_type_AV1E_SET_SINGLE_TILE_DECODING = c_uint;
pub type aom_codec_control_type_AV1E_ENABLE_MOTION_VECTOR_UNIT_TEST = c_uint;
pub type aom_codec_control_type_AV1E_SET_TIMING_INFO_TYPE = c_int;
pub type aom_codec_control_type_AV1E_SET_FILM_GRAIN_TEST_VECTOR = c_int;
pub type aom_codec_control_type_AV1E_SET_FILM_GRAIN_TABLE = *const c_char;
pub type aom_codec_control_type_AV1E_SET_DENOISE_NOISE_LEVEL = c_int;
pub type aom_codec_control_type_AV1E_SET_DENOISE_BLOCK_SIZE = c_uint;
pub type aom_codec_control_type_AV1E_SET_CHROMA_SUBSAMPLING_X = c_uint;
pub type aom_codec_control_type_AV1E_SET_CHROMA_SUBSAMPLING_Y = c_uint;
pub type aom_codec_control_type_AV1E_SET_REDUCED_TX_TYPE_SET = c_int;
pub type aom_codec_control_type_AV1E_SET_INTRA_DCT_ONLY = c_int;
pub type aom_codec_control_type_AV1E_SET_INTER_DCT_ONLY = c_int;
pub type aom_codec_control_type_AV1E_SET_INTRA_DEFAULT_TX_ONLY = c_int;
pub type aom_codec_control_type_AV1E_SET_QUANT_B_ADAPT = c_int;
pub type aom_codec_control_type_AV1E_SET_GF_MAX_PYRAMID_HEIGHT = c_uint;
pub type aom_codec_control_type_AV1E_SET_MAX_REFERENCE_FRAMES = c_int;
pub type aom_codec_control_type_AV1E_SET_REDUCED_REFERENCE_SET = c_int;
pub type aom_codec_control_type_AV1E_SET_COEFF_COST_UPD_FREQ = c_uint;
pub type aom_codec_control_type_AV1E_SET_MODE_COST_UPD_FREQ = c_uint;
pub type aom_codec_control_type_AV1E_SET_MV_COST_UPD_FREQ = c_uint;
pub type aom_codec_control_type_AV1E_SET_TIER_MASK = c_uint;
pub type aom_codec_control_type_AV1E_SET_MIN_CR = c_uint;
pub type aom_codec_control_type_AV1E_SET_SVC_LAYER_ID = *mut aom_svc_layer_id_t;
pub type aom_codec_control_type_AV1E_SET_SVC_PARAMS = *mut aom_svc_params_t;
pub type aom_codec_control_type_AV1E_SET_SVC_REF_FRAME_CONFIG = *mut aom_svc_ref_frame_config_t;
pub type aom_codec_control_type_AV1E_SET_VMAF_MODEL_PATH = *const c_char;
pub type aom_codec_control_type_AV1E_ENABLE_EXT_TILE_DEBUG = c_uint;
pub type aom_codec_control_type_AV1E_ENABLE_SB_MULTIPASS_UNIT_TEST = c_uint;
pub type aom_codec_control_type_AV1E_SET_GF_MIN_PYRAMID_HEIGHT = c_uint;
pub type aom_codec_control_type_AV1E_SET_VBR_CORPUS_COMPLEXITY_LAP = c_uint;
pub type aom_codec_control_type_AV1E_GET_BASELINE_GF_INTERVAL = *mut c_int;
pub type aom_codec_control_type_AV1E_SET_ENABLE_DNL_DENOISING = c_int;
pub type aom_codec_control_type_AV1E_SET_ENABLE_DIAGONAL_INTRA = c_int;
pub type aom_codec_control_type_AV1E_SET_DV_COST_UPD_FREQ = c_uint;
pub type aom_codec_control_type_AV1E_SET_PARTITION_INFO_PATH = *const c_char;
pub type aom_codec_control_type_AV1E_SET_EXTERNAL_PARTITION = *mut aom_ext_part_funcs_t;
pub type aom_codec_control_type_AV1E_SET_ENABLE_DIRECTIONAL_INTRA = c_int;
pub type aom_codec_control_type_AV1E_SET_ENABLE_TX_SIZE_SEARCH = c_int;
pub type aom_codec_control_type_AV1E_SET_SVC_REF_FRAME_COMP_PRED = *mut aom_svc_ref_frame_comp_pred_t;
pub type aom_codec_control_type_AV1E_SET_DELTAQ_STRENGTH = c_uint;
pub type aom_codec_control_type_AV1E_SET_LOOPFILTER_CONTROL = c_int;
pub type aom_codec_control_type_AOME_GET_LOOPFILTER_LEVEL = *mut c_int;
pub type aom_codec_control_type_AOME_SET_VALIDATE_HBD_INPUT = c_int;
pub type aom_codec_control_type_AV1E_SET_AUTO_INTRA_TOOLS_OFF = c_uint;
pub type aom_codec_control_type_AV1E_SET_RTC_EXTERNAL_RC = c_int;
pub type aom_codec_control_type_AV1E_SET_FP_MT = c_uint;
pub type aom_codec_control_type_AV1E_SET_FP_MT_UNIT_TEST = c_uint;
pub type aom_codec_control_type_AV1E_GET_TARGET_SEQ_LEVEL_IDX = *mut c_int;
pub type aom_codec_control_type_AV1E_GET_NUM_OPERATING_POINTS = *mut c_int;
pub type aom_codec_control_type_AV1E_SET_SKIP_POSTPROC_FILTERING = c_uint;
pub type aom_codec_control_type_AV1E_ENABLE_SB_QP_SWEEP = c_uint;
pub type aom_codec_control_type_AV1E_SET_QUANTIZER_ONE_PASS = c_int;
pub type aom_codec_control_type_AV1E_ENABLE_RATE_GUIDE_DELTAQ = c_uint;
pub type aom_codec_control_type_AV1E_SET_RATE_DISTRIBUTION_INFO = *const c_char;
pub type aom_codec_control_type_AV1E_GET_LUMA_CDEF_STRENGTH = *mut c_int;
pub type aom_codec_control_type_AV1E_SET_BITRATE_ONE_PASS_CBR = c_uint;
pub type aom_codec_control_type_AV1E_SET_SVC_FRAME_DROP_MODE = c_uint;
pub type aom_codec_control_type_AV1E_SET_MAX_CONSEC_FRAME_DROP_CBR = c_int;
pub type aom_codec_control_type_AV1E_SET_AUTO_TILES = c_uint;
pub type aom_codec_control_type_AV1E_GET_HIGH_MOTION_CONTENT_SCREEN_RTC = *mut c_int;
pub type aom_codec_control_type_AV1E_SET_POSTENCODE_DROP_RTC = c_int;
pub type aom_codec_control_type_AV1E_SET_MAX_CONSEC_FRAME_DROP_MS_CBR = c_int;
pub type aom_codec_control_type_AV1E_SET_ENABLE_LOW_COMPLEXITY_DECODE = c_uint;
pub type aom_codec_control_type_AV1E_SET_SCREEN_CONTENT_DETECTION_MODE = c_int;
pub type aom_codec_control_type_AV1E_SET_ENABLE_ADAPTIVE_SHARPNESS = c_uint;
pub type aom_codec_control_type_AV1E_SET_EXTERNAL_RATE_CONTROL = *mut aom_rc_funcs_t;
pub type aom_codec_control_type_AV1E_GET_GOP_INFO = *mut aom_gop_info_t;
pub type aom_codec_control_type_AV1E_SET_MODE_REF_DELTA_ENABLED = c_int;
unsafe extern "C" {
    pub static mut aom_codec_av1_dx_algo: aom_codec_iface_t;
}
unsafe extern "C" {
    pub fn aom_codec_av1_dx() -> *const aom_codec_iface;
}
#[repr(C)]
#[derive(Debug)]
pub struct Accounting {
    _unused: [u8; 0],
}
pub type aom_inspect_cb = Option<unsafe extern "C" fn(decoder: *mut c_void, ctx: *mut c_void)>;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct aom_inspect_init {
    pub inspect_cb: aom_inspect_cb,
    pub inspect_ctx: *mut c_void,
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of aom_inspect_init"][size_of::<aom_inspect_init>() - 16usize];
    ["Alignment of aom_inspect_init"][align_of::<aom_inspect_init>() - 8usize];
    ["Offset of field: aom_inspect_init::inspect_cb"][offset_of!(aom_inspect_init, inspect_cb) - 0usize];
    ["Offset of field: aom_inspect_init::inspect_ctx"][offset_of!(aom_inspect_init, inspect_ctx) - 8usize];
};
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct aom_tile_data {
    pub coded_tile_data_size: usize,
    pub coded_tile_data: *const c_void,
    pub extra_size: usize,
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of aom_tile_data"][size_of::<aom_tile_data>() - 24usize];
    ["Alignment of aom_tile_data"][align_of::<aom_tile_data>() - 8usize];
    ["Offset of field: aom_tile_data::coded_tile_data_size"][offset_of!(aom_tile_data, coded_tile_data_size) - 0usize];
    ["Offset of field: aom_tile_data::coded_tile_data"][offset_of!(aom_tile_data, coded_tile_data) - 8usize];
    ["Offset of field: aom_tile_data::extra_size"][offset_of!(aom_tile_data, extra_size) - 16usize];
};
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct aom_tile_info {
    pub tile_columns: c_int,
    pub tile_rows: c_int,
    pub tile_widths: [c_int; 64usize],
    pub tile_heights: [c_int; 64usize],
    pub num_tile_groups: c_int,
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of aom_tile_info"][size_of::<aom_tile_info>() - 524usize];
    ["Alignment of aom_tile_info"][align_of::<aom_tile_info>() - 4usize];
    ["Offset of field: aom_tile_info::tile_columns"][offset_of!(aom_tile_info, tile_columns) - 0usize];
    ["Offset of field: aom_tile_info::tile_rows"][offset_of!(aom_tile_info, tile_rows) - 4usize];
    ["Offset of field: aom_tile_info::tile_widths"][offset_of!(aom_tile_info, tile_widths) - 8usize];
    ["Offset of field: aom_tile_info::tile_heights"][offset_of!(aom_tile_info, tile_heights) - 264usize];
    ["Offset of field: aom_tile_info::num_tile_groups"][offset_of!(aom_tile_info, num_tile_groups) - 520usize];
};
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct aom_still_picture_info {
    pub is_still_picture: c_int,
    pub is_reduced_still_picture_hdr: c_int,
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of aom_still_picture_info"][size_of::<aom_still_picture_info>() - 8usize];
    ["Alignment of aom_still_picture_info"][align_of::<aom_still_picture_info>() - 4usize];
    ["Offset of field: aom_still_picture_info::is_still_picture"][offset_of!(aom_still_picture_info, is_still_picture) - 0usize];
    ["Offset of field: aom_still_picture_info::is_reduced_still_picture_hdr"]
        [offset_of!(aom_still_picture_info, is_reduced_still_picture_hdr) - 4usize];
};
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct aom_s_frame_info {
    pub is_s_frame: c_int,
    pub is_s_frame_at_altref: c_int,
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of aom_s_frame_info"][size_of::<aom_s_frame_info>() - 8usize];
    ["Alignment of aom_s_frame_info"][align_of::<aom_s_frame_info>() - 4usize];
    ["Offset of field: aom_s_frame_info::is_s_frame"][offset_of!(aom_s_frame_info, is_s_frame) - 0usize];
    ["Offset of field: aom_s_frame_info::is_s_frame_at_altref"][offset_of!(aom_s_frame_info, is_s_frame_at_altref) - 4usize];
};
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct aom_screen_content_tools_info {
    pub allow_screen_content_tools: c_int,
    pub allow_intrabc: c_int,
    pub force_integer_mv: c_int,
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of aom_screen_content_tools_info"][size_of::<aom_screen_content_tools_info>() - 12usize];
    ["Alignment of aom_screen_content_tools_info"][align_of::<aom_screen_content_tools_info>() - 4usize];
    ["Offset of field: aom_screen_content_tools_info::allow_screen_content_tools"]
        [offset_of!(aom_screen_content_tools_info, allow_screen_content_tools) - 0usize];
    ["Offset of field: aom_screen_content_tools_info::allow_intrabc"][offset_of!(aom_screen_content_tools_info, allow_intrabc) - 4usize];
    ["Offset of field: aom_screen_content_tools_info::force_integer_mv"][offset_of!(aom_screen_content_tools_info, force_integer_mv) - 8usize];
};
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct av1_ext_ref_frame {
    pub img: *mut aom_image_t,
    pub num: c_int,
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of av1_ext_ref_frame"][size_of::<av1_ext_ref_frame>() - 16usize];
    ["Alignment of av1_ext_ref_frame"][align_of::<av1_ext_ref_frame>() - 8usize];
    ["Offset of field: av1_ext_ref_frame::img"][offset_of!(av1_ext_ref_frame, img) - 0usize];
    ["Offset of field: av1_ext_ref_frame::num"][offset_of!(av1_ext_ref_frame, num) - 8usize];
};
pub type av1_ext_ref_frame_t = av1_ext_ref_frame;
pub const aom_dec_control_id_AOMD_GET_LAST_REF_UPDATES: aom_dec_control_id = 256;
pub const aom_dec_control_id_AOMD_GET_FRAME_CORRUPTED: aom_dec_control_id = 257;
pub const aom_dec_control_id_AOMD_GET_LAST_REF_USED: aom_dec_control_id = 258;
pub const aom_dec_control_id_AV1D_GET_FRAME_SIZE: aom_dec_control_id = 259;
pub const aom_dec_control_id_AV1D_GET_DISPLAY_SIZE: aom_dec_control_id = 260;
pub const aom_dec_control_id_AV1D_GET_BIT_DEPTH: aom_dec_control_id = 261;
pub const aom_dec_control_id_AV1D_GET_IMG_FORMAT: aom_dec_control_id = 262;
pub const aom_dec_control_id_AV1D_GET_TILE_SIZE: aom_dec_control_id = 263;
pub const aom_dec_control_id_AV1D_GET_TILE_COUNT: aom_dec_control_id = 264;
pub const aom_dec_control_id_AV1_SET_BYTE_ALIGNMENT: aom_dec_control_id = 265;
pub const aom_dec_control_id_AV1_INVERT_TILE_DECODE_ORDER: aom_dec_control_id = 266;
pub const aom_dec_control_id_AV1_SET_SKIP_LOOP_FILTER: aom_dec_control_id = 267;
pub const aom_dec_control_id_AV1_GET_ACCOUNTING: aom_dec_control_id = 268;
pub const aom_dec_control_id_AOMD_GET_LAST_QUANTIZER: aom_dec_control_id = 269;
pub const aom_dec_control_id_AV1_SET_DECODE_TILE_ROW: aom_dec_control_id = 270;
pub const aom_dec_control_id_AV1_SET_DECODE_TILE_COL: aom_dec_control_id = 271;
pub const aom_dec_control_id_AV1_SET_TILE_MODE: aom_dec_control_id = 272;
pub const aom_dec_control_id_AV1D_GET_FRAME_HEADER_INFO: aom_dec_control_id = 273;
pub const aom_dec_control_id_AV1D_GET_TILE_DATA: aom_dec_control_id = 274;
pub const aom_dec_control_id_AV1D_SET_EXT_REF_PTR: aom_dec_control_id = 275;
pub const aom_dec_control_id_AV1D_EXT_TILE_DEBUG: aom_dec_control_id = 276;
pub const aom_dec_control_id_AV1D_SET_ROW_MT: aom_dec_control_id = 277;
pub const aom_dec_control_id_AV1D_SET_IS_ANNEXB: aom_dec_control_id = 278;
pub const aom_dec_control_id_AV1D_SET_OPERATING_POINT: aom_dec_control_id = 279;
pub const aom_dec_control_id_AV1D_SET_OUTPUT_ALL_LAYERS: aom_dec_control_id = 280;
pub const aom_dec_control_id_AV1_SET_INSPECTION_CALLBACK: aom_dec_control_id = 281;
pub const aom_dec_control_id_AV1D_SET_SKIP_FILM_GRAIN: aom_dec_control_id = 282;
pub const aom_dec_control_id_AOMD_GET_FWD_KF_PRESENT: aom_dec_control_id = 283;
pub const aom_dec_control_id_AOMD_GET_FRAME_FLAGS: aom_dec_control_id = 284;
pub const aom_dec_control_id_AOMD_GET_ALTREF_PRESENT: aom_dec_control_id = 285;
pub const aom_dec_control_id_AOMD_GET_TILE_INFO: aom_dec_control_id = 286;
pub const aom_dec_control_id_AOMD_GET_SCREEN_CONTENT_TOOLS_INFO: aom_dec_control_id = 287;
pub const aom_dec_control_id_AOMD_GET_STILL_PICTURE: aom_dec_control_id = 288;
pub const aom_dec_control_id_AOMD_GET_SB_SIZE: aom_dec_control_id = 289;
pub const aom_dec_control_id_AOMD_GET_SHOW_EXISTING_FRAME_FLAG: aom_dec_control_id = 290;
pub const aom_dec_control_id_AOMD_GET_S_FRAME_INFO: aom_dec_control_id = 291;
pub const aom_dec_control_id_AOMD_GET_SHOW_FRAME_FLAG: aom_dec_control_id = 292;
pub const aom_dec_control_id_AOMD_GET_BASE_Q_IDX: aom_dec_control_id = 293;
pub const aom_dec_control_id_AOMD_GET_ORDER_HINT: aom_dec_control_id = 294;
pub const aom_dec_control_id_AV1D_GET_MI_INFO: aom_dec_control_id = 295;
pub const aom_dec_control_id_AOMD_SET_FRAME_SIZE_LIMIT: aom_dec_control_id = 296;
pub type aom_dec_control_id = c_uint;
pub type aom_codec_control_type_AOMD_GET_LAST_REF_UPDATES = *mut c_int;
pub type aom_codec_control_type_AOMD_GET_FRAME_CORRUPTED = *mut c_int;
pub type aom_codec_control_type_AOMD_GET_LAST_REF_USED = *mut c_int;
pub type aom_codec_control_type_AV1D_GET_FRAME_SIZE = *mut c_int;
pub type aom_codec_control_type_AV1D_GET_DISPLAY_SIZE = *mut c_int;
pub type aom_codec_control_type_AV1D_GET_BIT_DEPTH = *mut c_uint;
pub type aom_codec_control_type_AV1D_GET_IMG_FORMAT = *mut aom_img_fmt_t;
pub type aom_codec_control_type_AV1D_GET_TILE_SIZE = *mut c_uint;
pub type aom_codec_control_type_AV1D_GET_TILE_COUNT = *mut c_uint;
pub type aom_codec_control_type_AV1_INVERT_TILE_DECODE_ORDER = c_int;
pub type aom_codec_control_type_AV1_SET_SKIP_LOOP_FILTER = c_int;
pub type aom_codec_control_type_AV1_GET_ACCOUNTING = *mut *mut Accounting;
pub type aom_codec_control_type_AOMD_GET_LAST_QUANTIZER = *mut c_int;
pub type aom_codec_control_type_AV1_SET_DECODE_TILE_ROW = c_int;
pub type aom_codec_control_type_AV1_SET_DECODE_TILE_COL = c_int;
pub type aom_codec_control_type_AV1_SET_TILE_MODE = c_uint;
pub type aom_codec_control_type_AV1D_GET_FRAME_HEADER_INFO = *mut aom_tile_data;
pub type aom_codec_control_type_AV1D_GET_TILE_DATA = *mut aom_tile_data;
pub type aom_codec_control_type_AV1D_SET_EXT_REF_PTR = *mut av1_ext_ref_frame_t;
pub type aom_codec_control_type_AV1D_EXT_TILE_DEBUG = c_uint;
pub type aom_codec_control_type_AV1D_SET_ROW_MT = c_uint;
pub type aom_codec_control_type_AV1D_SET_IS_ANNEXB = c_uint;
pub type aom_codec_control_type_AV1D_SET_OPERATING_POINT = c_int;
pub type aom_codec_control_type_AV1D_SET_OUTPUT_ALL_LAYERS = c_int;
pub type aom_codec_control_type_AV1_SET_INSPECTION_CALLBACK = *mut aom_inspect_init;
pub type aom_codec_control_type_AV1D_SET_SKIP_FILM_GRAIN = c_int;
pub type aom_codec_control_type_AOMD_GET_FWD_KF_PRESENT = *mut c_int;
pub type aom_codec_control_type_AOMD_GET_FRAME_FLAGS = *mut c_int;
pub type aom_codec_control_type_AOMD_GET_ALTREF_PRESENT = *mut c_int;
pub type aom_codec_control_type_AOMD_GET_TILE_INFO = *mut aom_tile_info;
pub type aom_codec_control_type_AOMD_GET_SCREEN_CONTENT_TOOLS_INFO = *mut aom_screen_content_tools_info;
pub type aom_codec_control_type_AOMD_GET_STILL_PICTURE = *mut aom_still_picture_info;
pub type aom_codec_control_type_AOMD_GET_SB_SIZE = *mut aom_superblock_size_t;
pub type aom_codec_control_type_AOMD_GET_SHOW_EXISTING_FRAME_FLAG = *mut c_int;
pub type aom_codec_control_type_AOMD_GET_S_FRAME_INFO = *mut aom_s_frame_info;
pub type aom_codec_control_type_AOMD_GET_SHOW_FRAME_FLAG = *mut c_int;
pub type aom_codec_control_type_AOMD_GET_BASE_Q_IDX = *mut c_int;
pub type aom_codec_control_type_AOMD_GET_ORDER_HINT = *mut c_uint;
pub type aom_codec_control_type_AOMD_SET_FRAME_SIZE_LIMIT = c_uint;
