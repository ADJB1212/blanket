#![allow(dead_code, non_camel_case_types, non_upper_case_globals, non_snake_case, missing_debug_implementations)]

use std::ffi::{c_char, c_int, c_uint, c_void};
use std::mem::{align_of, offset_of, size_of};
use std::option::Option;

pub const X264_GPL: u32 = 1;
pub const X264_INTERLACED: u32 = 1;
pub const X264_BIT_DEPTH: u32 = 0;
pub const X264_CHROMA_FORMAT: u32 = 0;
pub const X264_REV: u32 = 3222;
pub const X264_REV_DIFF: u32 = 0;
pub const X264_VERSION: &[u8; 15] = b" r3222 b35605a\0";
pub const X264_POINTVER: &[u8; 19] = b"0.165.3222 b35605a\0";
pub const X264_BUILD: u32 = 165;
pub const X264_CPU_MMX: u32 = 1;
pub const X264_CPU_MMX2: u32 = 2;
pub const X264_CPU_MMXEXT: u32 = 2;
pub const X264_CPU_SSE: u32 = 4;
pub const X264_CPU_SSE2: u32 = 8;
pub const X264_CPU_LZCNT: u32 = 16;
pub const X264_CPU_SSE3: u32 = 32;
pub const X264_CPU_SSSE3: u32 = 64;
pub const X264_CPU_SSE4: u32 = 128;
pub const X264_CPU_SSE42: u32 = 256;
pub const X264_CPU_AVX: u32 = 512;
pub const X264_CPU_XOP: u32 = 1024;
pub const X264_CPU_FMA4: u32 = 2048;
pub const X264_CPU_FMA3: u32 = 4096;
pub const X264_CPU_BMI1: u32 = 8192;
pub const X264_CPU_BMI2: u32 = 16384;
pub const X264_CPU_AVX2: u32 = 32768;
pub const X264_CPU_AVX512: u32 = 65536;
pub const X264_CPU_CACHELINE_32: u32 = 131072;
pub const X264_CPU_CACHELINE_64: u32 = 262144;
pub const X264_CPU_SSE2_IS_SLOW: u32 = 524288;
pub const X264_CPU_SSE2_IS_FAST: u32 = 1048576;
pub const X264_CPU_SLOW_SHUFFLE: u32 = 2097152;
pub const X264_CPU_STACK_MOD4: u32 = 4194304;
pub const X264_CPU_SLOW_ATOM: u32 = 8388608;
pub const X264_CPU_SLOW_PSHUFB: u32 = 16777216;
pub const X264_CPU_SLOW_PALIGNR: u32 = 33554432;
pub const X264_CPU_ALTIVEC: u32 = 1;
pub const X264_CPU_ARMV6: u32 = 1;
pub const X264_CPU_NEON: u32 = 2;
pub const X264_CPU_FAST_NEON_MRC: u32 = 4;
pub const X264_CPU_ARMV8: u32 = 8;
pub const X264_CPU_SVE: u32 = 16;
pub const X264_CPU_SVE2: u32 = 32;
pub const X264_CPU_DOTPROD: u32 = 64;
pub const X264_CPU_I8MM: u32 = 128;
pub const X264_CPU_MSA: u32 = 1;
pub const X264_CPU_LSX: u32 = 1;
pub const X264_CPU_LASX: u32 = 2;
pub const X264_ANALYSE_I4x4: u32 = 1;
pub const X264_ANALYSE_I8x8: u32 = 2;
pub const X264_ANALYSE_PSUB16x16: u32 = 16;
pub const X264_ANALYSE_PSUB8x8: u32 = 32;
pub const X264_ANALYSE_BSUB16x16: u32 = 256;
pub const X264_DIRECT_PRED_NONE: u32 = 0;
pub const X264_DIRECT_PRED_SPATIAL: u32 = 1;
pub const X264_DIRECT_PRED_TEMPORAL: u32 = 2;
pub const X264_DIRECT_PRED_AUTO: u32 = 3;
pub const X264_ME_DIA: u32 = 0;
pub const X264_ME_HEX: u32 = 1;
pub const X264_ME_UMH: u32 = 2;
pub const X264_ME_ESA: u32 = 3;
pub const X264_ME_TESA: u32 = 4;
pub const X264_CQM_FLAT: u32 = 0;
pub const X264_CQM_JVT: u32 = 1;
pub const X264_CQM_CUSTOM: u32 = 2;
pub const X264_RC_CQP: u32 = 0;
pub const X264_RC_CRF: u32 = 1;
pub const X264_RC_ABR: u32 = 2;
pub const X264_QP_AUTO: u32 = 0;
pub const X264_AQ_NONE: u32 = 0;
pub const X264_AQ_VARIANCE: u32 = 1;
pub const X264_AQ_AUTOVARIANCE: u32 = 2;
pub const X264_AQ_AUTOVARIANCE_BIASED: u32 = 3;
pub const X264_B_ADAPT_NONE: u32 = 0;
pub const X264_B_ADAPT_FAST: u32 = 1;
pub const X264_B_ADAPT_TRELLIS: u32 = 2;
pub const X264_WEIGHTP_NONE: u32 = 0;
pub const X264_WEIGHTP_SIMPLE: u32 = 1;
pub const X264_WEIGHTP_SMART: u32 = 2;
pub const X264_B_PYRAMID_NONE: u32 = 0;
pub const X264_B_PYRAMID_STRICT: u32 = 1;
pub const X264_B_PYRAMID_NORMAL: u32 = 2;
pub const X264_KEYINT_MIN_AUTO: u32 = 0;
pub const X264_KEYINT_MAX_INFINITE: u32 = 1073741824;
pub const X264_AVCINTRA_FLAVOR_PANASONIC: u32 = 0;
pub const X264_AVCINTRA_FLAVOR_SONY: u32 = 1;
pub const X264_CSP_MASK: u32 = 255;
pub const X264_CSP_NONE: u32 = 0;
pub const X264_CSP_I400: u32 = 1;
pub const X264_CSP_I420: u32 = 2;
pub const X264_CSP_YV12: u32 = 3;
pub const X264_CSP_NV12: u32 = 4;
pub const X264_CSP_NV21: u32 = 5;
pub const X264_CSP_I422: u32 = 6;
pub const X264_CSP_YV16: u32 = 7;
pub const X264_CSP_NV16: u32 = 8;
pub const X264_CSP_YUYV: u32 = 9;
pub const X264_CSP_UYVY: u32 = 10;
pub const X264_CSP_V210: u32 = 11;
pub const X264_CSP_I444: u32 = 12;
pub const X264_CSP_YV24: u32 = 13;
pub const X264_CSP_BGR: u32 = 14;
pub const X264_CSP_BGRA: u32 = 15;
pub const X264_CSP_RGB: u32 = 16;
pub const X264_CSP_MAX: u32 = 17;
pub const X264_CSP_VFLIP: u32 = 4096;
pub const X264_CSP_HIGH_DEPTH: u32 = 8192;
pub const X264_TYPE_AUTO: u32 = 0;
pub const X264_TYPE_IDR: u32 = 1;
pub const X264_TYPE_I: u32 = 2;
pub const X264_TYPE_P: u32 = 3;
pub const X264_TYPE_BREF: u32 = 4;
pub const X264_TYPE_B: u32 = 5;
pub const X264_TYPE_KEYFRAME: u32 = 6;
pub const X264_LOG_NONE: i32 = -1;
pub const X264_LOG_ERROR: u32 = 0;
pub const X264_LOG_WARNING: u32 = 1;
pub const X264_LOG_INFO: u32 = 2;
pub const X264_LOG_DEBUG: u32 = 3;
pub const X264_THREADS_AUTO: u32 = 0;
pub const X264_SYNC_LOOKAHEAD_AUTO: i32 = -1;
pub const X264_NAL_HRD_NONE: u32 = 0;
pub const X264_NAL_HRD_VBR: u32 = 1;
pub const X264_NAL_HRD_CBR: u32 = 2;
pub const X264_PARAM_BAD_NAME: i32 = -1;
pub const X264_PARAM_BAD_VALUE: i32 = -2;
pub const X264_PARAM_ALLOC_FAILED: i32 = -3;
pub const X264_MBINFO_CONSTANT: u32 = 1;
pub type va_list = __builtin_va_list;
#[repr(C)]
#[derive(Debug)]
pub struct x264_t {
    _unused: [u8; 0],
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct x264_nal_t {
    pub i_ref_idc: c_int,
    pub i_type: c_int,
    pub b_long_startcode: c_int,
    pub i_first_mb: c_int,
    pub i_last_mb: c_int,
    pub i_payload: c_int,
    pub p_payload: *mut u8,
    pub i_padding: c_int,
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of x264_nal_t"][size_of::<x264_nal_t>() - 40usize];
    ["Alignment of x264_nal_t"][align_of::<x264_nal_t>() - 8usize];
    ["Offset of field: x264_nal_t::i_ref_idc"][offset_of!(x264_nal_t, i_ref_idc) - 0usize];
    ["Offset of field: x264_nal_t::i_type"][offset_of!(x264_nal_t, i_type) - 4usize];
    ["Offset of field: x264_nal_t::b_long_startcode"][offset_of!(x264_nal_t, b_long_startcode) - 8usize];
    ["Offset of field: x264_nal_t::i_first_mb"][offset_of!(x264_nal_t, i_first_mb) - 12usize];
    ["Offset of field: x264_nal_t::i_last_mb"][offset_of!(x264_nal_t, i_last_mb) - 16usize];
    ["Offset of field: x264_nal_t::i_payload"][offset_of!(x264_nal_t, i_payload) - 20usize];
    ["Offset of field: x264_nal_t::p_payload"][offset_of!(x264_nal_t, p_payload) - 24usize];
    ["Offset of field: x264_nal_t::i_padding"][offset_of!(x264_nal_t, i_padding) - 32usize];
};
unsafe extern "C" {
    pub static x264_direct_pred_names: [*const c_char; 5usize];
}
unsafe extern "C" {
    pub static x264_motion_est_names: [*const c_char; 6usize];
}
unsafe extern "C" {
    pub static x264_b_pyramid_names: [*const c_char; 4usize];
}
unsafe extern "C" {
    pub static x264_overscan_names: [*const c_char; 4usize];
}
unsafe extern "C" {
    pub static x264_vidformat_names: [*const c_char; 7usize];
}
unsafe extern "C" {
    pub static x264_fullrange_names: [*const c_char; 3usize];
}
unsafe extern "C" {
    pub static x264_colorprim_names: [*const c_char; 14usize];
}
unsafe extern "C" {
    pub static x264_transfer_names: [*const c_char; 20usize];
}
unsafe extern "C" {
    pub static x264_colmatrix_names: [*const c_char; 16usize];
}
unsafe extern "C" {
    pub static x264_nal_hrd_names: [*const c_char; 4usize];
}
unsafe extern "C" {
    pub static x264_avcintra_flavor_names: [*const c_char; 3usize];
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct x264_zone_t {
    pub i_start: c_int,
    pub i_end: c_int,
    pub b_force_qp: c_int,
    pub i_qp: c_int,
    pub f_bitrate_factor: f32,
    pub param: *mut x264_param_t,
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of x264_zone_t"][size_of::<x264_zone_t>() - 32usize];
    ["Alignment of x264_zone_t"][align_of::<x264_zone_t>() - 8usize];
    ["Offset of field: x264_zone_t::i_start"][offset_of!(x264_zone_t, i_start) - 0usize];
    ["Offset of field: x264_zone_t::i_end"][offset_of!(x264_zone_t, i_end) - 4usize];
    ["Offset of field: x264_zone_t::b_force_qp"][offset_of!(x264_zone_t, b_force_qp) - 8usize];
    ["Offset of field: x264_zone_t::i_qp"][offset_of!(x264_zone_t, i_qp) - 12usize];
    ["Offset of field: x264_zone_t::f_bitrate_factor"][offset_of!(x264_zone_t, f_bitrate_factor) - 16usize];
    ["Offset of field: x264_zone_t::param"][offset_of!(x264_zone_t, param) - 24usize];
};
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct x264_param_t {
    pub cpu: u32,
    pub i_threads: c_int,
    pub i_lookahead_threads: c_int,
    pub b_sliced_threads: c_int,
    pub b_deterministic: c_int,
    pub b_cpu_independent: c_int,
    pub i_sync_lookahead: c_int,
    pub i_width: c_int,
    pub i_height: c_int,
    pub i_csp: c_int,
    pub i_bitdepth: c_int,
    pub i_level_idc: c_int,
    pub i_frame_total: c_int,
    pub i_nal_hrd: c_int,
    pub vui: x264_param_t__bindgen_ty_1,
    pub i_frame_reference: c_int,
    pub i_dpb_size: c_int,
    pub i_keyint_max: c_int,
    pub i_keyint_min: c_int,
    pub i_scenecut_threshold: c_int,
    pub b_intra_refresh: c_int,
    pub i_bframe: c_int,
    pub i_bframe_adaptive: c_int,
    pub i_bframe_bias: c_int,
    pub i_bframe_pyramid: c_int,
    pub b_open_gop: c_int,
    pub b_bluray_compat: c_int,
    pub i_avcintra_class: c_int,
    pub i_avcintra_flavor: c_int,
    pub b_deblocking_filter: c_int,
    pub i_deblocking_filter_alphac0: c_int,
    pub i_deblocking_filter_beta: c_int,
    pub b_cabac: c_int,
    pub i_cabac_init_idc: c_int,
    pub b_interlaced: c_int,
    pub b_constrained_intra: c_int,
    pub i_cqm_preset: c_int,
    pub psz_cqm_file: *mut c_char,
    pub cqm_4iy: [u8; 16usize],
    pub cqm_4py: [u8; 16usize],
    pub cqm_4ic: [u8; 16usize],
    pub cqm_4pc: [u8; 16usize],
    pub cqm_8iy: [u8; 64usize],
    pub cqm_8py: [u8; 64usize],
    pub cqm_8ic: [u8; 64usize],
    pub cqm_8pc: [u8; 64usize],
    pub pf_log: Option<unsafe extern "C" fn(arg1: *mut c_void, i_level: c_int, psz: *const c_char, arg2: va_list)>,
    pub p_log_private: *mut c_void,
    pub i_log_level: c_int,
    pub b_full_recon: c_int,
    pub psz_dump_yuv: *mut c_char,
    pub analyse: x264_param_t__bindgen_ty_2,
    pub rc: x264_param_t__bindgen_ty_3,
    pub crop_rect: x264_param_t__bindgen_ty_4,
    pub i_frame_packing: c_int,
    pub mastering_display: x264_param_t__bindgen_ty_5,
    pub content_light_level: x264_param_t__bindgen_ty_6,
    pub i_alternative_transfer: c_int,
    pub b_aud: c_int,
    pub b_repeat_headers: c_int,
    pub b_annexb: c_int,
    pub i_sps_id: c_int,
    pub b_vfr_input: c_int,
    pub b_pulldown: c_int,
    pub i_fps_num: u32,
    pub i_fps_den: u32,
    pub i_timebase_num: u32,
    pub i_timebase_den: u32,
    pub b_tff: c_int,
    pub b_pic_struct: c_int,
    pub b_fake_interlaced: c_int,
    pub b_stitchable: c_int,
    pub b_opencl: c_int,
    pub i_opencl_device: c_int,
    pub opencl_device_id: *mut c_void,
    pub psz_clbin_file: *mut c_char,
    pub i_slice_max_size: c_int,
    pub i_slice_max_mbs: c_int,
    pub i_slice_min_mbs: c_int,
    pub i_slice_count: c_int,
    pub i_slice_count_max: c_int,
    pub param_free: Option<unsafe extern "C" fn(arg1: *mut c_void)>,
    pub nalu_process: Option<unsafe extern "C" fn(h: *mut x264_t, nal: *mut x264_nal_t, opaque: *mut c_void)>,
    pub opaque: *mut c_void,
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct x264_param_t__bindgen_ty_1 {
    pub i_sar_height: c_int,
    pub i_sar_width: c_int,
    pub i_overscan: c_int,
    pub i_vidformat: c_int,
    pub b_fullrange: c_int,
    pub i_colorprim: c_int,
    pub i_transfer: c_int,
    pub i_colmatrix: c_int,
    pub i_chroma_loc: c_int,
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of x264_param_t__bindgen_ty_1"][size_of::<x264_param_t__bindgen_ty_1>() - 36usize];
    ["Alignment of x264_param_t__bindgen_ty_1"][align_of::<x264_param_t__bindgen_ty_1>() - 4usize];
    ["Offset of field: x264_param_t__bindgen_ty_1::i_sar_height"][offset_of!(x264_param_t__bindgen_ty_1, i_sar_height) - 0usize];
    ["Offset of field: x264_param_t__bindgen_ty_1::i_sar_width"][offset_of!(x264_param_t__bindgen_ty_1, i_sar_width) - 4usize];
    ["Offset of field: x264_param_t__bindgen_ty_1::i_overscan"][offset_of!(x264_param_t__bindgen_ty_1, i_overscan) - 8usize];
    ["Offset of field: x264_param_t__bindgen_ty_1::i_vidformat"][offset_of!(x264_param_t__bindgen_ty_1, i_vidformat) - 12usize];
    ["Offset of field: x264_param_t__bindgen_ty_1::b_fullrange"][offset_of!(x264_param_t__bindgen_ty_1, b_fullrange) - 16usize];
    ["Offset of field: x264_param_t__bindgen_ty_1::i_colorprim"][offset_of!(x264_param_t__bindgen_ty_1, i_colorprim) - 20usize];
    ["Offset of field: x264_param_t__bindgen_ty_1::i_transfer"][offset_of!(x264_param_t__bindgen_ty_1, i_transfer) - 24usize];
    ["Offset of field: x264_param_t__bindgen_ty_1::i_colmatrix"][offset_of!(x264_param_t__bindgen_ty_1, i_colmatrix) - 28usize];
    ["Offset of field: x264_param_t__bindgen_ty_1::i_chroma_loc"][offset_of!(x264_param_t__bindgen_ty_1, i_chroma_loc) - 32usize];
};
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct x264_param_t__bindgen_ty_2 {
    pub intra: c_uint,
    pub inter: c_uint,
    pub b_transform_8x8: c_int,
    pub i_weighted_pred: c_int,
    pub b_weighted_bipred: c_int,
    pub i_direct_mv_pred: c_int,
    pub i_chroma_qp_offset: c_int,
    pub i_me_method: c_int,
    pub i_me_range: c_int,
    pub i_mv_range: c_int,
    pub i_mv_range_thread: c_int,
    pub i_subpel_refine: c_int,
    pub b_chroma_me: c_int,
    pub b_mixed_references: c_int,
    pub i_trellis: c_int,
    pub b_fast_pskip: c_int,
    pub b_dct_decimate: c_int,
    pub i_noise_reduction: c_int,
    pub f_psy_rd: f32,
    pub f_psy_trellis: f32,
    pub b_psy: c_int,
    pub b_mb_info: c_int,
    pub b_mb_info_update: c_int,
    pub i_luma_deadzone: [c_int; 2usize],
    pub b_psnr: c_int,
    pub b_ssim: c_int,
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of x264_param_t__bindgen_ty_2"][size_of::<x264_param_t__bindgen_ty_2>() - 108usize];
    ["Alignment of x264_param_t__bindgen_ty_2"][align_of::<x264_param_t__bindgen_ty_2>() - 4usize];
    ["Offset of field: x264_param_t__bindgen_ty_2::intra"][offset_of!(x264_param_t__bindgen_ty_2, intra) - 0usize];
    ["Offset of field: x264_param_t__bindgen_ty_2::inter"][offset_of!(x264_param_t__bindgen_ty_2, inter) - 4usize];
    ["Offset of field: x264_param_t__bindgen_ty_2::b_transform_8x8"][offset_of!(x264_param_t__bindgen_ty_2, b_transform_8x8) - 8usize];
    ["Offset of field: x264_param_t__bindgen_ty_2::i_weighted_pred"][offset_of!(x264_param_t__bindgen_ty_2, i_weighted_pred) - 12usize];
    ["Offset of field: x264_param_t__bindgen_ty_2::b_weighted_bipred"][offset_of!(x264_param_t__bindgen_ty_2, b_weighted_bipred) - 16usize];
    ["Offset of field: x264_param_t__bindgen_ty_2::i_direct_mv_pred"][offset_of!(x264_param_t__bindgen_ty_2, i_direct_mv_pred) - 20usize];
    ["Offset of field: x264_param_t__bindgen_ty_2::i_chroma_qp_offset"][offset_of!(x264_param_t__bindgen_ty_2, i_chroma_qp_offset) - 24usize];
    ["Offset of field: x264_param_t__bindgen_ty_2::i_me_method"][offset_of!(x264_param_t__bindgen_ty_2, i_me_method) - 28usize];
    ["Offset of field: x264_param_t__bindgen_ty_2::i_me_range"][offset_of!(x264_param_t__bindgen_ty_2, i_me_range) - 32usize];
    ["Offset of field: x264_param_t__bindgen_ty_2::i_mv_range"][offset_of!(x264_param_t__bindgen_ty_2, i_mv_range) - 36usize];
    ["Offset of field: x264_param_t__bindgen_ty_2::i_mv_range_thread"][offset_of!(x264_param_t__bindgen_ty_2, i_mv_range_thread) - 40usize];
    ["Offset of field: x264_param_t__bindgen_ty_2::i_subpel_refine"][offset_of!(x264_param_t__bindgen_ty_2, i_subpel_refine) - 44usize];
    ["Offset of field: x264_param_t__bindgen_ty_2::b_chroma_me"][offset_of!(x264_param_t__bindgen_ty_2, b_chroma_me) - 48usize];
    ["Offset of field: x264_param_t__bindgen_ty_2::b_mixed_references"][offset_of!(x264_param_t__bindgen_ty_2, b_mixed_references) - 52usize];
    ["Offset of field: x264_param_t__bindgen_ty_2::i_trellis"][offset_of!(x264_param_t__bindgen_ty_2, i_trellis) - 56usize];
    ["Offset of field: x264_param_t__bindgen_ty_2::b_fast_pskip"][offset_of!(x264_param_t__bindgen_ty_2, b_fast_pskip) - 60usize];
    ["Offset of field: x264_param_t__bindgen_ty_2::b_dct_decimate"][offset_of!(x264_param_t__bindgen_ty_2, b_dct_decimate) - 64usize];
    ["Offset of field: x264_param_t__bindgen_ty_2::i_noise_reduction"][offset_of!(x264_param_t__bindgen_ty_2, i_noise_reduction) - 68usize];
    ["Offset of field: x264_param_t__bindgen_ty_2::f_psy_rd"][offset_of!(x264_param_t__bindgen_ty_2, f_psy_rd) - 72usize];
    ["Offset of field: x264_param_t__bindgen_ty_2::f_psy_trellis"][offset_of!(x264_param_t__bindgen_ty_2, f_psy_trellis) - 76usize];
    ["Offset of field: x264_param_t__bindgen_ty_2::b_psy"][offset_of!(x264_param_t__bindgen_ty_2, b_psy) - 80usize];
    ["Offset of field: x264_param_t__bindgen_ty_2::b_mb_info"][offset_of!(x264_param_t__bindgen_ty_2, b_mb_info) - 84usize];
    ["Offset of field: x264_param_t__bindgen_ty_2::b_mb_info_update"][offset_of!(x264_param_t__bindgen_ty_2, b_mb_info_update) - 88usize];
    ["Offset of field: x264_param_t__bindgen_ty_2::i_luma_deadzone"][offset_of!(x264_param_t__bindgen_ty_2, i_luma_deadzone) - 92usize];
    ["Offset of field: x264_param_t__bindgen_ty_2::b_psnr"][offset_of!(x264_param_t__bindgen_ty_2, b_psnr) - 100usize];
    ["Offset of field: x264_param_t__bindgen_ty_2::b_ssim"][offset_of!(x264_param_t__bindgen_ty_2, b_ssim) - 104usize];
};
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct x264_param_t__bindgen_ty_3 {
    pub i_rc_method: c_int,
    pub i_qp_constant: c_int,
    pub i_qp_min: c_int,
    pub i_qp_max: c_int,
    pub i_qp_step: c_int,
    pub i_bitrate: c_int,
    pub f_rf_constant: f32,
    pub f_rf_constant_max: f32,
    pub f_rate_tolerance: f32,
    pub i_vbv_max_bitrate: c_int,
    pub i_vbv_buffer_size: c_int,
    pub f_vbv_buffer_init: f32,
    pub f_ip_factor: f32,
    pub f_pb_factor: f32,
    pub b_filler: c_int,
    pub i_aq_mode: c_int,
    pub f_aq_strength: f32,
    pub b_mb_tree: c_int,
    pub i_lookahead: c_int,
    pub b_stat_write: c_int,
    pub psz_stat_out: *mut c_char,
    pub b_stat_read: c_int,
    pub psz_stat_in: *mut c_char,
    pub f_qcompress: f32,
    pub f_qblur: f32,
    pub f_complexity_blur: f32,
    pub zones: *mut x264_zone_t,
    pub i_zones: c_int,
    pub psz_zones: *mut c_char,
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of x264_param_t__bindgen_ty_3"][size_of::<x264_param_t__bindgen_ty_3>() - 144usize];
    ["Alignment of x264_param_t__bindgen_ty_3"][align_of::<x264_param_t__bindgen_ty_3>() - 8usize];
    ["Offset of field: x264_param_t__bindgen_ty_3::i_rc_method"][offset_of!(x264_param_t__bindgen_ty_3, i_rc_method) - 0usize];
    ["Offset of field: x264_param_t__bindgen_ty_3::i_qp_constant"][offset_of!(x264_param_t__bindgen_ty_3, i_qp_constant) - 4usize];
    ["Offset of field: x264_param_t__bindgen_ty_3::i_qp_min"][offset_of!(x264_param_t__bindgen_ty_3, i_qp_min) - 8usize];
    ["Offset of field: x264_param_t__bindgen_ty_3::i_qp_max"][offset_of!(x264_param_t__bindgen_ty_3, i_qp_max) - 12usize];
    ["Offset of field: x264_param_t__bindgen_ty_3::i_qp_step"][offset_of!(x264_param_t__bindgen_ty_3, i_qp_step) - 16usize];
    ["Offset of field: x264_param_t__bindgen_ty_3::i_bitrate"][offset_of!(x264_param_t__bindgen_ty_3, i_bitrate) - 20usize];
    ["Offset of field: x264_param_t__bindgen_ty_3::f_rf_constant"][offset_of!(x264_param_t__bindgen_ty_3, f_rf_constant) - 24usize];
    ["Offset of field: x264_param_t__bindgen_ty_3::f_rf_constant_max"][offset_of!(x264_param_t__bindgen_ty_3, f_rf_constant_max) - 28usize];
    ["Offset of field: x264_param_t__bindgen_ty_3::f_rate_tolerance"][offset_of!(x264_param_t__bindgen_ty_3, f_rate_tolerance) - 32usize];
    ["Offset of field: x264_param_t__bindgen_ty_3::i_vbv_max_bitrate"][offset_of!(x264_param_t__bindgen_ty_3, i_vbv_max_bitrate) - 36usize];
    ["Offset of field: x264_param_t__bindgen_ty_3::i_vbv_buffer_size"][offset_of!(x264_param_t__bindgen_ty_3, i_vbv_buffer_size) - 40usize];
    ["Offset of field: x264_param_t__bindgen_ty_3::f_vbv_buffer_init"][offset_of!(x264_param_t__bindgen_ty_3, f_vbv_buffer_init) - 44usize];
    ["Offset of field: x264_param_t__bindgen_ty_3::f_ip_factor"][offset_of!(x264_param_t__bindgen_ty_3, f_ip_factor) - 48usize];
    ["Offset of field: x264_param_t__bindgen_ty_3::f_pb_factor"][offset_of!(x264_param_t__bindgen_ty_3, f_pb_factor) - 52usize];
    ["Offset of field: x264_param_t__bindgen_ty_3::b_filler"][offset_of!(x264_param_t__bindgen_ty_3, b_filler) - 56usize];
    ["Offset of field: x264_param_t__bindgen_ty_3::i_aq_mode"][offset_of!(x264_param_t__bindgen_ty_3, i_aq_mode) - 60usize];
    ["Offset of field: x264_param_t__bindgen_ty_3::f_aq_strength"][offset_of!(x264_param_t__bindgen_ty_3, f_aq_strength) - 64usize];
    ["Offset of field: x264_param_t__bindgen_ty_3::b_mb_tree"][offset_of!(x264_param_t__bindgen_ty_3, b_mb_tree) - 68usize];
    ["Offset of field: x264_param_t__bindgen_ty_3::i_lookahead"][offset_of!(x264_param_t__bindgen_ty_3, i_lookahead) - 72usize];
    ["Offset of field: x264_param_t__bindgen_ty_3::b_stat_write"][offset_of!(x264_param_t__bindgen_ty_3, b_stat_write) - 76usize];
    ["Offset of field: x264_param_t__bindgen_ty_3::psz_stat_out"][offset_of!(x264_param_t__bindgen_ty_3, psz_stat_out) - 80usize];
    ["Offset of field: x264_param_t__bindgen_ty_3::b_stat_read"][offset_of!(x264_param_t__bindgen_ty_3, b_stat_read) - 88usize];
    ["Offset of field: x264_param_t__bindgen_ty_3::psz_stat_in"][offset_of!(x264_param_t__bindgen_ty_3, psz_stat_in) - 96usize];
    ["Offset of field: x264_param_t__bindgen_ty_3::f_qcompress"][offset_of!(x264_param_t__bindgen_ty_3, f_qcompress) - 104usize];
    ["Offset of field: x264_param_t__bindgen_ty_3::f_qblur"][offset_of!(x264_param_t__bindgen_ty_3, f_qblur) - 108usize];
    ["Offset of field: x264_param_t__bindgen_ty_3::f_complexity_blur"][offset_of!(x264_param_t__bindgen_ty_3, f_complexity_blur) - 112usize];
    ["Offset of field: x264_param_t__bindgen_ty_3::zones"][offset_of!(x264_param_t__bindgen_ty_3, zones) - 120usize];
    ["Offset of field: x264_param_t__bindgen_ty_3::i_zones"][offset_of!(x264_param_t__bindgen_ty_3, i_zones) - 128usize];
    ["Offset of field: x264_param_t__bindgen_ty_3::psz_zones"][offset_of!(x264_param_t__bindgen_ty_3, psz_zones) - 136usize];
};
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct x264_param_t__bindgen_ty_4 {
    pub i_left: c_int,
    pub i_top: c_int,
    pub i_right: c_int,
    pub i_bottom: c_int,
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of x264_param_t__bindgen_ty_4"][size_of::<x264_param_t__bindgen_ty_4>() - 16usize];
    ["Alignment of x264_param_t__bindgen_ty_4"][align_of::<x264_param_t__bindgen_ty_4>() - 4usize];
    ["Offset of field: x264_param_t__bindgen_ty_4::i_left"][offset_of!(x264_param_t__bindgen_ty_4, i_left) - 0usize];
    ["Offset of field: x264_param_t__bindgen_ty_4::i_top"][offset_of!(x264_param_t__bindgen_ty_4, i_top) - 4usize];
    ["Offset of field: x264_param_t__bindgen_ty_4::i_right"][offset_of!(x264_param_t__bindgen_ty_4, i_right) - 8usize];
    ["Offset of field: x264_param_t__bindgen_ty_4::i_bottom"][offset_of!(x264_param_t__bindgen_ty_4, i_bottom) - 12usize];
};
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct x264_param_t__bindgen_ty_5 {
    pub b_mastering_display: c_int,
    pub i_green_x: c_int,
    pub i_green_y: c_int,
    pub i_blue_x: c_int,
    pub i_blue_y: c_int,
    pub i_red_x: c_int,
    pub i_red_y: c_int,
    pub i_white_x: c_int,
    pub i_white_y: c_int,
    pub i_display_max: i64,
    pub i_display_min: i64,
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of x264_param_t__bindgen_ty_5"][size_of::<x264_param_t__bindgen_ty_5>() - 56usize];
    ["Alignment of x264_param_t__bindgen_ty_5"][align_of::<x264_param_t__bindgen_ty_5>() - 8usize];
    ["Offset of field: x264_param_t__bindgen_ty_5::b_mastering_display"][offset_of!(x264_param_t__bindgen_ty_5, b_mastering_display) - 0usize];
    ["Offset of field: x264_param_t__bindgen_ty_5::i_green_x"][offset_of!(x264_param_t__bindgen_ty_5, i_green_x) - 4usize];
    ["Offset of field: x264_param_t__bindgen_ty_5::i_green_y"][offset_of!(x264_param_t__bindgen_ty_5, i_green_y) - 8usize];
    ["Offset of field: x264_param_t__bindgen_ty_5::i_blue_x"][offset_of!(x264_param_t__bindgen_ty_5, i_blue_x) - 12usize];
    ["Offset of field: x264_param_t__bindgen_ty_5::i_blue_y"][offset_of!(x264_param_t__bindgen_ty_5, i_blue_y) - 16usize];
    ["Offset of field: x264_param_t__bindgen_ty_5::i_red_x"][offset_of!(x264_param_t__bindgen_ty_5, i_red_x) - 20usize];
    ["Offset of field: x264_param_t__bindgen_ty_5::i_red_y"][offset_of!(x264_param_t__bindgen_ty_5, i_red_y) - 24usize];
    ["Offset of field: x264_param_t__bindgen_ty_5::i_white_x"][offset_of!(x264_param_t__bindgen_ty_5, i_white_x) - 28usize];
    ["Offset of field: x264_param_t__bindgen_ty_5::i_white_y"][offset_of!(x264_param_t__bindgen_ty_5, i_white_y) - 32usize];
    ["Offset of field: x264_param_t__bindgen_ty_5::i_display_max"][offset_of!(x264_param_t__bindgen_ty_5, i_display_max) - 40usize];
    ["Offset of field: x264_param_t__bindgen_ty_5::i_display_min"][offset_of!(x264_param_t__bindgen_ty_5, i_display_min) - 48usize];
};
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct x264_param_t__bindgen_ty_6 {
    pub b_cll: c_int,
    pub i_max_cll: c_int,
    pub i_max_fall: c_int,
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of x264_param_t__bindgen_ty_6"][size_of::<x264_param_t__bindgen_ty_6>() - 12usize];
    ["Alignment of x264_param_t__bindgen_ty_6"][align_of::<x264_param_t__bindgen_ty_6>() - 4usize];
    ["Offset of field: x264_param_t__bindgen_ty_6::b_cll"][offset_of!(x264_param_t__bindgen_ty_6, b_cll) - 0usize];
    ["Offset of field: x264_param_t__bindgen_ty_6::i_max_cll"][offset_of!(x264_param_t__bindgen_ty_6, i_max_cll) - 4usize];
    ["Offset of field: x264_param_t__bindgen_ty_6::i_max_fall"][offset_of!(x264_param_t__bindgen_ty_6, i_max_fall) - 8usize];
};
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of x264_param_t"][size_of::<x264_param_t>() - 1024usize];
    ["Alignment of x264_param_t"][align_of::<x264_param_t>() - 8usize];
    ["Offset of field: x264_param_t::cpu"][offset_of!(x264_param_t, cpu) - 0usize];
    ["Offset of field: x264_param_t::i_threads"][offset_of!(x264_param_t, i_threads) - 4usize];
    ["Offset of field: x264_param_t::i_lookahead_threads"][offset_of!(x264_param_t, i_lookahead_threads) - 8usize];
    ["Offset of field: x264_param_t::b_sliced_threads"][offset_of!(x264_param_t, b_sliced_threads) - 12usize];
    ["Offset of field: x264_param_t::b_deterministic"][offset_of!(x264_param_t, b_deterministic) - 16usize];
    ["Offset of field: x264_param_t::b_cpu_independent"][offset_of!(x264_param_t, b_cpu_independent) - 20usize];
    ["Offset of field: x264_param_t::i_sync_lookahead"][offset_of!(x264_param_t, i_sync_lookahead) - 24usize];
    ["Offset of field: x264_param_t::i_width"][offset_of!(x264_param_t, i_width) - 28usize];
    ["Offset of field: x264_param_t::i_height"][offset_of!(x264_param_t, i_height) - 32usize];
    ["Offset of field: x264_param_t::i_csp"][offset_of!(x264_param_t, i_csp) - 36usize];
    ["Offset of field: x264_param_t::i_bitdepth"][offset_of!(x264_param_t, i_bitdepth) - 40usize];
    ["Offset of field: x264_param_t::i_level_idc"][offset_of!(x264_param_t, i_level_idc) - 44usize];
    ["Offset of field: x264_param_t::i_frame_total"][offset_of!(x264_param_t, i_frame_total) - 48usize];
    ["Offset of field: x264_param_t::i_nal_hrd"][offset_of!(x264_param_t, i_nal_hrd) - 52usize];
    ["Offset of field: x264_param_t::vui"][offset_of!(x264_param_t, vui) - 56usize];
    ["Offset of field: x264_param_t::i_frame_reference"][offset_of!(x264_param_t, i_frame_reference) - 92usize];
    ["Offset of field: x264_param_t::i_dpb_size"][offset_of!(x264_param_t, i_dpb_size) - 96usize];
    ["Offset of field: x264_param_t::i_keyint_max"][offset_of!(x264_param_t, i_keyint_max) - 100usize];
    ["Offset of field: x264_param_t::i_keyint_min"][offset_of!(x264_param_t, i_keyint_min) - 104usize];
    ["Offset of field: x264_param_t::i_scenecut_threshold"][offset_of!(x264_param_t, i_scenecut_threshold) - 108usize];
    ["Offset of field: x264_param_t::b_intra_refresh"][offset_of!(x264_param_t, b_intra_refresh) - 112usize];
    ["Offset of field: x264_param_t::i_bframe"][offset_of!(x264_param_t, i_bframe) - 116usize];
    ["Offset of field: x264_param_t::i_bframe_adaptive"][offset_of!(x264_param_t, i_bframe_adaptive) - 120usize];
    ["Offset of field: x264_param_t::i_bframe_bias"][offset_of!(x264_param_t, i_bframe_bias) - 124usize];
    ["Offset of field: x264_param_t::i_bframe_pyramid"][offset_of!(x264_param_t, i_bframe_pyramid) - 128usize];
    ["Offset of field: x264_param_t::b_open_gop"][offset_of!(x264_param_t, b_open_gop) - 132usize];
    ["Offset of field: x264_param_t::b_bluray_compat"][offset_of!(x264_param_t, b_bluray_compat) - 136usize];
    ["Offset of field: x264_param_t::i_avcintra_class"][offset_of!(x264_param_t, i_avcintra_class) - 140usize];
    ["Offset of field: x264_param_t::i_avcintra_flavor"][offset_of!(x264_param_t, i_avcintra_flavor) - 144usize];
    ["Offset of field: x264_param_t::b_deblocking_filter"][offset_of!(x264_param_t, b_deblocking_filter) - 148usize];
    ["Offset of field: x264_param_t::i_deblocking_filter_alphac0"][offset_of!(x264_param_t, i_deblocking_filter_alphac0) - 152usize];
    ["Offset of field: x264_param_t::i_deblocking_filter_beta"][offset_of!(x264_param_t, i_deblocking_filter_beta) - 156usize];
    ["Offset of field: x264_param_t::b_cabac"][offset_of!(x264_param_t, b_cabac) - 160usize];
    ["Offset of field: x264_param_t::i_cabac_init_idc"][offset_of!(x264_param_t, i_cabac_init_idc) - 164usize];
    ["Offset of field: x264_param_t::b_interlaced"][offset_of!(x264_param_t, b_interlaced) - 168usize];
    ["Offset of field: x264_param_t::b_constrained_intra"][offset_of!(x264_param_t, b_constrained_intra) - 172usize];
    ["Offset of field: x264_param_t::i_cqm_preset"][offset_of!(x264_param_t, i_cqm_preset) - 176usize];
    ["Offset of field: x264_param_t::psz_cqm_file"][offset_of!(x264_param_t, psz_cqm_file) - 184usize];
    ["Offset of field: x264_param_t::cqm_4iy"][offset_of!(x264_param_t, cqm_4iy) - 192usize];
    ["Offset of field: x264_param_t::cqm_4py"][offset_of!(x264_param_t, cqm_4py) - 208usize];
    ["Offset of field: x264_param_t::cqm_4ic"][offset_of!(x264_param_t, cqm_4ic) - 224usize];
    ["Offset of field: x264_param_t::cqm_4pc"][offset_of!(x264_param_t, cqm_4pc) - 240usize];
    ["Offset of field: x264_param_t::cqm_8iy"][offset_of!(x264_param_t, cqm_8iy) - 256usize];
    ["Offset of field: x264_param_t::cqm_8py"][offset_of!(x264_param_t, cqm_8py) - 320usize];
    ["Offset of field: x264_param_t::cqm_8ic"][offset_of!(x264_param_t, cqm_8ic) - 384usize];
    ["Offset of field: x264_param_t::cqm_8pc"][offset_of!(x264_param_t, cqm_8pc) - 448usize];
    ["Offset of field: x264_param_t::pf_log"][offset_of!(x264_param_t, pf_log) - 512usize];
    ["Offset of field: x264_param_t::p_log_private"][offset_of!(x264_param_t, p_log_private) - 520usize];
    ["Offset of field: x264_param_t::i_log_level"][offset_of!(x264_param_t, i_log_level) - 528usize];
    ["Offset of field: x264_param_t::b_full_recon"][offset_of!(x264_param_t, b_full_recon) - 532usize];
    ["Offset of field: x264_param_t::psz_dump_yuv"][offset_of!(x264_param_t, psz_dump_yuv) - 536usize];
    ["Offset of field: x264_param_t::analyse"][offset_of!(x264_param_t, analyse) - 544usize];
    ["Offset of field: x264_param_t::rc"][offset_of!(x264_param_t, rc) - 656usize];
    ["Offset of field: x264_param_t::crop_rect"][offset_of!(x264_param_t, crop_rect) - 800usize];
    ["Offset of field: x264_param_t::i_frame_packing"][offset_of!(x264_param_t, i_frame_packing) - 816usize];
    ["Offset of field: x264_param_t::mastering_display"][offset_of!(x264_param_t, mastering_display) - 824usize];
    ["Offset of field: x264_param_t::content_light_level"][offset_of!(x264_param_t, content_light_level) - 880usize];
    ["Offset of field: x264_param_t::i_alternative_transfer"][offset_of!(x264_param_t, i_alternative_transfer) - 892usize];
    ["Offset of field: x264_param_t::b_aud"][offset_of!(x264_param_t, b_aud) - 896usize];
    ["Offset of field: x264_param_t::b_repeat_headers"][offset_of!(x264_param_t, b_repeat_headers) - 900usize];
    ["Offset of field: x264_param_t::b_annexb"][offset_of!(x264_param_t, b_annexb) - 904usize];
    ["Offset of field: x264_param_t::i_sps_id"][offset_of!(x264_param_t, i_sps_id) - 908usize];
    ["Offset of field: x264_param_t::b_vfr_input"][offset_of!(x264_param_t, b_vfr_input) - 912usize];
    ["Offset of field: x264_param_t::b_pulldown"][offset_of!(x264_param_t, b_pulldown) - 916usize];
    ["Offset of field: x264_param_t::i_fps_num"][offset_of!(x264_param_t, i_fps_num) - 920usize];
    ["Offset of field: x264_param_t::i_fps_den"][offset_of!(x264_param_t, i_fps_den) - 924usize];
    ["Offset of field: x264_param_t::i_timebase_num"][offset_of!(x264_param_t, i_timebase_num) - 928usize];
    ["Offset of field: x264_param_t::i_timebase_den"][offset_of!(x264_param_t, i_timebase_den) - 932usize];
    ["Offset of field: x264_param_t::b_tff"][offset_of!(x264_param_t, b_tff) - 936usize];
    ["Offset of field: x264_param_t::b_pic_struct"][offset_of!(x264_param_t, b_pic_struct) - 940usize];
    ["Offset of field: x264_param_t::b_fake_interlaced"][offset_of!(x264_param_t, b_fake_interlaced) - 944usize];
    ["Offset of field: x264_param_t::b_stitchable"][offset_of!(x264_param_t, b_stitchable) - 948usize];
    ["Offset of field: x264_param_t::b_opencl"][offset_of!(x264_param_t, b_opencl) - 952usize];
    ["Offset of field: x264_param_t::i_opencl_device"][offset_of!(x264_param_t, i_opencl_device) - 956usize];
    ["Offset of field: x264_param_t::opencl_device_id"][offset_of!(x264_param_t, opencl_device_id) - 960usize];
    ["Offset of field: x264_param_t::psz_clbin_file"][offset_of!(x264_param_t, psz_clbin_file) - 968usize];
    ["Offset of field: x264_param_t::i_slice_max_size"][offset_of!(x264_param_t, i_slice_max_size) - 976usize];
    ["Offset of field: x264_param_t::i_slice_max_mbs"][offset_of!(x264_param_t, i_slice_max_mbs) - 980usize];
    ["Offset of field: x264_param_t::i_slice_min_mbs"][offset_of!(x264_param_t, i_slice_min_mbs) - 984usize];
    ["Offset of field: x264_param_t::i_slice_count"][offset_of!(x264_param_t, i_slice_count) - 988usize];
    ["Offset of field: x264_param_t::i_slice_count_max"][offset_of!(x264_param_t, i_slice_count_max) - 992usize];
    ["Offset of field: x264_param_t::param_free"][offset_of!(x264_param_t, param_free) - 1000usize];
    ["Offset of field: x264_param_t::nalu_process"][offset_of!(x264_param_t, nalu_process) - 1008usize];
    ["Offset of field: x264_param_t::opaque"][offset_of!(x264_param_t, opaque) - 1016usize];
};
unsafe extern "C" {
    pub fn x264_nal_encode(h: *mut x264_t, dst: *mut u8, nal: *mut x264_nal_t);
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct x264_level_t {
    pub level_idc: u8,
    pub mbps: i32,
    pub frame_size: i32,
    pub dpb: i32,
    pub bitrate: i32,
    pub cpb: i32,
    pub mv_range: u16,
    pub mvs_per_2mb: u8,
    pub slice_rate: u8,
    pub mincr: u8,
    pub bipred8x8: u8,
    pub direct8x8: u8,
    pub frame_only: u8,
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of x264_level_t"][size_of::<x264_level_t>() - 32usize];
    ["Alignment of x264_level_t"][align_of::<x264_level_t>() - 4usize];
    ["Offset of field: x264_level_t::level_idc"][offset_of!(x264_level_t, level_idc) - 0usize];
    ["Offset of field: x264_level_t::mbps"][offset_of!(x264_level_t, mbps) - 4usize];
    ["Offset of field: x264_level_t::frame_size"][offset_of!(x264_level_t, frame_size) - 8usize];
    ["Offset of field: x264_level_t::dpb"][offset_of!(x264_level_t, dpb) - 12usize];
    ["Offset of field: x264_level_t::bitrate"][offset_of!(x264_level_t, bitrate) - 16usize];
    ["Offset of field: x264_level_t::cpb"][offset_of!(x264_level_t, cpb) - 20usize];
    ["Offset of field: x264_level_t::mv_range"][offset_of!(x264_level_t, mv_range) - 24usize];
    ["Offset of field: x264_level_t::mvs_per_2mb"][offset_of!(x264_level_t, mvs_per_2mb) - 26usize];
    ["Offset of field: x264_level_t::slice_rate"][offset_of!(x264_level_t, slice_rate) - 27usize];
    ["Offset of field: x264_level_t::mincr"][offset_of!(x264_level_t, mincr) - 28usize];
    ["Offset of field: x264_level_t::bipred8x8"][offset_of!(x264_level_t, bipred8x8) - 29usize];
    ["Offset of field: x264_level_t::direct8x8"][offset_of!(x264_level_t, direct8x8) - 30usize];
    ["Offset of field: x264_level_t::frame_only"][offset_of!(x264_level_t, frame_only) - 31usize];
};
unsafe extern "C" {
    pub static x264_levels: [x264_level_t; 0usize];
}
unsafe extern "C" {
    pub fn x264_param_default(arg1: *mut x264_param_t);
}
unsafe extern "C" {
    pub fn x264_param_parse(arg1: *mut x264_param_t, name: *const c_char, value: *const c_char) -> c_int;
}
unsafe extern "C" {
    pub fn x264_param_cleanup(param: *mut x264_param_t);
}
unsafe extern "C" {
    pub static x264_preset_names: [*const c_char; 11usize];
}
unsafe extern "C" {
    pub static x264_tune_names: [*const c_char; 9usize];
}
unsafe extern "C" {
    pub fn x264_param_default_preset(arg1: *mut x264_param_t, preset: *const c_char, tune: *const c_char) -> c_int;
}
unsafe extern "C" {
    pub fn x264_param_apply_fastfirstpass(arg1: *mut x264_param_t);
}
unsafe extern "C" {
    pub static x264_profile_names: [*const c_char; 7usize];
}
unsafe extern "C" {
    pub fn x264_param_apply_profile(arg1: *mut x264_param_t, profile: *const c_char) -> c_int;
}
unsafe extern "C" {
    pub static x264_chroma_format: c_int;
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct x264_hrd_t {
    pub cpb_initial_arrival_time: f64,
    pub cpb_final_arrival_time: f64,
    pub cpb_removal_time: f64,
    pub dpb_output_time: f64,
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of x264_hrd_t"][size_of::<x264_hrd_t>() - 32usize];
    ["Alignment of x264_hrd_t"][align_of::<x264_hrd_t>() - 8usize];
    ["Offset of field: x264_hrd_t::cpb_initial_arrival_time"][offset_of!(x264_hrd_t, cpb_initial_arrival_time) - 0usize];
    ["Offset of field: x264_hrd_t::cpb_final_arrival_time"][offset_of!(x264_hrd_t, cpb_final_arrival_time) - 8usize];
    ["Offset of field: x264_hrd_t::cpb_removal_time"][offset_of!(x264_hrd_t, cpb_removal_time) - 16usize];
    ["Offset of field: x264_hrd_t::dpb_output_time"][offset_of!(x264_hrd_t, dpb_output_time) - 24usize];
};
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct x264_sei_payload_t {
    pub payload_size: c_int,
    pub payload_type: c_int,
    pub payload: *mut u8,
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of x264_sei_payload_t"][size_of::<x264_sei_payload_t>() - 16usize];
    ["Alignment of x264_sei_payload_t"][align_of::<x264_sei_payload_t>() - 8usize];
    ["Offset of field: x264_sei_payload_t::payload_size"][offset_of!(x264_sei_payload_t, payload_size) - 0usize];
    ["Offset of field: x264_sei_payload_t::payload_type"][offset_of!(x264_sei_payload_t, payload_type) - 4usize];
    ["Offset of field: x264_sei_payload_t::payload"][offset_of!(x264_sei_payload_t, payload) - 8usize];
};
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct x264_sei_t {
    pub num_payloads: c_int,
    pub payloads: *mut x264_sei_payload_t,
    pub sei_free: Option<unsafe extern "C" fn(arg1: *mut c_void)>,
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of x264_sei_t"][size_of::<x264_sei_t>() - 24usize];
    ["Alignment of x264_sei_t"][align_of::<x264_sei_t>() - 8usize];
    ["Offset of field: x264_sei_t::num_payloads"][offset_of!(x264_sei_t, num_payloads) - 0usize];
    ["Offset of field: x264_sei_t::payloads"][offset_of!(x264_sei_t, payloads) - 8usize];
    ["Offset of field: x264_sei_t::sei_free"][offset_of!(x264_sei_t, sei_free) - 16usize];
};
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct x264_image_t {
    pub i_csp: c_int,
    pub i_plane: c_int,
    pub i_stride: [c_int; 4usize],
    pub plane: [*mut u8; 4usize],
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of x264_image_t"][size_of::<x264_image_t>() - 56usize];
    ["Alignment of x264_image_t"][align_of::<x264_image_t>() - 8usize];
    ["Offset of field: x264_image_t::i_csp"][offset_of!(x264_image_t, i_csp) - 0usize];
    ["Offset of field: x264_image_t::i_plane"][offset_of!(x264_image_t, i_plane) - 4usize];
    ["Offset of field: x264_image_t::i_stride"][offset_of!(x264_image_t, i_stride) - 8usize];
    ["Offset of field: x264_image_t::plane"][offset_of!(x264_image_t, plane) - 24usize];
};
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct x264_image_properties_t {
    pub quant_offsets: *mut f32,
    pub quant_offsets_free: Option<unsafe extern "C" fn(arg1: *mut c_void)>,
    pub mb_info: *mut u8,
    pub mb_info_free: Option<unsafe extern "C" fn(arg1: *mut c_void)>,
    pub f_ssim: f64,
    pub f_psnr_avg: f64,
    pub f_psnr: [f64; 3usize],
    pub f_crf_avg: f64,
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of x264_image_properties_t"][size_of::<x264_image_properties_t>() - 80usize];
    ["Alignment of x264_image_properties_t"][align_of::<x264_image_properties_t>() - 8usize];
    ["Offset of field: x264_image_properties_t::quant_offsets"][offset_of!(x264_image_properties_t, quant_offsets) - 0usize];
    ["Offset of field: x264_image_properties_t::quant_offsets_free"][offset_of!(x264_image_properties_t, quant_offsets_free) - 8usize];
    ["Offset of field: x264_image_properties_t::mb_info"][offset_of!(x264_image_properties_t, mb_info) - 16usize];
    ["Offset of field: x264_image_properties_t::mb_info_free"][offset_of!(x264_image_properties_t, mb_info_free) - 24usize];
    ["Offset of field: x264_image_properties_t::f_ssim"][offset_of!(x264_image_properties_t, f_ssim) - 32usize];
    ["Offset of field: x264_image_properties_t::f_psnr_avg"][offset_of!(x264_image_properties_t, f_psnr_avg) - 40usize];
    ["Offset of field: x264_image_properties_t::f_psnr"][offset_of!(x264_image_properties_t, f_psnr) - 48usize];
    ["Offset of field: x264_image_properties_t::f_crf_avg"][offset_of!(x264_image_properties_t, f_crf_avg) - 72usize];
};
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct x264_picture_t {
    pub i_type: c_int,
    pub i_qpplus1: c_int,
    pub i_pic_struct: c_int,
    pub b_keyframe: c_int,
    pub i_pts: i64,
    pub i_dts: i64,
    pub param: *mut x264_param_t,
    pub img: x264_image_t,
    pub prop: x264_image_properties_t,
    pub hrd_timing: x264_hrd_t,
    pub extra_sei: x264_sei_t,
    pub opaque: *mut c_void,
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of x264_picture_t"][size_of::<x264_picture_t>() - 240usize];
    ["Alignment of x264_picture_t"][align_of::<x264_picture_t>() - 8usize];
    ["Offset of field: x264_picture_t::i_type"][offset_of!(x264_picture_t, i_type) - 0usize];
    ["Offset of field: x264_picture_t::i_qpplus1"][offset_of!(x264_picture_t, i_qpplus1) - 4usize];
    ["Offset of field: x264_picture_t::i_pic_struct"][offset_of!(x264_picture_t, i_pic_struct) - 8usize];
    ["Offset of field: x264_picture_t::b_keyframe"][offset_of!(x264_picture_t, b_keyframe) - 12usize];
    ["Offset of field: x264_picture_t::i_pts"][offset_of!(x264_picture_t, i_pts) - 16usize];
    ["Offset of field: x264_picture_t::i_dts"][offset_of!(x264_picture_t, i_dts) - 24usize];
    ["Offset of field: x264_picture_t::param"][offset_of!(x264_picture_t, param) - 32usize];
    ["Offset of field: x264_picture_t::img"][offset_of!(x264_picture_t, img) - 40usize];
    ["Offset of field: x264_picture_t::prop"][offset_of!(x264_picture_t, prop) - 96usize];
    ["Offset of field: x264_picture_t::hrd_timing"][offset_of!(x264_picture_t, hrd_timing) - 176usize];
    ["Offset of field: x264_picture_t::extra_sei"][offset_of!(x264_picture_t, extra_sei) - 208usize];
    ["Offset of field: x264_picture_t::opaque"][offset_of!(x264_picture_t, opaque) - 232usize];
};
unsafe extern "C" {
    pub fn x264_picture_init(pic: *mut x264_picture_t);
}
unsafe extern "C" {
    pub fn x264_picture_alloc(pic: *mut x264_picture_t, i_csp: c_int, i_width: c_int, i_height: c_int) -> c_int;
}
unsafe extern "C" {
    pub fn x264_picture_clean(pic: *mut x264_picture_t);
}
unsafe extern "C" {
    pub fn x264_encoder_open_165(arg1: *mut x264_param_t) -> *mut x264_t;
}
unsafe extern "C" {
    pub fn x264_encoder_reconfig(arg1: *mut x264_t, arg2: *mut x264_param_t) -> c_int;
}
unsafe extern "C" {
    pub fn x264_encoder_parameters(arg1: *mut x264_t, arg2: *mut x264_param_t);
}
unsafe extern "C" {
    pub fn x264_encoder_headers(arg1: *mut x264_t, pp_nal: *mut *mut x264_nal_t, pi_nal: *mut c_int) -> c_int;
}
unsafe extern "C" {
    pub fn x264_encoder_encode(
        arg1: *mut x264_t, pp_nal: *mut *mut x264_nal_t, pi_nal: *mut c_int, pic_in: *mut x264_picture_t, pic_out: *mut x264_picture_t,
    ) -> c_int;
}
unsafe extern "C" {
    pub fn x264_encoder_close(arg1: *mut x264_t);
}
unsafe extern "C" {
    pub fn x264_encoder_delayed_frames(arg1: *mut x264_t) -> c_int;
}
unsafe extern "C" {
    pub fn x264_encoder_maximum_delayed_frames(arg1: *mut x264_t) -> c_int;
}
unsafe extern "C" {
    pub fn x264_encoder_intra_refresh(arg1: *mut x264_t);
}
unsafe extern "C" {
    pub fn x264_encoder_invalidate_reference(arg1: *mut x264_t, pts: i64) -> c_int;
}
pub type __builtin_va_list = *mut c_char;
