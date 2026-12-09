#![allow(dead_code, non_camel_case_types, non_upper_case_globals, non_snake_case, missing_debug_implementations)]

use std::ffi::{c_char, c_int, c_longlong, c_short, c_uchar, c_uint, c_void};
use std::mem::{align_of, offset_of, size_of};
use std::option::Option;

pub const X265_BUILD: u32 = 217;
pub const X265_MAX_STRING_SIZE: u32 = 256;
pub const X265_LOOKAHEAD_MAX: u32 = 250;
pub const X265_CPU_MMX: u32 = 1;
pub const X265_CPU_MMX2: u32 = 2;
pub const X265_CPU_MMXEXT: u32 = 2;
pub const X265_CPU_SSE: u32 = 4;
pub const X265_CPU_SSE2: u32 = 8;
pub const X265_CPU_LZCNT: u32 = 16;
pub const X265_CPU_SSE3: u32 = 32;
pub const X265_CPU_SSSE3: u32 = 64;
pub const X265_CPU_SSE4: u32 = 128;
pub const X265_CPU_SSE42: u32 = 256;
pub const X265_CPU_AVX: u32 = 512;
pub const X265_CPU_XOP: u32 = 1024;
pub const X265_CPU_FMA4: u32 = 2048;
pub const X265_CPU_FMA3: u32 = 4096;
pub const X265_CPU_BMI1: u32 = 8192;
pub const X265_CPU_BMI2: u32 = 16384;
pub const X265_CPU_AVX2: u32 = 32768;
pub const X265_CPU_AVX512: u32 = 65536;
pub const X265_CPU_CACHELINE_32: u32 = 131072;
pub const X265_CPU_CACHELINE_64: u32 = 262144;
pub const X265_CPU_SSE2_IS_SLOW: u32 = 524288;
pub const X265_CPU_SSE2_IS_FAST: u32 = 1048576;
pub const X265_CPU_SLOW_SHUFFLE: u32 = 2097152;
pub const X265_CPU_STACK_MOD4: u32 = 4194304;
pub const X265_CPU_SLOW_ATOM: u32 = 8388608;
pub const X265_CPU_SLOW_PSHUFB: u32 = 16777216;
pub const X265_CPU_SLOW_PALIGNR: u32 = 33554432;
pub const X265_CPU_ARMV6: u32 = 1;
pub const X265_CPU_NEON: u32 = 2;
pub const X265_CPU_FAST_NEON_MRC: u32 = 4;
pub const X265_CPU_SVE2: u32 = 8;
pub const X265_CPU_SVE: u32 = 16;
pub const X265_CPU_NEON_DOTPROD: u32 = 32;
pub const X265_CPU_NEON_I8MM: u32 = 64;
pub const X265_CPU_SVE2_BITPERM: u32 = 128;
pub const X265_CPU_RVV: u32 = 1;
pub const X265_CPU_ZBB: u32 = 2;
pub const X265_CPU_LSX: u32 = 1;
pub const X265_CPU_LASX: u32 = 2;
pub const X265_CPU_ALTIVEC: u32 = 1;
pub const X265_MAX_SUBPEL_LEVEL: u32 = 7;
pub const X265_LOG_NONE: i32 = -1;
pub const X265_LOG_ERROR: u32 = 0;
pub const X265_LOG_WARNING: u32 = 1;
pub const X265_LOG_INFO: u32 = 2;
pub const X265_LOG_DEBUG: u32 = 3;
pub const X265_LOG_FULL: u32 = 4;
pub const X265_B_ADAPT_NONE: u32 = 0;
pub const X265_B_ADAPT_FAST: u32 = 1;
pub const X265_B_ADAPT_TRELLIS: u32 = 2;
pub const X265_B_PYRAMID_NONE: u32 = 0;
pub const X265_B_PYRAMID_NORMAL: u32 = 1;
pub const X265_B_PYRAMID_HIERARCHICAL: u32 = 2;
pub const X265_REF_LIMIT_DEPTH: u32 = 1;
pub const X265_REF_LIMIT_CU: u32 = 2;
pub const X265_TU_LIMIT_BFS: u32 = 1;
pub const X265_TU_LIMIT_DFS: u32 = 2;
pub const X265_TU_LIMIT_NEIGH: u32 = 4;
pub const X265_BFRAME_MAX: u32 = 16;
pub const X265_MAX_FRAME_THREADS: u32 = 16;
pub const X265_TYPE_AUTO: u32 = 0;
pub const X265_TYPE_IDR: u32 = 1;
pub const X265_TYPE_I: u32 = 2;
pub const X265_TYPE_P: u32 = 3;
pub const X265_TYPE_BREF: u32 = 4;
pub const X265_TYPE_B: u32 = 5;
pub const X265_QP_AUTO: u32 = 0;
pub const X265_AQ_NONE: u32 = 0;
pub const X265_AQ_VARIANCE: u32 = 1;
pub const X265_AQ_AUTO_VARIANCE: u32 = 2;
pub const X265_AQ_AUTO_VARIANCE_BIASED: u32 = 3;
pub const X265_AQ_EDGE: u32 = 4;
pub const x265_ADAPT_RD_STRENGTH: u32 = 4;
pub const X265_REFINE_INTER_LEVELS: u32 = 3;
pub const X265_CSP_I400: u32 = 0;
pub const X265_CSP_I420: u32 = 1;
pub const X265_CSP_I422: u32 = 2;
pub const X265_CSP_I444: u32 = 3;
pub const X265_CSP_COUNT: u32 = 4;
pub const X265_CSP_NV12: u32 = 4;
pub const X265_CSP_NV16: u32 = 5;
pub const X265_CSP_BGR: u32 = 6;
pub const X265_CSP_BGRA: u32 = 7;
pub const X265_CSP_RGB: u32 = 8;
pub const X265_CSP_MAX: u32 = 9;
pub const X265_EXTENDED_SAR: u32 = 255;
pub const X265_ANALYSIS_OFF: u32 = 0;
pub const X265_ANALYSIS_SAVE: u32 = 1;
pub const X265_ANALYSIS_LOAD: u32 = 2;
pub const X265_MAX_GOP_CONFIG: u32 = 3;
pub const X265_MAX_GOP_LENGTH: u32 = 16;
pub const X265_IPRATIO_STRENGTH: f64 = 1.43;
pub const X265_PARAM_BAD_NAME: i32 = -1;
pub const X265_PARAM_BAD_VALUE: i32 = -2;
pub const X265_MAJOR_VERSION: u32 = 1;
pub const X265_API_QUERY_ERR_NONE: u32 = 0;
pub const X265_API_QUERY_ERR_VER_REFUSED: u32 = 1;
pub const X265_API_QUERY_ERR_LIB_NOT_FOUND: u32 = 2;
pub const X265_API_QUERY_ERR_FUNC_NOT_FOUND: u32 = 3;
pub const X265_API_QUERY_ERR_WRONG_BITDEPTH: u32 = 4;
pub type __int64_t = c_longlong;
pub type __darwin_off_t = __int64_t;
pub type fpos_t = __darwin_off_t;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct __sbuf {
    pub _base: *mut c_uchar,
    pub _size: c_int,
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of __sbuf"][size_of::<__sbuf>() - 16usize];
    ["Alignment of __sbuf"][align_of::<__sbuf>() - 8usize];
    ["Offset of field: __sbuf::_base"][offset_of!(__sbuf, _base) - 0usize];
    ["Offset of field: __sbuf::_size"][offset_of!(__sbuf, _size) - 8usize];
};
#[repr(C)]
#[derive(Debug)]
pub struct __sFILEX {
    _unused: [u8; 0],
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct __sFILE {
    pub _p: *mut c_uchar,
    pub _r: c_int,
    pub _w: c_int,
    pub _flags: c_short,
    pub _file: c_short,
    pub _bf: __sbuf,
    pub _lbfsize: c_int,
    pub _cookie: *mut c_void,
    pub _close: Option<unsafe extern "C" fn(arg1: *mut c_void) -> c_int>,
    pub _read: Option<unsafe extern "C" fn(arg1: *mut c_void, arg2: *mut c_char, __n: c_int) -> c_int>,
    pub _seek: Option<unsafe extern "C" fn(arg1: *mut c_void, arg2: fpos_t, arg3: c_int) -> fpos_t>,
    pub _write: Option<unsafe extern "C" fn(arg1: *mut c_void, arg2: *const c_char, __n: c_int) -> c_int>,
    pub _ub: __sbuf,
    pub _extra: *mut __sFILEX,
    pub _ur: c_int,
    pub _ubuf: [c_uchar; 3usize],
    pub _nbuf: [c_uchar; 1usize],
    pub _lb: __sbuf,
    pub _blksize: c_int,
    pub _offset: fpos_t,
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of __sFILE"][size_of::<__sFILE>() - 152usize];
    ["Alignment of __sFILE"][align_of::<__sFILE>() - 8usize];
    ["Offset of field: __sFILE::_p"][offset_of!(__sFILE, _p) - 0usize];
    ["Offset of field: __sFILE::_r"][offset_of!(__sFILE, _r) - 8usize];
    ["Offset of field: __sFILE::_w"][offset_of!(__sFILE, _w) - 12usize];
    ["Offset of field: __sFILE::_flags"][offset_of!(__sFILE, _flags) - 16usize];
    ["Offset of field: __sFILE::_file"][offset_of!(__sFILE, _file) - 18usize];
    ["Offset of field: __sFILE::_bf"][offset_of!(__sFILE, _bf) - 24usize];
    ["Offset of field: __sFILE::_lbfsize"][offset_of!(__sFILE, _lbfsize) - 40usize];
    ["Offset of field: __sFILE::_cookie"][offset_of!(__sFILE, _cookie) - 48usize];
    ["Offset of field: __sFILE::_close"][offset_of!(__sFILE, _close) - 56usize];
    ["Offset of field: __sFILE::_read"][offset_of!(__sFILE, _read) - 64usize];
    ["Offset of field: __sFILE::_seek"][offset_of!(__sFILE, _seek) - 72usize];
    ["Offset of field: __sFILE::_write"][offset_of!(__sFILE, _write) - 80usize];
    ["Offset of field: __sFILE::_ub"][offset_of!(__sFILE, _ub) - 88usize];
    ["Offset of field: __sFILE::_extra"][offset_of!(__sFILE, _extra) - 104usize];
    ["Offset of field: __sFILE::_ur"][offset_of!(__sFILE, _ur) - 112usize];
    ["Offset of field: __sFILE::_ubuf"][offset_of!(__sFILE, _ubuf) - 116usize];
    ["Offset of field: __sFILE::_nbuf"][offset_of!(__sFILE, _nbuf) - 119usize];
    ["Offset of field: __sFILE::_lb"][offset_of!(__sFILE, _lb) - 120usize];
    ["Offset of field: __sFILE::_blksize"][offset_of!(__sFILE, _blksize) - 136usize];
    ["Offset of field: __sFILE::_offset"][offset_of!(__sFILE, _offset) - 144usize];
};
pub type FILE = __sFILE;
#[repr(C)]
#[derive(Debug)]
pub struct x265_encoder {
    _unused: [u8; 0],
}
#[repr(C)]
#[derive(Debug)]
pub struct x265_picyuv {
    _unused: [u8; 0],
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct x265_nal {
    pub type_: u32,
    pub sizeBytes: u32,
    pub payload: *mut u8,
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of x265_nal"][size_of::<x265_nal>() - 16usize];
    ["Alignment of x265_nal"][align_of::<x265_nal>() - 8usize];
    ["Offset of field: x265_nal::type_"][offset_of!(x265_nal, type_) - 0usize];
    ["Offset of field: x265_nal::sizeBytes"][offset_of!(x265_nal, sizeBytes) - 4usize];
    ["Offset of field: x265_nal::payload"][offset_of!(x265_nal, payload) - 8usize];
};
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct x265_lookahead_data {
    pub plannedSatd: [i64; 251usize],
    pub vbvCost: *mut u32,
    pub intraVbvCost: *mut u32,
    pub satdForVbv: *mut u32,
    pub intraSatdForVbv: *mut u32,
    pub keyframe: c_int,
    pub lastMiniGopBFrame: c_int,
    pub plannedType: [c_int; 251usize],
    pub dts: i64,
    pub reorderedPts: i64,
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of x265_lookahead_data"][size_of::<x265_lookahead_data>() - 3072usize];
    ["Alignment of x265_lookahead_data"][align_of::<x265_lookahead_data>() - 8usize];
    ["Offset of field: x265_lookahead_data::plannedSatd"][offset_of!(x265_lookahead_data, plannedSatd) - 0usize];
    ["Offset of field: x265_lookahead_data::vbvCost"][offset_of!(x265_lookahead_data, vbvCost) - 2008usize];
    ["Offset of field: x265_lookahead_data::intraVbvCost"][offset_of!(x265_lookahead_data, intraVbvCost) - 2016usize];
    ["Offset of field: x265_lookahead_data::satdForVbv"][offset_of!(x265_lookahead_data, satdForVbv) - 2024usize];
    ["Offset of field: x265_lookahead_data::intraSatdForVbv"][offset_of!(x265_lookahead_data, intraSatdForVbv) - 2032usize];
    ["Offset of field: x265_lookahead_data::keyframe"][offset_of!(x265_lookahead_data, keyframe) - 2040usize];
    ["Offset of field: x265_lookahead_data::lastMiniGopBFrame"][offset_of!(x265_lookahead_data, lastMiniGopBFrame) - 2044usize];
    ["Offset of field: x265_lookahead_data::plannedType"][offset_of!(x265_lookahead_data, plannedType) - 2048usize];
    ["Offset of field: x265_lookahead_data::dts"][offset_of!(x265_lookahead_data, dts) - 3056usize];
    ["Offset of field: x265_lookahead_data::reorderedPts"][offset_of!(x265_lookahead_data, reorderedPts) - 3064usize];
};
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct x265_analysis_validate {
    pub maxNumReferences: c_int,
    pub analysisReuseLevel: c_int,
    pub sourceWidth: c_int,
    pub sourceHeight: c_int,
    pub keyframeMax: c_int,
    pub keyframeMin: c_int,
    pub openGOP: c_int,
    pub bframes: c_int,
    pub bPyramid: c_int,
    pub maxCUSize: c_int,
    pub minCUSize: c_int,
    pub intraRefresh: c_int,
    pub lookaheadDepth: c_int,
    pub chunkStart: c_int,
    pub chunkEnd: c_int,
    pub cuTree: c_int,
    pub ctuDistortionRefine: c_int,
    pub rightOffset: c_int,
    pub bottomOffset: c_int,
    pub frameDuplication: c_int,
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of x265_analysis_validate"][size_of::<x265_analysis_validate>() - 80usize];
    ["Alignment of x265_analysis_validate"][align_of::<x265_analysis_validate>() - 4usize];
    ["Offset of field: x265_analysis_validate::maxNumReferences"][offset_of!(x265_analysis_validate, maxNumReferences) - 0usize];
    ["Offset of field: x265_analysis_validate::analysisReuseLevel"][offset_of!(x265_analysis_validate, analysisReuseLevel) - 4usize];
    ["Offset of field: x265_analysis_validate::sourceWidth"][offset_of!(x265_analysis_validate, sourceWidth) - 8usize];
    ["Offset of field: x265_analysis_validate::sourceHeight"][offset_of!(x265_analysis_validate, sourceHeight) - 12usize];
    ["Offset of field: x265_analysis_validate::keyframeMax"][offset_of!(x265_analysis_validate, keyframeMax) - 16usize];
    ["Offset of field: x265_analysis_validate::keyframeMin"][offset_of!(x265_analysis_validate, keyframeMin) - 20usize];
    ["Offset of field: x265_analysis_validate::openGOP"][offset_of!(x265_analysis_validate, openGOP) - 24usize];
    ["Offset of field: x265_analysis_validate::bframes"][offset_of!(x265_analysis_validate, bframes) - 28usize];
    ["Offset of field: x265_analysis_validate::bPyramid"][offset_of!(x265_analysis_validate, bPyramid) - 32usize];
    ["Offset of field: x265_analysis_validate::maxCUSize"][offset_of!(x265_analysis_validate, maxCUSize) - 36usize];
    ["Offset of field: x265_analysis_validate::minCUSize"][offset_of!(x265_analysis_validate, minCUSize) - 40usize];
    ["Offset of field: x265_analysis_validate::intraRefresh"][offset_of!(x265_analysis_validate, intraRefresh) - 44usize];
    ["Offset of field: x265_analysis_validate::lookaheadDepth"][offset_of!(x265_analysis_validate, lookaheadDepth) - 48usize];
    ["Offset of field: x265_analysis_validate::chunkStart"][offset_of!(x265_analysis_validate, chunkStart) - 52usize];
    ["Offset of field: x265_analysis_validate::chunkEnd"][offset_of!(x265_analysis_validate, chunkEnd) - 56usize];
    ["Offset of field: x265_analysis_validate::cuTree"][offset_of!(x265_analysis_validate, cuTree) - 60usize];
    ["Offset of field: x265_analysis_validate::ctuDistortionRefine"][offset_of!(x265_analysis_validate, ctuDistortionRefine) - 64usize];
    ["Offset of field: x265_analysis_validate::rightOffset"][offset_of!(x265_analysis_validate, rightOffset) - 68usize];
    ["Offset of field: x265_analysis_validate::bottomOffset"][offset_of!(x265_analysis_validate, bottomOffset) - 72usize];
    ["Offset of field: x265_analysis_validate::frameDuplication"][offset_of!(x265_analysis_validate, frameDuplication) - 76usize];
};
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct x265_analysis_intra_data {
    pub depth: *mut u8,
    pub modes: *mut u8,
    pub partSizes: *mut c_char,
    pub chromaModes: *mut u8,
    pub cuQPOff: *mut i8,
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of x265_analysis_intra_data"][size_of::<x265_analysis_intra_data>() - 40usize];
    ["Alignment of x265_analysis_intra_data"][align_of::<x265_analysis_intra_data>() - 8usize];
    ["Offset of field: x265_analysis_intra_data::depth"][offset_of!(x265_analysis_intra_data, depth) - 0usize];
    ["Offset of field: x265_analysis_intra_data::modes"][offset_of!(x265_analysis_intra_data, modes) - 8usize];
    ["Offset of field: x265_analysis_intra_data::partSizes"][offset_of!(x265_analysis_intra_data, partSizes) - 16usize];
    ["Offset of field: x265_analysis_intra_data::chromaModes"][offset_of!(x265_analysis_intra_data, chromaModes) - 24usize];
    ["Offset of field: x265_analysis_intra_data::cuQPOff"][offset_of!(x265_analysis_intra_data, cuQPOff) - 32usize];
};
#[repr(C)]
#[derive(Copy, Clone)]
pub struct x265_analysis_MV {
    pub __bindgen_anon_1: x265_analysis_MV__bindgen_ty_1,
}
#[repr(C)]
#[derive(Copy, Clone)]
pub union x265_analysis_MV__bindgen_ty_1 {
    pub __bindgen_anon_1: x265_analysis_MV__bindgen_ty_1__bindgen_ty_1,
    pub word: i64,
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct x265_analysis_MV__bindgen_ty_1__bindgen_ty_1 {
    pub x: i32,
    pub y: i32,
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of x265_analysis_MV__bindgen_ty_1__bindgen_ty_1"][size_of::<x265_analysis_MV__bindgen_ty_1__bindgen_ty_1>() - 8usize];
    ["Alignment of x265_analysis_MV__bindgen_ty_1__bindgen_ty_1"][align_of::<x265_analysis_MV__bindgen_ty_1__bindgen_ty_1>() - 4usize];
    ["Offset of field: x265_analysis_MV__bindgen_ty_1__bindgen_ty_1::x"][offset_of!(x265_analysis_MV__bindgen_ty_1__bindgen_ty_1, x) - 0usize];
    ["Offset of field: x265_analysis_MV__bindgen_ty_1__bindgen_ty_1::y"][offset_of!(x265_analysis_MV__bindgen_ty_1__bindgen_ty_1, y) - 4usize];
};
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of x265_analysis_MV__bindgen_ty_1"][size_of::<x265_analysis_MV__bindgen_ty_1>() - 8usize];
    ["Alignment of x265_analysis_MV__bindgen_ty_1"][align_of::<x265_analysis_MV__bindgen_ty_1>() - 8usize];
    ["Offset of field: x265_analysis_MV__bindgen_ty_1::word"][offset_of!(x265_analysis_MV__bindgen_ty_1, word) - 0usize];
};
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of x265_analysis_MV"][size_of::<x265_analysis_MV>() - 8usize];
    ["Alignment of x265_analysis_MV"][align_of::<x265_analysis_MV>() - 8usize];
};
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct x265_analysis_inter_data {
    pub ref_: *mut i32,
    pub depth: *mut u8,
    pub modes: *mut u8,
    pub partSize: *mut u8,
    pub mergeFlag: *mut u8,
    pub interDir: *mut u8,
    pub mvpIdx: [*mut u8; 2usize],
    pub refIdx: [*mut i8; 2usize],
    pub mv: [*mut x265_analysis_MV; 2usize],
    pub sadCost: *mut i64,
    pub cuQPOff: *mut i8,
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of x265_analysis_inter_data"][size_of::<x265_analysis_inter_data>() - 112usize];
    ["Alignment of x265_analysis_inter_data"][align_of::<x265_analysis_inter_data>() - 8usize];
    ["Offset of field: x265_analysis_inter_data::ref_"][offset_of!(x265_analysis_inter_data, ref_) - 0usize];
    ["Offset of field: x265_analysis_inter_data::depth"][offset_of!(x265_analysis_inter_data, depth) - 8usize];
    ["Offset of field: x265_analysis_inter_data::modes"][offset_of!(x265_analysis_inter_data, modes) - 16usize];
    ["Offset of field: x265_analysis_inter_data::partSize"][offset_of!(x265_analysis_inter_data, partSize) - 24usize];
    ["Offset of field: x265_analysis_inter_data::mergeFlag"][offset_of!(x265_analysis_inter_data, mergeFlag) - 32usize];
    ["Offset of field: x265_analysis_inter_data::interDir"][offset_of!(x265_analysis_inter_data, interDir) - 40usize];
    ["Offset of field: x265_analysis_inter_data::mvpIdx"][offset_of!(x265_analysis_inter_data, mvpIdx) - 48usize];
    ["Offset of field: x265_analysis_inter_data::refIdx"][offset_of!(x265_analysis_inter_data, refIdx) - 64usize];
    ["Offset of field: x265_analysis_inter_data::mv"][offset_of!(x265_analysis_inter_data, mv) - 80usize];
    ["Offset of field: x265_analysis_inter_data::sadCost"][offset_of!(x265_analysis_inter_data, sadCost) - 96usize];
    ["Offset of field: x265_analysis_inter_data::cuQPOff"][offset_of!(x265_analysis_inter_data, cuQPOff) - 104usize];
};
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct x265_weight_param {
    pub log2WeightDenom: u32,
    pub inputWeight: c_int,
    pub inputOffset: c_int,
    pub wtPresent: c_int,
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of x265_weight_param"][size_of::<x265_weight_param>() - 16usize];
    ["Alignment of x265_weight_param"][align_of::<x265_weight_param>() - 4usize];
    ["Offset of field: x265_weight_param::log2WeightDenom"][offset_of!(x265_weight_param, log2WeightDenom) - 0usize];
    ["Offset of field: x265_weight_param::inputWeight"][offset_of!(x265_weight_param, inputWeight) - 4usize];
    ["Offset of field: x265_weight_param::inputOffset"][offset_of!(x265_weight_param, inputOffset) - 8usize];
    ["Offset of field: x265_weight_param::wtPresent"][offset_of!(x265_weight_param, wtPresent) - 12usize];
};
pub type sse_t = u64;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct x265_analysis_distortion_data {
    pub ctuDistortion: *mut sse_t,
    pub scaledDistortion: *mut f64,
    pub averageDistortion: f64,
    pub sdDistortion: f64,
    pub highDistortionCtuCount: u32,
    pub lowDistortionCtuCount: u32,
    pub offset: *mut f64,
    pub threshold: *mut f64,
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of x265_analysis_distortion_data"][size_of::<x265_analysis_distortion_data>() - 56usize];
    ["Alignment of x265_analysis_distortion_data"][align_of::<x265_analysis_distortion_data>() - 8usize];
    ["Offset of field: x265_analysis_distortion_data::ctuDistortion"][offset_of!(x265_analysis_distortion_data, ctuDistortion) - 0usize];
    ["Offset of field: x265_analysis_distortion_data::scaledDistortion"][offset_of!(x265_analysis_distortion_data, scaledDistortion) - 8usize];
    ["Offset of field: x265_analysis_distortion_data::averageDistortion"][offset_of!(x265_analysis_distortion_data, averageDistortion) - 16usize];
    ["Offset of field: x265_analysis_distortion_data::sdDistortion"][offset_of!(x265_analysis_distortion_data, sdDistortion) - 24usize];
    ["Offset of field: x265_analysis_distortion_data::highDistortionCtuCount"]
        [offset_of!(x265_analysis_distortion_data, highDistortionCtuCount) - 32usize];
    ["Offset of field: x265_analysis_distortion_data::lowDistortionCtuCount"]
        [offset_of!(x265_analysis_distortion_data, lowDistortionCtuCount) - 36usize];
    ["Offset of field: x265_analysis_distortion_data::offset"][offset_of!(x265_analysis_distortion_data, offset) - 40usize];
    ["Offset of field: x265_analysis_distortion_data::threshold"][offset_of!(x265_analysis_distortion_data, threshold) - 48usize];
};
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct x265_analysis_data {
    pub satdCost: i64,
    pub frameRecordSize: u32,
    pub poc: u32,
    pub sliceType: u32,
    pub numCUsInFrame: u32,
    pub numPartitions: u32,
    pub depthBytes: u32,
    pub edgeHist: [i32; 2usize],
    pub yuvHist: [[i32; 1024usize]; 3usize],
    pub bScenecut: c_int,
    pub wt: *mut x265_weight_param,
    pub interData: *mut x265_analysis_inter_data,
    pub intraData: *mut x265_analysis_intra_data,
    pub numCuInHeight: u32,
    pub lookahead: x265_lookahead_data,
    pub modeFlag: [*mut u8; 2usize],
    pub saveParam: x265_analysis_validate,
    pub distortionData: *mut x265_analysis_distortion_data,
    pub frameBits: u64,
    pub list0POC: [c_int; 16usize],
    pub list1POC: [c_int; 16usize],
    pub totalIntraPercent: f64,
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of x265_analysis_data"][size_of::<x265_analysis_data>() - 15688usize];
    ["Alignment of x265_analysis_data"][align_of::<x265_analysis_data>() - 8usize];
    ["Offset of field: x265_analysis_data::satdCost"][offset_of!(x265_analysis_data, satdCost) - 0usize];
    ["Offset of field: x265_analysis_data::frameRecordSize"][offset_of!(x265_analysis_data, frameRecordSize) - 8usize];
    ["Offset of field: x265_analysis_data::poc"][offset_of!(x265_analysis_data, poc) - 12usize];
    ["Offset of field: x265_analysis_data::sliceType"][offset_of!(x265_analysis_data, sliceType) - 16usize];
    ["Offset of field: x265_analysis_data::numCUsInFrame"][offset_of!(x265_analysis_data, numCUsInFrame) - 20usize];
    ["Offset of field: x265_analysis_data::numPartitions"][offset_of!(x265_analysis_data, numPartitions) - 24usize];
    ["Offset of field: x265_analysis_data::depthBytes"][offset_of!(x265_analysis_data, depthBytes) - 28usize];
    ["Offset of field: x265_analysis_data::edgeHist"][offset_of!(x265_analysis_data, edgeHist) - 32usize];
    ["Offset of field: x265_analysis_data::yuvHist"][offset_of!(x265_analysis_data, yuvHist) - 40usize];
    ["Offset of field: x265_analysis_data::bScenecut"][offset_of!(x265_analysis_data, bScenecut) - 12328usize];
    ["Offset of field: x265_analysis_data::wt"][offset_of!(x265_analysis_data, wt) - 12336usize];
    ["Offset of field: x265_analysis_data::interData"][offset_of!(x265_analysis_data, interData) - 12344usize];
    ["Offset of field: x265_analysis_data::intraData"][offset_of!(x265_analysis_data, intraData) - 12352usize];
    ["Offset of field: x265_analysis_data::numCuInHeight"][offset_of!(x265_analysis_data, numCuInHeight) - 12360usize];
    ["Offset of field: x265_analysis_data::lookahead"][offset_of!(x265_analysis_data, lookahead) - 12368usize];
    ["Offset of field: x265_analysis_data::modeFlag"][offset_of!(x265_analysis_data, modeFlag) - 15440usize];
    ["Offset of field: x265_analysis_data::saveParam"][offset_of!(x265_analysis_data, saveParam) - 15456usize];
    ["Offset of field: x265_analysis_data::distortionData"][offset_of!(x265_analysis_data, distortionData) - 15536usize];
    ["Offset of field: x265_analysis_data::frameBits"][offset_of!(x265_analysis_data, frameBits) - 15544usize];
    ["Offset of field: x265_analysis_data::list0POC"][offset_of!(x265_analysis_data, list0POC) - 15552usize];
    ["Offset of field: x265_analysis_data::list1POC"][offset_of!(x265_analysis_data, list1POC) - 15616usize];
    ["Offset of field: x265_analysis_data::totalIntraPercent"][offset_of!(x265_analysis_data, totalIntraPercent) - 15680usize];
};
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct x265_cu_stats {
    pub percentSkipCu: [f64; 4usize],
    pub percentMergeCu: [f64; 4usize],
    pub percentIntraDistribution: [[f64; 3usize]; 4usize],
    pub percentInterDistribution: [[f64; 3usize]; 4usize],
    pub percentIntraNxN: f64,
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of x265_cu_stats"][size_of::<x265_cu_stats>() - 264usize];
    ["Alignment of x265_cu_stats"][align_of::<x265_cu_stats>() - 8usize];
    ["Offset of field: x265_cu_stats::percentSkipCu"][offset_of!(x265_cu_stats, percentSkipCu) - 0usize];
    ["Offset of field: x265_cu_stats::percentMergeCu"][offset_of!(x265_cu_stats, percentMergeCu) - 32usize];
    ["Offset of field: x265_cu_stats::percentIntraDistribution"][offset_of!(x265_cu_stats, percentIntraDistribution) - 64usize];
    ["Offset of field: x265_cu_stats::percentInterDistribution"][offset_of!(x265_cu_stats, percentInterDistribution) - 160usize];
    ["Offset of field: x265_cu_stats::percentIntraNxN"][offset_of!(x265_cu_stats, percentIntraNxN) - 256usize];
};
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct x265_pu_stats {
    pub percentSkipPu: [f64; 4usize],
    pub percentIntraPu: [f64; 4usize],
    pub percentAmpPu: [f64; 4usize],
    pub percentInterPu: [[f64; 3usize]; 4usize],
    pub percentMergePu: [[f64; 3usize]; 4usize],
    pub percentNxN: f64,
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of x265_pu_stats"][size_of::<x265_pu_stats>() - 296usize];
    ["Alignment of x265_pu_stats"][align_of::<x265_pu_stats>() - 8usize];
    ["Offset of field: x265_pu_stats::percentSkipPu"][offset_of!(x265_pu_stats, percentSkipPu) - 0usize];
    ["Offset of field: x265_pu_stats::percentIntraPu"][offset_of!(x265_pu_stats, percentIntraPu) - 32usize];
    ["Offset of field: x265_pu_stats::percentAmpPu"][offset_of!(x265_pu_stats, percentAmpPu) - 64usize];
    ["Offset of field: x265_pu_stats::percentInterPu"][offset_of!(x265_pu_stats, percentInterPu) - 96usize];
    ["Offset of field: x265_pu_stats::percentMergePu"][offset_of!(x265_pu_stats, percentMergePu) - 192usize];
    ["Offset of field: x265_pu_stats::percentNxN"][offset_of!(x265_pu_stats, percentNxN) - 288usize];
};
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct x265_frame_stats {
    pub qp: f64,
    pub rateFactor: f64,
    pub psnrY: f64,
    pub psnrU: f64,
    pub psnrV: f64,
    pub psnr: f64,
    pub ssim: f64,
    pub decideWaitTime: f64,
    pub row0WaitTime: f64,
    pub wallTime: f64,
    pub tmeTime: i64,
    pub tmeWaitTime: i64,
    pub refWaitWallTime: f64,
    pub totalCTUTime: f64,
    pub stallTime: f64,
    pub avgWPP: f64,
    pub avgLumaDistortion: f64,
    pub avgChromaDistortion: f64,
    pub avgPsyEnergy: f64,
    pub avgResEnergy: f64,
    pub avgLumaLevel: f64,
    pub bufferFill: f64,
    pub bits: u64,
    pub encoderOrder: c_int,
    pub poc: c_int,
    pub countRowBlocks: c_int,
    pub list0POC: [c_int; 16usize],
    pub list1POC: [c_int; 16usize],
    pub maxLumaLevel: u16,
    pub minLumaLevel: u16,
    pub maxChromaULevel: u16,
    pub minChromaULevel: u16,
    pub avgChromaULevel: f64,
    pub maxChromaVLevel: u16,
    pub minChromaVLevel: u16,
    pub avgChromaVLevel: f64,
    pub sliceType: c_char,
    pub bScenecut: c_int,
    pub ipCostRatio: f64,
    pub frameLatency: c_int,
    pub cuStats: x265_cu_stats,
    pub puStats: x265_pu_stats,
    pub totalFrameTime: f64,
    pub vmafFrameScore: f64,
    pub bufferFillFinal: f64,
    pub unclippedBufferFillFinal: f64,
    pub tLayer: u8,
    pub currTrBitrate: i64,
    pub currTrCRF: f64,
    pub currTrQP: c_int,
    pub frameNoise: i32,
    pub isMCSTFEnabled: c_int,
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of x265_frame_stats"][size_of::<x265_frame_stats>() - 1016usize];
    ["Alignment of x265_frame_stats"][align_of::<x265_frame_stats>() - 8usize];
    ["Offset of field: x265_frame_stats::qp"][offset_of!(x265_frame_stats, qp) - 0usize];
    ["Offset of field: x265_frame_stats::rateFactor"][offset_of!(x265_frame_stats, rateFactor) - 8usize];
    ["Offset of field: x265_frame_stats::psnrY"][offset_of!(x265_frame_stats, psnrY) - 16usize];
    ["Offset of field: x265_frame_stats::psnrU"][offset_of!(x265_frame_stats, psnrU) - 24usize];
    ["Offset of field: x265_frame_stats::psnrV"][offset_of!(x265_frame_stats, psnrV) - 32usize];
    ["Offset of field: x265_frame_stats::psnr"][offset_of!(x265_frame_stats, psnr) - 40usize];
    ["Offset of field: x265_frame_stats::ssim"][offset_of!(x265_frame_stats, ssim) - 48usize];
    ["Offset of field: x265_frame_stats::decideWaitTime"][offset_of!(x265_frame_stats, decideWaitTime) - 56usize];
    ["Offset of field: x265_frame_stats::row0WaitTime"][offset_of!(x265_frame_stats, row0WaitTime) - 64usize];
    ["Offset of field: x265_frame_stats::wallTime"][offset_of!(x265_frame_stats, wallTime) - 72usize];
    ["Offset of field: x265_frame_stats::tmeTime"][offset_of!(x265_frame_stats, tmeTime) - 80usize];
    ["Offset of field: x265_frame_stats::tmeWaitTime"][offset_of!(x265_frame_stats, tmeWaitTime) - 88usize];
    ["Offset of field: x265_frame_stats::refWaitWallTime"][offset_of!(x265_frame_stats, refWaitWallTime) - 96usize];
    ["Offset of field: x265_frame_stats::totalCTUTime"][offset_of!(x265_frame_stats, totalCTUTime) - 104usize];
    ["Offset of field: x265_frame_stats::stallTime"][offset_of!(x265_frame_stats, stallTime) - 112usize];
    ["Offset of field: x265_frame_stats::avgWPP"][offset_of!(x265_frame_stats, avgWPP) - 120usize];
    ["Offset of field: x265_frame_stats::avgLumaDistortion"][offset_of!(x265_frame_stats, avgLumaDistortion) - 128usize];
    ["Offset of field: x265_frame_stats::avgChromaDistortion"][offset_of!(x265_frame_stats, avgChromaDistortion) - 136usize];
    ["Offset of field: x265_frame_stats::avgPsyEnergy"][offset_of!(x265_frame_stats, avgPsyEnergy) - 144usize];
    ["Offset of field: x265_frame_stats::avgResEnergy"][offset_of!(x265_frame_stats, avgResEnergy) - 152usize];
    ["Offset of field: x265_frame_stats::avgLumaLevel"][offset_of!(x265_frame_stats, avgLumaLevel) - 160usize];
    ["Offset of field: x265_frame_stats::bufferFill"][offset_of!(x265_frame_stats, bufferFill) - 168usize];
    ["Offset of field: x265_frame_stats::bits"][offset_of!(x265_frame_stats, bits) - 176usize];
    ["Offset of field: x265_frame_stats::encoderOrder"][offset_of!(x265_frame_stats, encoderOrder) - 184usize];
    ["Offset of field: x265_frame_stats::poc"][offset_of!(x265_frame_stats, poc) - 188usize];
    ["Offset of field: x265_frame_stats::countRowBlocks"][offset_of!(x265_frame_stats, countRowBlocks) - 192usize];
    ["Offset of field: x265_frame_stats::list0POC"][offset_of!(x265_frame_stats, list0POC) - 196usize];
    ["Offset of field: x265_frame_stats::list1POC"][offset_of!(x265_frame_stats, list1POC) - 260usize];
    ["Offset of field: x265_frame_stats::maxLumaLevel"][offset_of!(x265_frame_stats, maxLumaLevel) - 324usize];
    ["Offset of field: x265_frame_stats::minLumaLevel"][offset_of!(x265_frame_stats, minLumaLevel) - 326usize];
    ["Offset of field: x265_frame_stats::maxChromaULevel"][offset_of!(x265_frame_stats, maxChromaULevel) - 328usize];
    ["Offset of field: x265_frame_stats::minChromaULevel"][offset_of!(x265_frame_stats, minChromaULevel) - 330usize];
    ["Offset of field: x265_frame_stats::avgChromaULevel"][offset_of!(x265_frame_stats, avgChromaULevel) - 336usize];
    ["Offset of field: x265_frame_stats::maxChromaVLevel"][offset_of!(x265_frame_stats, maxChromaVLevel) - 344usize];
    ["Offset of field: x265_frame_stats::minChromaVLevel"][offset_of!(x265_frame_stats, minChromaVLevel) - 346usize];
    ["Offset of field: x265_frame_stats::avgChromaVLevel"][offset_of!(x265_frame_stats, avgChromaVLevel) - 352usize];
    ["Offset of field: x265_frame_stats::sliceType"][offset_of!(x265_frame_stats, sliceType) - 360usize];
    ["Offset of field: x265_frame_stats::bScenecut"][offset_of!(x265_frame_stats, bScenecut) - 364usize];
    ["Offset of field: x265_frame_stats::ipCostRatio"][offset_of!(x265_frame_stats, ipCostRatio) - 368usize];
    ["Offset of field: x265_frame_stats::frameLatency"][offset_of!(x265_frame_stats, frameLatency) - 376usize];
    ["Offset of field: x265_frame_stats::cuStats"][offset_of!(x265_frame_stats, cuStats) - 384usize];
    ["Offset of field: x265_frame_stats::puStats"][offset_of!(x265_frame_stats, puStats) - 648usize];
    ["Offset of field: x265_frame_stats::totalFrameTime"][offset_of!(x265_frame_stats, totalFrameTime) - 944usize];
    ["Offset of field: x265_frame_stats::vmafFrameScore"][offset_of!(x265_frame_stats, vmafFrameScore) - 952usize];
    ["Offset of field: x265_frame_stats::bufferFillFinal"][offset_of!(x265_frame_stats, bufferFillFinal) - 960usize];
    ["Offset of field: x265_frame_stats::unclippedBufferFillFinal"][offset_of!(x265_frame_stats, unclippedBufferFillFinal) - 968usize];
    ["Offset of field: x265_frame_stats::tLayer"][offset_of!(x265_frame_stats, tLayer) - 976usize];
    ["Offset of field: x265_frame_stats::currTrBitrate"][offset_of!(x265_frame_stats, currTrBitrate) - 984usize];
    ["Offset of field: x265_frame_stats::currTrCRF"][offset_of!(x265_frame_stats, currTrCRF) - 992usize];
    ["Offset of field: x265_frame_stats::currTrQP"][offset_of!(x265_frame_stats, currTrQP) - 1000usize];
    ["Offset of field: x265_frame_stats::frameNoise"][offset_of!(x265_frame_stats, frameNoise) - 1004usize];
    ["Offset of field: x265_frame_stats::isMCSTFEnabled"][offset_of!(x265_frame_stats, isMCSTFEnabled) - 1008usize];
};
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct x265_ctu_info_t {
    pub ctuAddress: i32,
    pub ctuPartitions: [i32; 64usize],
    pub ctuInfo: *mut c_void,
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of x265_ctu_info_t"][size_of::<x265_ctu_info_t>() - 272usize];
    ["Alignment of x265_ctu_info_t"][align_of::<x265_ctu_info_t>() - 8usize];
    ["Offset of field: x265_ctu_info_t::ctuAddress"][offset_of!(x265_ctu_info_t, ctuAddress) - 0usize];
    ["Offset of field: x265_ctu_info_t::ctuPartitions"][offset_of!(x265_ctu_info_t, ctuPartitions) - 4usize];
    ["Offset of field: x265_ctu_info_t::ctuInfo"][offset_of!(x265_ctu_info_t, ctuInfo) - 264usize];
};
pub const SEIPayloadType_BUFFERING_PERIOD: SEIPayloadType = 0;
pub const SEIPayloadType_PICTURE_TIMING: SEIPayloadType = 1;
pub const SEIPayloadType_PAN_SCAN_RECT: SEIPayloadType = 2;
pub const SEIPayloadType_FILLER_PAYLOAD: SEIPayloadType = 3;
pub const SEIPayloadType_USER_DATA_REGISTERED_ITU_T_T35: SEIPayloadType = 4;
pub const SEIPayloadType_USER_DATA_UNREGISTERED: SEIPayloadType = 5;
pub const SEIPayloadType_RECOVERY_POINT: SEIPayloadType = 6;
pub const SEIPayloadType_SCENE_INFO: SEIPayloadType = 9;
pub const SEIPayloadType_FULL_FRAME_SNAPSHOT: SEIPayloadType = 15;
pub const SEIPayloadType_PROGRESSIVE_REFINEMENT_SEGMENT_START: SEIPayloadType = 16;
pub const SEIPayloadType_PROGRESSIVE_REFINEMENT_SEGMENT_END: SEIPayloadType = 17;
pub const SEIPayloadType_FILM_GRAIN_CHARACTERISTICS: SEIPayloadType = 19;
pub const SEIPayloadType_POST_FILTER_HINT: SEIPayloadType = 22;
pub const SEIPayloadType_TONE_MAPPING_INFO: SEIPayloadType = 23;
pub const SEIPayloadType_FRAME_PACKING: SEIPayloadType = 45;
pub const SEIPayloadType_DISPLAY_ORIENTATION: SEIPayloadType = 47;
pub const SEIPayloadType_SOP_DESCRIPTION: SEIPayloadType = 128;
pub const SEIPayloadType_ACTIVE_PARAMETER_SETS: SEIPayloadType = 129;
pub const SEIPayloadType_DECODING_UNIT_INFO: SEIPayloadType = 130;
pub const SEIPayloadType_TEMPORAL_LEVEL0_INDEX: SEIPayloadType = 131;
pub const SEIPayloadType_DECODED_PICTURE_HASH: SEIPayloadType = 132;
pub const SEIPayloadType_SCALABLE_NESTING: SEIPayloadType = 133;
pub const SEIPayloadType_REGION_REFRESH_INFO: SEIPayloadType = 134;
pub const SEIPayloadType_MASTERING_DISPLAY_INFO: SEIPayloadType = 137;
pub const SEIPayloadType_CONTENT_LIGHT_LEVEL_INFO: SEIPayloadType = 144;
pub const SEIPayloadType_ALTERNATIVE_TRANSFER_CHARACTERISTICS: SEIPayloadType = 147;
pub const SEIPayloadType_ALPHA_CHANNEL_INFO: SEIPayloadType = 165;
pub const SEIPayloadType_THREE_DIMENSIONAL_REFERENCE_DISPLAYS_INFO: SEIPayloadType = 176;
pub const SEIPayloadType_MULTIVIEW_SCENE_INFO: SEIPayloadType = 178;
pub const SEIPayloadType_MULTIVIEW_ACQUISITION_INFO: SEIPayloadType = 179;
pub const SEIPayloadType_MULTIVIEW_VIEW_POSITION: SEIPayloadType = 180;
pub type SEIPayloadType = c_uint;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct x265_sei_payload {
    pub payloadSize: c_int,
    pub payloadType: SEIPayloadType,
    pub payload: *mut u8,
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of x265_sei_payload"][size_of::<x265_sei_payload>() - 16usize];
    ["Alignment of x265_sei_payload"][align_of::<x265_sei_payload>() - 8usize];
    ["Offset of field: x265_sei_payload::payloadSize"][offset_of!(x265_sei_payload, payloadSize) - 0usize];
    ["Offset of field: x265_sei_payload::payloadType"][offset_of!(x265_sei_payload, payloadType) - 4usize];
    ["Offset of field: x265_sei_payload::payload"][offset_of!(x265_sei_payload, payload) - 8usize];
};
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct x265_sei {
    pub numPayloads: c_int,
    pub payloads: *mut x265_sei_payload,
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of x265_sei"][size_of::<x265_sei>() - 16usize];
    ["Alignment of x265_sei"][align_of::<x265_sei>() - 8usize];
    ["Offset of field: x265_sei::numPayloads"][offset_of!(x265_sei, numPayloads) - 0usize];
    ["Offset of field: x265_sei::payloads"][offset_of!(x265_sei, payloads) - 8usize];
};
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct x265_dolby_vision_rpu {
    pub payloadSize: c_int,
    pub payload: *mut u8,
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of x265_dolby_vision_rpu"][size_of::<x265_dolby_vision_rpu>() - 16usize];
    ["Alignment of x265_dolby_vision_rpu"][align_of::<x265_dolby_vision_rpu>() - 8usize];
    ["Offset of field: x265_dolby_vision_rpu::payloadSize"][offset_of!(x265_dolby_vision_rpu, payloadSize) - 0usize];
    ["Offset of field: x265_dolby_vision_rpu::payload"][offset_of!(x265_dolby_vision_rpu, payload) - 8usize];
};
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct x265_picture {
    pub pts: i64,
    pub dts: i64,
    pub vbvEndFlag: c_int,
    pub userData: *mut c_void,
    pub planes: [*mut c_void; 4usize],
    pub stride: [c_int; 4usize],
    pub bitDepth: c_int,
    pub sliceType: c_int,
    pub poc: c_int,
    pub colorSpace: c_int,
    pub forceqp: c_int,
    pub analysisData: x265_analysis_data,
    pub quantOffsets: *mut f32,
    pub frameData: x265_frame_stats,
    pub userSEI: x265_sei,
    pub rcData: *mut c_void,
    pub framesize: usize,
    pub height: c_int,
    pub width: c_int,
    pub reorderedPts: i64,
    pub rpu: x265_dolby_vision_rpu,
    pub fieldNum: c_int,
    pub picStruct: u32,
    pub durationInTicks: u32,
    pub layerID: c_int,
    pub format: c_int,
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of x265_picture"][size_of::<x265_picture>() - 16904usize];
    ["Alignment of x265_picture"][align_of::<x265_picture>() - 8usize];
    ["Offset of field: x265_picture::pts"][offset_of!(x265_picture, pts) - 0usize];
    ["Offset of field: x265_picture::dts"][offset_of!(x265_picture, dts) - 8usize];
    ["Offset of field: x265_picture::vbvEndFlag"][offset_of!(x265_picture, vbvEndFlag) - 16usize];
    ["Offset of field: x265_picture::userData"][offset_of!(x265_picture, userData) - 24usize];
    ["Offset of field: x265_picture::planes"][offset_of!(x265_picture, planes) - 32usize];
    ["Offset of field: x265_picture::stride"][offset_of!(x265_picture, stride) - 64usize];
    ["Offset of field: x265_picture::bitDepth"][offset_of!(x265_picture, bitDepth) - 80usize];
    ["Offset of field: x265_picture::sliceType"][offset_of!(x265_picture, sliceType) - 84usize];
    ["Offset of field: x265_picture::poc"][offset_of!(x265_picture, poc) - 88usize];
    ["Offset of field: x265_picture::colorSpace"][offset_of!(x265_picture, colorSpace) - 92usize];
    ["Offset of field: x265_picture::forceqp"][offset_of!(x265_picture, forceqp) - 96usize];
    ["Offset of field: x265_picture::analysisData"][offset_of!(x265_picture, analysisData) - 104usize];
    ["Offset of field: x265_picture::quantOffsets"][offset_of!(x265_picture, quantOffsets) - 15792usize];
    ["Offset of field: x265_picture::frameData"][offset_of!(x265_picture, frameData) - 15800usize];
    ["Offset of field: x265_picture::userSEI"][offset_of!(x265_picture, userSEI) - 16816usize];
    ["Offset of field: x265_picture::rcData"][offset_of!(x265_picture, rcData) - 16832usize];
    ["Offset of field: x265_picture::framesize"][offset_of!(x265_picture, framesize) - 16840usize];
    ["Offset of field: x265_picture::height"][offset_of!(x265_picture, height) - 16848usize];
    ["Offset of field: x265_picture::width"][offset_of!(x265_picture, width) - 16852usize];
    ["Offset of field: x265_picture::reorderedPts"][offset_of!(x265_picture, reorderedPts) - 16856usize];
    ["Offset of field: x265_picture::rpu"][offset_of!(x265_picture, rpu) - 16864usize];
    ["Offset of field: x265_picture::fieldNum"][offset_of!(x265_picture, fieldNum) - 16880usize];
    ["Offset of field: x265_picture::picStruct"][offset_of!(x265_picture, picStruct) - 16884usize];
    ["Offset of field: x265_picture::durationInTicks"][offset_of!(x265_picture, durationInTicks) - 16888usize];
    ["Offset of field: x265_picture::layerID"][offset_of!(x265_picture, layerID) - 16892usize];
    ["Offset of field: x265_picture::format"][offset_of!(x265_picture, format) - 16896usize];
};
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct x265_cli_csp {
    pub planes: c_int,
    pub width: [c_int; 4usize],
    pub height: [c_int; 4usize],
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of x265_cli_csp"][size_of::<x265_cli_csp>() - 36usize];
    ["Alignment of x265_cli_csp"][align_of::<x265_cli_csp>() - 4usize];
    ["Offset of field: x265_cli_csp::planes"][offset_of!(x265_cli_csp, planes) - 0usize];
    ["Offset of field: x265_cli_csp::width"][offset_of!(x265_cli_csp, width) - 4usize];
    ["Offset of field: x265_cli_csp::height"][offset_of!(x265_cli_csp, height) - 20usize];
};
unsafe extern "C" {
    pub static x265_cli_csps: [x265_cli_csp; 6usize];
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct x265_sliceType_stats {
    pub avgQp: f64,
    pub bitrate: f64,
    pub psnrY: f64,
    pub psnrU: f64,
    pub psnrV: f64,
    pub ssim: f64,
    pub numPics: u32,
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of x265_sliceType_stats"][size_of::<x265_sliceType_stats>() - 56usize];
    ["Alignment of x265_sliceType_stats"][align_of::<x265_sliceType_stats>() - 8usize];
    ["Offset of field: x265_sliceType_stats::avgQp"][offset_of!(x265_sliceType_stats, avgQp) - 0usize];
    ["Offset of field: x265_sliceType_stats::bitrate"][offset_of!(x265_sliceType_stats, bitrate) - 8usize];
    ["Offset of field: x265_sliceType_stats::psnrY"][offset_of!(x265_sliceType_stats, psnrY) - 16usize];
    ["Offset of field: x265_sliceType_stats::psnrU"][offset_of!(x265_sliceType_stats, psnrU) - 24usize];
    ["Offset of field: x265_sliceType_stats::psnrV"][offset_of!(x265_sliceType_stats, psnrV) - 32usize];
    ["Offset of field: x265_sliceType_stats::ssim"][offset_of!(x265_sliceType_stats, ssim) - 40usize];
    ["Offset of field: x265_sliceType_stats::numPics"][offset_of!(x265_sliceType_stats, numPics) - 48usize];
};
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct x265_stats {
    pub globalPsnrY: f64,
    pub globalPsnrU: f64,
    pub globalPsnrV: f64,
    pub globalPsnr: f64,
    pub globalSsim: f64,
    pub elapsedEncodeTime: f64,
    pub elapsedVideoTime: f64,
    pub bitrate: f64,
    pub aggregateVmafScore: f64,
    pub accBits: u64,
    pub encodedPictureCount: u32,
    pub totalWPFrames: u32,
    pub statsI: x265_sliceType_stats,
    pub statsP: x265_sliceType_stats,
    pub statsB: x265_sliceType_stats,
    pub maxCLL: u16,
    pub maxFALL: u16,
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of x265_stats"][size_of::<x265_stats>() - 264usize];
    ["Alignment of x265_stats"][align_of::<x265_stats>() - 8usize];
    ["Offset of field: x265_stats::globalPsnrY"][offset_of!(x265_stats, globalPsnrY) - 0usize];
    ["Offset of field: x265_stats::globalPsnrU"][offset_of!(x265_stats, globalPsnrU) - 8usize];
    ["Offset of field: x265_stats::globalPsnrV"][offset_of!(x265_stats, globalPsnrV) - 16usize];
    ["Offset of field: x265_stats::globalPsnr"][offset_of!(x265_stats, globalPsnr) - 24usize];
    ["Offset of field: x265_stats::globalSsim"][offset_of!(x265_stats, globalSsim) - 32usize];
    ["Offset of field: x265_stats::elapsedEncodeTime"][offset_of!(x265_stats, elapsedEncodeTime) - 40usize];
    ["Offset of field: x265_stats::elapsedVideoTime"][offset_of!(x265_stats, elapsedVideoTime) - 48usize];
    ["Offset of field: x265_stats::bitrate"][offset_of!(x265_stats, bitrate) - 56usize];
    ["Offset of field: x265_stats::aggregateVmafScore"][offset_of!(x265_stats, aggregateVmafScore) - 64usize];
    ["Offset of field: x265_stats::accBits"][offset_of!(x265_stats, accBits) - 72usize];
    ["Offset of field: x265_stats::encodedPictureCount"][offset_of!(x265_stats, encodedPictureCount) - 80usize];
    ["Offset of field: x265_stats::totalWPFrames"][offset_of!(x265_stats, totalWPFrames) - 84usize];
    ["Offset of field: x265_stats::statsI"][offset_of!(x265_stats, statsI) - 88usize];
    ["Offset of field: x265_stats::statsP"][offset_of!(x265_stats, statsP) - 144usize];
    ["Offset of field: x265_stats::statsB"][offset_of!(x265_stats, statsB) - 200usize];
    ["Offset of field: x265_stats::maxCLL"][offset_of!(x265_stats, maxCLL) - 256usize];
    ["Offset of field: x265_stats::maxFALL"][offset_of!(x265_stats, maxFALL) - 258usize];
};
unsafe extern "C" {
    pub static x265_motion_est_names: [*const c_char; 7usize];
}
unsafe extern "C" {
    pub static x265_source_csp_names: [*const c_char; 7usize];
}
unsafe extern "C" {
    pub static x265_video_format_names: [*const c_char; 7usize];
}
unsafe extern "C" {
    pub static x265_fullrange_names: [*const c_char; 3usize];
}
unsafe extern "C" {
    pub static x265_colorprim_names: [*const c_char; 14usize];
}
unsafe extern "C" {
    pub static x265_transfer_names: [*const c_char; 20usize];
}
unsafe extern "C" {
    pub static x265_colmatrix_names: [*const c_char; 17usize];
}
unsafe extern "C" {
    pub static x265_sar_names: [*const c_char; 18usize];
}
unsafe extern "C" {
    pub static x265_interlace_names: [*const c_char; 4usize];
}
unsafe extern "C" {
    pub static x265_analysis_names: [*const c_char; 4usize];
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct x265_zone {
    pub startFrame: c_int,
    pub endFrame: c_int,
    pub keyframeMax: c_int,
    pub bForceQp: c_int,
    pub qp: c_int,
    pub bitrateFactor: f32,
    pub zoneParam: *mut x265_param,
    pub relativeComplexity: *mut f64,
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of x265_zone"][size_of::<x265_zone>() - 40usize];
    ["Alignment of x265_zone"][align_of::<x265_zone>() - 8usize];
    ["Offset of field: x265_zone::startFrame"][offset_of!(x265_zone, startFrame) - 0usize];
    ["Offset of field: x265_zone::endFrame"][offset_of!(x265_zone, endFrame) - 4usize];
    ["Offset of field: x265_zone::keyframeMax"][offset_of!(x265_zone, keyframeMax) - 8usize];
    ["Offset of field: x265_zone::bForceQp"][offset_of!(x265_zone, bForceQp) - 12usize];
    ["Offset of field: x265_zone::qp"][offset_of!(x265_zone, qp) - 16usize];
    ["Offset of field: x265_zone::bitrateFactor"][offset_of!(x265_zone, bitrateFactor) - 20usize];
    ["Offset of field: x265_zone::zoneParam"][offset_of!(x265_zone, zoneParam) - 24usize];
    ["Offset of field: x265_zone::relativeComplexity"][offset_of!(x265_zone, relativeComplexity) - 32usize];
};
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct x265_vmaf_data {
    pub width: c_int,
    pub height: c_int,
    pub offset: usize,
    pub internalBitDepth: c_int,
    pub reference_file: *mut FILE,
    pub distorted_file: *mut FILE,
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of x265_vmaf_data"][size_of::<x265_vmaf_data>() - 40usize];
    ["Alignment of x265_vmaf_data"][align_of::<x265_vmaf_data>() - 8usize];
    ["Offset of field: x265_vmaf_data::width"][offset_of!(x265_vmaf_data, width) - 0usize];
    ["Offset of field: x265_vmaf_data::height"][offset_of!(x265_vmaf_data, height) - 4usize];
    ["Offset of field: x265_vmaf_data::offset"][offset_of!(x265_vmaf_data, offset) - 8usize];
    ["Offset of field: x265_vmaf_data::internalBitDepth"][offset_of!(x265_vmaf_data, internalBitDepth) - 16usize];
    ["Offset of field: x265_vmaf_data::reference_file"][offset_of!(x265_vmaf_data, reference_file) - 24usize];
    ["Offset of field: x265_vmaf_data::distorted_file"][offset_of!(x265_vmaf_data, distorted_file) - 32usize];
};
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct x265_vmaf_framedata {
    pub width: c_int,
    pub height: c_int,
    pub frame_set: c_int,
    pub internalBitDepth: c_int,
    pub reference_frame: *mut c_void,
    pub distorted_frame: *mut c_void,
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of x265_vmaf_framedata"][size_of::<x265_vmaf_framedata>() - 32usize];
    ["Alignment of x265_vmaf_framedata"][align_of::<x265_vmaf_framedata>() - 8usize];
    ["Offset of field: x265_vmaf_framedata::width"][offset_of!(x265_vmaf_framedata, width) - 0usize];
    ["Offset of field: x265_vmaf_framedata::height"][offset_of!(x265_vmaf_framedata, height) - 4usize];
    ["Offset of field: x265_vmaf_framedata::frame_set"][offset_of!(x265_vmaf_framedata, frame_set) - 8usize];
    ["Offset of field: x265_vmaf_framedata::internalBitDepth"][offset_of!(x265_vmaf_framedata, internalBitDepth) - 12usize];
    ["Offset of field: x265_vmaf_framedata::reference_frame"][offset_of!(x265_vmaf_framedata, reference_frame) - 16usize];
    ["Offset of field: x265_vmaf_framedata::distorted_frame"][offset_of!(x265_vmaf_framedata, distorted_frame) - 24usize];
};
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct x265_vmaf_commondata {
    pub format: *mut c_char,
    pub model_path: *mut c_char,
    pub log_path: *mut c_char,
    pub log_fmt: *mut c_char,
    pub disable_clip: c_int,
    pub disable_avx: c_int,
    pub enable_transform: c_int,
    pub phone_model: c_int,
    pub psnr: c_int,
    pub ssim: c_int,
    pub ms_ssim: c_int,
    pub pool: *mut c_char,
    pub thread: c_int,
    pub subsample: c_int,
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of x265_vmaf_commondata"][size_of::<x265_vmaf_commondata>() - 80usize];
    ["Alignment of x265_vmaf_commondata"][align_of::<x265_vmaf_commondata>() - 8usize];
    ["Offset of field: x265_vmaf_commondata::format"][offset_of!(x265_vmaf_commondata, format) - 0usize];
    ["Offset of field: x265_vmaf_commondata::model_path"][offset_of!(x265_vmaf_commondata, model_path) - 8usize];
    ["Offset of field: x265_vmaf_commondata::log_path"][offset_of!(x265_vmaf_commondata, log_path) - 16usize];
    ["Offset of field: x265_vmaf_commondata::log_fmt"][offset_of!(x265_vmaf_commondata, log_fmt) - 24usize];
    ["Offset of field: x265_vmaf_commondata::disable_clip"][offset_of!(x265_vmaf_commondata, disable_clip) - 32usize];
    ["Offset of field: x265_vmaf_commondata::disable_avx"][offset_of!(x265_vmaf_commondata, disable_avx) - 36usize];
    ["Offset of field: x265_vmaf_commondata::enable_transform"][offset_of!(x265_vmaf_commondata, enable_transform) - 40usize];
    ["Offset of field: x265_vmaf_commondata::phone_model"][offset_of!(x265_vmaf_commondata, phone_model) - 44usize];
    ["Offset of field: x265_vmaf_commondata::psnr"][offset_of!(x265_vmaf_commondata, psnr) - 48usize];
    ["Offset of field: x265_vmaf_commondata::ssim"][offset_of!(x265_vmaf_commondata, ssim) - 52usize];
    ["Offset of field: x265_vmaf_commondata::ms_ssim"][offset_of!(x265_vmaf_commondata, ms_ssim) - 56usize];
    ["Offset of field: x265_vmaf_commondata::pool"][offset_of!(x265_vmaf_commondata, pool) - 64usize];
    ["Offset of field: x265_vmaf_commondata::thread"][offset_of!(x265_vmaf_commondata, thread) - 72usize];
    ["Offset of field: x265_vmaf_commondata::subsample"][offset_of!(x265_vmaf_commondata, subsample) - 76usize];
};
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct x265_temporal_layer {
    pub poc_offset: c_int,
    pub layer: i8,
    pub qp_offset: i8,
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of x265_temporal_layer"][size_of::<x265_temporal_layer>() - 8usize];
    ["Alignment of x265_temporal_layer"][align_of::<x265_temporal_layer>() - 4usize];
    ["Offset of field: x265_temporal_layer::poc_offset"][offset_of!(x265_temporal_layer, poc_offset) - 0usize];
    ["Offset of field: x265_temporal_layer::layer"][offset_of!(x265_temporal_layer, layer) - 4usize];
    ["Offset of field: x265_temporal_layer::qp_offset"][offset_of!(x265_temporal_layer, qp_offset) - 5usize];
};
unsafe extern "C" {
    pub static x265_temporal_layer_bframes: [i8; 7usize];
}
unsafe extern "C" {
    pub static x265_gop_ra_length: [i8; 3usize];
}
unsafe extern "C" {
    pub static mut x265_gop_ra: [[x265_temporal_layer; 16usize]; 3usize];
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct x265_param {
    pub cpuid: c_int,
    pub frameNumThreads: c_int,
    pub numaPools: [c_char; 256usize],
    pub bEnableWavefront: c_int,
    pub bDistributeModeAnalysis: c_int,
    pub bDistributeMotionEstimation: c_int,
    pub bThreadedME: c_int,
    pub bLogCuStats: c_int,
    pub bEnablePsnr: c_int,
    pub bEnableSsim: c_int,
    pub logLevel: c_int,
    pub csvLogLevel: c_int,
    pub csvfn: [c_char; 256usize],
    pub internalBitDepth: c_int,
    pub internalCsp: c_int,
    pub fpsNum: u32,
    pub fpsDenom: u32,
    pub sourceWidth: c_int,
    pub sourceHeight: c_int,
    pub interlaceMode: c_int,
    pub totalFrames: c_int,
    pub levelIdc: c_int,
    pub bHighTier: c_int,
    pub uhdBluray: c_int,
    pub maxNumReferences: c_int,
    pub bAllowNonConformance: c_int,
    pub bRepeatHeaders: c_int,
    pub bAnnexB: c_int,
    pub bEnableAccessUnitDelimiters: c_int,
    pub bEmitHRDSEI: c_int,
    pub bEmitFrameFieldInfo: c_int,
    pub bEmitInfoSEI: c_int,
    pub decodedPictureHashSEI: c_int,
    pub bEnableTemporalSubLayers: c_int,
    pub bOpenGOP: c_int,
    pub craNal: c_int,
    pub keyframeMin: c_int,
    pub keyframeMax: c_int,
    pub bframes: c_int,
    pub bFrameAdaptive: c_int,
    pub bBPyramid: c_int,
    pub bFrameBias: c_int,
    pub lookaheadDepth: c_int,
    pub lookaheadSlices: c_int,
    pub scenecutThreshold: c_int,
    pub bIntraRefresh: c_int,
    pub maxCUSize: u32,
    pub minCUSize: u32,
    pub bEnableRectInter: c_int,
    pub bEnableAMP: c_int,
    pub maxTUSize: u32,
    pub tuQTMaxInterDepth: u32,
    pub tuQTMaxIntraDepth: u32,
    pub limitTU: u32,
    pub rdoqLevel: c_int,
    pub bEnableSignHiding: c_int,
    pub bEnableTransformSkip: c_int,
    pub noiseReductionIntra: c_int,
    pub noiseReductionInter: c_int,
    pub scalingLists: [c_char; 256usize],
    pub bEnableConstrainedIntra: c_int,
    pub bEnableStrongIntraSmoothing: c_int,
    pub maxNumMergeCand: u32,
    pub limitReferences: u32,
    pub limitModes: u32,
    pub searchMethod: c_int,
    pub subpelRefine: c_int,
    pub searchRange: c_int,
    pub bEnableTemporalMvp: c_int,
    pub bEnableHME: c_int,
    pub hmeSearchMethod: [c_int; 3usize],
    pub bEnableWeightedPred: c_int,
    pub bEnableWeightedBiPred: c_int,
    pub bSourceReferenceEstimation: c_int,
    pub bEnableLoopFilter: c_int,
    pub deblockingFilterTCOffset: c_int,
    pub deblockingFilterBetaOffset: c_int,
    pub bEnableSAO: c_int,
    pub bSaoNonDeblocked: c_int,
    pub selectiveSAO: c_int,
    pub rdLevel: c_int,
    pub bEnableEarlySkip: c_int,
    pub recursionSkipMode: c_int,
    pub bEnableFastIntra: c_int,
    pub bEnableTSkipFast: c_int,
    pub bCULossless: c_int,
    pub bIntraInBFrames: c_int,
    pub rdPenalty: c_int,
    pub psyRd: f64,
    pub psyRdoq: f64,
    pub bEnableRdRefine: c_int,
    pub analysisReuseMode: c_int,
    pub analysisReuseFileName: [c_char; 256usize],
    pub bLossless: c_int,
    pub cbQpOffset: c_int,
    pub crQpOffset: c_int,
    pub preferredTransferCharacteristics: c_int,
    pub pictureStructure: c_int,
    pub rc: x265_param__bindgen_ty_1,
    pub vui: x265_param__bindgen_ty_2,
    pub masteringDisplayColorVolume: [c_char; 256usize],
    pub maxCLL: u16,
    pub maxFALL: u16,
    pub minLuma: u16,
    pub maxLuma: u16,
    pub log2MaxPocLsb: c_int,
    pub bEmitVUITimingInfo: c_int,
    pub bEmitVUIHRDInfo: c_int,
    pub maxSlices: c_uint,
    pub bOptQpPPS: c_int,
    pub bOptRefListLengthPPS: c_int,
    pub bMultiPassOptRPS: c_int,
    pub scenecutBias: f64,
    pub lookaheadThreads: c_int,
    pub bOptCUDeltaQP: c_int,
    pub analysisMultiPassRefine: c_int,
    pub analysisMultiPassDistortion: c_int,
    pub bAQMotion: c_int,
    pub bSsimRd: c_int,
    pub dynamicRd: f64,
    pub bEmitHDRSEI: c_int,
    pub bHDROpt: c_int,
    pub analysisReuseLevel: c_int,
    pub bLimitSAO: c_int,
    pub toneMapFile: [c_char; 256usize],
    pub bDhdr10opt: c_int,
    pub bCTUInfo: c_int,
    pub bUseRcStats: c_int,
    pub scaleFactor: c_int,
    pub intraRefine: c_int,
    pub interRefine: c_int,
    pub mvRefine: c_int,
    pub maxLog2CUSize: u32,
    pub maxCUDepth: u32,
    pub unitSizeDepth: u32,
    pub num4x4Partitions: u32,
    pub bUseAnalysisFile: c_int,
    pub csvfpt: *mut FILE,
    pub forceFlush: c_int,
    pub bEnableSplitRdSkip: c_int,
    pub bDisableLookahead: c_int,
    pub bLowPassDct: c_int,
    pub vbvBufferEnd: f64,
    pub vbvEndFrameAdjust: f64,
    pub bAnalysisType: c_int,
    pub bCopyPicToFrame: c_int,
    pub gopLookahead: c_int,
    pub analysisSave: [c_char; 256usize],
    pub analysisLoad: [c_char; 256usize],
    pub radl: c_int,
    pub maxAUSizeFactor: f64,
    pub bEmitIDRRecoverySEI: c_int,
    pub bDynamicRefine: c_int,
    pub bSingleSeiNal: c_int,
    pub chunkStart: c_int,
    pub chunkEnd: c_int,
    pub naluFile: [c_char; 256usize],
    pub dolbyProfile: c_int,
    pub bEnableHRDConcatFlag: c_int,
    pub ctuDistortionRefine: c_int,
    pub bEnableSvtHevc: c_int,
    pub svtHevcParam: *mut c_void,
    pub bEnableFades: c_int,
    pub bField: c_int,
    pub bEmitCLL: c_int,
    pub bEnableFrameDuplication: c_int,
    pub dupThreshold: c_int,
    pub sourceBitDepth: c_int,
    pub reconfigWindowSize: u32,
    pub bResetZoneConfig: c_int,
    pub bNoResetZoneConfig: c_int,
    pub bEnableSceneCutAwareQp: c_int,
    pub fwdMaxScenecutWindow: c_int,
    pub fwdScenecutWindow: [c_int; 6usize],
    pub fwdRefQpDelta: [f64; 6usize],
    pub fwdNonRefQpDelta: [f64; 6usize],
    pub bHistBasedSceneCut: c_int,
    pub hmeRange: [c_int; 3usize],
    pub bHDR10Opt: c_int,
    pub bEmitHDR10SEI: c_int,
    pub analysisSaveReuseLevel: c_int,
    pub analysisLoadReuseLevel: c_int,
    pub confWinRightOffset: c_int,
    pub confWinBottomOffset: c_int,
    pub edgeVarThreshold: f32,
    pub decoderVbvMaxRate: c_int,
    pub bliveVBV2pass: c_int,
    pub minVbvFullness: f64,
    pub maxVbvFullness: f64,
    pub bwdMaxScenecutWindow: c_int,
    pub bwdScenecutWindow: [c_int; 6usize],
    pub bwdRefQpDelta: [f64; 6usize],
    pub bwdNonRefQpDelta: [f64; 6usize],
    pub videoSignalTypePreset: [c_char; 256usize],
    pub bEnableEndOfBitstream: c_int,
    pub bEnableEndOfSequence: c_int,
    pub filmGrain: *mut c_char,
    pub aomFilmGrain: *mut c_char,
    pub bEnableTemporalFilter: c_int,
    pub mcstfFrameRange: c_int,
    pub bSelectiveMCSTF: c_int,
    pub tmeTaskBlockSize: c_int,
    pub tmeNumBufferRows: c_int,
    pub tmeNumThreads: c_int,
    pub bEnableSBRC: c_int,
    pub bEnableAlpha: c_int,
    pub numScalableLayers: c_int,
    pub numViews: c_int,
    pub format: c_int,
    pub numLayers: c_int,
    pub bEnableSCC: c_int,
    pub bConfigRCFrame: c_int,
    pub isAbrLadderEnable: c_int,
    pub tune: *const c_char,
    pub foveaGazeX: f32,
    pub foveaGazeY: f32,
    pub foveaDelta: f32,
    pub foveaSigma: f32,
    pub foveaGazeFile: *mut c_char,
    pub framePacking: c_int,
    pub bUserSEIRaw: c_int,
    pub bEnableMLCTUPred: c_int,
    pub mlModelDir: [c_char; 256usize],
    pub bPyramidQpScale: f64,
    pub bEnableIntra64x64: c_int,
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct x265_param__bindgen_ty_1 {
    pub rateControlMode: c_int,
    pub qp: c_int,
    pub bitrate: c_int,
    pub qCompress: f64,
    pub ipFactor: f64,
    pub pbFactor: f64,
    pub rfConstant: f64,
    pub qpStep: c_int,
    pub aqMode: c_int,
    pub hevcAq: c_int,
    pub aqStrength: f64,
    pub qpAdaptationRange: f64,
    pub vbvMaxBitrate: c_int,
    pub vbvBufferSize: c_int,
    pub vbvBufferInit: f64,
    pub cuTree: c_int,
    pub rfConstantMax: f64,
    pub rfConstantMin: f64,
    pub bStatWrite: c_int,
    pub bStatRead: c_int,
    pub statFileName: [c_char; 256usize],
    pub qblur: f64,
    pub complexityBlur: f64,
    pub bEnableSlowFirstPass: c_int,
    pub zoneCount: c_int,
    pub zones: *mut x265_zone,
    pub zonefileCount: c_int,
    pub lambdaFileName: [c_char; 256usize],
    pub bStrictCbr: c_int,
    pub qgSize: u32,
    pub bEnableGrain: c_int,
    pub qpMax: c_int,
    pub qpMin: c_int,
    pub bEnableConstVbv: c_int,
    pub bEncFocusedFramesOnly: c_int,
    pub dataShareMode: c_int,
    pub sharedMemName: [c_char; 256usize],
    pub bVfrFlag: c_int,
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of x265_param__bindgen_ty_1"][size_of::<x265_param__bindgen_ty_1>() - 968usize];
    ["Alignment of x265_param__bindgen_ty_1"][align_of::<x265_param__bindgen_ty_1>() - 8usize];
    ["Offset of field: x265_param__bindgen_ty_1::rateControlMode"][offset_of!(x265_param__bindgen_ty_1, rateControlMode) - 0usize];
    ["Offset of field: x265_param__bindgen_ty_1::qp"][offset_of!(x265_param__bindgen_ty_1, qp) - 4usize];
    ["Offset of field: x265_param__bindgen_ty_1::bitrate"][offset_of!(x265_param__bindgen_ty_1, bitrate) - 8usize];
    ["Offset of field: x265_param__bindgen_ty_1::qCompress"][offset_of!(x265_param__bindgen_ty_1, qCompress) - 16usize];
    ["Offset of field: x265_param__bindgen_ty_1::ipFactor"][offset_of!(x265_param__bindgen_ty_1, ipFactor) - 24usize];
    ["Offset of field: x265_param__bindgen_ty_1::pbFactor"][offset_of!(x265_param__bindgen_ty_1, pbFactor) - 32usize];
    ["Offset of field: x265_param__bindgen_ty_1::rfConstant"][offset_of!(x265_param__bindgen_ty_1, rfConstant) - 40usize];
    ["Offset of field: x265_param__bindgen_ty_1::qpStep"][offset_of!(x265_param__bindgen_ty_1, qpStep) - 48usize];
    ["Offset of field: x265_param__bindgen_ty_1::aqMode"][offset_of!(x265_param__bindgen_ty_1, aqMode) - 52usize];
    ["Offset of field: x265_param__bindgen_ty_1::hevcAq"][offset_of!(x265_param__bindgen_ty_1, hevcAq) - 56usize];
    ["Offset of field: x265_param__bindgen_ty_1::aqStrength"][offset_of!(x265_param__bindgen_ty_1, aqStrength) - 64usize];
    ["Offset of field: x265_param__bindgen_ty_1::qpAdaptationRange"][offset_of!(x265_param__bindgen_ty_1, qpAdaptationRange) - 72usize];
    ["Offset of field: x265_param__bindgen_ty_1::vbvMaxBitrate"][offset_of!(x265_param__bindgen_ty_1, vbvMaxBitrate) - 80usize];
    ["Offset of field: x265_param__bindgen_ty_1::vbvBufferSize"][offset_of!(x265_param__bindgen_ty_1, vbvBufferSize) - 84usize];
    ["Offset of field: x265_param__bindgen_ty_1::vbvBufferInit"][offset_of!(x265_param__bindgen_ty_1, vbvBufferInit) - 88usize];
    ["Offset of field: x265_param__bindgen_ty_1::cuTree"][offset_of!(x265_param__bindgen_ty_1, cuTree) - 96usize];
    ["Offset of field: x265_param__bindgen_ty_1::rfConstantMax"][offset_of!(x265_param__bindgen_ty_1, rfConstantMax) - 104usize];
    ["Offset of field: x265_param__bindgen_ty_1::rfConstantMin"][offset_of!(x265_param__bindgen_ty_1, rfConstantMin) - 112usize];
    ["Offset of field: x265_param__bindgen_ty_1::bStatWrite"][offset_of!(x265_param__bindgen_ty_1, bStatWrite) - 120usize];
    ["Offset of field: x265_param__bindgen_ty_1::bStatRead"][offset_of!(x265_param__bindgen_ty_1, bStatRead) - 124usize];
    ["Offset of field: x265_param__bindgen_ty_1::statFileName"][offset_of!(x265_param__bindgen_ty_1, statFileName) - 128usize];
    ["Offset of field: x265_param__bindgen_ty_1::qblur"][offset_of!(x265_param__bindgen_ty_1, qblur) - 384usize];
    ["Offset of field: x265_param__bindgen_ty_1::complexityBlur"][offset_of!(x265_param__bindgen_ty_1, complexityBlur) - 392usize];
    ["Offset of field: x265_param__bindgen_ty_1::bEnableSlowFirstPass"][offset_of!(x265_param__bindgen_ty_1, bEnableSlowFirstPass) - 400usize];
    ["Offset of field: x265_param__bindgen_ty_1::zoneCount"][offset_of!(x265_param__bindgen_ty_1, zoneCount) - 404usize];
    ["Offset of field: x265_param__bindgen_ty_1::zones"][offset_of!(x265_param__bindgen_ty_1, zones) - 408usize];
    ["Offset of field: x265_param__bindgen_ty_1::zonefileCount"][offset_of!(x265_param__bindgen_ty_1, zonefileCount) - 416usize];
    ["Offset of field: x265_param__bindgen_ty_1::lambdaFileName"][offset_of!(x265_param__bindgen_ty_1, lambdaFileName) - 420usize];
    ["Offset of field: x265_param__bindgen_ty_1::bStrictCbr"][offset_of!(x265_param__bindgen_ty_1, bStrictCbr) - 676usize];
    ["Offset of field: x265_param__bindgen_ty_1::qgSize"][offset_of!(x265_param__bindgen_ty_1, qgSize) - 680usize];
    ["Offset of field: x265_param__bindgen_ty_1::bEnableGrain"][offset_of!(x265_param__bindgen_ty_1, bEnableGrain) - 684usize];
    ["Offset of field: x265_param__bindgen_ty_1::qpMax"][offset_of!(x265_param__bindgen_ty_1, qpMax) - 688usize];
    ["Offset of field: x265_param__bindgen_ty_1::qpMin"][offset_of!(x265_param__bindgen_ty_1, qpMin) - 692usize];
    ["Offset of field: x265_param__bindgen_ty_1::bEnableConstVbv"][offset_of!(x265_param__bindgen_ty_1, bEnableConstVbv) - 696usize];
    ["Offset of field: x265_param__bindgen_ty_1::bEncFocusedFramesOnly"][offset_of!(x265_param__bindgen_ty_1, bEncFocusedFramesOnly) - 700usize];
    ["Offset of field: x265_param__bindgen_ty_1::dataShareMode"][offset_of!(x265_param__bindgen_ty_1, dataShareMode) - 704usize];
    ["Offset of field: x265_param__bindgen_ty_1::sharedMemName"][offset_of!(x265_param__bindgen_ty_1, sharedMemName) - 708usize];
    ["Offset of field: x265_param__bindgen_ty_1::bVfrFlag"][offset_of!(x265_param__bindgen_ty_1, bVfrFlag) - 964usize];
};
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct x265_param__bindgen_ty_2 {
    pub aspectRatioIdc: c_int,
    pub sarWidth: c_int,
    pub sarHeight: c_int,
    pub bEnableOverscanInfoPresentFlag: c_int,
    pub bEnableOverscanAppropriateFlag: c_int,
    pub bEnableVideoSignalTypePresentFlag: c_int,
    pub videoFormat: c_int,
    pub bEnableVideoFullRangeFlag: c_int,
    pub bEnableColorDescriptionPresentFlag: c_int,
    pub colorPrimaries: c_int,
    pub transferCharacteristics: c_int,
    pub matrixCoeffs: c_int,
    pub bEnableChromaLocInfoPresentFlag: c_int,
    pub chromaSampleLocTypeTopField: c_int,
    pub chromaSampleLocTypeBottomField: c_int,
    pub bEnableDefaultDisplayWindowFlag: c_int,
    pub defDispWinLeftOffset: c_int,
    pub defDispWinRightOffset: c_int,
    pub defDispWinTopOffset: c_int,
    pub defDispWinBottomOffset: c_int,
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of x265_param__bindgen_ty_2"][size_of::<x265_param__bindgen_ty_2>() - 80usize];
    ["Alignment of x265_param__bindgen_ty_2"][align_of::<x265_param__bindgen_ty_2>() - 4usize];
    ["Offset of field: x265_param__bindgen_ty_2::aspectRatioIdc"][offset_of!(x265_param__bindgen_ty_2, aspectRatioIdc) - 0usize];
    ["Offset of field: x265_param__bindgen_ty_2::sarWidth"][offset_of!(x265_param__bindgen_ty_2, sarWidth) - 4usize];
    ["Offset of field: x265_param__bindgen_ty_2::sarHeight"][offset_of!(x265_param__bindgen_ty_2, sarHeight) - 8usize];
    ["Offset of field: x265_param__bindgen_ty_2::bEnableOverscanInfoPresentFlag"]
        [offset_of!(x265_param__bindgen_ty_2, bEnableOverscanInfoPresentFlag) - 12usize];
    ["Offset of field: x265_param__bindgen_ty_2::bEnableOverscanAppropriateFlag"]
        [offset_of!(x265_param__bindgen_ty_2, bEnableOverscanAppropriateFlag) - 16usize];
    ["Offset of field: x265_param__bindgen_ty_2::bEnableVideoSignalTypePresentFlag"]
        [offset_of!(x265_param__bindgen_ty_2, bEnableVideoSignalTypePresentFlag) - 20usize];
    ["Offset of field: x265_param__bindgen_ty_2::videoFormat"][offset_of!(x265_param__bindgen_ty_2, videoFormat) - 24usize];
    ["Offset of field: x265_param__bindgen_ty_2::bEnableVideoFullRangeFlag"]
        [offset_of!(x265_param__bindgen_ty_2, bEnableVideoFullRangeFlag) - 28usize];
    ["Offset of field: x265_param__bindgen_ty_2::bEnableColorDescriptionPresentFlag"]
        [offset_of!(x265_param__bindgen_ty_2, bEnableColorDescriptionPresentFlag) - 32usize];
    ["Offset of field: x265_param__bindgen_ty_2::colorPrimaries"][offset_of!(x265_param__bindgen_ty_2, colorPrimaries) - 36usize];
    ["Offset of field: x265_param__bindgen_ty_2::transferCharacteristics"][offset_of!(x265_param__bindgen_ty_2, transferCharacteristics) - 40usize];
    ["Offset of field: x265_param__bindgen_ty_2::matrixCoeffs"][offset_of!(x265_param__bindgen_ty_2, matrixCoeffs) - 44usize];
    ["Offset of field: x265_param__bindgen_ty_2::bEnableChromaLocInfoPresentFlag"]
        [offset_of!(x265_param__bindgen_ty_2, bEnableChromaLocInfoPresentFlag) - 48usize];
    ["Offset of field: x265_param__bindgen_ty_2::chromaSampleLocTypeTopField"]
        [offset_of!(x265_param__bindgen_ty_2, chromaSampleLocTypeTopField) - 52usize];
    ["Offset of field: x265_param__bindgen_ty_2::chromaSampleLocTypeBottomField"]
        [offset_of!(x265_param__bindgen_ty_2, chromaSampleLocTypeBottomField) - 56usize];
    ["Offset of field: x265_param__bindgen_ty_2::bEnableDefaultDisplayWindowFlag"]
        [offset_of!(x265_param__bindgen_ty_2, bEnableDefaultDisplayWindowFlag) - 60usize];
    ["Offset of field: x265_param__bindgen_ty_2::defDispWinLeftOffset"][offset_of!(x265_param__bindgen_ty_2, defDispWinLeftOffset) - 64usize];
    ["Offset of field: x265_param__bindgen_ty_2::defDispWinRightOffset"][offset_of!(x265_param__bindgen_ty_2, defDispWinRightOffset) - 68usize];
    ["Offset of field: x265_param__bindgen_ty_2::defDispWinTopOffset"][offset_of!(x265_param__bindgen_ty_2, defDispWinTopOffset) - 72usize];
    ["Offset of field: x265_param__bindgen_ty_2::defDispWinBottomOffset"][offset_of!(x265_param__bindgen_ty_2, defDispWinBottomOffset) - 76usize];
};
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of x265_param"][size_of::<x265_param>() - 5040usize];
    ["Alignment of x265_param"][align_of::<x265_param>() - 8usize];
    ["Offset of field: x265_param::cpuid"][offset_of!(x265_param, cpuid) - 0usize];
    ["Offset of field: x265_param::frameNumThreads"][offset_of!(x265_param, frameNumThreads) - 4usize];
    ["Offset of field: x265_param::numaPools"][offset_of!(x265_param, numaPools) - 8usize];
    ["Offset of field: x265_param::bEnableWavefront"][offset_of!(x265_param, bEnableWavefront) - 264usize];
    ["Offset of field: x265_param::bDistributeModeAnalysis"][offset_of!(x265_param, bDistributeModeAnalysis) - 268usize];
    ["Offset of field: x265_param::bDistributeMotionEstimation"][offset_of!(x265_param, bDistributeMotionEstimation) - 272usize];
    ["Offset of field: x265_param::bThreadedME"][offset_of!(x265_param, bThreadedME) - 276usize];
    ["Offset of field: x265_param::bLogCuStats"][offset_of!(x265_param, bLogCuStats) - 280usize];
    ["Offset of field: x265_param::bEnablePsnr"][offset_of!(x265_param, bEnablePsnr) - 284usize];
    ["Offset of field: x265_param::bEnableSsim"][offset_of!(x265_param, bEnableSsim) - 288usize];
    ["Offset of field: x265_param::logLevel"][offset_of!(x265_param, logLevel) - 292usize];
    ["Offset of field: x265_param::csvLogLevel"][offset_of!(x265_param, csvLogLevel) - 296usize];
    ["Offset of field: x265_param::csvfn"][offset_of!(x265_param, csvfn) - 300usize];
    ["Offset of field: x265_param::internalBitDepth"][offset_of!(x265_param, internalBitDepth) - 556usize];
    ["Offset of field: x265_param::internalCsp"][offset_of!(x265_param, internalCsp) - 560usize];
    ["Offset of field: x265_param::fpsNum"][offset_of!(x265_param, fpsNum) - 564usize];
    ["Offset of field: x265_param::fpsDenom"][offset_of!(x265_param, fpsDenom) - 568usize];
    ["Offset of field: x265_param::sourceWidth"][offset_of!(x265_param, sourceWidth) - 572usize];
    ["Offset of field: x265_param::sourceHeight"][offset_of!(x265_param, sourceHeight) - 576usize];
    ["Offset of field: x265_param::interlaceMode"][offset_of!(x265_param, interlaceMode) - 580usize];
    ["Offset of field: x265_param::totalFrames"][offset_of!(x265_param, totalFrames) - 584usize];
    ["Offset of field: x265_param::levelIdc"][offset_of!(x265_param, levelIdc) - 588usize];
    ["Offset of field: x265_param::bHighTier"][offset_of!(x265_param, bHighTier) - 592usize];
    ["Offset of field: x265_param::uhdBluray"][offset_of!(x265_param, uhdBluray) - 596usize];
    ["Offset of field: x265_param::maxNumReferences"][offset_of!(x265_param, maxNumReferences) - 600usize];
    ["Offset of field: x265_param::bAllowNonConformance"][offset_of!(x265_param, bAllowNonConformance) - 604usize];
    ["Offset of field: x265_param::bRepeatHeaders"][offset_of!(x265_param, bRepeatHeaders) - 608usize];
    ["Offset of field: x265_param::bAnnexB"][offset_of!(x265_param, bAnnexB) - 612usize];
    ["Offset of field: x265_param::bEnableAccessUnitDelimiters"][offset_of!(x265_param, bEnableAccessUnitDelimiters) - 616usize];
    ["Offset of field: x265_param::bEmitHRDSEI"][offset_of!(x265_param, bEmitHRDSEI) - 620usize];
    ["Offset of field: x265_param::bEmitFrameFieldInfo"][offset_of!(x265_param, bEmitFrameFieldInfo) - 624usize];
    ["Offset of field: x265_param::bEmitInfoSEI"][offset_of!(x265_param, bEmitInfoSEI) - 628usize];
    ["Offset of field: x265_param::decodedPictureHashSEI"][offset_of!(x265_param, decodedPictureHashSEI) - 632usize];
    ["Offset of field: x265_param::bEnableTemporalSubLayers"][offset_of!(x265_param, bEnableTemporalSubLayers) - 636usize];
    ["Offset of field: x265_param::bOpenGOP"][offset_of!(x265_param, bOpenGOP) - 640usize];
    ["Offset of field: x265_param::craNal"][offset_of!(x265_param, craNal) - 644usize];
    ["Offset of field: x265_param::keyframeMin"][offset_of!(x265_param, keyframeMin) - 648usize];
    ["Offset of field: x265_param::keyframeMax"][offset_of!(x265_param, keyframeMax) - 652usize];
    ["Offset of field: x265_param::bframes"][offset_of!(x265_param, bframes) - 656usize];
    ["Offset of field: x265_param::bFrameAdaptive"][offset_of!(x265_param, bFrameAdaptive) - 660usize];
    ["Offset of field: x265_param::bBPyramid"][offset_of!(x265_param, bBPyramid) - 664usize];
    ["Offset of field: x265_param::bFrameBias"][offset_of!(x265_param, bFrameBias) - 668usize];
    ["Offset of field: x265_param::lookaheadDepth"][offset_of!(x265_param, lookaheadDepth) - 672usize];
    ["Offset of field: x265_param::lookaheadSlices"][offset_of!(x265_param, lookaheadSlices) - 676usize];
    ["Offset of field: x265_param::scenecutThreshold"][offset_of!(x265_param, scenecutThreshold) - 680usize];
    ["Offset of field: x265_param::bIntraRefresh"][offset_of!(x265_param, bIntraRefresh) - 684usize];
    ["Offset of field: x265_param::maxCUSize"][offset_of!(x265_param, maxCUSize) - 688usize];
    ["Offset of field: x265_param::minCUSize"][offset_of!(x265_param, minCUSize) - 692usize];
    ["Offset of field: x265_param::bEnableRectInter"][offset_of!(x265_param, bEnableRectInter) - 696usize];
    ["Offset of field: x265_param::bEnableAMP"][offset_of!(x265_param, bEnableAMP) - 700usize];
    ["Offset of field: x265_param::maxTUSize"][offset_of!(x265_param, maxTUSize) - 704usize];
    ["Offset of field: x265_param::tuQTMaxInterDepth"][offset_of!(x265_param, tuQTMaxInterDepth) - 708usize];
    ["Offset of field: x265_param::tuQTMaxIntraDepth"][offset_of!(x265_param, tuQTMaxIntraDepth) - 712usize];
    ["Offset of field: x265_param::limitTU"][offset_of!(x265_param, limitTU) - 716usize];
    ["Offset of field: x265_param::rdoqLevel"][offset_of!(x265_param, rdoqLevel) - 720usize];
    ["Offset of field: x265_param::bEnableSignHiding"][offset_of!(x265_param, bEnableSignHiding) - 724usize];
    ["Offset of field: x265_param::bEnableTransformSkip"][offset_of!(x265_param, bEnableTransformSkip) - 728usize];
    ["Offset of field: x265_param::noiseReductionIntra"][offset_of!(x265_param, noiseReductionIntra) - 732usize];
    ["Offset of field: x265_param::noiseReductionInter"][offset_of!(x265_param, noiseReductionInter) - 736usize];
    ["Offset of field: x265_param::scalingLists"][offset_of!(x265_param, scalingLists) - 740usize];
    ["Offset of field: x265_param::bEnableConstrainedIntra"][offset_of!(x265_param, bEnableConstrainedIntra) - 996usize];
    ["Offset of field: x265_param::bEnableStrongIntraSmoothing"][offset_of!(x265_param, bEnableStrongIntraSmoothing) - 1000usize];
    ["Offset of field: x265_param::maxNumMergeCand"][offset_of!(x265_param, maxNumMergeCand) - 1004usize];
    ["Offset of field: x265_param::limitReferences"][offset_of!(x265_param, limitReferences) - 1008usize];
    ["Offset of field: x265_param::limitModes"][offset_of!(x265_param, limitModes) - 1012usize];
    ["Offset of field: x265_param::searchMethod"][offset_of!(x265_param, searchMethod) - 1016usize];
    ["Offset of field: x265_param::subpelRefine"][offset_of!(x265_param, subpelRefine) - 1020usize];
    ["Offset of field: x265_param::searchRange"][offset_of!(x265_param, searchRange) - 1024usize];
    ["Offset of field: x265_param::bEnableTemporalMvp"][offset_of!(x265_param, bEnableTemporalMvp) - 1028usize];
    ["Offset of field: x265_param::bEnableHME"][offset_of!(x265_param, bEnableHME) - 1032usize];
    ["Offset of field: x265_param::hmeSearchMethod"][offset_of!(x265_param, hmeSearchMethod) - 1036usize];
    ["Offset of field: x265_param::bEnableWeightedPred"][offset_of!(x265_param, bEnableWeightedPred) - 1048usize];
    ["Offset of field: x265_param::bEnableWeightedBiPred"][offset_of!(x265_param, bEnableWeightedBiPred) - 1052usize];
    ["Offset of field: x265_param::bSourceReferenceEstimation"][offset_of!(x265_param, bSourceReferenceEstimation) - 1056usize];
    ["Offset of field: x265_param::bEnableLoopFilter"][offset_of!(x265_param, bEnableLoopFilter) - 1060usize];
    ["Offset of field: x265_param::deblockingFilterTCOffset"][offset_of!(x265_param, deblockingFilterTCOffset) - 1064usize];
    ["Offset of field: x265_param::deblockingFilterBetaOffset"][offset_of!(x265_param, deblockingFilterBetaOffset) - 1068usize];
    ["Offset of field: x265_param::bEnableSAO"][offset_of!(x265_param, bEnableSAO) - 1072usize];
    ["Offset of field: x265_param::bSaoNonDeblocked"][offset_of!(x265_param, bSaoNonDeblocked) - 1076usize];
    ["Offset of field: x265_param::selectiveSAO"][offset_of!(x265_param, selectiveSAO) - 1080usize];
    ["Offset of field: x265_param::rdLevel"][offset_of!(x265_param, rdLevel) - 1084usize];
    ["Offset of field: x265_param::bEnableEarlySkip"][offset_of!(x265_param, bEnableEarlySkip) - 1088usize];
    ["Offset of field: x265_param::recursionSkipMode"][offset_of!(x265_param, recursionSkipMode) - 1092usize];
    ["Offset of field: x265_param::bEnableFastIntra"][offset_of!(x265_param, bEnableFastIntra) - 1096usize];
    ["Offset of field: x265_param::bEnableTSkipFast"][offset_of!(x265_param, bEnableTSkipFast) - 1100usize];
    ["Offset of field: x265_param::bCULossless"][offset_of!(x265_param, bCULossless) - 1104usize];
    ["Offset of field: x265_param::bIntraInBFrames"][offset_of!(x265_param, bIntraInBFrames) - 1108usize];
    ["Offset of field: x265_param::rdPenalty"][offset_of!(x265_param, rdPenalty) - 1112usize];
    ["Offset of field: x265_param::psyRd"][offset_of!(x265_param, psyRd) - 1120usize];
    ["Offset of field: x265_param::psyRdoq"][offset_of!(x265_param, psyRdoq) - 1128usize];
    ["Offset of field: x265_param::bEnableRdRefine"][offset_of!(x265_param, bEnableRdRefine) - 1136usize];
    ["Offset of field: x265_param::analysisReuseMode"][offset_of!(x265_param, analysisReuseMode) - 1140usize];
    ["Offset of field: x265_param::analysisReuseFileName"][offset_of!(x265_param, analysisReuseFileName) - 1144usize];
    ["Offset of field: x265_param::bLossless"][offset_of!(x265_param, bLossless) - 1400usize];
    ["Offset of field: x265_param::cbQpOffset"][offset_of!(x265_param, cbQpOffset) - 1404usize];
    ["Offset of field: x265_param::crQpOffset"][offset_of!(x265_param, crQpOffset) - 1408usize];
    ["Offset of field: x265_param::preferredTransferCharacteristics"][offset_of!(x265_param, preferredTransferCharacteristics) - 1412usize];
    ["Offset of field: x265_param::pictureStructure"][offset_of!(x265_param, pictureStructure) - 1416usize];
    ["Offset of field: x265_param::rc"][offset_of!(x265_param, rc) - 1424usize];
    ["Offset of field: x265_param::vui"][offset_of!(x265_param, vui) - 2392usize];
    ["Offset of field: x265_param::masteringDisplayColorVolume"][offset_of!(x265_param, masteringDisplayColorVolume) - 2472usize];
    ["Offset of field: x265_param::maxCLL"][offset_of!(x265_param, maxCLL) - 2728usize];
    ["Offset of field: x265_param::maxFALL"][offset_of!(x265_param, maxFALL) - 2730usize];
    ["Offset of field: x265_param::minLuma"][offset_of!(x265_param, minLuma) - 2732usize];
    ["Offset of field: x265_param::maxLuma"][offset_of!(x265_param, maxLuma) - 2734usize];
    ["Offset of field: x265_param::log2MaxPocLsb"][offset_of!(x265_param, log2MaxPocLsb) - 2736usize];
    ["Offset of field: x265_param::bEmitVUITimingInfo"][offset_of!(x265_param, bEmitVUITimingInfo) - 2740usize];
    ["Offset of field: x265_param::bEmitVUIHRDInfo"][offset_of!(x265_param, bEmitVUIHRDInfo) - 2744usize];
    ["Offset of field: x265_param::maxSlices"][offset_of!(x265_param, maxSlices) - 2748usize];
    ["Offset of field: x265_param::bOptQpPPS"][offset_of!(x265_param, bOptQpPPS) - 2752usize];
    ["Offset of field: x265_param::bOptRefListLengthPPS"][offset_of!(x265_param, bOptRefListLengthPPS) - 2756usize];
    ["Offset of field: x265_param::bMultiPassOptRPS"][offset_of!(x265_param, bMultiPassOptRPS) - 2760usize];
    ["Offset of field: x265_param::scenecutBias"][offset_of!(x265_param, scenecutBias) - 2768usize];
    ["Offset of field: x265_param::lookaheadThreads"][offset_of!(x265_param, lookaheadThreads) - 2776usize];
    ["Offset of field: x265_param::bOptCUDeltaQP"][offset_of!(x265_param, bOptCUDeltaQP) - 2780usize];
    ["Offset of field: x265_param::analysisMultiPassRefine"][offset_of!(x265_param, analysisMultiPassRefine) - 2784usize];
    ["Offset of field: x265_param::analysisMultiPassDistortion"][offset_of!(x265_param, analysisMultiPassDistortion) - 2788usize];
    ["Offset of field: x265_param::bAQMotion"][offset_of!(x265_param, bAQMotion) - 2792usize];
    ["Offset of field: x265_param::bSsimRd"][offset_of!(x265_param, bSsimRd) - 2796usize];
    ["Offset of field: x265_param::dynamicRd"][offset_of!(x265_param, dynamicRd) - 2800usize];
    ["Offset of field: x265_param::bEmitHDRSEI"][offset_of!(x265_param, bEmitHDRSEI) - 2808usize];
    ["Offset of field: x265_param::bHDROpt"][offset_of!(x265_param, bHDROpt) - 2812usize];
    ["Offset of field: x265_param::analysisReuseLevel"][offset_of!(x265_param, analysisReuseLevel) - 2816usize];
    ["Offset of field: x265_param::bLimitSAO"][offset_of!(x265_param, bLimitSAO) - 2820usize];
    ["Offset of field: x265_param::toneMapFile"][offset_of!(x265_param, toneMapFile) - 2824usize];
    ["Offset of field: x265_param::bDhdr10opt"][offset_of!(x265_param, bDhdr10opt) - 3080usize];
    ["Offset of field: x265_param::bCTUInfo"][offset_of!(x265_param, bCTUInfo) - 3084usize];
    ["Offset of field: x265_param::bUseRcStats"][offset_of!(x265_param, bUseRcStats) - 3088usize];
    ["Offset of field: x265_param::scaleFactor"][offset_of!(x265_param, scaleFactor) - 3092usize];
    ["Offset of field: x265_param::intraRefine"][offset_of!(x265_param, intraRefine) - 3096usize];
    ["Offset of field: x265_param::interRefine"][offset_of!(x265_param, interRefine) - 3100usize];
    ["Offset of field: x265_param::mvRefine"][offset_of!(x265_param, mvRefine) - 3104usize];
    ["Offset of field: x265_param::maxLog2CUSize"][offset_of!(x265_param, maxLog2CUSize) - 3108usize];
    ["Offset of field: x265_param::maxCUDepth"][offset_of!(x265_param, maxCUDepth) - 3112usize];
    ["Offset of field: x265_param::unitSizeDepth"][offset_of!(x265_param, unitSizeDepth) - 3116usize];
    ["Offset of field: x265_param::num4x4Partitions"][offset_of!(x265_param, num4x4Partitions) - 3120usize];
    ["Offset of field: x265_param::bUseAnalysisFile"][offset_of!(x265_param, bUseAnalysisFile) - 3124usize];
    ["Offset of field: x265_param::csvfpt"][offset_of!(x265_param, csvfpt) - 3128usize];
    ["Offset of field: x265_param::forceFlush"][offset_of!(x265_param, forceFlush) - 3136usize];
    ["Offset of field: x265_param::bEnableSplitRdSkip"][offset_of!(x265_param, bEnableSplitRdSkip) - 3140usize];
    ["Offset of field: x265_param::bDisableLookahead"][offset_of!(x265_param, bDisableLookahead) - 3144usize];
    ["Offset of field: x265_param::bLowPassDct"][offset_of!(x265_param, bLowPassDct) - 3148usize];
    ["Offset of field: x265_param::vbvBufferEnd"][offset_of!(x265_param, vbvBufferEnd) - 3152usize];
    ["Offset of field: x265_param::vbvEndFrameAdjust"][offset_of!(x265_param, vbvEndFrameAdjust) - 3160usize];
    ["Offset of field: x265_param::bAnalysisType"][offset_of!(x265_param, bAnalysisType) - 3168usize];
    ["Offset of field: x265_param::bCopyPicToFrame"][offset_of!(x265_param, bCopyPicToFrame) - 3172usize];
    ["Offset of field: x265_param::gopLookahead"][offset_of!(x265_param, gopLookahead) - 3176usize];
    ["Offset of field: x265_param::analysisSave"][offset_of!(x265_param, analysisSave) - 3180usize];
    ["Offset of field: x265_param::analysisLoad"][offset_of!(x265_param, analysisLoad) - 3436usize];
    ["Offset of field: x265_param::radl"][offset_of!(x265_param, radl) - 3692usize];
    ["Offset of field: x265_param::maxAUSizeFactor"][offset_of!(x265_param, maxAUSizeFactor) - 3696usize];
    ["Offset of field: x265_param::bEmitIDRRecoverySEI"][offset_of!(x265_param, bEmitIDRRecoverySEI) - 3704usize];
    ["Offset of field: x265_param::bDynamicRefine"][offset_of!(x265_param, bDynamicRefine) - 3708usize];
    ["Offset of field: x265_param::bSingleSeiNal"][offset_of!(x265_param, bSingleSeiNal) - 3712usize];
    ["Offset of field: x265_param::chunkStart"][offset_of!(x265_param, chunkStart) - 3716usize];
    ["Offset of field: x265_param::chunkEnd"][offset_of!(x265_param, chunkEnd) - 3720usize];
    ["Offset of field: x265_param::naluFile"][offset_of!(x265_param, naluFile) - 3724usize];
    ["Offset of field: x265_param::dolbyProfile"][offset_of!(x265_param, dolbyProfile) - 3980usize];
    ["Offset of field: x265_param::bEnableHRDConcatFlag"][offset_of!(x265_param, bEnableHRDConcatFlag) - 3984usize];
    ["Offset of field: x265_param::ctuDistortionRefine"][offset_of!(x265_param, ctuDistortionRefine) - 3988usize];
    ["Offset of field: x265_param::bEnableSvtHevc"][offset_of!(x265_param, bEnableSvtHevc) - 3992usize];
    ["Offset of field: x265_param::svtHevcParam"][offset_of!(x265_param, svtHevcParam) - 4000usize];
    ["Offset of field: x265_param::bEnableFades"][offset_of!(x265_param, bEnableFades) - 4008usize];
    ["Offset of field: x265_param::bField"][offset_of!(x265_param, bField) - 4012usize];
    ["Offset of field: x265_param::bEmitCLL"][offset_of!(x265_param, bEmitCLL) - 4016usize];
    ["Offset of field: x265_param::bEnableFrameDuplication"][offset_of!(x265_param, bEnableFrameDuplication) - 4020usize];
    ["Offset of field: x265_param::dupThreshold"][offset_of!(x265_param, dupThreshold) - 4024usize];
    ["Offset of field: x265_param::sourceBitDepth"][offset_of!(x265_param, sourceBitDepth) - 4028usize];
    ["Offset of field: x265_param::reconfigWindowSize"][offset_of!(x265_param, reconfigWindowSize) - 4032usize];
    ["Offset of field: x265_param::bResetZoneConfig"][offset_of!(x265_param, bResetZoneConfig) - 4036usize];
    ["Offset of field: x265_param::bNoResetZoneConfig"][offset_of!(x265_param, bNoResetZoneConfig) - 4040usize];
    ["Offset of field: x265_param::bEnableSceneCutAwareQp"][offset_of!(x265_param, bEnableSceneCutAwareQp) - 4044usize];
    ["Offset of field: x265_param::fwdMaxScenecutWindow"][offset_of!(x265_param, fwdMaxScenecutWindow) - 4048usize];
    ["Offset of field: x265_param::fwdScenecutWindow"][offset_of!(x265_param, fwdScenecutWindow) - 4052usize];
    ["Offset of field: x265_param::fwdRefQpDelta"][offset_of!(x265_param, fwdRefQpDelta) - 4080usize];
    ["Offset of field: x265_param::fwdNonRefQpDelta"][offset_of!(x265_param, fwdNonRefQpDelta) - 4128usize];
    ["Offset of field: x265_param::bHistBasedSceneCut"][offset_of!(x265_param, bHistBasedSceneCut) - 4176usize];
    ["Offset of field: x265_param::hmeRange"][offset_of!(x265_param, hmeRange) - 4180usize];
    ["Offset of field: x265_param::bHDR10Opt"][offset_of!(x265_param, bHDR10Opt) - 4192usize];
    ["Offset of field: x265_param::bEmitHDR10SEI"][offset_of!(x265_param, bEmitHDR10SEI) - 4196usize];
    ["Offset of field: x265_param::analysisSaveReuseLevel"][offset_of!(x265_param, analysisSaveReuseLevel) - 4200usize];
    ["Offset of field: x265_param::analysisLoadReuseLevel"][offset_of!(x265_param, analysisLoadReuseLevel) - 4204usize];
    ["Offset of field: x265_param::confWinRightOffset"][offset_of!(x265_param, confWinRightOffset) - 4208usize];
    ["Offset of field: x265_param::confWinBottomOffset"][offset_of!(x265_param, confWinBottomOffset) - 4212usize];
    ["Offset of field: x265_param::edgeVarThreshold"][offset_of!(x265_param, edgeVarThreshold) - 4216usize];
    ["Offset of field: x265_param::decoderVbvMaxRate"][offset_of!(x265_param, decoderVbvMaxRate) - 4220usize];
    ["Offset of field: x265_param::bliveVBV2pass"][offset_of!(x265_param, bliveVBV2pass) - 4224usize];
    ["Offset of field: x265_param::minVbvFullness"][offset_of!(x265_param, minVbvFullness) - 4232usize];
    ["Offset of field: x265_param::maxVbvFullness"][offset_of!(x265_param, maxVbvFullness) - 4240usize];
    ["Offset of field: x265_param::bwdMaxScenecutWindow"][offset_of!(x265_param, bwdMaxScenecutWindow) - 4248usize];
    ["Offset of field: x265_param::bwdScenecutWindow"][offset_of!(x265_param, bwdScenecutWindow) - 4252usize];
    ["Offset of field: x265_param::bwdRefQpDelta"][offset_of!(x265_param, bwdRefQpDelta) - 4280usize];
    ["Offset of field: x265_param::bwdNonRefQpDelta"][offset_of!(x265_param, bwdNonRefQpDelta) - 4328usize];
    ["Offset of field: x265_param::videoSignalTypePreset"][offset_of!(x265_param, videoSignalTypePreset) - 4376usize];
    ["Offset of field: x265_param::bEnableEndOfBitstream"][offset_of!(x265_param, bEnableEndOfBitstream) - 4632usize];
    ["Offset of field: x265_param::bEnableEndOfSequence"][offset_of!(x265_param, bEnableEndOfSequence) - 4636usize];
    ["Offset of field: x265_param::filmGrain"][offset_of!(x265_param, filmGrain) - 4640usize];
    ["Offset of field: x265_param::aomFilmGrain"][offset_of!(x265_param, aomFilmGrain) - 4648usize];
    ["Offset of field: x265_param::bEnableTemporalFilter"][offset_of!(x265_param, bEnableTemporalFilter) - 4656usize];
    ["Offset of field: x265_param::mcstfFrameRange"][offset_of!(x265_param, mcstfFrameRange) - 4660usize];
    ["Offset of field: x265_param::bSelectiveMCSTF"][offset_of!(x265_param, bSelectiveMCSTF) - 4664usize];
    ["Offset of field: x265_param::tmeTaskBlockSize"][offset_of!(x265_param, tmeTaskBlockSize) - 4668usize];
    ["Offset of field: x265_param::tmeNumBufferRows"][offset_of!(x265_param, tmeNumBufferRows) - 4672usize];
    ["Offset of field: x265_param::tmeNumThreads"][offset_of!(x265_param, tmeNumThreads) - 4676usize];
    ["Offset of field: x265_param::bEnableSBRC"][offset_of!(x265_param, bEnableSBRC) - 4680usize];
    ["Offset of field: x265_param::bEnableAlpha"][offset_of!(x265_param, bEnableAlpha) - 4684usize];
    ["Offset of field: x265_param::numScalableLayers"][offset_of!(x265_param, numScalableLayers) - 4688usize];
    ["Offset of field: x265_param::numViews"][offset_of!(x265_param, numViews) - 4692usize];
    ["Offset of field: x265_param::format"][offset_of!(x265_param, format) - 4696usize];
    ["Offset of field: x265_param::numLayers"][offset_of!(x265_param, numLayers) - 4700usize];
    ["Offset of field: x265_param::bEnableSCC"][offset_of!(x265_param, bEnableSCC) - 4704usize];
    ["Offset of field: x265_param::bConfigRCFrame"][offset_of!(x265_param, bConfigRCFrame) - 4708usize];
    ["Offset of field: x265_param::isAbrLadderEnable"][offset_of!(x265_param, isAbrLadderEnable) - 4712usize];
    ["Offset of field: x265_param::tune"][offset_of!(x265_param, tune) - 4720usize];
    ["Offset of field: x265_param::foveaGazeX"][offset_of!(x265_param, foveaGazeX) - 4728usize];
    ["Offset of field: x265_param::foveaGazeY"][offset_of!(x265_param, foveaGazeY) - 4732usize];
    ["Offset of field: x265_param::foveaDelta"][offset_of!(x265_param, foveaDelta) - 4736usize];
    ["Offset of field: x265_param::foveaSigma"][offset_of!(x265_param, foveaSigma) - 4740usize];
    ["Offset of field: x265_param::foveaGazeFile"][offset_of!(x265_param, foveaGazeFile) - 4744usize];
    ["Offset of field: x265_param::framePacking"][offset_of!(x265_param, framePacking) - 4752usize];
    ["Offset of field: x265_param::bUserSEIRaw"][offset_of!(x265_param, bUserSEIRaw) - 4756usize];
    ["Offset of field: x265_param::bEnableMLCTUPred"][offset_of!(x265_param, bEnableMLCTUPred) - 4760usize];
    ["Offset of field: x265_param::mlModelDir"][offset_of!(x265_param, mlModelDir) - 4764usize];
    ["Offset of field: x265_param::bPyramidQpScale"][offset_of!(x265_param, bPyramidQpScale) - 5024usize];
    ["Offset of field: x265_param::bEnableIntra64x64"][offset_of!(x265_param, bEnableIntra64x64) - 5032usize];
};
unsafe extern "C" {
    pub fn x265_param_alloc() -> *mut x265_param;
}
unsafe extern "C" {
    pub fn x265_param_free(arg1: *mut x265_param);
}
unsafe extern "C" {
    pub fn x265_param_default(param: *mut x265_param);
}
unsafe extern "C" {
    pub fn x265_param_parse(p: *mut x265_param, name: *const c_char, value: *const c_char) -> c_int;
}
unsafe extern "C" {
    pub fn x265_zone_alloc(zoneCount: c_int, isZoneFile: c_int) -> *mut x265_zone;
}
unsafe extern "C" {
    pub fn x265_zone_free(param: *mut x265_param);
}
unsafe extern "C" {
    pub fn x265_zone_param_parse(p: *mut x265_param, name: *const c_char, value: *const c_char) -> c_int;
}
unsafe extern "C" {
    pub fn x265_scenecut_aware_qp_param_parse(p: *mut x265_param, name: *const c_char, value: *const c_char) -> c_int;
}
unsafe extern "C" {
    pub static x265_profile_names: [*const c_char; 22usize];
}
unsafe extern "C" {
    pub fn x265_param_apply_profile(arg1: *mut x265_param, profile: *const c_char) -> c_int;
}
unsafe extern "C" {
    pub static x265_preset_names: [*const c_char; 11usize];
}
unsafe extern "C" {
    pub static x265_tune_names: [*const c_char; 7usize];
}
unsafe extern "C" {
    pub fn x265_param_default_preset(arg1: *mut x265_param, preset: *const c_char, tune: *const c_char) -> c_int;
}
unsafe extern "C" {
    pub fn x265_picture_alloc() -> *mut x265_picture;
}
unsafe extern "C" {
    pub fn x265_picture_free(arg1: *mut x265_picture);
}
unsafe extern "C" {
    pub fn x265_picture_init(param: *mut x265_param, pic: *mut x265_picture);
}
unsafe extern "C" {
    pub static x265_max_bit_depth: c_int;
}
unsafe extern "C" {
    pub static mut x265_version_str: *const c_char;
}
unsafe extern "C" {
    pub static mut x265_build_info_str: *const c_char;
}
unsafe extern "C" {
    pub fn x265_alloc_analysis_data(param: *mut x265_param, analysis: *mut x265_analysis_data);
}
unsafe extern "C" {
    pub fn x265_free_analysis_data(param: *mut x265_param, analysis: *mut x265_analysis_data);
}
unsafe extern "C" {
    pub fn x265_encoder_open_217(arg1: *mut x265_param) -> *mut x265_encoder;
}
unsafe extern "C" {
    pub fn x265_encoder_parameters(arg1: *mut x265_encoder, arg2: *mut x265_param);
}
unsafe extern "C" {
    pub fn x265_encoder_headers(arg1: *mut x265_encoder, pp_nal: *mut *mut x265_nal, pi_nal: *mut u32) -> c_int;
}
unsafe extern "C" {
    pub fn x265_encoder_encode(
        encoder: *mut x265_encoder, pp_nal: *mut *mut x265_nal, pi_nal: *mut u32, pic_in: *mut x265_picture, pic_out: *mut x265_picture,
    ) -> c_int;
}
unsafe extern "C" {
    pub fn x265_configure_vbv_end(enc: *mut x265_encoder, picture: *mut x265_picture, totalstreamduration: f64);
}
unsafe extern "C" {
    pub fn x265_encoder_reconfig(arg1: *mut x265_encoder, arg2: *mut x265_param) -> c_int;
}
unsafe extern "C" {
    pub fn x265_encoder_reconfig_zone(arg1: *mut x265_encoder, arg2: *mut x265_zone) -> c_int;
}
unsafe extern "C" {
    pub fn x265_encoder_get_stats(encoder: *mut x265_encoder, arg1: *mut x265_stats, statsSizeBytes: u32);
}
unsafe extern "C" {
    pub fn x265_encoder_log(encoder: *mut x265_encoder, argc: c_int, argv: *mut *mut c_char);
}
unsafe extern "C" {
    pub fn x265_encoder_close(arg1: *mut x265_encoder);
}
unsafe extern "C" {
    pub fn x265_encoder_intra_refresh(arg1: *mut x265_encoder) -> c_int;
}
unsafe extern "C" {
    pub fn x265_encoder_ctu_info(arg1: *mut x265_encoder, poc: c_int, ctu: *mut *mut x265_ctu_info_t) -> c_int;
}
unsafe extern "C" {
    pub fn x265_get_slicetype_poc_and_scenecut(encoder: *mut x265_encoder, slicetype: *mut c_int, poc: *mut c_int, sceneCut: *mut c_int) -> c_int;
}
unsafe extern "C" {
    pub fn x265_get_ref_frame_list(
        encoder: *mut x265_encoder, arg1: *mut *mut x265_picyuv, arg2: *mut *mut x265_picyuv, arg3: c_int, arg4: c_int, arg5: *mut c_int,
        arg6: *mut c_int,
    ) -> c_int;
}
unsafe extern "C" {
    pub fn x265_set_analysis_data(encoder: *mut x265_encoder, analysis_data: *mut x265_analysis_data, poc: c_int, cuBytes: u32) -> c_int;
}
unsafe extern "C" {
    pub fn x265_cleanup();
}
unsafe extern "C" {
    pub fn x265_csvlog_open(arg1: *const x265_param) -> *mut FILE;
}
unsafe extern "C" {
    pub fn x265_csvlog_frame(arg1: *const x265_param, arg2: *const x265_picture);
}
unsafe extern "C" {
    pub fn x265_csvlog_encode(arg1: *const x265_param, arg2: *const x265_stats, padx: c_int, pady: c_int, argc: c_int, argv: *mut *mut c_char);
}
unsafe extern "C" {
    pub fn x265_dither_image(arg1: *mut x265_picture, picWidth: c_int, picHeight: c_int, errorBuf: *mut i16, bitDepth: c_int);
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct x265_api {
    pub api_major_version: c_int,
    pub api_build_number: c_int,
    pub sizeof_param: c_int,
    pub sizeof_picture: c_int,
    pub sizeof_analysis_data: c_int,
    pub sizeof_zone: c_int,
    pub sizeof_stats: c_int,
    pub bit_depth: c_int,
    pub version_str: *const c_char,
    pub build_info_str: *const c_char,
    pub param_alloc: Option<unsafe extern "C" fn() -> *mut x265_param>,
    pub param_free: Option<unsafe extern "C" fn(arg1: *mut x265_param)>,
    pub param_default: Option<unsafe extern "C" fn(arg1: *mut x265_param)>,
    pub param_parse: Option<unsafe extern "C" fn(arg1: *mut x265_param, arg2: *const c_char, arg3: *const c_char) -> c_int>,
    pub scenecut_aware_qp_param_parse: Option<unsafe extern "C" fn(arg1: *mut x265_param, arg2: *const c_char, arg3: *const c_char) -> c_int>,
    pub param_apply_profile: Option<unsafe extern "C" fn(arg1: *mut x265_param, arg2: *const c_char) -> c_int>,
    pub param_default_preset: Option<unsafe extern "C" fn(arg1: *mut x265_param, arg2: *const c_char, arg3: *const c_char) -> c_int>,
    pub picture_alloc: Option<unsafe extern "C" fn() -> *mut x265_picture>,
    pub picture_free: Option<unsafe extern "C" fn(arg1: *mut x265_picture)>,
    pub picture_init: Option<unsafe extern "C" fn(arg1: *mut x265_param, arg2: *mut x265_picture)>,
    pub encoder_open: Option<unsafe extern "C" fn(arg1: *mut x265_param) -> *mut x265_encoder>,
    pub encoder_parameters: Option<unsafe extern "C" fn(arg1: *mut x265_encoder, arg2: *mut x265_param)>,
    pub encoder_reconfig: Option<unsafe extern "C" fn(arg1: *mut x265_encoder, arg2: *mut x265_param) -> c_int>,
    pub encoder_reconfig_zone: Option<unsafe extern "C" fn(arg1: *mut x265_encoder, arg2: *mut x265_zone) -> c_int>,
    pub encoder_headers: Option<unsafe extern "C" fn(arg1: *mut x265_encoder, arg2: *mut *mut x265_nal, arg3: *mut u32) -> c_int>,
    pub configure_vbv_end: Option<unsafe extern "C" fn(arg1: *mut x265_encoder, arg2: *mut x265_picture, arg3: f64)>,
    pub encoder_encode: Option<
        unsafe extern "C" fn(
            arg1: *mut x265_encoder,
            arg2: *mut *mut x265_nal,
            arg3: *mut u32,
            arg4: *mut x265_picture,
            arg5: *mut x265_picture,
        ) -> c_int,
    >,
    pub encoder_get_stats: Option<unsafe extern "C" fn(arg1: *mut x265_encoder, arg2: *mut x265_stats, arg3: u32)>,
    pub encoder_log: Option<unsafe extern "C" fn(arg1: *mut x265_encoder, arg2: c_int, arg3: *mut *mut c_char)>,
    pub encoder_close: Option<unsafe extern "C" fn(arg1: *mut x265_encoder)>,
    pub cleanup: Option<unsafe extern "C" fn()>,
    pub sizeof_frame_stats: c_int,
    pub encoder_intra_refresh: Option<unsafe extern "C" fn(arg1: *mut x265_encoder) -> c_int>,
    pub encoder_ctu_info: Option<unsafe extern "C" fn(arg1: *mut x265_encoder, arg2: c_int, arg3: *mut *mut x265_ctu_info_t) -> c_int>,
    pub get_slicetype_poc_and_scenecut:
        Option<unsafe extern "C" fn(arg1: *mut x265_encoder, arg2: *mut c_int, arg3: *mut c_int, arg4: *mut c_int) -> c_int>,
    pub get_ref_frame_list: Option<
        unsafe extern "C" fn(
            arg1: *mut x265_encoder,
            arg2: *mut *mut x265_picyuv,
            arg3: *mut *mut x265_picyuv,
            arg4: c_int,
            arg5: c_int,
            arg6: *mut c_int,
            arg7: *mut c_int,
        ) -> c_int,
    >,
    pub csvlog_open: Option<unsafe extern "C" fn(arg1: *const x265_param) -> *mut FILE>,
    pub csvlog_frame: Option<unsafe extern "C" fn(arg1: *const x265_param, arg2: *const x265_picture)>,
    pub csvlog_encode:
        Option<unsafe extern "C" fn(arg1: *const x265_param, arg2: *const x265_stats, arg3: c_int, arg4: c_int, arg5: c_int, arg6: *mut *mut c_char)>,
    pub dither_image: Option<unsafe extern "C" fn(arg1: *mut x265_picture, arg2: c_int, arg3: c_int, arg4: *mut i16, arg5: c_int)>,
    pub set_analysis_data:
        Option<unsafe extern "C" fn(encoder: *mut x265_encoder, analysis_data: *mut x265_analysis_data, poc: c_int, cuBytes: u32) -> c_int>,
    pub zone_param_parse: Option<unsafe extern "C" fn(arg1: *mut x265_param, arg2: *const c_char, arg3: *const c_char) -> c_int>,
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of x265_api"][size_of::<x265_api>() - 304usize];
    ["Alignment of x265_api"][align_of::<x265_api>() - 8usize];
    ["Offset of field: x265_api::api_major_version"][offset_of!(x265_api, api_major_version) - 0usize];
    ["Offset of field: x265_api::api_build_number"][offset_of!(x265_api, api_build_number) - 4usize];
    ["Offset of field: x265_api::sizeof_param"][offset_of!(x265_api, sizeof_param) - 8usize];
    ["Offset of field: x265_api::sizeof_picture"][offset_of!(x265_api, sizeof_picture) - 12usize];
    ["Offset of field: x265_api::sizeof_analysis_data"][offset_of!(x265_api, sizeof_analysis_data) - 16usize];
    ["Offset of field: x265_api::sizeof_zone"][offset_of!(x265_api, sizeof_zone) - 20usize];
    ["Offset of field: x265_api::sizeof_stats"][offset_of!(x265_api, sizeof_stats) - 24usize];
    ["Offset of field: x265_api::bit_depth"][offset_of!(x265_api, bit_depth) - 28usize];
    ["Offset of field: x265_api::version_str"][offset_of!(x265_api, version_str) - 32usize];
    ["Offset of field: x265_api::build_info_str"][offset_of!(x265_api, build_info_str) - 40usize];
    ["Offset of field: x265_api::param_alloc"][offset_of!(x265_api, param_alloc) - 48usize];
    ["Offset of field: x265_api::param_free"][offset_of!(x265_api, param_free) - 56usize];
    ["Offset of field: x265_api::param_default"][offset_of!(x265_api, param_default) - 64usize];
    ["Offset of field: x265_api::param_parse"][offset_of!(x265_api, param_parse) - 72usize];
    ["Offset of field: x265_api::scenecut_aware_qp_param_parse"][offset_of!(x265_api, scenecut_aware_qp_param_parse) - 80usize];
    ["Offset of field: x265_api::param_apply_profile"][offset_of!(x265_api, param_apply_profile) - 88usize];
    ["Offset of field: x265_api::param_default_preset"][offset_of!(x265_api, param_default_preset) - 96usize];
    ["Offset of field: x265_api::picture_alloc"][offset_of!(x265_api, picture_alloc) - 104usize];
    ["Offset of field: x265_api::picture_free"][offset_of!(x265_api, picture_free) - 112usize];
    ["Offset of field: x265_api::picture_init"][offset_of!(x265_api, picture_init) - 120usize];
    ["Offset of field: x265_api::encoder_open"][offset_of!(x265_api, encoder_open) - 128usize];
    ["Offset of field: x265_api::encoder_parameters"][offset_of!(x265_api, encoder_parameters) - 136usize];
    ["Offset of field: x265_api::encoder_reconfig"][offset_of!(x265_api, encoder_reconfig) - 144usize];
    ["Offset of field: x265_api::encoder_reconfig_zone"][offset_of!(x265_api, encoder_reconfig_zone) - 152usize];
    ["Offset of field: x265_api::encoder_headers"][offset_of!(x265_api, encoder_headers) - 160usize];
    ["Offset of field: x265_api::configure_vbv_end"][offset_of!(x265_api, configure_vbv_end) - 168usize];
    ["Offset of field: x265_api::encoder_encode"][offset_of!(x265_api, encoder_encode) - 176usize];
    ["Offset of field: x265_api::encoder_get_stats"][offset_of!(x265_api, encoder_get_stats) - 184usize];
    ["Offset of field: x265_api::encoder_log"][offset_of!(x265_api, encoder_log) - 192usize];
    ["Offset of field: x265_api::encoder_close"][offset_of!(x265_api, encoder_close) - 200usize];
    ["Offset of field: x265_api::cleanup"][offset_of!(x265_api, cleanup) - 208usize];
    ["Offset of field: x265_api::sizeof_frame_stats"][offset_of!(x265_api, sizeof_frame_stats) - 216usize];
    ["Offset of field: x265_api::encoder_intra_refresh"][offset_of!(x265_api, encoder_intra_refresh) - 224usize];
    ["Offset of field: x265_api::encoder_ctu_info"][offset_of!(x265_api, encoder_ctu_info) - 232usize];
    ["Offset of field: x265_api::get_slicetype_poc_and_scenecut"][offset_of!(x265_api, get_slicetype_poc_and_scenecut) - 240usize];
    ["Offset of field: x265_api::get_ref_frame_list"][offset_of!(x265_api, get_ref_frame_list) - 248usize];
    ["Offset of field: x265_api::csvlog_open"][offset_of!(x265_api, csvlog_open) - 256usize];
    ["Offset of field: x265_api::csvlog_frame"][offset_of!(x265_api, csvlog_frame) - 264usize];
    ["Offset of field: x265_api::csvlog_encode"][offset_of!(x265_api, csvlog_encode) - 272usize];
    ["Offset of field: x265_api::dither_image"][offset_of!(x265_api, dither_image) - 280usize];
    ["Offset of field: x265_api::set_analysis_data"][offset_of!(x265_api, set_analysis_data) - 288usize];
    ["Offset of field: x265_api::zone_param_parse"][offset_of!(x265_api, zone_param_parse) - 296usize];
};
unsafe extern "C" {
    pub fn x265_api_get_217(bitDepth: c_int) -> *const x265_api;
}
unsafe extern "C" {
    pub fn x265_api_query(bitDepth: c_int, apiVersion: c_int, err: *mut c_int) -> *const x265_api;
}
unsafe extern "C" {
    pub static x265_api_query_errnames: [*const c_char; 5usize];
}
