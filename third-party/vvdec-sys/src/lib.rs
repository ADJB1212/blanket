#![allow(dead_code, non_camel_case_types, non_upper_case_globals, non_snake_case, missing_debug_implementations)]

use std::ffi::{c_char, c_int, c_uchar, c_uint, c_void};

pub const VVDEC_MAX_NUM_COMPONENT: usize = 3;

pub type vvdecErrorCodes = c_int;
pub const VVDEC_OK: vvdecErrorCodes = 0;
pub const VVDEC_ERR_UNSPECIFIED: vvdecErrorCodes = -1;
pub const VVDEC_ERR_INITIALIZE: vvdecErrorCodes = -2;
pub const VVDEC_ERR_ALLOCATE: vvdecErrorCodes = -3;
pub const VVDEC_ERR_DEC_INPUT: vvdecErrorCodes = -4;
pub const VVDEC_NOT_ENOUGH_MEM: vvdecErrorCodes = -5;
pub const VVDEC_ERR_PARAMETER: vvdecErrorCodes = -7;
pub const VVDEC_ERR_NOT_SUPPORTED: vvdecErrorCodes = -10;
pub const VVDEC_ERR_RESTART_REQUIRED: vvdecErrorCodes = -11;
pub const VVDEC_ERR_CPU: vvdecErrorCodes = -30;
pub const VVDEC_TRY_AGAIN: vvdecErrorCodes = -40;
pub const VVDEC_EOF: vvdecErrorCodes = -50;

pub type vvdecLogLevel = c_uint;
pub const VVDEC_SILENT: vvdecLogLevel = 0;
pub const VVDEC_ERROR: vvdecLogLevel = 1;
pub const VVDEC_WARNING: vvdecLogLevel = 2;

pub type vvdecPicHashError = c_int;
pub type vvdecSIMD_Extension = c_uint;
pub const VVDEC_SIMD_DEFAULT: vvdecSIMD_Extension = 0;

pub type vvdecErrHandlingFlags = c_uint;
pub const VVDEC_ERR_HANDLING_OFF: vvdecErrHandlingFlags = 0;
pub const VVDEC_ERR_HANDLING_TRY_CONTINUE: vvdecErrHandlingFlags = 1;

pub type vvdecColorFormat = c_int;
pub const VVDEC_CF_INVALID: vvdecColorFormat = -1;
pub const VVDEC_CF_YUV400_PLANAR: vvdecColorFormat = 0;
pub const VVDEC_CF_YUV420_PLANAR: vvdecColorFormat = 1;
pub const VVDEC_CF_YUV422_PLANAR: vvdecColorFormat = 2;
pub const VVDEC_CF_YUV444_PLANAR: vvdecColorFormat = 3;

pub type vvdecFrameFormat = c_int;
pub type vvdecSliceType = c_uint;
pub type vvdecNalType = c_uint;

#[repr(C)]
pub struct vvdecDecoder {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct vvdecAccessUnit {
    pub payload: *mut c_uchar,
    pub payloadSize: c_int,
    pub payloadUsedSize: c_int,
    pub cts: u64,
    pub dts: u64,
    pub ctsValid: bool,
    pub dtsValid: bool,
    pub rap: bool,
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct vvdecVui {
    pub aspectRatioInfoPresentFlag: bool,
    pub aspectRatioConstantFlag: bool,
    pub nonPackedFlag: bool,
    pub nonProjectedFlag: bool,
    pub aspectRatioIdc: c_int,
    pub sarWidth: c_int,
    pub sarHeight: c_int,
    pub colourDescriptionPresentFlag: bool,
    pub colourPrimaries: c_int,
    pub transferCharacteristics: c_int,
    pub matrixCoefficients: c_int,
    pub progressiveSourceFlag: bool,
    pub interlacedSourceFlag: bool,
    pub chromaLocInfoPresentFlag: bool,
    pub chromaSampleLocTypeTopField: c_int,
    pub chromaSampleLocTypeBottomField: c_int,
    pub chromaSampleLocType: c_int,
    pub overscanInfoPresentFlag: bool,
    pub overscanAppropriateFlag: bool,
    pub videoSignalTypePresentFlag: bool,
    pub videoFullRangeFlag: bool,
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct vvdecPicAttributes {
    pub nalType: vvdecNalType,
    pub sliceType: vvdecSliceType,
    pub isRefPic: bool,
    pub temporalLayer: u32,
    pub poc: i64,
    pub bits: u32,
    pub vui: *mut vvdecVui,
    pub hrd: *mut c_void,
    pub olsHrd: *mut c_void,
    pub seqInfo: *mut c_void,
    pub picHashError: vvdecPicHashError,
    pub userData: *mut c_void,
    pub reservedPtr_2: *mut c_void,
    pub reserved_1: i64,
    pub reserved_2: i64,
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct vvdecPlane {
    pub ptr: *mut c_uchar,
    pub width: u32,
    pub height: u32,
    pub stride: u32,
    pub bytesPerSample: u32,
    pub allocator: *mut c_void,
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct vvdecFrame {
    pub planes: [vvdecPlane; VVDEC_MAX_NUM_COMPONENT],
    pub numPlanes: u32,
    pub width: u32,
    pub height: u32,
    pub bitDepth: u32,
    pub frameFormat: vvdecFrameFormat,
    pub colorFormat: vvdecColorFormat,
    pub sequenceNumber: u64,
    pub cts: u64,
    pub ctsValid: bool,
    pub picAttributes: *mut vvdecPicAttributes,
}

#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct vvdecParams {
    pub threads: c_int,
    pub parseDelay: c_int,
    pub logLevel: vvdecLogLevel,
    pub verifyPictureHash: bool,
    pub filmGrainSynthesis: bool,
    pub simd: vvdecSIMD_Extension,
    pub opaque: *mut c_void,
    pub errHandlingFlags: vvdecErrHandlingFlags,
    pub reserved_1: i32,
    pub reserved_2: i32,
    pub reserved_3: i32,
    pub reserved_4: i32,
}

unsafe extern "C" {
    pub fn vvdec_accessUnit_default(accessUnit: *mut vvdecAccessUnit);
    pub fn vvdec_params_default(param: *mut vvdecParams);
    pub fn vvdec_get_version() -> *const c_char;
    pub fn vvdec_decoder_open(param: *mut vvdecParams) -> *mut vvdecDecoder;
    pub fn vvdec_decoder_close(dec: *mut vvdecDecoder) -> c_int;
    pub fn vvdec_decode(dec: *mut vvdecDecoder, accessUnit: *mut vvdecAccessUnit, frame: *mut *mut vvdecFrame) -> c_int;
    pub fn vvdec_flush(dec: *mut vvdecDecoder, frame: *mut *mut vvdecFrame) -> c_int;
    pub fn vvdec_frame_unref(dec: *mut vvdecDecoder, frame: *mut vvdecFrame) -> c_int;
    pub fn vvdec_get_last_error(dec: *mut vvdecDecoder) -> *const c_char;
    pub fn vvdec_get_error_msg(nRet: c_int) -> *const c_char;
}
