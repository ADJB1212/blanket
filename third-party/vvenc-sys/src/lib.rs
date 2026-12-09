#![allow(dead_code, non_camel_case_types, non_upper_case_globals, non_snake_case, missing_debug_implementations)]

use std::ffi::{c_char, c_int, c_uchar, c_uint, c_void};
use std::mem::{align_of, offset_of, size_of};
use std::option::Option;

pub const VVENC_MAX_GOP: u32 = 64;
pub const VVENC_MAX_NUM_REF_PICS: u32 = 29;
pub const VVENC_MAX_TLAYER: u32 = 7;
pub const VVENC_MAX_NUM_CQP_MAPPING_TABLES: u32 = 3;
pub const VVENC_MAX_NUM_ALF_ALTERNATIVES_CHROMA: u32 = 8;
pub const VVENC_MCTF_RANGE: u32 = 6;
pub const VVENC_MAX_NUM_COMP: u32 = 3;
pub const VVENC_MAX_QP_VALS_CHROMA: u32 = 8;
pub const VVENC_MAX_MCTF_FRAMES: u32 = 16;
pub const VVENC_MAX_STRING_LEN: u32 = 1024;
pub const VVENC_DEFAULT_QP: u32 = 32;
pub const VVENC_AUTO_QP: i32 = -1;
pub const VVENC_RC_OFF: u32 = 0;
pub const VVENC_TICKS_PER_SEC_DEF: u32 = 27000000;
pub const VVENC_OPT_SIZE: &[u8; 5] = b"size\0";
pub const VVENC_OPT_WIDTH: &[u8; 12] = b"sourcewidth\0";
pub const VVENC_OPT_HEIGHT: &[u8; 13] = b"sourceheight\0";
pub const VVENC_OPT_FRAMERATE: &[u8; 10] = b"framerate\0";
pub const VVENC_OPT_FRAMESCALE: &[u8; 11] = b"framescale\0";
pub const VVENC_OPT_FPS: &[u8; 4] = b"fps\0";
pub const VVENC_OPT_TICKSPERSEC: &[u8; 12] = b"tickspersec\0";
pub const VVENC_OPT_INPUTBITDEPTH: &[u8; 14] = b"inputbitdepth\0";
pub const VVENC_OPT_FRAMES: &[u8; 18] = b"framestobeencoded\0";
pub const VVENC_OPT_PRESET: &[u8; 7] = b"preset\0";
pub const VVENC_OPT_THREADS: &[u8; 8] = b"threads\0";
pub const VVENC_OPT_BITRATE: &[u8; 8] = b"bitrate\0";
pub const VVENC_OPT_QP: &[u8; 3] = b"qp\0";
pub const VVENC_OPT_TILES: &[u8; 6] = b"tiles\0";
pub const VVENC_OPT_VERBOSITY: &[u8; 10] = b"verbosity\0";
pub const VVENC_OPT_PROFILE: &[u8; 8] = b"profile\0";
pub const VVENC_OPT_LEVEL: &[u8; 6] = b"level\0";
pub const VVENC_OPT_TIER: &[u8; 5] = b"tier\0";
pub const VVENC_OPT_REFRESHDSEC: &[u8; 11] = b"refreshsec\0";
pub const VVENC_OPT_INTRAPERIOD: &[u8; 12] = b"intraperiod\0";
pub const VVENC_OPT_DECODINGREFRESHTYPE: &[u8; 20] = b"decodingrefreshtype\0";
pub const VVENC_OPT_GOPSIZE: &[u8; 8] = b"gopsize\0";
pub const VVENC_OPT_QPA: &[u8; 4] = b"qpa\0";
pub const VVENC_OPT_RCPASSES: &[u8; 7] = b"passes\0";
pub const VVENC_OPT_RCPASS: &[u8; 5] = b"pass\0";
pub const VVENC_OPT_INTERNALBITDEPTH: &[u8; 17] = b"internalbitdepth\0";
pub const VVENC_OPT_HDR: &[u8; 4] = b"hdr\0";
pub const VVENC_OPT_SEGMENT: &[u8; 8] = b"segment\0";
pub const VVENC_PARAM_BAD_NAME: i32 = -1;
pub const VVENC_PARAM_BAD_VALUE: i32 = -2;
pub const VVENC_PARAM_INFO: u32 = 1;
pub const VVENC_USE_UNSTABLE_API: u32 = 0;
pub type __darwin_va_list = __builtin_va_list;
pub type va_list = __darwin_va_list;
pub type vvencLoggingCallback = Option<unsafe extern "C" fn(arg1: *mut c_void, arg2: c_int, arg3: *const c_char, arg4: va_list)>;
pub const vvencMsgLevel_VVENC_SILENT: vvencMsgLevel = 0;
pub const vvencMsgLevel_VVENC_ERROR: vvencMsgLevel = 1;
pub const vvencMsgLevel_VVENC_WARNING: vvencMsgLevel = 2;
pub const vvencMsgLevel_VVENC_INFO: vvencMsgLevel = 3;
pub const vvencMsgLevel_VVENC_NOTICE: vvencMsgLevel = 4;
pub const vvencMsgLevel_VVENC_VERBOSE: vvencMsgLevel = 5;
pub const vvencMsgLevel_VVENC_DETAILS: vvencMsgLevel = 6;
pub type vvencMsgLevel = c_uint;
pub const vvencPresetMode_VVENC_NONE: vvencPresetMode = -1;
pub const vvencPresetMode_VVENC_FASTER: vvencPresetMode = 0;
pub const vvencPresetMode_VVENC_FAST: vvencPresetMode = 1;
pub const vvencPresetMode_VVENC_MEDIUM: vvencPresetMode = 2;
pub const vvencPresetMode_VVENC_SLOW: vvencPresetMode = 3;
pub const vvencPresetMode_VVENC_SLOWER: vvencPresetMode = 4;
pub const vvencPresetMode_VVENC_MEDIUM_LOWDECNRG: vvencPresetMode = 130;
pub const vvencPresetMode_VVENC_FIRSTPASS: vvencPresetMode = 254;
pub const vvencPresetMode_VVENC_TOOLTEST: vvencPresetMode = 255;
pub type vvencPresetMode = c_int;
pub const vvencSliceType_VVENC_B_SLICE: vvencSliceType = 0;
pub const vvencSliceType_VVENC_P_SLICE: vvencSliceType = 1;
pub const vvencSliceType_VVENC_I_SLICE: vvencSliceType = 2;
pub const vvencSliceType_VVENC_NUMBER_OF_SLICE_TYPES: vvencSliceType = 3;
pub type vvencSliceType = c_uint;
pub const vvencProfile_VVENC_PROFILE_AUTO: vvencProfile = 0;
pub const vvencProfile_VVENC_MAIN_10: vvencProfile = 1;
pub const vvencProfile_VVENC_MAIN_10_STILL_PICTURE: vvencProfile = 65;
pub const vvencProfile_VVENC_MAIN_10_444: vvencProfile = 33;
pub const vvencProfile_VVENC_MAIN_10_444_STILL_PICTURE: vvencProfile = 97;
pub const vvencProfile_VVENC_MULTILAYER_MAIN_10: vvencProfile = 17;
pub const vvencProfile_VVENC_MULTILAYER_MAIN_10_STILL_PICTURE: vvencProfile = 81;
pub const vvencProfile_VVENC_MULTILAYER_MAIN_10_444: vvencProfile = 49;
pub const vvencProfile_VVENC_MULTILAYER_MAIN_10_444_STILL_PICTURE: vvencProfile = 113;
pub type vvencProfile = c_uint;
pub const vvencTier_VVENC_TIER_MAIN: vvencTier = 0;
pub const vvencTier_VVENC_TIER_HIGH: vvencTier = 1;
pub const vvencTier_VVENC_NUMBER_OF_TIERS: vvencTier = 2;
pub type vvencTier = c_uint;
pub const vvencLevel_VVENC_LEVEL_AUTO: vvencLevel = 0;
pub const vvencLevel_VVENC_LEVEL1: vvencLevel = 16;
pub const vvencLevel_VVENC_LEVEL2: vvencLevel = 32;
pub const vvencLevel_VVENC_LEVEL2_1: vvencLevel = 35;
pub const vvencLevel_VVENC_LEVEL3: vvencLevel = 48;
pub const vvencLevel_VVENC_LEVEL3_1: vvencLevel = 51;
pub const vvencLevel_VVENC_LEVEL4: vvencLevel = 64;
pub const vvencLevel_VVENC_LEVEL4_1: vvencLevel = 67;
pub const vvencLevel_VVENC_LEVEL5: vvencLevel = 80;
pub const vvencLevel_VVENC_LEVEL5_1: vvencLevel = 83;
pub const vvencLevel_VVENC_LEVEL5_2: vvencLevel = 86;
pub const vvencLevel_VVENC_LEVEL6: vvencLevel = 96;
pub const vvencLevel_VVENC_LEVEL6_1: vvencLevel = 99;
pub const vvencLevel_VVENC_LEVEL6_2: vvencLevel = 102;
pub const vvencLevel_VVENC_LEVEL6_3: vvencLevel = 105;
pub const vvencLevel_VVENC_LEVEL15_5: vvencLevel = 255;
pub const vvencLevel_VVENC_NUMBER_OF_LEVELS: vvencLevel = 256;
pub type vvencLevel = c_uint;
pub const vvencDecodingRefreshType_VVENC_DRT_NONE: vvencDecodingRefreshType = 0;
pub const vvencDecodingRefreshType_VVENC_DRT_CRA: vvencDecodingRefreshType = 1;
pub const vvencDecodingRefreshType_VVENC_DRT_IDR: vvencDecodingRefreshType = 2;
pub const vvencDecodingRefreshType_VVENC_DRT_RECOVERY_POINT_SEI: vvencDecodingRefreshType = 3;
pub const vvencDecodingRefreshType_VVENC_DRT_IDR2: vvencDecodingRefreshType = 4;
pub const vvencDecodingRefreshType_VVENC_DRT_CRA_CRE: vvencDecodingRefreshType = 5;
pub const vvencDecodingRefreshType_VVENC_DRT_IDR_NO_RADL: vvencDecodingRefreshType = 6;
pub type vvencDecodingRefreshType = c_uint;
pub const vvencSegmentMode_VVENC_SEG_OFF: vvencSegmentMode = 0;
pub const vvencSegmentMode_VVENC_SEG_FIRST: vvencSegmentMode = 1;
pub const vvencSegmentMode_VVENC_SEG_MID: vvencSegmentMode = 2;
pub const vvencSegmentMode_VVENC_SEG_LAST: vvencSegmentMode = 3;
pub type vvencSegmentMode = c_uint;
pub const vvencHDRMode_VVENC_HDR_OFF: vvencHDRMode = 0;
pub const vvencHDRMode_VVENC_HDR_PQ: vvencHDRMode = 1;
pub const vvencHDRMode_VVENC_HDR_HLG: vvencHDRMode = 2;
pub const vvencHDRMode_VVENC_HDR_PQ_BT2020: vvencHDRMode = 3;
pub const vvencHDRMode_VVENC_HDR_HLG_BT2020: vvencHDRMode = 4;
pub const vvencHDRMode_VVENC_HDR_USER_DEFINED: vvencHDRMode = 5;
pub const vvencHDRMode_VVENC_SDR_BT709: vvencHDRMode = 6;
pub const vvencHDRMode_VVENC_SDR_BT2020: vvencHDRMode = 7;
pub const vvencHDRMode_VVENC_SDR_BT470BG: vvencHDRMode = 8;
pub type vvencHDRMode = c_uint;
pub const vvencChromaFormat_VVENC_CHROMA_400: vvencChromaFormat = 0;
pub const vvencChromaFormat_VVENC_CHROMA_420: vvencChromaFormat = 1;
pub const vvencChromaFormat_VVENC_CHROMA_422: vvencChromaFormat = 2;
pub const vvencChromaFormat_VVENC_CHROMA_444: vvencChromaFormat = 3;
pub const vvencChromaFormat_VVENC_NUM_CHROMA_FORMAT: vvencChromaFormat = 4;
pub type vvencChromaFormat = c_uint;
pub const vvencCostMode_VVENC_COST_STANDARD_LOSSY: vvencCostMode = 0;
pub const vvencCostMode_VVENC_COST_SEQUENCE_LEVEL_LOSSLESS: vvencCostMode = 1;
pub const vvencCostMode_VVENC_COST_LOSSLESS_CODING: vvencCostMode = 2;
pub const vvencCostMode_VVENC_COST_MIXED_LOSSLESS_LOSSY_CODING: vvencCostMode = 3;
pub type vvencCostMode = c_uint;
pub const vvencHashType_VVENC_HASHTYPE_MD5: vvencHashType = 0;
pub const vvencHashType_VVENC_HASHTYPE_CRC: vvencHashType = 1;
pub const vvencHashType_VVENC_HASHTYPE_CHECKSUM: vvencHashType = 2;
pub const vvencHashType_VVENC_HASHTYPE_MD5_LOG: vvencHashType = 10;
pub const vvencHashType_VVENC_HASHTYPE_CRC_LOG: vvencHashType = 11;
pub const vvencHashType_VVENC_HASHTYPE_CHECKSUM_LOG: vvencHashType = 12;
pub const vvencHashType_VVENC_HASHTYPE_NONE: vvencHashType = 13;
pub type vvencHashType = c_uint;
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct vvencGOPEntry {
    pub m_POC: c_int,
    pub m_QPOffset: c_int,
    pub m_QPOffsetModelOffset: f64,
    pub m_QPOffsetModelScale: f64,
    pub m_CbQPoffset: c_int,
    pub m_CrQPoffset: c_int,
    pub m_QPFactor: f64,
    pub m_tcOffsetDiv2: c_int,
    pub m_betaOffsetDiv2: c_int,
    pub m_cfgUnused1: c_int,
    pub m_cfgUnused2: c_int,
    pub m_cfgUnused3: c_int,
    pub m_cfgUnused4: c_int,
    pub m_temporalId: c_int,
    pub m_cfgUnused5: bool,
    pub m_sliceType: c_char,
    pub m_numRefPicsActive: [c_int; 2usize],
    pub m_numRefPics: [c_int; 2usize],
    pub m_deltaRefPics: [[c_int; 29usize]; 2usize],
    pub m_cfgUnused6: bool,
    pub m_cfgUnused7: bool,
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of vvencGOPEntry"][size_of::<vvencGOPEntry>() - 328usize];
    ["Alignment of vvencGOPEntry"][align_of::<vvencGOPEntry>() - 8usize];
    ["Offset of field: vvencGOPEntry::m_POC"][offset_of!(vvencGOPEntry, m_POC) - 0usize];
    ["Offset of field: vvencGOPEntry::m_QPOffset"][offset_of!(vvencGOPEntry, m_QPOffset) - 4usize];
    ["Offset of field: vvencGOPEntry::m_QPOffsetModelOffset"][offset_of!(vvencGOPEntry, m_QPOffsetModelOffset) - 8usize];
    ["Offset of field: vvencGOPEntry::m_QPOffsetModelScale"][offset_of!(vvencGOPEntry, m_QPOffsetModelScale) - 16usize];
    ["Offset of field: vvencGOPEntry::m_CbQPoffset"][offset_of!(vvencGOPEntry, m_CbQPoffset) - 24usize];
    ["Offset of field: vvencGOPEntry::m_CrQPoffset"][offset_of!(vvencGOPEntry, m_CrQPoffset) - 28usize];
    ["Offset of field: vvencGOPEntry::m_QPFactor"][offset_of!(vvencGOPEntry, m_QPFactor) - 32usize];
    ["Offset of field: vvencGOPEntry::m_tcOffsetDiv2"][offset_of!(vvencGOPEntry, m_tcOffsetDiv2) - 40usize];
    ["Offset of field: vvencGOPEntry::m_betaOffsetDiv2"][offset_of!(vvencGOPEntry, m_betaOffsetDiv2) - 44usize];
    ["Offset of field: vvencGOPEntry::m_cfgUnused1"][offset_of!(vvencGOPEntry, m_cfgUnused1) - 48usize];
    ["Offset of field: vvencGOPEntry::m_cfgUnused2"][offset_of!(vvencGOPEntry, m_cfgUnused2) - 52usize];
    ["Offset of field: vvencGOPEntry::m_cfgUnused3"][offset_of!(vvencGOPEntry, m_cfgUnused3) - 56usize];
    ["Offset of field: vvencGOPEntry::m_cfgUnused4"][offset_of!(vvencGOPEntry, m_cfgUnused4) - 60usize];
    ["Offset of field: vvencGOPEntry::m_temporalId"][offset_of!(vvencGOPEntry, m_temporalId) - 64usize];
    ["Offset of field: vvencGOPEntry::m_cfgUnused5"][offset_of!(vvencGOPEntry, m_cfgUnused5) - 68usize];
    ["Offset of field: vvencGOPEntry::m_sliceType"][offset_of!(vvencGOPEntry, m_sliceType) - 69usize];
    ["Offset of field: vvencGOPEntry::m_numRefPicsActive"][offset_of!(vvencGOPEntry, m_numRefPicsActive) - 72usize];
    ["Offset of field: vvencGOPEntry::m_numRefPics"][offset_of!(vvencGOPEntry, m_numRefPics) - 80usize];
    ["Offset of field: vvencGOPEntry::m_deltaRefPics"][offset_of!(vvencGOPEntry, m_deltaRefPics) - 88usize];
    ["Offset of field: vvencGOPEntry::m_cfgUnused6"][offset_of!(vvencGOPEntry, m_cfgUnused6) - 320usize];
    ["Offset of field: vvencGOPEntry::m_cfgUnused7"][offset_of!(vvencGOPEntry, m_cfgUnused7) - 321usize];
};
unsafe extern "C" {
    pub fn vvenc_GOPEntry_default(GOPEntry: *mut vvencGOPEntry);
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct vvencRPLEntry {
    pub m_POC: c_int,
    pub m_temporalId: c_int,
    pub m_refPic: bool,
    pub m_ltrp_in_slice_header_flag: bool,
    pub m_numRefPicsActive: c_int,
    pub m_sliceType: c_char,
    pub m_numRefPics: c_int,
    pub m_deltaRefPics: [c_int; 29usize],
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of vvencRPLEntry"][size_of::<vvencRPLEntry>() - 140usize];
    ["Alignment of vvencRPLEntry"][align_of::<vvencRPLEntry>() - 4usize];
    ["Offset of field: vvencRPLEntry::m_POC"][offset_of!(vvencRPLEntry, m_POC) - 0usize];
    ["Offset of field: vvencRPLEntry::m_temporalId"][offset_of!(vvencRPLEntry, m_temporalId) - 4usize];
    ["Offset of field: vvencRPLEntry::m_refPic"][offset_of!(vvencRPLEntry, m_refPic) - 8usize];
    ["Offset of field: vvencRPLEntry::m_ltrp_in_slice_header_flag"][offset_of!(vvencRPLEntry, m_ltrp_in_slice_header_flag) - 9usize];
    ["Offset of field: vvencRPLEntry::m_numRefPicsActive"][offset_of!(vvencRPLEntry, m_numRefPicsActive) - 12usize];
    ["Offset of field: vvencRPLEntry::m_sliceType"][offset_of!(vvencRPLEntry, m_sliceType) - 16usize];
    ["Offset of field: vvencRPLEntry::m_numRefPics"][offset_of!(vvencRPLEntry, m_numRefPics) - 20usize];
    ["Offset of field: vvencRPLEntry::m_deltaRefPics"][offset_of!(vvencRPLEntry, m_deltaRefPics) - 24usize];
};
unsafe extern "C" {
    pub fn vvenc_RPLEntry_default(RPLEntry: *mut vvencRPLEntry);
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct vvencUnusedStruct0 {
    pub m_cfgUnused0: bool,
    pub m_cfgUnused1: f64,
    pub m_cfgUnused2: f64,
    pub m_cfgUnused3: f64,
    pub m_cfgUnused4: f64,
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of vvencUnusedStruct0"][size_of::<vvencUnusedStruct0>() - 40usize];
    ["Alignment of vvencUnusedStruct0"][align_of::<vvencUnusedStruct0>() - 8usize];
    ["Offset of field: vvencUnusedStruct0::m_cfgUnused0"][offset_of!(vvencUnusedStruct0, m_cfgUnused0) - 0usize];
    ["Offset of field: vvencUnusedStruct0::m_cfgUnused1"][offset_of!(vvencUnusedStruct0, m_cfgUnused1) - 8usize];
    ["Offset of field: vvencUnusedStruct0::m_cfgUnused2"][offset_of!(vvencUnusedStruct0, m_cfgUnused2) - 16usize];
    ["Offset of field: vvencUnusedStruct0::m_cfgUnused3"][offset_of!(vvencUnusedStruct0, m_cfgUnused3) - 24usize];
    ["Offset of field: vvencUnusedStruct0::m_cfgUnused4"][offset_of!(vvencUnusedStruct0, m_cfgUnused4) - 32usize];
};
pub type vvencWCGChromaQPControl = vvencUnusedStruct0;
unsafe extern "C" {
    pub fn vvenc_WCGChromaQPControl_default(WCGChromaQPControl: *mut vvencWCGChromaQPControl);
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct vvencChromaQpMappingTableParams {
    pub m_numQpTables: c_int,
    pub m_qpBdOffset: c_int,
    pub m_sameCQPTableForAllChromaFlag: bool,
    pub m_qpTableStartMinus26: [c_int; 3usize],
    pub m_numPtsInCQPTableMinus1: [c_int; 3usize],
    pub m_deltaQpInValMinus1: [[c_int; 16usize]; 3usize],
    pub m_deltaQpOutVal: [[c_int; 16usize]; 3usize],
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of vvencChromaQpMappingTableParams"][size_of::<vvencChromaQpMappingTableParams>() - 420usize];
    ["Alignment of vvencChromaQpMappingTableParams"][align_of::<vvencChromaQpMappingTableParams>() - 4usize];
    ["Offset of field: vvencChromaQpMappingTableParams::m_numQpTables"][offset_of!(vvencChromaQpMappingTableParams, m_numQpTables) - 0usize];
    ["Offset of field: vvencChromaQpMappingTableParams::m_qpBdOffset"][offset_of!(vvencChromaQpMappingTableParams, m_qpBdOffset) - 4usize];
    ["Offset of field: vvencChromaQpMappingTableParams::m_sameCQPTableForAllChromaFlag"]
        [offset_of!(vvencChromaQpMappingTableParams, m_sameCQPTableForAllChromaFlag) - 8usize];
    ["Offset of field: vvencChromaQpMappingTableParams::m_qpTableStartMinus26"]
        [offset_of!(vvencChromaQpMappingTableParams, m_qpTableStartMinus26) - 12usize];
    ["Offset of field: vvencChromaQpMappingTableParams::m_numPtsInCQPTableMinus1"]
        [offset_of!(vvencChromaQpMappingTableParams, m_numPtsInCQPTableMinus1) - 24usize];
    ["Offset of field: vvencChromaQpMappingTableParams::m_deltaQpInValMinus1"]
        [offset_of!(vvencChromaQpMappingTableParams, m_deltaQpInValMinus1) - 36usize];
    ["Offset of field: vvencChromaQpMappingTableParams::m_deltaQpOutVal"][offset_of!(vvencChromaQpMappingTableParams, m_deltaQpOutVal) - 228usize];
};
unsafe extern "C" {
    pub fn vvenc_ChromaQpMappingTableParams_default(ChromaQpMappingTableParams: *mut vvencChromaQpMappingTableParams);
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct vvencReshapeCW {
    pub binCW: [c_uint; 3usize],
    pub updateCtrl: c_int,
    pub adpOption: c_int,
    pub initialCW: c_uint,
    pub rspPicSize: c_int,
    pub rspUnused: c_int,
    pub rspFps: c_int,
    pub rspTid: c_int,
    pub rspFpsToIp: c_int,
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of vvencReshapeCW"][size_of::<vvencReshapeCW>() - 44usize];
    ["Alignment of vvencReshapeCW"][align_of::<vvencReshapeCW>() - 4usize];
    ["Offset of field: vvencReshapeCW::binCW"][offset_of!(vvencReshapeCW, binCW) - 0usize];
    ["Offset of field: vvencReshapeCW::updateCtrl"][offset_of!(vvencReshapeCW, updateCtrl) - 12usize];
    ["Offset of field: vvencReshapeCW::adpOption"][offset_of!(vvencReshapeCW, adpOption) - 16usize];
    ["Offset of field: vvencReshapeCW::initialCW"][offset_of!(vvencReshapeCW, initialCW) - 20usize];
    ["Offset of field: vvencReshapeCW::rspPicSize"][offset_of!(vvencReshapeCW, rspPicSize) - 24usize];
    ["Offset of field: vvencReshapeCW::rspUnused"][offset_of!(vvencReshapeCW, rspUnused) - 28usize];
    ["Offset of field: vvencReshapeCW::rspFps"][offset_of!(vvencReshapeCW, rspFps) - 32usize];
    ["Offset of field: vvencReshapeCW::rspTid"][offset_of!(vvencReshapeCW, rspTid) - 36usize];
    ["Offset of field: vvencReshapeCW::rspFpsToIp"][offset_of!(vvencReshapeCW, rspFpsToIp) - 40usize];
};
unsafe extern "C" {
    pub fn vvenc_ReshapeCW_default(ReshapeCW: *mut vvencReshapeCW);
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct vvencMCTF {
    pub MCTF: c_int,
    pub MCTFSpeed: c_int,
    pub MCTFFutureReference: bool,
    pub MCTFUnitSize: c_int,
    pub mctfUnused: c_int,
    pub numFrames: c_int,
    pub MCTFFrames: [c_int; 16usize],
    pub numStrength: c_int,
    pub MCTFStrengths: [f64; 16usize],
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of vvencMCTF"][size_of::<vvencMCTF>() - 224usize];
    ["Alignment of vvencMCTF"][align_of::<vvencMCTF>() - 8usize];
    ["Offset of field: vvencMCTF::MCTF"][offset_of!(vvencMCTF, MCTF) - 0usize];
    ["Offset of field: vvencMCTF::MCTFSpeed"][offset_of!(vvencMCTF, MCTFSpeed) - 4usize];
    ["Offset of field: vvencMCTF::MCTFFutureReference"][offset_of!(vvencMCTF, MCTFFutureReference) - 8usize];
    ["Offset of field: vvencMCTF::MCTFUnitSize"][offset_of!(vvencMCTF, MCTFUnitSize) - 12usize];
    ["Offset of field: vvencMCTF::mctfUnused"][offset_of!(vvencMCTF, mctfUnused) - 16usize];
    ["Offset of field: vvencMCTF::numFrames"][offset_of!(vvencMCTF, numFrames) - 20usize];
    ["Offset of field: vvencMCTF::MCTFFrames"][offset_of!(vvencMCTF, MCTFFrames) - 24usize];
    ["Offset of field: vvencMCTF::numStrength"][offset_of!(vvencMCTF, numStrength) - 88usize];
    ["Offset of field: vvencMCTF::MCTFStrengths"][offset_of!(vvencMCTF, MCTFStrengths) - 96usize];
};
unsafe extern "C" {
    pub fn vvenc_vvencMCTF_default(vvencMCTF: *mut vvencMCTF);
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct vvenc_config {
    pub m_SourceWidth: c_int,
    pub m_SourceHeight: c_int,
    pub m_FrameRate: c_int,
    pub m_FrameScale: c_int,
    pub m_TicksPerSecond: c_int,
    pub m_framesToBeEncoded: c_int,
    pub m_inputBitDepth: [c_int; 2usize],
    pub m_numThreads: c_int,
    pub m_QP: c_int,
    pub m_RCTargetBitrate: c_int,
    pub m_verbosity: vvencMsgLevel,
    pub m_profile: vvencProfile,
    pub m_levelTier: vvencTier,
    pub m_level: vvencLevel,
    pub m_IntraPeriod: c_int,
    pub m_IntraPeriodSec: c_int,
    pub m_DecodingRefreshType: vvencDecodingRefreshType,
    pub m_GOPSize: c_int,
    pub m_RCNumPasses: c_int,
    pub m_RCPass: c_int,
    pub m_cfgUnused1: bool,
    pub m_internalBitDepth: [c_int; 2usize],
    pub m_HdrMode: vvencHDRMode,
    pub m_SegmentMode: vvencSegmentMode,
    pub m_usePerceptQPA: bool,
    pub m_numTileCols: i32,
    pub m_numTileRows: i32,
    pub m_conformanceWindowMode: c_int,
    pub m_confWinLeft: c_int,
    pub m_confWinRight: c_int,
    pub m_confWinTop: c_int,
    pub m_confWinBottom: c_int,
    pub m_cfgUnused15: c_uint,
    pub m_PadSourceWidth: c_int,
    pub m_PadSourceHeight: c_int,
    pub m_aiPad: [c_int; 2usize],
    pub m_enablePictureHeaderInSliceHeader: bool,
    pub m_AccessUnitDelimiter: c_int,
    pub m_printMSEBasedSequencePSNR: bool,
    pub m_printHexPsnr: bool,
    pub m_printFrameMSE: bool,
    pub m_printSequenceMSE: bool,
    pub m_cabacZeroWordPaddingEnabled: bool,
    pub m_subProfile: c_uint,
    pub m_bitDepthConstraintValue: c_uint,
    pub m_intraOnlyConstraintFlag: bool,
    pub m_rewriteParamSets: bool,
    pub m_idrRefParamList: bool,
    pub m_cfgUnused2: [vvencRPLEntry; 64usize],
    pub m_cfgUnused3: [vvencRPLEntry; 64usize],
    pub m_GOPList: [vvencGOPEntry; 64usize],
    pub m_cfgUnused4: [c_int; 7usize],
    pub m_cfgUnused5: [c_int; 7usize],
    pub m_cfgUnused6: c_int,
    pub m_maxPicWidth: c_int,
    pub m_maxPicHeight: c_int,
    pub m_useSameChromaQPTables: bool,
    pub m_chromaQpMappingTableParams: vvencChromaQpMappingTableParams,
    pub m_intraQPOffset: c_int,
    pub m_lambdaFromQPEnable: bool,
    pub m_adLambdaModifier: [f64; 7usize],
    pub m_adIntraLambdaModifier: [f64; 7usize],
    pub m_dIntraQpFactor: f64,
    pub m_qpInValsCb: [c_int; 8usize],
    pub m_qpInValsCr: [c_int; 8usize],
    pub m_qpInValsCbCr: [c_int; 8usize],
    pub m_qpOutValsCb: [c_int; 8usize],
    pub m_qpOutValsCr: [c_int; 8usize],
    pub m_qpOutValsCbCr: [c_int; 8usize],
    pub m_cuQpDeltaSubdiv: c_int,
    pub m_cuChromaQpOffsetSubdiv: c_int,
    pub m_chromaCbQpOffset: c_int,
    pub m_chromaCrQpOffset: c_int,
    pub m_chromaCbQpOffsetDualTree: c_int,
    pub m_chromaCrQpOffsetDualTree: c_int,
    pub m_chromaCbCrQpOffset: c_int,
    pub m_chromaCbCrQpOffsetDualTree: c_int,
    pub m_sliceChromaQpOffsetPeriodicity: c_int,
    pub m_sliceChromaQpOffsetIntraOrPeriodic: [c_int; 2usize],
    pub m_usePerceptQPATempFiltISlice: c_int,
    pub m_lumaLevelToDeltaQPEnabled: bool,
    pub m_cfgUnused24: vvencUnusedStruct0,
    pub m_internChromaFormat: vvencChromaFormat,
    pub m_useIdentityTableForNon420Chroma: bool,
    pub m_outputBitDepth: [c_int; 2usize],
    pub m_MSBExtendedBitDepth: [c_int; 2usize],
    pub m_costMode: vvencCostMode,
    pub m_decodedPictureHashSEIType: vvencHashType,
    pub m_bufferingPeriodSEIEnabled: bool,
    pub m_pictureTimingSEIEnabled: bool,
    pub m_decodingUnitInfoSEIEnabled: bool,
    pub m_entropyCodingSyncEnabled: i8,
    pub m_entryPointsPresent: bool,
    pub m_CTUSize: c_uint,
    pub m_MinQT: [c_uint; 3usize],
    pub m_maxMTTDepth: c_uint,
    pub m_maxMTTDepthI: c_uint,
    pub m_maxMTTDepthIChroma: c_int,
    pub m_maxBT: [c_uint; 3usize],
    pub m_maxTT: [c_uint; 3usize],
    pub m_dualITree: bool,
    pub m_cfgUnused9: c_uint,
    pub m_cfgUnused10: c_uint,
    pub m_log2MaxTbSize: c_int,
    pub m_log2MinCodingBlockSize: c_int,
    pub m_bUseASR: bool,
    pub m_bUseHADME: bool,
    pub m_RDOQ: c_int,
    pub m_useRDOQTS: bool,
    pub m_useSelectiveRDOQ: i8,
    pub m_JointCbCrMode: bool,
    pub m_cabacInitPresent: c_int,
    pub m_useFastLCTU: bool,
    pub m_usePbIntraFast: c_int,
    pub m_useFastMrg: c_int,
    pub m_useAMaxBT: c_int,
    pub m_fastQtBtEnc: bool,
    pub m_contentBasedFastQtbt: bool,
    pub m_fastInterSearchMode: c_int,
    pub m_useEarlyCU: c_int,
    pub m_useFastDecisionForMerge: bool,
    pub m_bDisableIntraCUsInInterSlices: bool,
    pub m_cfgUnused11: bool,
    pub m_bFastUDIUseMPMEnabled: bool,
    pub m_bFastMEForGenBLowDelayEnabled: bool,
    pub m_MTSImplicit: bool,
    pub m_TMVPModeId: c_int,
    pub m_DepQuantEnabled: bool,
    pub m_SignDataHidingEnabled: bool,
    pub m_MIP: bool,
    pub m_useFastMIP: c_int,
    pub m_maxNumMergeCand: c_uint,
    pub m_maxNumAffineMergeCand: c_uint,
    pub m_Geo: c_int,
    pub m_maxNumGeoCand: c_uint,
    pub m_FastIntraTools: c_int,
    pub m_IntraEstDecBit: c_int,
    pub m_RCInitialQP: c_int,
    pub m_cfgUnused16: bool,
    pub m_motionEstimationSearchMethod: c_int,
    pub m_motionEstimationSearchMethodSCC: c_int,
    pub m_cfgUnused12: bool,
    pub m_SearchRange: c_int,
    pub m_bipredSearchRange: c_int,
    pub m_minSearchWindow: c_int,
    pub m_bClipForBiPredMeEnabled: bool,
    pub m_bFastMEAssumingSmootherMVEnabled: bool,
    pub m_bIntegerET: bool,
    pub m_fastSubPel: c_int,
    pub m_SMVD: c_int,
    pub m_AMVRspeed: c_int,
    pub m_LMChroma: bool,
    pub m_horCollocatedChromaFlag: bool,
    pub m_verCollocatedChromaFlag: bool,
    pub m_MRL: bool,
    pub m_BDOF: bool,
    pub m_DMVR: bool,
    pub m_EDO: c_int,
    pub m_lumaReshapeEnable: c_int,
    pub m_reshapeSignalType: c_int,
    pub m_updateCtrl: c_int,
    pub m_adpOption: c_int,
    pub m_initialCW: c_int,
    pub m_LMCSOffset: c_int,
    pub m_reshapeCW: vvencReshapeCW,
    pub m_Affine: c_int,
    pub m_PROF: bool,
    pub m_AffineType: bool,
    pub m_MMVD: c_int,
    pub m_MmvdDisNum: c_int,
    pub m_allowDisFracMMVD: bool,
    pub m_CIIP: c_int,
    pub m_SbTMVP: bool,
    pub m_SBT: c_int,
    pub m_LFNST: c_int,
    pub m_MTS: c_int,
    pub m_MTSIntraMaxCand: c_int,
    pub m_ISP: c_int,
    pub m_TS: c_int,
    pub m_TSsize: c_int,
    pub m_useChromaTS: c_int,
    pub m_useBDPCM: c_int,
    pub m_rprEnabledFlag: c_int,
    pub m_resChangeInClvsEnabled: bool,
    pub m_craAPSreset: bool,
    pub m_rprRASLtoolSwitch: bool,
    pub m_IBCMode: c_int,
    pub m_IBCFastMethod: c_int,
    pub m_BCW: c_int,
    pub m_FIMMode: c_int,
    pub m_FastInferMerge: c_int,
    pub m_bLoopFilterDisable: bool,
    pub m_loopFilterOffsetInPPS: bool,
    pub m_loopFilterBetaOffsetDiv2: [c_int; 3usize],
    pub m_loopFilterTcOffsetDiv2: [c_int; 3usize],
    pub m_cfgUnused13: c_int,
    pub m_bDisableLFCrossTileBoundaryFlag: bool,
    pub m_bDisableLFCrossSliceBoundaryFlag: bool,
    pub m_bUseSAO: bool,
    pub m_saoEncodingRate: f64,
    pub m_saoEncodingRateChroma: f64,
    pub m_log2SaoOffsetScale: [c_uint; 2usize],
    pub m_saoOffsetBitShift: [c_int; 2usize],
    pub m_decodingParameterSetEnabled: bool,
    pub m_vuiParametersPresent: c_int,
    pub m_hrdParametersPresent: bool,
    pub m_aspectRatioInfoPresent: bool,
    pub m_aspectRatioIdc: c_int,
    pub m_sarWidth: c_int,
    pub m_sarHeight: c_int,
    pub m_colourDescriptionPresent: bool,
    pub m_colourPrimaries: c_int,
    pub m_transferCharacteristics: c_int,
    pub m_matrixCoefficients: c_int,
    pub m_chromaLocInfoPresent: i8,
    pub m_cfgUnused26: c_int,
    pub m_cfgUnused27: c_int,
    pub m_chromaSampleLocType: c_int,
    pub m_overscanInfoPresent: bool,
    pub m_overscanAppropriateFlag: bool,
    pub m_cfgUnused14: bool,
    pub m_videoFullRangeFlag: bool,
    pub m_masteringDisplay: [c_uint; 10usize],
    pub m_contentLightLevel: [c_uint; 2usize],
    pub m_preferredTransferCharacteristics: c_int,
    pub m_alf: bool,
    pub m_useNonLinearAlfLuma: bool,
    pub m_useNonLinearAlfChroma: bool,
    pub m_maxNumAlfAlternativesChroma: c_uint,
    pub m_ccalf: bool,
    pub m_cfgUnused25: c_int,
    pub m_alfTempPred: c_int,
    pub m_alfSpeed: c_int,
    pub m_vvencMCTF: vvencMCTF,
    pub m_quantThresholdVal: c_int,
    pub m_qtbttSpeedUp: c_int,
    pub m_qtbttSpeedUpMode: c_int,
    pub m_fastTTSplit: c_int,
    pub m_fastTT_th: f32,
    pub m_fastLocalDualTreeMode: c_int,
    pub m_maxParallelFrames: c_int,
    pub m_ensureWppBitEqual: c_int,
    pub m_tileParallelCtuEnc: bool,
    pub m_picPartitionFlag: bool,
    pub m_tileColumnWidth: [c_uint; 10usize],
    pub m_tileRowHeight: [c_uint; 10usize],
    pub m_numExpTileCols: u32,
    pub m_numExpTileRows: u32,
    pub m_numSlicesInPic: u32,
    pub m_cfgUnused17: c_int,
    pub m_cfgUnused18: c_int,
    pub m_cfgUnused19: c_int,
    pub m_cfgUnused20: bool,
    pub m_cfgUnused21: bool,
    pub m_cfgUnused22: bool,
    pub m_cfgUnused23: [[c_char; 1024usize]; 2usize],
    pub m_listTracingChannels: bool,
    pub m_traceRule: [c_char; 1024usize],
    pub m_traceFile: [c_char; 1024usize],
    pub m_summaryOutFilename: [c_char; 1024usize],
    pub m_summaryPicFilenameBase: [c_char; 1024usize],
    pub m_summaryVerboseness: c_uint,
    pub m_numIntraModesFullRD: c_int,
    pub m_reduceIntraChromaModesFullRD: bool,
    pub m_FirstPassMode: c_int,
    pub m_numRefPics: c_int,
    pub m_numRefPicsSCC: c_int,
    pub m_alfUnitSize: c_int,
    pub m_meReduceTap: c_int,
    pub m_deblockLastTLayers: c_int,
    pub m_leadFrames: c_int,
    pub m_trailFrames: c_int,
    pub m_LookAhead: c_int,
    pub m_explicitAPSid: c_int,
    pub m_picReordering: bool,
    pub m_fga: bool,
    pub m_poc0idr: bool,
    pub m_ifpLines: i8,
    pub m_blockImportanceMapping: bool,
    pub m_saoScc: bool,
    pub m_addGOP32refPics: bool,
    pub m_fastHad: bool,
    pub m_sliceTypeAdapt: i8,
    pub m_treatAsSubPic: bool,
    pub m_RCMaxBitrate: c_int,
    pub m_forceScc: i8,
    pub m_ifp: i8,
    pub m_mtProfile: i8,
    pub m_GOPQPA: i8,
    pub m_minIntraDist: c_int,
    pub m_numParallelGOPs: i8,
    pub m_reservedInt8: [i8; 3usize],
    pub m_reservedDouble: [f64; 8usize],
    pub m_configDone: bool,
    pub m_confirmFailed: bool,
    pub m_msgFnc: vvencLoggingCallback,
    pub m_msgCtx: *mut c_void,
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of vvenc_config"][size_of::<vvenc_config>() - 47312usize];
    ["Alignment of vvenc_config"][align_of::<vvenc_config>() - 8usize];
    ["Offset of field: vvenc_config::m_SourceWidth"][offset_of!(vvenc_config, m_SourceWidth) - 0usize];
    ["Offset of field: vvenc_config::m_SourceHeight"][offset_of!(vvenc_config, m_SourceHeight) - 4usize];
    ["Offset of field: vvenc_config::m_FrameRate"][offset_of!(vvenc_config, m_FrameRate) - 8usize];
    ["Offset of field: vvenc_config::m_FrameScale"][offset_of!(vvenc_config, m_FrameScale) - 12usize];
    ["Offset of field: vvenc_config::m_TicksPerSecond"][offset_of!(vvenc_config, m_TicksPerSecond) - 16usize];
    ["Offset of field: vvenc_config::m_framesToBeEncoded"][offset_of!(vvenc_config, m_framesToBeEncoded) - 20usize];
    ["Offset of field: vvenc_config::m_inputBitDepth"][offset_of!(vvenc_config, m_inputBitDepth) - 24usize];
    ["Offset of field: vvenc_config::m_numThreads"][offset_of!(vvenc_config, m_numThreads) - 32usize];
    ["Offset of field: vvenc_config::m_QP"][offset_of!(vvenc_config, m_QP) - 36usize];
    ["Offset of field: vvenc_config::m_RCTargetBitrate"][offset_of!(vvenc_config, m_RCTargetBitrate) - 40usize];
    ["Offset of field: vvenc_config::m_verbosity"][offset_of!(vvenc_config, m_verbosity) - 44usize];
    ["Offset of field: vvenc_config::m_profile"][offset_of!(vvenc_config, m_profile) - 48usize];
    ["Offset of field: vvenc_config::m_levelTier"][offset_of!(vvenc_config, m_levelTier) - 52usize];
    ["Offset of field: vvenc_config::m_level"][offset_of!(vvenc_config, m_level) - 56usize];
    ["Offset of field: vvenc_config::m_IntraPeriod"][offset_of!(vvenc_config, m_IntraPeriod) - 60usize];
    ["Offset of field: vvenc_config::m_IntraPeriodSec"][offset_of!(vvenc_config, m_IntraPeriodSec) - 64usize];
    ["Offset of field: vvenc_config::m_DecodingRefreshType"][offset_of!(vvenc_config, m_DecodingRefreshType) - 68usize];
    ["Offset of field: vvenc_config::m_GOPSize"][offset_of!(vvenc_config, m_GOPSize) - 72usize];
    ["Offset of field: vvenc_config::m_RCNumPasses"][offset_of!(vvenc_config, m_RCNumPasses) - 76usize];
    ["Offset of field: vvenc_config::m_RCPass"][offset_of!(vvenc_config, m_RCPass) - 80usize];
    ["Offset of field: vvenc_config::m_cfgUnused1"][offset_of!(vvenc_config, m_cfgUnused1) - 84usize];
    ["Offset of field: vvenc_config::m_internalBitDepth"][offset_of!(vvenc_config, m_internalBitDepth) - 88usize];
    ["Offset of field: vvenc_config::m_HdrMode"][offset_of!(vvenc_config, m_HdrMode) - 96usize];
    ["Offset of field: vvenc_config::m_SegmentMode"][offset_of!(vvenc_config, m_SegmentMode) - 100usize];
    ["Offset of field: vvenc_config::m_usePerceptQPA"][offset_of!(vvenc_config, m_usePerceptQPA) - 104usize];
    ["Offset of field: vvenc_config::m_numTileCols"][offset_of!(vvenc_config, m_numTileCols) - 108usize];
    ["Offset of field: vvenc_config::m_numTileRows"][offset_of!(vvenc_config, m_numTileRows) - 112usize];
    ["Offset of field: vvenc_config::m_conformanceWindowMode"][offset_of!(vvenc_config, m_conformanceWindowMode) - 116usize];
    ["Offset of field: vvenc_config::m_confWinLeft"][offset_of!(vvenc_config, m_confWinLeft) - 120usize];
    ["Offset of field: vvenc_config::m_confWinRight"][offset_of!(vvenc_config, m_confWinRight) - 124usize];
    ["Offset of field: vvenc_config::m_confWinTop"][offset_of!(vvenc_config, m_confWinTop) - 128usize];
    ["Offset of field: vvenc_config::m_confWinBottom"][offset_of!(vvenc_config, m_confWinBottom) - 132usize];
    ["Offset of field: vvenc_config::m_cfgUnused15"][offset_of!(vvenc_config, m_cfgUnused15) - 136usize];
    ["Offset of field: vvenc_config::m_PadSourceWidth"][offset_of!(vvenc_config, m_PadSourceWidth) - 140usize];
    ["Offset of field: vvenc_config::m_PadSourceHeight"][offset_of!(vvenc_config, m_PadSourceHeight) - 144usize];
    ["Offset of field: vvenc_config::m_aiPad"][offset_of!(vvenc_config, m_aiPad) - 148usize];
    ["Offset of field: vvenc_config::m_enablePictureHeaderInSliceHeader"][offset_of!(vvenc_config, m_enablePictureHeaderInSliceHeader) - 156usize];
    ["Offset of field: vvenc_config::m_AccessUnitDelimiter"][offset_of!(vvenc_config, m_AccessUnitDelimiter) - 160usize];
    ["Offset of field: vvenc_config::m_printMSEBasedSequencePSNR"][offset_of!(vvenc_config, m_printMSEBasedSequencePSNR) - 164usize];
    ["Offset of field: vvenc_config::m_printHexPsnr"][offset_of!(vvenc_config, m_printHexPsnr) - 165usize];
    ["Offset of field: vvenc_config::m_printFrameMSE"][offset_of!(vvenc_config, m_printFrameMSE) - 166usize];
    ["Offset of field: vvenc_config::m_printSequenceMSE"][offset_of!(vvenc_config, m_printSequenceMSE) - 167usize];
    ["Offset of field: vvenc_config::m_cabacZeroWordPaddingEnabled"][offset_of!(vvenc_config, m_cabacZeroWordPaddingEnabled) - 168usize];
    ["Offset of field: vvenc_config::m_subProfile"][offset_of!(vvenc_config, m_subProfile) - 172usize];
    ["Offset of field: vvenc_config::m_bitDepthConstraintValue"][offset_of!(vvenc_config, m_bitDepthConstraintValue) - 176usize];
    ["Offset of field: vvenc_config::m_intraOnlyConstraintFlag"][offset_of!(vvenc_config, m_intraOnlyConstraintFlag) - 180usize];
    ["Offset of field: vvenc_config::m_rewriteParamSets"][offset_of!(vvenc_config, m_rewriteParamSets) - 181usize];
    ["Offset of field: vvenc_config::m_idrRefParamList"][offset_of!(vvenc_config, m_idrRefParamList) - 182usize];
    ["Offset of field: vvenc_config::m_cfgUnused2"][offset_of!(vvenc_config, m_cfgUnused2) - 184usize];
    ["Offset of field: vvenc_config::m_cfgUnused3"][offset_of!(vvenc_config, m_cfgUnused3) - 9144usize];
    ["Offset of field: vvenc_config::m_GOPList"][offset_of!(vvenc_config, m_GOPList) - 18104usize];
    ["Offset of field: vvenc_config::m_cfgUnused4"][offset_of!(vvenc_config, m_cfgUnused4) - 39096usize];
    ["Offset of field: vvenc_config::m_cfgUnused5"][offset_of!(vvenc_config, m_cfgUnused5) - 39124usize];
    ["Offset of field: vvenc_config::m_cfgUnused6"][offset_of!(vvenc_config, m_cfgUnused6) - 39152usize];
    ["Offset of field: vvenc_config::m_maxPicWidth"][offset_of!(vvenc_config, m_maxPicWidth) - 39156usize];
    ["Offset of field: vvenc_config::m_maxPicHeight"][offset_of!(vvenc_config, m_maxPicHeight) - 39160usize];
    ["Offset of field: vvenc_config::m_useSameChromaQPTables"][offset_of!(vvenc_config, m_useSameChromaQPTables) - 39164usize];
    ["Offset of field: vvenc_config::m_chromaQpMappingTableParams"][offset_of!(vvenc_config, m_chromaQpMappingTableParams) - 39168usize];
    ["Offset of field: vvenc_config::m_intraQPOffset"][offset_of!(vvenc_config, m_intraQPOffset) - 39588usize];
    ["Offset of field: vvenc_config::m_lambdaFromQPEnable"][offset_of!(vvenc_config, m_lambdaFromQPEnable) - 39592usize];
    ["Offset of field: vvenc_config::m_adLambdaModifier"][offset_of!(vvenc_config, m_adLambdaModifier) - 39600usize];
    ["Offset of field: vvenc_config::m_adIntraLambdaModifier"][offset_of!(vvenc_config, m_adIntraLambdaModifier) - 39656usize];
    ["Offset of field: vvenc_config::m_dIntraQpFactor"][offset_of!(vvenc_config, m_dIntraQpFactor) - 39712usize];
    ["Offset of field: vvenc_config::m_qpInValsCb"][offset_of!(vvenc_config, m_qpInValsCb) - 39720usize];
    ["Offset of field: vvenc_config::m_qpInValsCr"][offset_of!(vvenc_config, m_qpInValsCr) - 39752usize];
    ["Offset of field: vvenc_config::m_qpInValsCbCr"][offset_of!(vvenc_config, m_qpInValsCbCr) - 39784usize];
    ["Offset of field: vvenc_config::m_qpOutValsCb"][offset_of!(vvenc_config, m_qpOutValsCb) - 39816usize];
    ["Offset of field: vvenc_config::m_qpOutValsCr"][offset_of!(vvenc_config, m_qpOutValsCr) - 39848usize];
    ["Offset of field: vvenc_config::m_qpOutValsCbCr"][offset_of!(vvenc_config, m_qpOutValsCbCr) - 39880usize];
    ["Offset of field: vvenc_config::m_cuQpDeltaSubdiv"][offset_of!(vvenc_config, m_cuQpDeltaSubdiv) - 39912usize];
    ["Offset of field: vvenc_config::m_cuChromaQpOffsetSubdiv"][offset_of!(vvenc_config, m_cuChromaQpOffsetSubdiv) - 39916usize];
    ["Offset of field: vvenc_config::m_chromaCbQpOffset"][offset_of!(vvenc_config, m_chromaCbQpOffset) - 39920usize];
    ["Offset of field: vvenc_config::m_chromaCrQpOffset"][offset_of!(vvenc_config, m_chromaCrQpOffset) - 39924usize];
    ["Offset of field: vvenc_config::m_chromaCbQpOffsetDualTree"][offset_of!(vvenc_config, m_chromaCbQpOffsetDualTree) - 39928usize];
    ["Offset of field: vvenc_config::m_chromaCrQpOffsetDualTree"][offset_of!(vvenc_config, m_chromaCrQpOffsetDualTree) - 39932usize];
    ["Offset of field: vvenc_config::m_chromaCbCrQpOffset"][offset_of!(vvenc_config, m_chromaCbCrQpOffset) - 39936usize];
    ["Offset of field: vvenc_config::m_chromaCbCrQpOffsetDualTree"][offset_of!(vvenc_config, m_chromaCbCrQpOffsetDualTree) - 39940usize];
    ["Offset of field: vvenc_config::m_sliceChromaQpOffsetPeriodicity"][offset_of!(vvenc_config, m_sliceChromaQpOffsetPeriodicity) - 39944usize];
    ["Offset of field: vvenc_config::m_sliceChromaQpOffsetIntraOrPeriodic"]
        [offset_of!(vvenc_config, m_sliceChromaQpOffsetIntraOrPeriodic) - 39948usize];
    ["Offset of field: vvenc_config::m_usePerceptQPATempFiltISlice"][offset_of!(vvenc_config, m_usePerceptQPATempFiltISlice) - 39956usize];
    ["Offset of field: vvenc_config::m_lumaLevelToDeltaQPEnabled"][offset_of!(vvenc_config, m_lumaLevelToDeltaQPEnabled) - 39960usize];
    ["Offset of field: vvenc_config::m_cfgUnused24"][offset_of!(vvenc_config, m_cfgUnused24) - 39968usize];
    ["Offset of field: vvenc_config::m_internChromaFormat"][offset_of!(vvenc_config, m_internChromaFormat) - 40008usize];
    ["Offset of field: vvenc_config::m_useIdentityTableForNon420Chroma"][offset_of!(vvenc_config, m_useIdentityTableForNon420Chroma) - 40012usize];
    ["Offset of field: vvenc_config::m_outputBitDepth"][offset_of!(vvenc_config, m_outputBitDepth) - 40016usize];
    ["Offset of field: vvenc_config::m_MSBExtendedBitDepth"][offset_of!(vvenc_config, m_MSBExtendedBitDepth) - 40024usize];
    ["Offset of field: vvenc_config::m_costMode"][offset_of!(vvenc_config, m_costMode) - 40032usize];
    ["Offset of field: vvenc_config::m_decodedPictureHashSEIType"][offset_of!(vvenc_config, m_decodedPictureHashSEIType) - 40036usize];
    ["Offset of field: vvenc_config::m_bufferingPeriodSEIEnabled"][offset_of!(vvenc_config, m_bufferingPeriodSEIEnabled) - 40040usize];
    ["Offset of field: vvenc_config::m_pictureTimingSEIEnabled"][offset_of!(vvenc_config, m_pictureTimingSEIEnabled) - 40041usize];
    ["Offset of field: vvenc_config::m_decodingUnitInfoSEIEnabled"][offset_of!(vvenc_config, m_decodingUnitInfoSEIEnabled) - 40042usize];
    ["Offset of field: vvenc_config::m_entropyCodingSyncEnabled"][offset_of!(vvenc_config, m_entropyCodingSyncEnabled) - 40043usize];
    ["Offset of field: vvenc_config::m_entryPointsPresent"][offset_of!(vvenc_config, m_entryPointsPresent) - 40044usize];
    ["Offset of field: vvenc_config::m_CTUSize"][offset_of!(vvenc_config, m_CTUSize) - 40048usize];
    ["Offset of field: vvenc_config::m_MinQT"][offset_of!(vvenc_config, m_MinQT) - 40052usize];
    ["Offset of field: vvenc_config::m_maxMTTDepth"][offset_of!(vvenc_config, m_maxMTTDepth) - 40064usize];
    ["Offset of field: vvenc_config::m_maxMTTDepthI"][offset_of!(vvenc_config, m_maxMTTDepthI) - 40068usize];
    ["Offset of field: vvenc_config::m_maxMTTDepthIChroma"][offset_of!(vvenc_config, m_maxMTTDepthIChroma) - 40072usize];
    ["Offset of field: vvenc_config::m_maxBT"][offset_of!(vvenc_config, m_maxBT) - 40076usize];
    ["Offset of field: vvenc_config::m_maxTT"][offset_of!(vvenc_config, m_maxTT) - 40088usize];
    ["Offset of field: vvenc_config::m_dualITree"][offset_of!(vvenc_config, m_dualITree) - 40100usize];
    ["Offset of field: vvenc_config::m_cfgUnused9"][offset_of!(vvenc_config, m_cfgUnused9) - 40104usize];
    ["Offset of field: vvenc_config::m_cfgUnused10"][offset_of!(vvenc_config, m_cfgUnused10) - 40108usize];
    ["Offset of field: vvenc_config::m_log2MaxTbSize"][offset_of!(vvenc_config, m_log2MaxTbSize) - 40112usize];
    ["Offset of field: vvenc_config::m_log2MinCodingBlockSize"][offset_of!(vvenc_config, m_log2MinCodingBlockSize) - 40116usize];
    ["Offset of field: vvenc_config::m_bUseASR"][offset_of!(vvenc_config, m_bUseASR) - 40120usize];
    ["Offset of field: vvenc_config::m_bUseHADME"][offset_of!(vvenc_config, m_bUseHADME) - 40121usize];
    ["Offset of field: vvenc_config::m_RDOQ"][offset_of!(vvenc_config, m_RDOQ) - 40124usize];
    ["Offset of field: vvenc_config::m_useRDOQTS"][offset_of!(vvenc_config, m_useRDOQTS) - 40128usize];
    ["Offset of field: vvenc_config::m_useSelectiveRDOQ"][offset_of!(vvenc_config, m_useSelectiveRDOQ) - 40129usize];
    ["Offset of field: vvenc_config::m_JointCbCrMode"][offset_of!(vvenc_config, m_JointCbCrMode) - 40130usize];
    ["Offset of field: vvenc_config::m_cabacInitPresent"][offset_of!(vvenc_config, m_cabacInitPresent) - 40132usize];
    ["Offset of field: vvenc_config::m_useFastLCTU"][offset_of!(vvenc_config, m_useFastLCTU) - 40136usize];
    ["Offset of field: vvenc_config::m_usePbIntraFast"][offset_of!(vvenc_config, m_usePbIntraFast) - 40140usize];
    ["Offset of field: vvenc_config::m_useFastMrg"][offset_of!(vvenc_config, m_useFastMrg) - 40144usize];
    ["Offset of field: vvenc_config::m_useAMaxBT"][offset_of!(vvenc_config, m_useAMaxBT) - 40148usize];
    ["Offset of field: vvenc_config::m_fastQtBtEnc"][offset_of!(vvenc_config, m_fastQtBtEnc) - 40152usize];
    ["Offset of field: vvenc_config::m_contentBasedFastQtbt"][offset_of!(vvenc_config, m_contentBasedFastQtbt) - 40153usize];
    ["Offset of field: vvenc_config::m_fastInterSearchMode"][offset_of!(vvenc_config, m_fastInterSearchMode) - 40156usize];
    ["Offset of field: vvenc_config::m_useEarlyCU"][offset_of!(vvenc_config, m_useEarlyCU) - 40160usize];
    ["Offset of field: vvenc_config::m_useFastDecisionForMerge"][offset_of!(vvenc_config, m_useFastDecisionForMerge) - 40164usize];
    ["Offset of field: vvenc_config::m_bDisableIntraCUsInInterSlices"][offset_of!(vvenc_config, m_bDisableIntraCUsInInterSlices) - 40165usize];
    ["Offset of field: vvenc_config::m_cfgUnused11"][offset_of!(vvenc_config, m_cfgUnused11) - 40166usize];
    ["Offset of field: vvenc_config::m_bFastUDIUseMPMEnabled"][offset_of!(vvenc_config, m_bFastUDIUseMPMEnabled) - 40167usize];
    ["Offset of field: vvenc_config::m_bFastMEForGenBLowDelayEnabled"][offset_of!(vvenc_config, m_bFastMEForGenBLowDelayEnabled) - 40168usize];
    ["Offset of field: vvenc_config::m_MTSImplicit"][offset_of!(vvenc_config, m_MTSImplicit) - 40169usize];
    ["Offset of field: vvenc_config::m_TMVPModeId"][offset_of!(vvenc_config, m_TMVPModeId) - 40172usize];
    ["Offset of field: vvenc_config::m_DepQuantEnabled"][offset_of!(vvenc_config, m_DepQuantEnabled) - 40176usize];
    ["Offset of field: vvenc_config::m_SignDataHidingEnabled"][offset_of!(vvenc_config, m_SignDataHidingEnabled) - 40177usize];
    ["Offset of field: vvenc_config::m_MIP"][offset_of!(vvenc_config, m_MIP) - 40178usize];
    ["Offset of field: vvenc_config::m_useFastMIP"][offset_of!(vvenc_config, m_useFastMIP) - 40180usize];
    ["Offset of field: vvenc_config::m_maxNumMergeCand"][offset_of!(vvenc_config, m_maxNumMergeCand) - 40184usize];
    ["Offset of field: vvenc_config::m_maxNumAffineMergeCand"][offset_of!(vvenc_config, m_maxNumAffineMergeCand) - 40188usize];
    ["Offset of field: vvenc_config::m_Geo"][offset_of!(vvenc_config, m_Geo) - 40192usize];
    ["Offset of field: vvenc_config::m_maxNumGeoCand"][offset_of!(vvenc_config, m_maxNumGeoCand) - 40196usize];
    ["Offset of field: vvenc_config::m_FastIntraTools"][offset_of!(vvenc_config, m_FastIntraTools) - 40200usize];
    ["Offset of field: vvenc_config::m_IntraEstDecBit"][offset_of!(vvenc_config, m_IntraEstDecBit) - 40204usize];
    ["Offset of field: vvenc_config::m_RCInitialQP"][offset_of!(vvenc_config, m_RCInitialQP) - 40208usize];
    ["Offset of field: vvenc_config::m_cfgUnused16"][offset_of!(vvenc_config, m_cfgUnused16) - 40212usize];
    ["Offset of field: vvenc_config::m_motionEstimationSearchMethod"][offset_of!(vvenc_config, m_motionEstimationSearchMethod) - 40216usize];
    ["Offset of field: vvenc_config::m_motionEstimationSearchMethodSCC"][offset_of!(vvenc_config, m_motionEstimationSearchMethodSCC) - 40220usize];
    ["Offset of field: vvenc_config::m_cfgUnused12"][offset_of!(vvenc_config, m_cfgUnused12) - 40224usize];
    ["Offset of field: vvenc_config::m_SearchRange"][offset_of!(vvenc_config, m_SearchRange) - 40228usize];
    ["Offset of field: vvenc_config::m_bipredSearchRange"][offset_of!(vvenc_config, m_bipredSearchRange) - 40232usize];
    ["Offset of field: vvenc_config::m_minSearchWindow"][offset_of!(vvenc_config, m_minSearchWindow) - 40236usize];
    ["Offset of field: vvenc_config::m_bClipForBiPredMeEnabled"][offset_of!(vvenc_config, m_bClipForBiPredMeEnabled) - 40240usize];
    ["Offset of field: vvenc_config::m_bFastMEAssumingSmootherMVEnabled"][offset_of!(vvenc_config, m_bFastMEAssumingSmootherMVEnabled) - 40241usize];
    ["Offset of field: vvenc_config::m_bIntegerET"][offset_of!(vvenc_config, m_bIntegerET) - 40242usize];
    ["Offset of field: vvenc_config::m_fastSubPel"][offset_of!(vvenc_config, m_fastSubPel) - 40244usize];
    ["Offset of field: vvenc_config::m_SMVD"][offset_of!(vvenc_config, m_SMVD) - 40248usize];
    ["Offset of field: vvenc_config::m_AMVRspeed"][offset_of!(vvenc_config, m_AMVRspeed) - 40252usize];
    ["Offset of field: vvenc_config::m_LMChroma"][offset_of!(vvenc_config, m_LMChroma) - 40256usize];
    ["Offset of field: vvenc_config::m_horCollocatedChromaFlag"][offset_of!(vvenc_config, m_horCollocatedChromaFlag) - 40257usize];
    ["Offset of field: vvenc_config::m_verCollocatedChromaFlag"][offset_of!(vvenc_config, m_verCollocatedChromaFlag) - 40258usize];
    ["Offset of field: vvenc_config::m_MRL"][offset_of!(vvenc_config, m_MRL) - 40259usize];
    ["Offset of field: vvenc_config::m_BDOF"][offset_of!(vvenc_config, m_BDOF) - 40260usize];
    ["Offset of field: vvenc_config::m_DMVR"][offset_of!(vvenc_config, m_DMVR) - 40261usize];
    ["Offset of field: vvenc_config::m_EDO"][offset_of!(vvenc_config, m_EDO) - 40264usize];
    ["Offset of field: vvenc_config::m_lumaReshapeEnable"][offset_of!(vvenc_config, m_lumaReshapeEnable) - 40268usize];
    ["Offset of field: vvenc_config::m_reshapeSignalType"][offset_of!(vvenc_config, m_reshapeSignalType) - 40272usize];
    ["Offset of field: vvenc_config::m_updateCtrl"][offset_of!(vvenc_config, m_updateCtrl) - 40276usize];
    ["Offset of field: vvenc_config::m_adpOption"][offset_of!(vvenc_config, m_adpOption) - 40280usize];
    ["Offset of field: vvenc_config::m_initialCW"][offset_of!(vvenc_config, m_initialCW) - 40284usize];
    ["Offset of field: vvenc_config::m_LMCSOffset"][offset_of!(vvenc_config, m_LMCSOffset) - 40288usize];
    ["Offset of field: vvenc_config::m_reshapeCW"][offset_of!(vvenc_config, m_reshapeCW) - 40292usize];
    ["Offset of field: vvenc_config::m_Affine"][offset_of!(vvenc_config, m_Affine) - 40336usize];
    ["Offset of field: vvenc_config::m_PROF"][offset_of!(vvenc_config, m_PROF) - 40340usize];
    ["Offset of field: vvenc_config::m_AffineType"][offset_of!(vvenc_config, m_AffineType) - 40341usize];
    ["Offset of field: vvenc_config::m_MMVD"][offset_of!(vvenc_config, m_MMVD) - 40344usize];
    ["Offset of field: vvenc_config::m_MmvdDisNum"][offset_of!(vvenc_config, m_MmvdDisNum) - 40348usize];
    ["Offset of field: vvenc_config::m_allowDisFracMMVD"][offset_of!(vvenc_config, m_allowDisFracMMVD) - 40352usize];
    ["Offset of field: vvenc_config::m_CIIP"][offset_of!(vvenc_config, m_CIIP) - 40356usize];
    ["Offset of field: vvenc_config::m_SbTMVP"][offset_of!(vvenc_config, m_SbTMVP) - 40360usize];
    ["Offset of field: vvenc_config::m_SBT"][offset_of!(vvenc_config, m_SBT) - 40364usize];
    ["Offset of field: vvenc_config::m_LFNST"][offset_of!(vvenc_config, m_LFNST) - 40368usize];
    ["Offset of field: vvenc_config::m_MTS"][offset_of!(vvenc_config, m_MTS) - 40372usize];
    ["Offset of field: vvenc_config::m_MTSIntraMaxCand"][offset_of!(vvenc_config, m_MTSIntraMaxCand) - 40376usize];
    ["Offset of field: vvenc_config::m_ISP"][offset_of!(vvenc_config, m_ISP) - 40380usize];
    ["Offset of field: vvenc_config::m_TS"][offset_of!(vvenc_config, m_TS) - 40384usize];
    ["Offset of field: vvenc_config::m_TSsize"][offset_of!(vvenc_config, m_TSsize) - 40388usize];
    ["Offset of field: vvenc_config::m_useChromaTS"][offset_of!(vvenc_config, m_useChromaTS) - 40392usize];
    ["Offset of field: vvenc_config::m_useBDPCM"][offset_of!(vvenc_config, m_useBDPCM) - 40396usize];
    ["Offset of field: vvenc_config::m_rprEnabledFlag"][offset_of!(vvenc_config, m_rprEnabledFlag) - 40400usize];
    ["Offset of field: vvenc_config::m_resChangeInClvsEnabled"][offset_of!(vvenc_config, m_resChangeInClvsEnabled) - 40404usize];
    ["Offset of field: vvenc_config::m_craAPSreset"][offset_of!(vvenc_config, m_craAPSreset) - 40405usize];
    ["Offset of field: vvenc_config::m_rprRASLtoolSwitch"][offset_of!(vvenc_config, m_rprRASLtoolSwitch) - 40406usize];
    ["Offset of field: vvenc_config::m_IBCMode"][offset_of!(vvenc_config, m_IBCMode) - 40408usize];
    ["Offset of field: vvenc_config::m_IBCFastMethod"][offset_of!(vvenc_config, m_IBCFastMethod) - 40412usize];
    ["Offset of field: vvenc_config::m_BCW"][offset_of!(vvenc_config, m_BCW) - 40416usize];
    ["Offset of field: vvenc_config::m_FIMMode"][offset_of!(vvenc_config, m_FIMMode) - 40420usize];
    ["Offset of field: vvenc_config::m_FastInferMerge"][offset_of!(vvenc_config, m_FastInferMerge) - 40424usize];
    ["Offset of field: vvenc_config::m_bLoopFilterDisable"][offset_of!(vvenc_config, m_bLoopFilterDisable) - 40428usize];
    ["Offset of field: vvenc_config::m_loopFilterOffsetInPPS"][offset_of!(vvenc_config, m_loopFilterOffsetInPPS) - 40429usize];
    ["Offset of field: vvenc_config::m_loopFilterBetaOffsetDiv2"][offset_of!(vvenc_config, m_loopFilterBetaOffsetDiv2) - 40432usize];
    ["Offset of field: vvenc_config::m_loopFilterTcOffsetDiv2"][offset_of!(vvenc_config, m_loopFilterTcOffsetDiv2) - 40444usize];
    ["Offset of field: vvenc_config::m_cfgUnused13"][offset_of!(vvenc_config, m_cfgUnused13) - 40456usize];
    ["Offset of field: vvenc_config::m_bDisableLFCrossTileBoundaryFlag"][offset_of!(vvenc_config, m_bDisableLFCrossTileBoundaryFlag) - 40460usize];
    ["Offset of field: vvenc_config::m_bDisableLFCrossSliceBoundaryFlag"][offset_of!(vvenc_config, m_bDisableLFCrossSliceBoundaryFlag) - 40461usize];
    ["Offset of field: vvenc_config::m_bUseSAO"][offset_of!(vvenc_config, m_bUseSAO) - 40462usize];
    ["Offset of field: vvenc_config::m_saoEncodingRate"][offset_of!(vvenc_config, m_saoEncodingRate) - 40464usize];
    ["Offset of field: vvenc_config::m_saoEncodingRateChroma"][offset_of!(vvenc_config, m_saoEncodingRateChroma) - 40472usize];
    ["Offset of field: vvenc_config::m_log2SaoOffsetScale"][offset_of!(vvenc_config, m_log2SaoOffsetScale) - 40480usize];
    ["Offset of field: vvenc_config::m_saoOffsetBitShift"][offset_of!(vvenc_config, m_saoOffsetBitShift) - 40488usize];
    ["Offset of field: vvenc_config::m_decodingParameterSetEnabled"][offset_of!(vvenc_config, m_decodingParameterSetEnabled) - 40496usize];
    ["Offset of field: vvenc_config::m_vuiParametersPresent"][offset_of!(vvenc_config, m_vuiParametersPresent) - 40500usize];
    ["Offset of field: vvenc_config::m_hrdParametersPresent"][offset_of!(vvenc_config, m_hrdParametersPresent) - 40504usize];
    ["Offset of field: vvenc_config::m_aspectRatioInfoPresent"][offset_of!(vvenc_config, m_aspectRatioInfoPresent) - 40505usize];
    ["Offset of field: vvenc_config::m_aspectRatioIdc"][offset_of!(vvenc_config, m_aspectRatioIdc) - 40508usize];
    ["Offset of field: vvenc_config::m_sarWidth"][offset_of!(vvenc_config, m_sarWidth) - 40512usize];
    ["Offset of field: vvenc_config::m_sarHeight"][offset_of!(vvenc_config, m_sarHeight) - 40516usize];
    ["Offset of field: vvenc_config::m_colourDescriptionPresent"][offset_of!(vvenc_config, m_colourDescriptionPresent) - 40520usize];
    ["Offset of field: vvenc_config::m_colourPrimaries"][offset_of!(vvenc_config, m_colourPrimaries) - 40524usize];
    ["Offset of field: vvenc_config::m_transferCharacteristics"][offset_of!(vvenc_config, m_transferCharacteristics) - 40528usize];
    ["Offset of field: vvenc_config::m_matrixCoefficients"][offset_of!(vvenc_config, m_matrixCoefficients) - 40532usize];
    ["Offset of field: vvenc_config::m_chromaLocInfoPresent"][offset_of!(vvenc_config, m_chromaLocInfoPresent) - 40536usize];
    ["Offset of field: vvenc_config::m_cfgUnused26"][offset_of!(vvenc_config, m_cfgUnused26) - 40540usize];
    ["Offset of field: vvenc_config::m_cfgUnused27"][offset_of!(vvenc_config, m_cfgUnused27) - 40544usize];
    ["Offset of field: vvenc_config::m_chromaSampleLocType"][offset_of!(vvenc_config, m_chromaSampleLocType) - 40548usize];
    ["Offset of field: vvenc_config::m_overscanInfoPresent"][offset_of!(vvenc_config, m_overscanInfoPresent) - 40552usize];
    ["Offset of field: vvenc_config::m_overscanAppropriateFlag"][offset_of!(vvenc_config, m_overscanAppropriateFlag) - 40553usize];
    ["Offset of field: vvenc_config::m_cfgUnused14"][offset_of!(vvenc_config, m_cfgUnused14) - 40554usize];
    ["Offset of field: vvenc_config::m_videoFullRangeFlag"][offset_of!(vvenc_config, m_videoFullRangeFlag) - 40555usize];
    ["Offset of field: vvenc_config::m_masteringDisplay"][offset_of!(vvenc_config, m_masteringDisplay) - 40556usize];
    ["Offset of field: vvenc_config::m_contentLightLevel"][offset_of!(vvenc_config, m_contentLightLevel) - 40596usize];
    ["Offset of field: vvenc_config::m_preferredTransferCharacteristics"][offset_of!(vvenc_config, m_preferredTransferCharacteristics) - 40604usize];
    ["Offset of field: vvenc_config::m_alf"][offset_of!(vvenc_config, m_alf) - 40608usize];
    ["Offset of field: vvenc_config::m_useNonLinearAlfLuma"][offset_of!(vvenc_config, m_useNonLinearAlfLuma) - 40609usize];
    ["Offset of field: vvenc_config::m_useNonLinearAlfChroma"][offset_of!(vvenc_config, m_useNonLinearAlfChroma) - 40610usize];
    ["Offset of field: vvenc_config::m_maxNumAlfAlternativesChroma"][offset_of!(vvenc_config, m_maxNumAlfAlternativesChroma) - 40612usize];
    ["Offset of field: vvenc_config::m_ccalf"][offset_of!(vvenc_config, m_ccalf) - 40616usize];
    ["Offset of field: vvenc_config::m_cfgUnused25"][offset_of!(vvenc_config, m_cfgUnused25) - 40620usize];
    ["Offset of field: vvenc_config::m_alfTempPred"][offset_of!(vvenc_config, m_alfTempPred) - 40624usize];
    ["Offset of field: vvenc_config::m_alfSpeed"][offset_of!(vvenc_config, m_alfSpeed) - 40628usize];
    ["Offset of field: vvenc_config::m_vvencMCTF"][offset_of!(vvenc_config, m_vvencMCTF) - 40632usize];
    ["Offset of field: vvenc_config::m_quantThresholdVal"][offset_of!(vvenc_config, m_quantThresholdVal) - 40856usize];
    ["Offset of field: vvenc_config::m_qtbttSpeedUp"][offset_of!(vvenc_config, m_qtbttSpeedUp) - 40860usize];
    ["Offset of field: vvenc_config::m_qtbttSpeedUpMode"][offset_of!(vvenc_config, m_qtbttSpeedUpMode) - 40864usize];
    ["Offset of field: vvenc_config::m_fastTTSplit"][offset_of!(vvenc_config, m_fastTTSplit) - 40868usize];
    ["Offset of field: vvenc_config::m_fastTT_th"][offset_of!(vvenc_config, m_fastTT_th) - 40872usize];
    ["Offset of field: vvenc_config::m_fastLocalDualTreeMode"][offset_of!(vvenc_config, m_fastLocalDualTreeMode) - 40876usize];
    ["Offset of field: vvenc_config::m_maxParallelFrames"][offset_of!(vvenc_config, m_maxParallelFrames) - 40880usize];
    ["Offset of field: vvenc_config::m_ensureWppBitEqual"][offset_of!(vvenc_config, m_ensureWppBitEqual) - 40884usize];
    ["Offset of field: vvenc_config::m_tileParallelCtuEnc"][offset_of!(vvenc_config, m_tileParallelCtuEnc) - 40888usize];
    ["Offset of field: vvenc_config::m_picPartitionFlag"][offset_of!(vvenc_config, m_picPartitionFlag) - 40889usize];
    ["Offset of field: vvenc_config::m_tileColumnWidth"][offset_of!(vvenc_config, m_tileColumnWidth) - 40892usize];
    ["Offset of field: vvenc_config::m_tileRowHeight"][offset_of!(vvenc_config, m_tileRowHeight) - 40932usize];
    ["Offset of field: vvenc_config::m_numExpTileCols"][offset_of!(vvenc_config, m_numExpTileCols) - 40972usize];
    ["Offset of field: vvenc_config::m_numExpTileRows"][offset_of!(vvenc_config, m_numExpTileRows) - 40976usize];
    ["Offset of field: vvenc_config::m_numSlicesInPic"][offset_of!(vvenc_config, m_numSlicesInPic) - 40980usize];
    ["Offset of field: vvenc_config::m_cfgUnused17"][offset_of!(vvenc_config, m_cfgUnused17) - 40984usize];
    ["Offset of field: vvenc_config::m_cfgUnused18"][offset_of!(vvenc_config, m_cfgUnused18) - 40988usize];
    ["Offset of field: vvenc_config::m_cfgUnused19"][offset_of!(vvenc_config, m_cfgUnused19) - 40992usize];
    ["Offset of field: vvenc_config::m_cfgUnused20"][offset_of!(vvenc_config, m_cfgUnused20) - 40996usize];
    ["Offset of field: vvenc_config::m_cfgUnused21"][offset_of!(vvenc_config, m_cfgUnused21) - 40997usize];
    ["Offset of field: vvenc_config::m_cfgUnused22"][offset_of!(vvenc_config, m_cfgUnused22) - 40998usize];
    ["Offset of field: vvenc_config::m_cfgUnused23"][offset_of!(vvenc_config, m_cfgUnused23) - 40999usize];
    ["Offset of field: vvenc_config::m_listTracingChannels"][offset_of!(vvenc_config, m_listTracingChannels) - 43047usize];
    ["Offset of field: vvenc_config::m_traceRule"][offset_of!(vvenc_config, m_traceRule) - 43048usize];
    ["Offset of field: vvenc_config::m_traceFile"][offset_of!(vvenc_config, m_traceFile) - 44072usize];
    ["Offset of field: vvenc_config::m_summaryOutFilename"][offset_of!(vvenc_config, m_summaryOutFilename) - 45096usize];
    ["Offset of field: vvenc_config::m_summaryPicFilenameBase"][offset_of!(vvenc_config, m_summaryPicFilenameBase) - 46120usize];
    ["Offset of field: vvenc_config::m_summaryVerboseness"][offset_of!(vvenc_config, m_summaryVerboseness) - 47144usize];
    ["Offset of field: vvenc_config::m_numIntraModesFullRD"][offset_of!(vvenc_config, m_numIntraModesFullRD) - 47148usize];
    ["Offset of field: vvenc_config::m_reduceIntraChromaModesFullRD"][offset_of!(vvenc_config, m_reduceIntraChromaModesFullRD) - 47152usize];
    ["Offset of field: vvenc_config::m_FirstPassMode"][offset_of!(vvenc_config, m_FirstPassMode) - 47156usize];
    ["Offset of field: vvenc_config::m_numRefPics"][offset_of!(vvenc_config, m_numRefPics) - 47160usize];
    ["Offset of field: vvenc_config::m_numRefPicsSCC"][offset_of!(vvenc_config, m_numRefPicsSCC) - 47164usize];
    ["Offset of field: vvenc_config::m_alfUnitSize"][offset_of!(vvenc_config, m_alfUnitSize) - 47168usize];
    ["Offset of field: vvenc_config::m_meReduceTap"][offset_of!(vvenc_config, m_meReduceTap) - 47172usize];
    ["Offset of field: vvenc_config::m_deblockLastTLayers"][offset_of!(vvenc_config, m_deblockLastTLayers) - 47176usize];
    ["Offset of field: vvenc_config::m_leadFrames"][offset_of!(vvenc_config, m_leadFrames) - 47180usize];
    ["Offset of field: vvenc_config::m_trailFrames"][offset_of!(vvenc_config, m_trailFrames) - 47184usize];
    ["Offset of field: vvenc_config::m_LookAhead"][offset_of!(vvenc_config, m_LookAhead) - 47188usize];
    ["Offset of field: vvenc_config::m_explicitAPSid"][offset_of!(vvenc_config, m_explicitAPSid) - 47192usize];
    ["Offset of field: vvenc_config::m_picReordering"][offset_of!(vvenc_config, m_picReordering) - 47196usize];
    ["Offset of field: vvenc_config::m_fga"][offset_of!(vvenc_config, m_fga) - 47197usize];
    ["Offset of field: vvenc_config::m_poc0idr"][offset_of!(vvenc_config, m_poc0idr) - 47198usize];
    ["Offset of field: vvenc_config::m_ifpLines"][offset_of!(vvenc_config, m_ifpLines) - 47199usize];
    ["Offset of field: vvenc_config::m_blockImportanceMapping"][offset_of!(vvenc_config, m_blockImportanceMapping) - 47200usize];
    ["Offset of field: vvenc_config::m_saoScc"][offset_of!(vvenc_config, m_saoScc) - 47201usize];
    ["Offset of field: vvenc_config::m_addGOP32refPics"][offset_of!(vvenc_config, m_addGOP32refPics) - 47202usize];
    ["Offset of field: vvenc_config::m_fastHad"][offset_of!(vvenc_config, m_fastHad) - 47203usize];
    ["Offset of field: vvenc_config::m_sliceTypeAdapt"][offset_of!(vvenc_config, m_sliceTypeAdapt) - 47204usize];
    ["Offset of field: vvenc_config::m_treatAsSubPic"][offset_of!(vvenc_config, m_treatAsSubPic) - 47205usize];
    ["Offset of field: vvenc_config::m_RCMaxBitrate"][offset_of!(vvenc_config, m_RCMaxBitrate) - 47208usize];
    ["Offset of field: vvenc_config::m_forceScc"][offset_of!(vvenc_config, m_forceScc) - 47212usize];
    ["Offset of field: vvenc_config::m_ifp"][offset_of!(vvenc_config, m_ifp) - 47213usize];
    ["Offset of field: vvenc_config::m_mtProfile"][offset_of!(vvenc_config, m_mtProfile) - 47214usize];
    ["Offset of field: vvenc_config::m_GOPQPA"][offset_of!(vvenc_config, m_GOPQPA) - 47215usize];
    ["Offset of field: vvenc_config::m_minIntraDist"][offset_of!(vvenc_config, m_minIntraDist) - 47216usize];
    ["Offset of field: vvenc_config::m_numParallelGOPs"][offset_of!(vvenc_config, m_numParallelGOPs) - 47220usize];
    ["Offset of field: vvenc_config::m_reservedInt8"][offset_of!(vvenc_config, m_reservedInt8) - 47221usize];
    ["Offset of field: vvenc_config::m_reservedDouble"][offset_of!(vvenc_config, m_reservedDouble) - 47224usize];
    ["Offset of field: vvenc_config::m_configDone"][offset_of!(vvenc_config, m_configDone) - 47288usize];
    ["Offset of field: vvenc_config::m_confirmFailed"][offset_of!(vvenc_config, m_confirmFailed) - 47289usize];
    ["Offset of field: vvenc_config::m_msgFnc"][offset_of!(vvenc_config, m_msgFnc) - 47296usize];
    ["Offset of field: vvenc_config::m_msgCtx"][offset_of!(vvenc_config, m_msgCtx) - 47304usize];
};
unsafe extern "C" {
    pub fn vvenc_config_default(cfg: *mut vvenc_config);
}
unsafe extern "C" {
    pub fn vvenc_init_default(
        cfg: *mut vvenc_config, width: c_int, height: c_int, framerate: c_int, targetbitrate: c_int, qp: c_int, preset: vvencPresetMode,
    ) -> c_int;
}
unsafe extern "C" {
    pub fn vvenc_init_preset(cfg: *mut vvenc_config, preset: vvencPresetMode) -> c_int;
}
unsafe extern "C" {
    pub fn vvenc_set_msg_callback(cfg: *mut vvenc_config, msgCtx: *mut c_void, msgFnc: vvencLoggingCallback);
}
unsafe extern "C" {
    pub fn vvenc_init_config_parameter(cfg: *mut vvenc_config) -> bool;
}
unsafe extern "C" {
    pub fn vvenc_set_param(cfg: *mut vvenc_config, name: *const c_char, value: *const c_char) -> c_int;
}
unsafe extern "C" {
    pub fn vvenc_set_param_list(c: *mut vvenc_config, argc: c_int, argv: *mut *mut c_char) -> c_int;
}
unsafe extern "C" {
    pub fn vvenc_get_config_as_string(cfg: *mut vvenc_config, eMsgLevel: vvencMsgLevel) -> *const c_char;
}
#[repr(C)]
#[derive(Debug)]
pub struct vvencEncoder {
    _unused: [u8; 0],
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct vvencYUVPlane {
    pub ptr: *mut i16,
    pub width: c_int,
    pub height: c_int,
    pub stride: c_int,
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of vvencYUVPlane"][size_of::<vvencYUVPlane>() - 24usize];
    ["Alignment of vvencYUVPlane"][align_of::<vvencYUVPlane>() - 8usize];
    ["Offset of field: vvencYUVPlane::ptr"][offset_of!(vvencYUVPlane, ptr) - 0usize];
    ["Offset of field: vvencYUVPlane::width"][offset_of!(vvencYUVPlane, width) - 8usize];
    ["Offset of field: vvencYUVPlane::height"][offset_of!(vvencYUVPlane, height) - 12usize];
    ["Offset of field: vvencYUVPlane::stride"][offset_of!(vvencYUVPlane, stride) - 16usize];
};
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct vvencYUVBuffer {
    pub planes: [vvencYUVPlane; 3usize],
    pub sequenceNumber: u64,
    pub cts: i64,
    pub ctsValid: bool,
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of vvencYUVBuffer"][size_of::<vvencYUVBuffer>() - 96usize];
    ["Alignment of vvencYUVBuffer"][align_of::<vvencYUVBuffer>() - 8usize];
    ["Offset of field: vvencYUVBuffer::planes"][offset_of!(vvencYUVBuffer, planes) - 0usize];
    ["Offset of field: vvencYUVBuffer::sequenceNumber"][offset_of!(vvencYUVBuffer, sequenceNumber) - 72usize];
    ["Offset of field: vvencYUVBuffer::cts"][offset_of!(vvencYUVBuffer, cts) - 80usize];
    ["Offset of field: vvencYUVBuffer::ctsValid"][offset_of!(vvencYUVBuffer, ctsValid) - 88usize];
};
unsafe extern "C" {
    pub fn vvenc_YUVBuffer_alloc() -> *mut vvencYUVBuffer;
}
unsafe extern "C" {
    pub fn vvenc_YUVBuffer_free(yuvBuffer: *mut vvencYUVBuffer, freePicBuffer: bool);
}
unsafe extern "C" {
    pub fn vvenc_YUVBuffer_default(yuvBuffer: *mut vvencYUVBuffer);
}
unsafe extern "C" {
    pub fn vvenc_YUVBuffer_alloc_buffer(yuvBuffer: *mut vvencYUVBuffer, chFmt: vvencChromaFormat, frameWidth: c_int, frameHeight: c_int);
}
unsafe extern "C" {
    pub fn vvenc_YUVBuffer_free_buffer(yuvBuffer: *mut vvencYUVBuffer);
}
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct vvencAccessUnit {
    pub payload: *mut c_uchar,
    pub payloadSize: c_int,
    pub payloadUsedSize: c_int,
    pub cts: i64,
    pub dts: i64,
    pub ctsValid: bool,
    pub dtsValid: bool,
    pub rap: bool,
    pub sliceType: vvencSliceType,
    pub refPic: bool,
    pub temporalLayer: c_int,
    pub poc: u64,
    pub status: c_int,
    pub essentialBytes: c_int,
    pub infoString: [c_char; 1024usize],
}
#[allow(clippy::unnecessary_operation, clippy::identity_op)]
const _: () = {
    ["Size of vvencAccessUnit"][size_of::<vvencAccessUnit>() - 1088usize];
    ["Alignment of vvencAccessUnit"][align_of::<vvencAccessUnit>() - 8usize];
    ["Offset of field: vvencAccessUnit::payload"][offset_of!(vvencAccessUnit, payload) - 0usize];
    ["Offset of field: vvencAccessUnit::payloadSize"][offset_of!(vvencAccessUnit, payloadSize) - 8usize];
    ["Offset of field: vvencAccessUnit::payloadUsedSize"][offset_of!(vvencAccessUnit, payloadUsedSize) - 12usize];
    ["Offset of field: vvencAccessUnit::cts"][offset_of!(vvencAccessUnit, cts) - 16usize];
    ["Offset of field: vvencAccessUnit::dts"][offset_of!(vvencAccessUnit, dts) - 24usize];
    ["Offset of field: vvencAccessUnit::ctsValid"][offset_of!(vvencAccessUnit, ctsValid) - 32usize];
    ["Offset of field: vvencAccessUnit::dtsValid"][offset_of!(vvencAccessUnit, dtsValid) - 33usize];
    ["Offset of field: vvencAccessUnit::rap"][offset_of!(vvencAccessUnit, rap) - 34usize];
    ["Offset of field: vvencAccessUnit::sliceType"][offset_of!(vvencAccessUnit, sliceType) - 36usize];
    ["Offset of field: vvencAccessUnit::refPic"][offset_of!(vvencAccessUnit, refPic) - 40usize];
    ["Offset of field: vvencAccessUnit::temporalLayer"][offset_of!(vvencAccessUnit, temporalLayer) - 44usize];
    ["Offset of field: vvencAccessUnit::poc"][offset_of!(vvencAccessUnit, poc) - 48usize];
    ["Offset of field: vvencAccessUnit::status"][offset_of!(vvencAccessUnit, status) - 56usize];
    ["Offset of field: vvencAccessUnit::essentialBytes"][offset_of!(vvencAccessUnit, essentialBytes) - 60usize];
    ["Offset of field: vvencAccessUnit::infoString"][offset_of!(vvencAccessUnit, infoString) - 64usize];
};
unsafe extern "C" {
    pub fn vvenc_accessUnit_alloc() -> *mut vvencAccessUnit;
}
unsafe extern "C" {
    pub fn vvenc_accessUnit_free(accessUnit: *mut vvencAccessUnit, freePayload: bool);
}
unsafe extern "C" {
    pub fn vvenc_accessUnit_alloc_payload(accessUnit: *mut vvencAccessUnit, payload_size: c_int);
}
unsafe extern "C" {
    pub fn vvenc_accessUnit_free_payload(accessUnit: *mut vvencAccessUnit);
}
unsafe extern "C" {
    pub fn vvenc_accessUnit_reset(accessUnit: *mut vvencAccessUnit);
}
unsafe extern "C" {
    pub fn vvenc_accessUnit_default(accessUnit: *mut vvencAccessUnit);
}
unsafe extern "C" {
    pub fn vvenc_get_version() -> *const c_char;
}
unsafe extern "C" {
    pub fn vvenc_encoder_create() -> *mut vvencEncoder;
}
unsafe extern "C" {
    pub fn vvenc_encoder_open(arg1: *mut vvencEncoder, arg2: *mut vvenc_config) -> c_int;
}
unsafe extern "C" {
    pub fn vvenc_encoder_close(arg1: *mut vvencEncoder) -> c_int;
}
pub type vvencRecYUVBufferCallback = Option<unsafe extern "C" fn(arg1: *mut c_void, arg2: *mut vvencYUVBuffer)>;
unsafe extern "C" {
    pub fn vvenc_encoder_set_RecYUVBufferCallback(arg1: *mut vvencEncoder, ctx: *mut c_void, callback: vvencRecYUVBufferCallback) -> c_int;
}
unsafe extern "C" {
    pub fn vvenc_init_pass(arg1: *mut vvencEncoder, pass: c_int, statsFName: *const c_char) -> c_int;
}
unsafe extern "C" {
    pub fn vvenc_encode(arg1: *mut vvencEncoder, YUVBuffer: *mut vvencYUVBuffer, accessUnit: *mut vvencAccessUnit, encodeDone: *mut bool) -> c_int;
}
unsafe extern "C" {
    pub fn vvenc_get_config(arg1: *mut vvencEncoder, arg2: *mut vvenc_config) -> c_int;
}
unsafe extern "C" {
    pub fn vvenc_reconfig(arg1: *mut vvencEncoder, arg2: *const vvenc_config) -> c_int;
}
unsafe extern "C" {
    pub fn vvenc_check_config(arg1: *mut vvencEncoder, arg2: *const vvenc_config) -> c_int;
}
unsafe extern "C" {
    pub fn vvenc_get_headers(arg1: *mut vvencEncoder, arg2: *mut vvencAccessUnit) -> c_int;
}
unsafe extern "C" {
    pub fn vvenc_get_last_error(arg1: *mut vvencEncoder) -> *const c_char;
}
unsafe extern "C" {
    pub fn vvenc_get_enc_information(arg1: *mut vvencEncoder) -> *const c_char;
}
unsafe extern "C" {
    pub fn vvenc_get_num_lead_frames(arg1: *mut vvencEncoder) -> c_int;
}
unsafe extern "C" {
    pub fn vvenc_get_num_trail_frames(arg1: *mut vvencEncoder) -> c_int;
}
unsafe extern "C" {
    pub fn vvenc_print_summary(arg1: *mut vvencEncoder) -> c_int;
}
unsafe extern "C" {
    pub fn vvenc_get_error_msg(nRet: c_int) -> *const c_char;
}
unsafe extern "C" {
    pub fn vvenc_set_logging_callback(ctx: *mut c_void, callback: vvencLoggingCallback) -> c_int;
}
unsafe extern "C" {
    pub fn vvenc_get_compile_info_string() -> *const c_char;
}
unsafe extern "C" {
    pub fn vvenc_set_SIMD_extension(simdId: *const c_char) -> *const c_char;
}
unsafe extern "C" {
    pub fn vvenc_get_width_of_component(chFmt: vvencChromaFormat, frameWidth: c_int, compId: c_int) -> c_int;
}
unsafe extern "C" {
    pub fn vvenc_get_height_of_component(chFmt: vvencChromaFormat, frameHeight: c_int, compId: c_int) -> c_int;
}
unsafe extern "C" {
    pub fn vvenc_is_tracing_enabled() -> bool;
}
unsafe extern "C" {
    pub fn vvenc_decode_bitstream(FileName: *const c_char, trcFile: *const c_char, trcRule: *const c_char) -> c_int;
}
pub type __builtin_va_list = *mut c_char;
