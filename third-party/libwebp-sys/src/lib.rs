#![cfg_attr(not(feature = "std"), no_std)]
#![allow(non_snake_case, clippy::missing_safety_doc, clippy::result_unit_err, clippy::derivable_impls)]

#[cfg(feature = "std")]
use std as core;

#[allow(non_camel_case_types)]
mod ffi;
pub use ffi::*;

pub fn WebPMuxNew() -> *mut WebPMux {
    unsafe { WebPNewInternal(ffi::WEBP_MUX_ABI_VERSION as _) }
}

pub fn WebPGetMuxABIVersion() -> core::ffi::c_int {
    WEBP_MUX_ABI_VERSION as _
}

pub fn WebPGetDemuxABIVersion() -> core::ffi::c_int {
    ffi::WEBP_DEMUX_ABI_VERSION as _
}

pub unsafe fn WebPInitDecoderConfig(config: *mut WebPDecoderConfig) -> bool {
    unsafe { WebPInitDecoderConfigInternal(config, ffi::WEBP_DECODER_ABI_VERSION as _) != 0 }
}

impl WebPDecoderConfig {
    pub fn new() -> Result<Self, ()> {
        unsafe {
            let mut out = core::mem::MaybeUninit::uninit();
            if WebPInitDecoderConfig(out.as_mut_ptr()) { Ok(out.assume_init()) } else { Err(()) }
        }
    }
}

pub unsafe fn WebPInitConfig(config: *mut WebPConfig) -> bool {
    unsafe { WebPConfigInitInternal(config, WebPPreset::WEBP_PRESET_DEFAULT, 75.0, ffi::WEBP_DECODER_ABI_VERSION as _) != 0 }
}

impl WebPConfig {
    pub fn new() -> Result<Self, ()> {
        unsafe {
            let mut out = core::mem::MaybeUninit::uninit();
            if WebPInitConfig(out.as_mut_ptr()) { Ok(out.assume_init()) } else { Err(()) }
        }
    }

    pub fn new_with_preset(preset: WebPPreset, quality: f32) -> Result<Self, ()> {
        unsafe {
            let mut out = core::mem::MaybeUninit::uninit();
            if WebPConfigInitInternal(out.as_mut_ptr(), preset, quality, ffi::WEBP_DECODER_ABI_VERSION as _) != 0 {
                Ok(out.assume_init())
            } else {
                Err(())
            }
        }
    }
}

pub unsafe fn WebPPictureInit(config: *mut WebPPicture) -> bool {
    unsafe { WebPPictureInitInternal(config, ffi::WEBP_DECODER_ABI_VERSION as _) != 0 }
}

impl WebPPicture {
    pub fn new() -> Result<Self, ()> {
        unsafe {
            let mut out = core::mem::MaybeUninit::uninit();
            if WebPPictureInit(out.as_mut_ptr()) { Ok(out.assume_init()) } else { Err(()) }
        }
    }
}

pub unsafe fn WebPGetFeatures(arg1: *const u8, arg2: usize, arg3: *mut WebPBitstreamFeatures) -> VP8StatusCode {
    unsafe { WebPGetFeaturesInternal(arg1, arg2, arg3, ffi::WEBP_DECODER_ABI_VERSION as _) }
}

pub fn WebPDataInit(data: &mut WebPData) {
    *data = WebPData { bytes: core::ptr::null_mut(), size: 0 }
}

impl Default for WebPData {
    fn default() -> Self {
        Self { bytes: core::ptr::null(), size: 0 }
    }
}

pub unsafe fn WebPDataClear(data: &mut WebPData) {
    unsafe {
        WebPFree(data.bytes as *mut _);
    }
    WebPDataInit(data);
}

pub unsafe fn WebPAnimDecoderOptionsInit(arg1: *mut WebPAnimDecoderOptions) -> core::ffi::c_int {
    unsafe { WebPAnimDecoderOptionsInitInternal(arg1, ffi::WEBP_DEMUX_ABI_VERSION as _) }
}

pub unsafe fn WebPAnimDecoderNew(arg1: *const WebPData, arg2: *const WebPAnimDecoderOptions) -> *mut WebPAnimDecoder {
    unsafe { WebPAnimDecoderNewInternal(arg1, arg2, ffi::WEBP_DEMUX_ABI_VERSION as _) }
}

impl Default for WebPAnimInfo {
    fn default() -> Self {
        WebPAnimInfo { canvas_width: 0, canvas_height: 0, loop_count: 0, bgcolor: 0, frame_count: 0, pad: [0u32; 4usize] }
    }
}
