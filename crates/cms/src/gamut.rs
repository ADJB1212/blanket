//! Unclipped RGB bounds and proofing gamut diagnostics.

use blanket_core::buffers::{copy, output};
use blanket_core::raster::{Image, PixelMode, alloc_pixels};
use lcms2::{Flags, Intent, PixelFormat, Profile, ProfileClassSignature, Tag, TagSignature, ThreadContext, ToneCurve, Transform};
use pyo3::prelude::*;

use crate::{builtin_profile, error};

const BATCH_PIXELS: usize = 1024;
// Allow for fixed-point ICC colorant serialization and float transform roundoff.
const GAMUT_EPSILON: f32 = 1e-4;

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(_cms_gamut, module)?)
}

enum GamutTransform {
    LinearRgb(Transform<[f32; 3], [f32; 3], ThreadContext>),
    Proof(Transform<[f32; 3], f32, ThreadContext>),
}

impl GamutTransform {
    fn new(context: &ThreadContext, source: &Profile<ThreadContext>, target_space: Option<&str>, target_profile: Option<&[u8]>) -> PyResult<Self> {
        let intent = Intent::RelativeColorimetric;
        match (target_space, target_profile) {
            (Some(space @ ("sRGB" | "Display P3")), None) => {
                let mut target = builtin_profile(context, space, 0.0)?;
                let linear = ToneCurve::new(1.0);
                for channel in [TagSignature::RedTRCTag, TagSignature::GreenTRCTag, TagSignature::BlueTRCTag] {
                    if !target.write_tag(channel, Tag::ToneCurve(&linear)) {
                        return Err(error("cannot create a linear RGB gamut profile"));
                    }
                }
                let transform =
                    Transform::new_flags_context(context, source, PixelFormat::RGB_FLT, &target, PixelFormat::RGB_FLT, intent, Flags::NO_OPTIMIZE)
                        .map_err(error)?;
                Ok(Self::LinearRgb(transform))
            }
            (None, Some(data)) => {
                let proof = Profile::new_icc_context(context, data).map_err(|e| error(format!("invalid target ICC profile: {e}")))?;
                if !matches!(
                    proof.device_class(),
                    ProfileClassSignature::InputClass
                        | ProfileClassSignature::DisplayClass
                        | ProfileClassSignature::OutputClass
                        | ProfileClassSignature::ColorSpaceClass
                ) {
                    return Err(error("target ICC profile must describe a device or color space"));
                }
                // The NULL profile emits zero for every in-gamut pixel, so no real color can collide with the alarm.
                let target = Profile::new_null_context(context);
                let transform = Transform::new_proofing_context(
                    context,
                    source,
                    PixelFormat::RGB_FLT,
                    &target,
                    PixelFormat::GRAY_FLT,
                    &proof,
                    intent,
                    intent,
                    Flags::GAMUT_CHECK | Flags::NO_OPTIMIZE,
                )
                .map_err(error)?;
                Ok(Self::Proof(transform))
            }
            _ => Err(error("expected an sRGB or Display P3 target space or a target ICC profile")),
        }
    }

    fn classify(&self, source: &[[f32; 3]], mask: &mut [u8]) {
        match self {
            Self::LinearRgb(transform) => {
                let mut values = [[0.0; 3]; BATCH_PIXELS];
                transform.transform_pixels(source, &mut values[..source.len()]);
                for (marked, pixel) in mask.iter_mut().zip(values) {
                    if pixel.iter().any(|value| !(-GAMUT_EPSILON..=1.0 + GAMUT_EPSILON).contains(value)) {
                        *marked = 255;
                    }
                }
            }
            Self::Proof(transform) => {
                let mut alarms = [0.0; BATCH_PIXELS];
                transform.transform_pixels(source, &mut alarms[..source.len()]);
                for (marked, alarm) in mask.iter_mut().zip(alarms) {
                    if alarm != 0.0 {
                        *marked = 255;
                    }
                }
            }
        }
    }
}

fn read_sample(sample: &[u8], maximum: f32) -> f32 {
    match *sample {
        [v] => f32::from(v) / maximum,
        [a, b] => f32::from(u16::from_le_bytes([a, b])) / maximum,
        [a, b, c, d] => f32::from_le_bytes([a, b, c, d]),
        _ => unreachable!("validated RGB sample width"),
    }
}

fn write_warning(image: &Image, source: &[u8], mask: &[u8], color: [u8; 3]) -> PyResult<Image> {
    let mut pixels = copy(source)?;
    let stride = image.raw_bytes_per_pixel();
    let sample_bytes = stride / image.pixel_mode().channels();
    let mut fill = [0; 12];
    for (sample, value) in fill.chunks_exact_mut(sample_bytes).zip(color) {
        let bytes = if sample_bytes == 4 {
            (f32::from(value) / 255.0).to_le_bytes()
        } else {
            let maximum = (1_u32 << image.bit_depth()) - 1;
            ((u32::from(value) * maximum + 127) / 255).to_le_bytes()
        };
        sample.copy_from_slice(&bytes[..sample_bytes]);
    }
    let fill = &fill[..3 * sample_bytes];
    for (pixel, &marked) in pixels.chunks_exact_mut(stride).zip(mask) {
        if marked != 0 {
            pixel[..fill.len()].copy_from_slice(fill);
        }
    }
    output(image, image.size(), pixels)
}

#[pyfunction(signature = (image, source_profile, target_space, target_profile, warning))]
fn _cms_gamut(
    py: Python<'_>, image: &Image, source_profile: Option<&[u8]>, target_space: Option<&str>, target_profile: Option<&[u8]>, warning: Option<[u8; 3]>,
) -> PyResult<Image> {
    let mode = image.pixel_mode();
    if !matches!(mode, PixelMode::Rgb | PixelMode::Rgba | PixelMode::RgbF | PixelMode::RgbaF) {
        return Err(error("gamut diagnostics require RGB, RGBA, RGB;F, or RGBA;F images"));
    }
    let stride = image.raw_bytes_per_pixel();
    let sample_bytes = stride / mode.channels();
    let color_bytes = sample_bytes * 3;
    let maximum = if mode.is_float() { 1.0 } else { ((1_u32 << image.bit_depth()) - 1) as f32 };
    let raw = image.raw_data()?;
    py.detach(|| {
        let mut context = ThreadContext::new();
        let mut alarms = context.alarm_codes();
        alarms[0] = u16::MAX;
        context.set_alarm_codes(alarms);
        let source = source_profile.map_or_else(
            || Ok(Profile::new_srgb_context(&context)),
            |data| Profile::new_icc_context(&context, data).map_err(|e| error(format!("invalid source ICC profile: {e}"))),
        )?;
        let transform = GamutTransform::new(&context, &source, target_space, target_profile)?;
        let mut mask = alloc_pixels(raw.len() / stride)?;
        let mut values = [[0.0; 3]; BATCH_PIXELS];
        let mut visible = [false; BATCH_PIXELS];
        for (raw, mask) in raw.chunks(stride * BATCH_PIXELS).zip(mask.chunks_mut(BATCH_PIXELS)) {
            for (i, pixel) in raw.chunks_exact(stride).enumerate() {
                let (rgb, alpha) = pixel.split_at(color_bytes);
                visible[i] = alpha.is_empty() || read_sample(alpha, maximum) != 0.0;
                values[i] = [0.0; 3];
                if visible[i] {
                    for (value, sample) in values[i].iter_mut().zip(rgb.chunks_exact(sample_bytes)) {
                        *value = read_sample(sample, maximum);
                        if !value.is_finite() {
                            return Err(error("visible RGB samples must be finite"));
                        }
                        if target_profile.is_some() && !(0.0..=1.0).contains(value) {
                            return Err(error("ICC proofing requires visible RGB samples in [0, 1]"));
                        }
                    }
                }
            }
            transform.classify(&values[..mask.len()], mask);
            for (value, visible) in mask.iter_mut().zip(visible) {
                if !visible {
                    *value = 0;
                }
            }
        }
        match warning {
            Some(color) => write_warning(image, raw, &mask, color),
            None => Image::from_pixels(image.width(), image.height(), PixelMode::L, mask, None),
        }
    })
}
