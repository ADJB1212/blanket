//! Output layouts, validation, and grid sizes of the staged AUTO operation.

use crate::Descriptor;
use crate::protocol::auto::*;
use crate::protocol::{PARAMETER_COUNT, parameter};

fn rgba(width: u32, height: u32) -> Descriptor {
    Descriptor { width, height, channels: 4, float: true }
}

fn half(descriptor: Descriptor) -> Descriptor {
    rgba(descriptor.width.div_ceil(2), descriptor.height.div_ceil(2))
}

/// Channels and float storage of a stage's output.
pub fn layout(stage: u32, source: Descriptor) -> (u32, bool) {
    match stage {
        HISTOGRAM | MERGE | NOISE => (1, true),
        COMPOSE => (source.channels, source.float),
        _ => (4, true),
    }
}

/// Threads of a stage: histogram rows, noise blocks, or output pixels.
pub fn threads(parameters: &[u32; PARAMETER_COUNT]) -> usize {
    let (width, height) = (parameters[parameter::OUTPUT_WIDTH] as usize, parameters[parameter::OUTPUT_HEIGHT] as usize);
    match parameters[parameter::KERNEL_OR_X] {
        HISTOGRAM => height,
        NOISE => width / 2 * height,
        _ => width * height,
    }
}

/// Check that a stage reads and writes only within its images and controls.
pub fn valid(source: Descriptor, other: Descriptor, output: Descriptor, parameters: &[u32; PARAMETER_COUNT], values: &[f32]) -> bool {
    let stage = parameters[parameter::KERNEL_OR_X];
    let option = parameters[parameter::AXIS_OR_Y];
    let same = rgba(source.width, source.height);
    let working = source == same;
    let finite = values.iter().all(|value| value.is_finite());
    let controls = |len: usize| finite && values.len() == len;
    let colors = |value: f32| matches!(value, 1.0 | 3.0);
    match stage {
        PREPARE => source.float && source.channels != 2 && output == same && controls(5) && values[0] > 0.0 && matches!(values[1], 0.0 | 1.0 | 3.0),
        CONTINUITY => working && output == same && controls(1) && values[0] > 0.0,
        HISTOGRAM => {
            working
                && (1..=MAX_CHANNELS).contains(&option)
                && output.width == BINS * option
                && (1..=MAX_ROWS.min(source.width.saturating_mul(source.height))).contains(&output.height)
        }
        MERGE => source.float && source.channels == 1 && output.width == source.width && output.height == 1,
        THUMBNAIL => {
            working
                && option >= 1
                && output.channels == 4
                && u64::from(output.width) * u64::from(option) <= u64::from(source.width)
                && u64::from(output.height) * u64::from(option) <= u64::from(source.height)
        }
        APPLY => working && output == same && controls(6),
        FILL_DOWN => working && output == half(source),
        FILL_UP => working && output == same && other == half(source),
        NOISE => {
            let blocks = (source.width.saturating_sub(2) / BLOCK, source.height.saturating_sub(2) / BLOCK);
            working && blocks.0 > 0 && blocks.1 > 0 && output.width == 2 * blocks.0 && output.height == blocks.1 && controls(1) && colors(values[0])
        }
        DENOISE => {
            working
                && output == same
                && other == same
                && controls(8)
                && values[..5].iter().all(|&band| band >= 0.0)
                && matches!(values[5], 1.0 | 2.0)
                && colors(values[6])
                && option < source.height
                && values[7] > option as f32
                && values[7] <= source.height as f32
        }
        STATS => working && output == same && option <= 1 && controls(1) && colors(values[0]),
        TONES => working && output == same && option <= 1 && controls(7) && colors(values[6]),
        LAPLACIAN => working && output == same && controls(KNOTS),
        DOWNSAMPLE => working && output == half(source) && option <= 2 && (option == 0 || other == output) && controls(3),
        ACCUMULATE => working && output == same && option <= 3 && (option & 1 == 1 || other == half(source)) && controls(3),
        COLLAPSE => working && output == same && other == half(source),
        EXCESS => working && output == same,
        TARGET => working && output == same && other == same && option <= 1 && controls(if option == 0 { KNOTS } else { 4 }),
        COMPOSE => {
            output == source
                && other == same
                && controls(COMPOSE_LEN)
                && values[1] > 0.0
                && colors(values[2])
                && (source.channels >= 3) == (values[2] == 3.0)
                && matches!(values[10], 0.0 | 1.0 | 3.0)
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::operation;

    fn parameters(source: Descriptor, output: Descriptor, stage: u32, option: u32) -> [u32; PARAMETER_COUNT] {
        [source.width, source.height, source.channels, output.width, output.height, operation::AUTO, stage, option]
    }

    #[test]
    fn stages_bound_their_outputs_and_controls() {
        let source = rgba(19, 11);
        let histogram = Descriptor { width: 2 * BINS, height: 4, channels: 1, float: true };
        assert!(valid(source, source, histogram, &parameters(source, histogram, HISTOGRAM, 2), &[0.0]));
        assert!(!valid(source, source, histogram, &parameters(source, histogram, HISTOGRAM, 1), &[0.0]));
        assert_eq!(threads(&parameters(source, histogram, HISTOGRAM, 2)), 4);
        let noise = Descriptor { width: 4, height: 1, channels: 1, float: true };
        assert!(valid(source, source, noise, &parameters(source, noise, NOISE, 0), &[3.0]));
        assert_eq!(threads(&parameters(source, noise, NOISE, 0)), 2);
        assert!(!valid(source, source, noise, &parameters(source, noise, NOISE, 0), &[2.0]));
        let coarse = half(source);
        assert_eq!((coarse.width, coarse.height), (10, 6));
        assert!(valid(source, coarse, source, &parameters(source, source, ACCUMULATE, 2), &[0.0; 3]));
        assert!(valid(source, source, source, &parameters(source, source, ACCUMULATE, 1), &[0.0; 3]));
        assert!(!valid(source, source, source, &parameters(source, source, ACCUMULATE, 0), &[0.0; 3]));
        let controls = [1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 3.0, 11.0];
        assert!(valid(source, source, source, &parameters(source, source, DENOISE, 10), &controls));
        assert!(!valid(source, source, source, &parameters(source, source, DENOISE, 11), &controls));
        assert!(!valid(source, source, source, &parameters(source, source, DENOISE, 0), &[f32::NAN; 8]));
    }

    #[test]
    fn compose_keeps_the_source_layout() {
        let byte = Descriptor { width: 5, height: 3, channels: 2, float: false };
        assert_eq!(layout(COMPOSE, byte), (2, false));
        let mut values = [0.0; COMPOSE_LEN];
        values[..3].copy_from_slice(&[1.0, 255.0, 1.0]);
        let target = rgba(5, 3);
        assert!(valid(byte, target, byte, &parameters(byte, byte, COMPOSE, 0), &values));
        values[2] = 3.0;
        assert!(!valid(byte, target, byte, &parameters(byte, byte, COMPOSE, 0), &values));
        assert!(!valid(byte, rgba(5, 2), byte, &parameters(byte, byte, COMPOSE, 0), &values));
    }
}
