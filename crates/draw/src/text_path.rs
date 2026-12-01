//! Arc-length placement of shaped text on Bezier geometry.

use blanket_core::Image;
use blanket_font::font::NativeFont;
use kurbo::{Affine, ParamCurve, ParamCurveArclen, ParamCurveDeriv, ParamCurveExtrema, PathSeg, Rect};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use tiny_skia::{FillRule, PathBuilder};

use crate::bezier_path::{BezierPath, path_elements, push_element, rasterize};
use crate::draw::{check_coverage, ink};

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(draw_text_on_path, module)?)
}

struct MeasuredSegment {
    curve: PathSeg,
    start: f64,
    end: f64,
    accuracy: f64,
}

impl MeasuredSegment {
    fn transform(&self, distance: f64) -> Affine {
        let t = self.curve.inv_arclen(distance - self.start, self.accuracy);
        let point = self.curve.eval(t);
        let deriv = self.curve.to_cubic().deriv();
        let mut tangent = deriv.eval(t).to_vec2();
        if tangent.hypot2() == 0.0 {
            let second = deriv.deriv();
            tangent = second.eval(t).to_vec2() * if t == 1.0 { -1.0 } else { 1.0 };
            if tangent.hypot2() == 0.0 {
                tangent = second.deriv().eval(t).to_vec2();
            }
        }
        let unit = tangent.normalize();
        Affine::new([unit.x, unit.y, -unit.y, unit.x, point.x, point.y])
    }
}

#[pyfunction]
fn draw_text_on_path(
    image: &mut Image, path: PyRef<'_, BezierPath>, font: &NativeFont, text: &str, size: f32, fill: &Bound<'_, PyAny>, start_offset: f64, side: &str,
    direction: Option<&str>, features: Vec<String>, language: Option<&str>, blend: bool, antialias: bool,
) -> PyResult<()> {
    if !start_offset.is_finite() {
        return Err(PyValueError::new_err("start_offset must be finite"));
    }
    let reverse = match side {
        "left" => false,
        "right" => true,
        _ => return Err(PyValueError::new_err("side must be 'left' or 'right'")),
    };
    let fill = ink(image, fill, blend)?;
    if antialias {
        check_coverage(image)?;
    }
    let py = path.py();
    let path = path.finish();
    py.detach(|| {
        let mut curves: Vec<_> = path.iter().flat_map(|path| kurbo::segments(path_elements(path))).collect();
        if reverse {
            curves.reverse();
        }
        let mut length = 0.0;
        let mut segments = Vec::with_capacity(curves.len());
        for curve in curves {
            let curve = if reverse { curve.reverse() } else { curve };
            let bounds = curve.bounding_box();
            let accuracy = 0.001_f64.max(bounds.width().max(bounds.height()) * 1e-12);
            let end = length + curve.arclen(accuracy);
            if end > length {
                segments.push(MeasuredSegment { curve, start: length, end, accuracy });
                length = end;
            }
        }
        let clip = Rect::new(-1.0, -1.0, f64::from(image.width()), f64::from(image.height()));
        let outlines = font.outline_on_path(text, size, direction, features, language, clip, |midpoint| {
            let distance = start_offset + midpoint;
            if !(0.0..=length).contains(&distance) {
                return None;
            }
            let index = segments.partition_point(|segment| segment.end <= distance).min(segments.len().saturating_sub(1));
            segments.get(index).map(|segment| segment.transform(distance))
        })?;
        let mut builder = PathBuilder::new();
        for &element in outlines.elements() {
            push_element(&mut builder, element);
        }
        if let Some(path) = builder.finish() {
            image.ensure_owned()?;
            rasterize(image, &path, FillRule::Winding, &fill, blend, antialias)?;
        }
        Ok(())
    })
}
