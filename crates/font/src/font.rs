//! Font shaping and coverage masks without FreeType.

use std::num::NonZeroUsize;
use std::sync::{Arc, Mutex, MutexGuard};

use ab_glyph::{Font, FontVec, Glyph, GlyphId, Outline, OutlinedGlyph, PxScale, ScaleFont, VariableFont, point};
use blanket_core::{Image, PixelMode};
use blanket_kernels::cache::ByteLru;
use pyo3::exceptions::{PyOSError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use rustc_hash::FxHashMap;
use rustybuzz::ttf_parser::{GlyphId as TableGlyphId, RgbaColor};
use rustybuzz::{Direction, Feature, UnicodeBuffer};
use unicode_bidi::{BidiInfo, Level};
use unicode_script::{Script, UnicodeScript};
use unicode_segmentation::UnicodeSegmentation;

use crate::color::{self, Bitmap};

// Bound outline coordinates and mask storage before rasterization.
const MAX_MASK_PIXELS: usize = 100_000_000;
const MAX_OUTLINE_COORDINATE: f32 = 100_000_000.0;
// Match the Python font-size and stroke-width validation limits.
const MAX_FONT_SIZE: f32 = 1_000_000.0;
const MAX_STROKE_WIDTH: usize = 1024;

type Bounds = (i32, i32, i32, i32);
type MaskResult = (f32, Bounds, Py<PyBytes>);

enum Raster<'a> {
    Outline(Glyph, Option<RgbaColor>),
    Bitmap(Bitmap<'a>),
}

#[derive(Hash, PartialEq, Eq)]
struct ShapeKey {
    text: String,
    direction: Option<String>,
    features: Vec<String>,
    language: Option<String>,
}

impl ShapeKey {
    fn parse(
        text: &str, direction: Option<&str>, features: Vec<String>, language: Option<&str>,
    ) -> PyResult<(Self, Vec<Feature>, Option<rustybuzz::Language>)> {
        if !matches!(direction, None | Some("ltr" | "rtl" | "ttb")) {
            return Err(PyValueError::new_err("direction must be ltr, rtl, or ttb"));
        }
        let parsed_features = features
            .iter()
            .map(|value| {
                value
                    .parse::<Feature>()
                    .ok()
                    .filter(|feature| {
                        feature.tag.to_bytes().iter().all(u8::is_ascii_graphic) && feature.value <= i32::MAX as u32 && feature.start <= feature.end
                    })
                    .ok_or_else(|| PyValueError::new_err("invalid OpenType feature"))
            })
            .collect::<PyResult<_>>()?;
        let parsed_language = language.map(|value| value.parse().map_err(|_| PyValueError::new_err("invalid language tag"))).transpose()?;
        let key = Self { text: text.to_owned(), direction: direction.map(str::to_owned), features, language: language.map(str::to_owned) };
        Ok((key, parsed_features, parsed_language))
    }
}

struct ShapedGlyph {
    font: usize,
    space: bool,
    id: GlyphId,
    cluster: usize,
    position: rustybuzz::GlyphPosition,
}

#[pyfunction]
fn _line_breaks(text: &str) -> Vec<usize> {
    let mut boundaries = text.grapheme_indices(true).map(|(i, _)| i).chain([text.len()]).peekable();
    unicode_linebreak::linebreaks(text)
        .filter_map(|(i, _)| {
            while boundaries.peek().is_some_and(|&b| b < i) {
                boundaries.next();
            }
            (boundaries.peek() == Some(&i)).then_some(i)
        })
        .collect()
}

#[pyfunction]
fn _paragraph_rtl(text: &str) -> bool {
    BidiInfo::new(text, None).paragraphs.first().is_some_and(|p| p.level.is_rtl())
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(_line_breaks, module)?)?;
    module.add_function(wrap_pyfunction!(_paragraph_rtl, module)?)?;
    module.add_class::<NativeFont>()?;
    module.add_function(wrap_pyfunction!(_font_stroke, module)?)?;
    module.add_function(wrap_pyfunction!(_font_stroke_image, module)?)?;
    Ok(())
}

fn outline_cache() -> ByteLru<GlyphId, Arc<Option<Outline>>> {
    ByteLru::new(NonZeroUsize::new(2048).unwrap(), 4 * 1024 * 1024)
}

fn shape_cache() -> ByteLru<ShapeKey, Arc<Vec<ShapedGlyph>>> {
    ByteLru::new(NonZeroUsize::new(256).unwrap(), 2 * 1024 * 1024)
}

fn lock_cache<T>(cache: &Mutex<T>, empty: fn() -> T) -> MutexGuard<'_, T> {
    cache.lock().unwrap_or_else(|error| {
        let mut guard = error.into_inner();
        *guard = empty();
        cache.clear_poison();
        guard
    })
}

#[pyclass(module = "blanket._blanket", frozen)]
pub struct NativeFont {
    font: FontVec,
    variations: Vec<rustybuzz::Variation>,
    fallbacks: Vec<Py<NativeFont>>,
    index: u32,
    outlines: Mutex<ByteLru<GlyphId, Arc<Option<Outline>>>>,
    shapes: Mutex<ByteLru<ShapeKey, Arc<Vec<ShapedGlyph>>>>,
}

impl std::fmt::Debug for NativeFont {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NativeFont").field("index", &self.index).finish_non_exhaustive()
    }
}

#[pymethods]
impl NativeFont {
    #[new]
    #[pyo3(signature = (data, index, axes=Vec::new(), fallbacks=Vec::new()))]
    fn new(data: &[u8], index: u32, axes: Vec<(String, f32)>, fallbacks: Vec<Py<NativeFont>>) -> PyResult<Self> {
        let mut font = FontVec::try_from_vec_and_index(data.to_vec(), index).map_err(|_| PyOSError::new_err("invalid or unsupported font"))?;
        let mut variations = Vec::new();
        for (name, value) in axes {
            let axis = font
                .variations()
                .into_iter()
                .find(|a| a.tag == name.as_bytes())
                .ok_or_else(|| PyValueError::new_err(format!("unknown variation axis {name}")))?;
            if !(axis.min_value..=axis.max_value).contains(&value) || !font.set_variation(&axis.tag, value) {
                return Err(PyValueError::new_err(format!("invalid value for variation axis {name}")));
            }
            variations.push(rustybuzz::Variation { tag: rustybuzz::ttf_parser::Tag::from_bytes(&axis.tag), value });
        }
        if rustybuzz::Face::from_slice(font.font_data(), index).is_none() {
            return Err(PyOSError::new_err("invalid font face"));
        }
        Ok(Self { font, index, variations, fallbacks, outlines: Mutex::new(outline_cache()), shapes: Mutex::new(shape_cache()) })
    }

    fn metrics(&self, size: f32) -> PyResult<(f32, f32)> {
        self.validate_size(size)?;
        let mut metrics = (0_f32, 0_f32);
        for font in self.fonts() {
            let factor = size / font.font.units_per_em().unwrap();
            metrics.0 = metrics.0.max(font.font.ascent_unscaled() * factor);
            metrics.1 = metrics.1.max(-font.font.descent_unscaled() * factor);
        }
        Ok(metrics)
    }

    fn axes(&self) -> Vec<(String, f32, f32, f32)> {
        self.font
            .variations()
            .into_iter()
            .map(|a| (String::from_utf8_lossy(&a.tag).into_owned(), a.min_value, a.default_value, a.max_value))
            .collect()
    }

    fn name(&self) -> (String, String) {
        let face = rustybuzz::Face::from_slice(self.font.font_data(), self.index).unwrap();
        let find = |id| face.names().into_iter().filter(|name| name.name_id == id).find_map(|name| name.to_string()).unwrap_or_default();
        (find(1), find(2))
    }

    #[pyo3(signature = (text, size, direction, features, language, render, start, advance_only=false, foreground=None, justify_width=0.0))]
    fn layout(
        &self, py: Python<'_>, text: &str, size: f32, direction: Option<&str>, features: Vec<String>, language: Option<&str>, render: bool,
        start: (f32, f32), advance_only: bool, foreground: Option<[u8; 4]>, justify_width: f32,
    ) -> PyResult<MaskResult> {
        let (advance, bounds, data) =
            self.layout_raster(py, text, size, direction, features, language, render, start, advance_only, foreground, justify_width)?;
        Ok((advance, bounds, PyBytes::new(py, &data).unbind()))
    }

    #[pyo3(signature = (text, size, direction, features, language, start, foreground, justify_width=0.0))]
    fn color_image(
        &self, py: Python<'_>, text: &str, size: f32, direction: Option<&str>, features: Vec<String>, language: Option<&str>, start: (f32, f32),
        foreground: [u8; 4], justify_width: f32,
    ) -> PyResult<(f32, Bounds, Image)> {
        let (advance, bounds, data) =
            self.layout_raster(py, text, size, direction, features, language, true, start, false, Some(foreground), justify_width)?;
        let image = Image::from_pixels((bounds.2 - bounds.0) as u32, (bounds.3 - bounds.1) as u32, PixelMode::Rgba, data, None)?;
        Ok((advance, bounds, image))
    }
}

impl NativeFont {
    fn fonts(&self) -> impl Iterator<Item = &Self> {
        std::iter::once(self).chain(self.fallbacks.iter().map(Py::get))
    }

    fn face(&self) -> rustybuzz::Face<'_> {
        let mut face = rustybuzz::Face::from_slice(self.font.font_data(), self.index).unwrap();
        face.set_variations(&self.variations);
        face
    }

    fn layout_raster(
        &self, py: Python<'_>, text: &str, size: f32, direction: Option<&str>, features: Vec<String>, language: Option<&str>, render: bool,
        start: (f32, f32), advance_only: bool, foreground: Option<[u8; 4]>, justify_width: f32,
    ) -> PyResult<(f32, Bounds, Vec<u8>)> {
        self.validate_size(size)?;
        if !start.0.is_finite() || !start.1.is_finite() || start.0.abs() > 1.0 || start.1.abs() > 1.0 {
            return Err(PyValueError::new_err("start must contain fractional pixel offsets"));
        }
        let (key, parsed_features, parsed_language) = ShapeKey::parse(text, direction, features, language)?;
        py.detach(|| {
            let color = foreground.map(|[r, g, b, a]| RgbaColor::new(r, g, b, a));
            let fonts: Vec<_> = self
                .fonts()
                .map(|font| {
                    let units = font.font.units_per_em().unwrap();
                    let scale = PxScale::from(size * font.font.height_unscaled() / units);
                    (font, size / units, scale, font.font.as_scaled(scale).scale_factor())
                })
                .collect();
            let faces: Vec<_> = self.fonts().filter(|_| !advance_only).map(Self::face).collect();
            let vertical = direction == Some("ttb");
            let shaped = self.shape(key, &parsed_features, parsed_language);
            let spacing = if justify_width > 0.0 && !vertical {
                let mut natural = 0.0;
                let mut spaces = 0;
                for glyph in shaped.iter() {
                    natural += glyph.position.x_advance as f32 * fonts[glyph.font].1;
                    spaces += usize::from(glyph.space);
                }
                if spaces > 0 { (justify_width - natural).max(0.0) / spaces as f32 } else { 0.0 }
            } else {
                0.0
            };
            let mut pen = point(0.0, 0.0);
            let mut glyphs = Vec::new();
            let mut glyph_outlines: FxHashMap<(usize, GlyphId), Arc<Option<Outline>>> = FxHashMap::default();
            let mut ink: Option<Bounds> = None;
            for info in shaped.iter() {
                let (font, factor, scale, scale_factor) = fonts[info.font];
                let position = &info.position;
                let glyph = Glyph {
                    id: info.id,
                    scale,
                    position: point(pen.x + position.x_offset as f32 * factor + start.0, pen.y - position.y_offset as f32 * factor + start.1),
                };
                if !advance_only {
                    let mut outline = |glyph: Glyph, color| -> PyResult<()> {
                        if let Some(outline) = glyph_outlines.entry((info.font, glyph.id)).or_insert_with(|| font.outline(glyph.id)).as_ref() {
                            let bounds = extend_bounds(&mut ink, outline.px_bounds(scale_factor, glyph.position))?;
                            if render {
                                glyphs.push((bounds, info.font, scale_factor, Raster::Outline(glyph, color)));
                            }
                        }
                        Ok(())
                    };
                    let id = TableGlyphId(glyph.id.0);
                    let face = &faces[info.font];
                    let bitmap = Bitmap::matching(face, id, size);
                    let layers = if bitmap.is_none() { color.and_then(|color| color::layers(face, id, color)) } else { None };
                    if let Some(layers) = layers {
                        for (id, color) in layers {
                            outline(Glyph { id: GlyphId(id.0), ..glyph }, Some(color))?;
                        }
                    } else if let Some(bitmap) = bitmap.or_else(|| color.and_then(|_| Bitmap::scaled_color(face, id, size))) {
                        let bounds = extend_bounds(&mut ink, bitmap.rect(glyph.position))?;
                        if render {
                            glyphs.push((bounds, info.font, scale_factor, Raster::Bitmap(bitmap)));
                        }
                    } else {
                        outline(glyph, color)?;
                    }
                }
                pen.x += position.x_advance as f32 * factor;
                if info.space {
                    pen.x += spacing;
                }
                pen.y -= position.y_advance as f32 * factor;
                if !pen.x.is_finite() || !pen.y.is_finite() || pen.x.abs().max(pen.y.abs()) > MAX_OUTLINE_COORDINATE {
                    return Err(PyValueError::new_err("text layout is too large"));
                }
            }
            let advance = if vertical {
                pen.y
            } else if spacing > 0.0 {
                justify_width
            } else {
                pen.x
            };
            let mut bounds = ink.unwrap_or((0, 0, 0, 0));
            if vertical {
                bounds.1 = bounds.1.min(0);
                bounds.3 = bounds.3.max(advance.ceil() as i32);
            } else {
                bounds.0 = bounds.0.min(0);
                bounds.2 = bounds.2.max(advance.ceil() as i32);
            }
            let channels = if color.is_some() { 4 } else { 1 };
            let mut data = if render { allocate_mask_channels(bounds, channels)? } else { Vec::new() };
            if render {
                let width = (bounds.2 - bounds.0) as usize;
                for (rect, font, scale_factor, raster) in glyphs {
                    let x = (rect.0 - bounds.0) as usize;
                    let y = (rect.1 - bounds.1) as usize;
                    let mut paint = |gx, gy, ink, coverage| {
                        let i = ((y + gy) * width + x + gx) * channels;
                        if let Some(ink) = ink {
                            color::composite(&mut data[i..i + 4], ink, coverage);
                        } else {
                            let dst = &mut data[i];
                            *dst = (u32::from(*dst) + u32::from(coverage) - (u32::from(*dst) * u32::from(coverage) + 127) / 255) as u8;
                        }
                    };
                    match raster {
                        Raster::Outline(glyph, color) => {
                            let raw_outline = glyph_outlines[&(font, glyph.id)].as_ref().as_ref().unwrap().clone();
                            OutlinedGlyph::new(glyph, raw_outline, scale_factor).draw(|gx, gy, coverage| {
                                let value = (coverage * 255.0).round() as u8;
                                paint(gx as usize, gy as usize, color, value);
                            });
                        }
                        Raster::Bitmap(bitmap) => {
                            bitmap.draw((rect.2 - rect.0) as usize, (rect.3 - rect.1) as usize, |gx, gy, ink, coverage| {
                                if color.is_some() && ink.is_some() {
                                    paint(gx, gy, ink, 255);
                                } else {
                                    paint(gx, gy, color, coverage);
                                }
                            });
                        }
                    }
                }
            }
            Ok((advance, bounds, data))
        })
    }

    /// Shape horizontal text and collect visible outlines using a transform at each cluster's advance midpoint.
    pub fn outline_on_path(
        &self, text: &str, size: f32, direction: Option<&str>, features: Vec<String>, language: Option<&str>, clip: kurbo::Rect,
        mut place: impl FnMut(f64) -> Option<kurbo::Affine>,
    ) -> PyResult<kurbo::BezPath> {
        use kurbo::{Affine, BezPath, Rect, Vec2};

        self.validate_size(size)?;
        if direction == Some("ttb") {
            return Err(PyValueError::new_err("text on a path requires horizontal shaping"));
        }
        let (key, features, language) = ShapeKey::parse(text, direction, features, language)?;
        let shaped = self.shape(key, &features, language);
        let faces: Vec<_> = self.fonts().map(Self::face).collect();
        let mut path = BezPath::new();
        let mut pen = Vec2::ZERO;
        for cluster in shaped.chunk_by(|a, b| a.cluster == b.cluster) {
            let face = &faces[cluster[0].font];
            let factor = f64::from(size) / f64::from(face.units_per_em());
            let scale = Affine::scale_non_uniform(factor, -factor);
            let advance = cluster.iter().map(|glyph| f64::from(glyph.position.x_advance) * factor).sum::<f64>();
            let midpoint = pen.x + advance * 0.5;
            let placement = place(midpoint);
            for glyph in cluster {
                let position = glyph.position;
                if let Some(placement) = placement {
                    let origin = Vec2::new(pen.x - midpoint + f64::from(position.x_offset) * factor, pen.y - f64::from(position.y_offset) * factor);
                    let transform = placement * Affine::translate(origin) * scale;
                    let start = path.elements().len();
                    let bounds = face.outline_glyph(rustybuzz::ttf_parser::GlyphId(glyph.id.0), &mut GlyphPath { path: &mut path, transform });
                    let visible = bounds.is_some_and(|bounds| {
                        let rect = Rect::new(bounds.x_min.into(), bounds.y_min.into(), bounds.x_max.into(), bounds.y_max.into());
                        !transform.transform_rect_bbox(rect).intersect(clip).is_zero_area()
                    });
                    if !visible {
                        path.truncate(start);
                    }
                }
                pen.x += f64::from(position.x_advance) * factor;
                pen.y -= f64::from(position.y_advance) * factor;
            }
            if pen.x.abs().max(pen.y.abs()) > f64::from(MAX_OUTLINE_COORDINATE) {
                return Err(PyValueError::new_err("text layout is too large"));
            }
        }
        Ok(path)
    }

    fn outline(&self, id: GlyphId) -> Arc<Option<Outline>> {
        let cached = lock_cache(&self.outlines, outline_cache).get(&id).cloned();
        if let Some(outline) = cached {
            return outline;
        }
        let outline = Arc::new(self.font.outline(id));
        let bytes = size_of::<Option<Outline>>()
            + outline.as_ref().as_ref().map_or(0, |outline| outline.curves.capacity() * size_of::<ab_glyph::OutlineCurve>());
        lock_cache(&self.outlines, outline_cache).insert(id, Arc::clone(&outline), bytes);
        outline
    }

    fn shape(&self, key: ShapeKey, features: &[Feature], language: Option<rustybuzz::Language>) -> Arc<Vec<ShapedGlyph>> {
        let cached = lock_cache(&self.shapes, shape_cache).get(&key).cloned();
        if let Some(shape) = cached {
            return shape;
        }
        let base_level = match key.direction.as_deref() {
            Some("ltr") => Some(Level::ltr()),
            Some("rtl") => Some(Level::rtl()),
            _ => None,
        };
        let bidi = BidiInfo::new(&key.text, base_level);
        let mut segments = Vec::new();
        if key.direction.as_deref() == Some("ttb") {
            segments.extend(script_runs(&key.text).into_iter().map(|range| (range, Direction::TopToBottom)));
        } else {
            for paragraph in &bidi.paragraphs {
                let (levels, runs) = bidi.visual_runs(paragraph, paragraph.range.clone());
                for range in runs {
                    let rtl = levels[range.start].is_rtl();
                    let mut scripts = script_runs(&key.text[range.clone()]);
                    if rtl {
                        scripts.reverse();
                    }
                    segments.extend(scripts.into_iter().map(|script| {
                        (range.start + script.start..range.start + script.end, if rtl { Direction::RightToLeft } else { Direction::LeftToRight })
                    }));
                }
            }
        }
        let faces: Vec<_> = self.fonts().map(Self::face).collect();
        let mut buffer = UnicodeBuffer::new();
        let mut glyphs = Vec::new();
        // Ranged features use logical character indices even when runs are in visual order.
        let ranged = features.iter().any(|feature| feature.start != 0 || feature.end != u32::MAX);
        let offsets = (ranged && !key.text.is_ascii()).then(|| key.text.char_indices().map(|(i, _)| i).collect::<Vec<_>>());
        let mut runs = Vec::new();
        for (range, direction) in segments {
            if faces.len() == 1 {
                runs.push((range, direction, 0));
                continue;
            }
            let start = runs.len();
            for (offset, cluster) in key.text[range.clone()].grapheme_indices(true) {
                let font = faces
                    .iter()
                    .position(|face| {
                        cluster.chars().all(|ch| matches!(ch, '\u{200c}' | '\u{200d}' | '\u{fe00}'..='\u{fe0f}') || face.glyph_index(ch).is_some())
                    })
                    .unwrap_or(0);
                let i = range.start + offset;
                if runs.len() > start && runs.last().unwrap().2 == font {
                    runs.last_mut().unwrap().0.end = i + cluster.len();
                } else {
                    runs.push((i..i + cluster.len(), direction, font));
                }
            }
            if direction == Direction::RightToLeft {
                runs[start..].reverse();
            }
        }
        for (range, direction, font) in runs {
            let cluster_base = if ranged {
                let first = offsets.as_ref().map_or(range.start, |indices| indices.partition_point(|&i| i < range.start));
                for (i, ch) in key.text[range].chars().enumerate() {
                    buffer.add(ch, (first + i) as u32);
                }
                0
            } else {
                buffer.push_str(&key.text[range.clone()]);
                range.start
            };
            buffer.set_direction(direction);
            if let Some(language) = language.clone() {
                buffer.set_language(language);
            }
            buffer.guess_segment_properties();
            let shaped = rustybuzz::shape(&faces[font], features, buffer);
            let mut previous = None;
            for (info, position) in shaped.glyph_infos().iter().zip(shaped.glyph_positions()) {
                let cluster = cluster_base + info.cluster as usize;
                let byte = offsets.as_ref().map_or(cluster, |indices| indices[cluster]);
                let space = previous != Some(cluster) && key.text.as_bytes()[byte] == b' ';
                previous = Some(cluster);
                glyphs.push(ShapedGlyph { id: GlyphId(info.glyph_id as u16), font, space, cluster, position: *position });
            }
            buffer = shaped.clear();
        }
        let bytes = size_of::<ShapeKey>()
            + key.text.capacity()
            + key.direction.as_ref().map_or(0, String::capacity)
            + key.language.as_ref().map_or(0, String::capacity)
            + key.features.capacity() * size_of::<String>()
            + key.features.iter().map(String::capacity).sum::<usize>()
            + size_of::<Vec<ShapedGlyph>>()
            + glyphs.capacity() * size_of::<ShapedGlyph>();
        let glyphs = Arc::new(glyphs);
        lock_cache(&self.shapes, shape_cache).insert(key, Arc::clone(&glyphs), bytes);
        glyphs
    }

    fn validate_size(&self, size: f32) -> PyResult<()> {
        if !size.is_finite() || size <= 0.0 || size > MAX_FONT_SIZE {
            return Err(PyValueError::new_err("font size must be finite, positive, and at most 1000000"));
        }
        Ok(())
    }
}

struct GlyphPath<'a> {
    path: &'a mut kurbo::BezPath,
    transform: kurbo::Affine,
}

impl GlyphPath<'_> {
    fn point(&self, x: f32, y: f32) -> kurbo::Point {
        self.transform * kurbo::Point::new(f64::from(x), f64::from(y))
    }
}

impl rustybuzz::ttf_parser::OutlineBuilder for GlyphPath<'_> {
    fn move_to(&mut self, x: f32, y: f32) {
        self.path.move_to(self.point(x, y));
    }

    fn line_to(&mut self, x: f32, y: f32) {
        self.path.line_to(self.point(x, y));
    }

    fn quad_to(&mut self, x1: f32, y1: f32, x: f32, y: f32) {
        self.path.quad_to(self.point(x1, y1), self.point(x, y));
    }

    fn curve_to(&mut self, x1: f32, y1: f32, x2: f32, y2: f32, x: f32, y: f32) {
        self.path.curve_to(self.point(x1, y1), self.point(x2, y2), self.point(x, y));
    }

    fn close(&mut self) {
        self.path.close_path();
    }
}

fn script_runs(text: &str) -> Vec<std::ops::Range<usize>> {
    let mut runs = Vec::new();
    let mut start = 0;
    let mut script = Script::Common;
    for (offset, ch) in text.char_indices() {
        let next = ch.script();
        if matches!(next, Script::Common | Script::Inherited | Script::Unknown) {
            continue;
        }
        if script != Script::Common && script != next {
            runs.push(start..offset);
            start = offset;
        }
        script = next;
    }
    if start < text.len() {
        runs.push(start..text.len());
    }
    runs
}

fn extend_bounds(ink: &mut Option<Bounds>, rect: ab_glyph::Rect) -> PyResult<Bounds> {
    let coords = [rect.min.x, rect.min.y, rect.max.x, rect.max.y];
    if coords.iter().any(|value| !value.is_finite() || value.abs() > MAX_OUTLINE_COORDINATE) {
        return Err(PyValueError::new_err("glyph bounds are too large"));
    }
    let [left, top, right, bottom] = coords.map(|value| value as i32);
    let bounds = (left, top, right, bottom);
    *ink = Some(ink.map_or(bounds, |old| (old.0.min(left), old.1.min(top), old.2.max(right), old.3.max(bottom))));
    Ok(bounds)
}

fn allocate_mask(bounds: Bounds) -> PyResult<Vec<u8>> {
    allocate_mask_channels(bounds, 1)
}

fn allocate_mask_channels(bounds: Bounds, channels: usize) -> PyResult<Vec<u8>> {
    let width = i64::from(bounds.2) - i64::from(bounds.0);
    let height = i64::from(bounds.3) - i64::from(bounds.1);
    if width < 0 || height < 0 {
        return Err(PyValueError::new_err("invalid font mask bounds"));
    }
    let length = width
        .checked_mul(height)
        .and_then(|length| length.checked_mul(channels as i64))
        .filter(|&length| (0..=MAX_MASK_PIXELS as i64).contains(&length))
        .ok_or_else(|| PyValueError::new_err("font mask is too large"))?;
    let length = length as usize;
    let mut pixels = Vec::new();
    pixels.try_reserve_exact(length).map_err(|_| pyo3::exceptions::PyMemoryError::new_err("cannot allocate font mask"))?;
    pixels.resize(length, 0);
    Ok(pixels)
}

#[pyfunction]
fn _font_stroke(py: Python<'_>, data: &[u8], size: (usize, usize), stroke: usize) -> PyResult<Py<PyBytes>> {
    let (_, output) = stroked_mask(py, data, size, stroke)?;
    Ok(PyBytes::new(py, &output).unbind())
}

#[pyfunction]
fn _font_stroke_image(py: Python<'_>, image: &Image, stroke: usize) -> PyResult<Image> {
    if image.pixel_mode() != PixelMode::L || image.palette().is_some() {
        return Err(PyValueError::new_err("invalid font mask or stroke size"));
    }
    let size = (image.width() as usize, image.height() as usize);
    let ((width, height), output) = stroked_mask(py, image.pixel_data()?, size, stroke)?;
    Image::from_pixels(width, height, PixelMode::L, output, None)
}

fn stroked_mask(py: Python<'_>, data: &[u8], size: (usize, usize), stroke: usize) -> PyResult<((u32, u32), Vec<u8>)> {
    let (width, height) = size;
    if width.checked_mul(height) != Some(data.len()) || stroke > MAX_STROKE_WIDTH || width > MAX_MASK_PIXELS || height > MAX_MASK_PIXELS {
        return Err(PyValueError::new_err("invalid font mask or stroke size"));
    }
    let output_width = width + 2 * stroke;
    let output_height = height + 2 * stroke;
    let mut output = allocate_mask((0, 0, output_width as i32, output_height as i32))?;
    if width != 0 && height != 0 {
        py.detach(|| stroke_mask(data, width, stroke, &mut output));
    }
    Ok(((output_width as u32, output_height as u32), output))
}

fn stroke_mask(data: &[u8], width: usize, stroke: usize, output: &mut [u8]) {
    if stroke == 0 {
        output.copy_from_slice(data);
        return;
    }
    let stride = width + 2 * stroke;
    let mut horizontal = vec![0; stride];
    let mut span = stroke;
    let mut spans = Vec::with_capacity(stroke + 1);
    for dy in 0..=stroke {
        while span * span + dy * dy > stroke * stroke {
            span -= 1;
        }
        spans.push(span);
    }
    for (y, source) in data.chunks_exact(width).enumerate() {
        let mut previous_span = None;
        for (dy, &span) in spans.iter().enumerate() {
            let row_length = width + 2 * span;
            if previous_span != Some(span) {
                crate::font_simd::horizontal_max(source, span, &mut horizontal[..row_length]);
                previous_span = Some(span);
            }
            let start = (y + stroke - dy) * stride + stroke - span;
            crate::font_simd::max_assign(&mut output[start..start + row_length], &horizontal[..row_length]);
            if dy != 0 {
                let start = (y + stroke + dy) * stride + stroke - span;
                crate::font_simd::max_assign(&mut output[start..start + row_length], &horizontal[..row_length]);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn poisoned_cache_is_replaced_before_reuse() {
        let cache = Mutex::new(outline_cache());
        cache.lock().unwrap().insert(GlyphId(1), Arc::new(None), 1);
        std::thread::scope(|scope| {
            let worker = scope.spawn(|| {
                let _guard = cache.lock().unwrap();
                panic!("interrupted cache update");
            });
            assert!(worker.join().is_err());
        });
        assert!(lock_cache(&cache, outline_cache).get(&GlyphId(1)).is_none());
        assert!(!cache.is_poisoned());
    }

    #[test]
    fn splits_scripts_at_utf8_boundaries_and_keeps_marks() {
        let text = "Latin a\u{301} Ελληνικά Русский";
        let runs = script_runs(text);
        assert_eq!(runs.iter().map(|range| &text[range.clone()]).collect::<Vec<_>>(), ["Latin a\u{301} ", "Ελληνικά ", "Русский"]);
        assert!(script_runs("").is_empty());
    }

    #[test]
    fn rejects_oversized_masks_without_allocating() {
        assert!(allocate_mask((0, 0, 100_000_000, 2)).is_err());
        assert!(allocate_mask((i32::MIN, 0, i32::MAX, 2)).is_err());
        assert_eq!(allocate_mask((0, 0, 0, 0)).unwrap(), Vec::<u8>::new());
    }

    #[test]
    fn disk_strokes_match_scalar_reference_at_vector_boundaries() {
        for width in [1, 15, 16, 17, 31, 32, 33, 63, 65] {
            for height in [1, 3, 9] {
                let input: Vec<u8> = (0..width * height + 3).map(|i| (i * 73 + i / 7) as u8).collect();
                let source = &input[3..];
                for radius in [0, 1, 2, 4, 5, 8, 17] {
                    let stride = width + 2 * radius;
                    let length = stride * (height + 2 * radius);
                    let mut expected = vec![0; length];
                    for sy in 0..height {
                        for sx in 0..width {
                            for dy in 0..=2 * radius {
                                for dx in 0..=2 * radius {
                                    if dx.abs_diff(radius).pow(2) + dy.abs_diff(radius).pow(2) <= radius * radius {
                                        let dst = &mut expected[(sy + dy) * stride + sx + dx];
                                        *dst = (*dst).max(source[sy * width + sx]);
                                    }
                                }
                            }
                        }
                    }
                    let mut actual = vec![87; length + 10];
                    actual[5..5 + length].fill(0);
                    stroke_mask(source, width, radius, &mut actual[5..5 + length]);
                    assert_eq!(&actual[5..5 + length], expected, "{width}x{height}, radius {radius}");
                    assert_eq!(&actual[..5], &[87; 5]);
                    assert_eq!(&actual[5 + length..], &[87; 5]);
                }
            }
        }
    }
}
