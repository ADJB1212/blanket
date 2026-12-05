use std::io::Cursor;

use ab_glyph::Point;
use rustybuzz::ttf_parser::colr::{ClipBox, CompositeMode, Paint, Painter};
use rustybuzz::ttf_parser::{Face, GlyphId, RasterImageFormat, RgbaColor, Tag, Transform};

const MAX_BITMAP_PIXELS: usize = 4 * 1024 * 1024;
const MAX_COLOR_LAYERS: usize = 256;

#[derive(Default)]
struct Layers {
    glyph: Option<GlyphId>,
    paints: Vec<(GlyphId, RgbaColor)>,
    unsupported: bool,
}

impl<'a> Painter<'a> for Layers {
    fn outline_glyph(&mut self, glyph_id: GlyphId) {
        self.glyph = Some(glyph_id);
    }

    fn paint(&mut self, paint: Paint<'a>) {
        if let (Some(id), Paint::Solid(color)) = (self.glyph.take(), paint)
            && self.paints.len() < MAX_COLOR_LAYERS
        {
            self.paints.push((id, color));
        } else {
            self.unsupported = true;
        }
    }

    fn push_clip(&mut self) {
        self.unsupported = true;
    }

    fn push_clip_box(&mut self, _: ClipBox) {
        self.unsupported = true;
    }

    fn pop_clip(&mut self) {
        self.unsupported = true;
    }

    fn push_layer(&mut self, _: CompositeMode) {
        self.unsupported = true;
    }

    fn pop_layer(&mut self) {
        self.unsupported = true;
    }

    fn push_transform(&mut self, _: Transform) {
        self.unsupported = true;
    }

    fn pop_transform(&mut self) {
        self.unsupported = true;
    }
}

pub(super) fn layers(face: &Face<'_>, id: GlyphId, foreground: RgbaColor) -> Option<Vec<(GlyphId, RgbaColor)>> {
    if face.raw_face().table(Tag::from_bytes(b"COLR"))?.get(..2)? != [0, 0] || !face.is_color_glyph(id) {
        return None;
    }
    let mut layers = Layers::default();
    face.paint_color_glyph(id, 0, foreground, &mut layers)?;
    (!layers.unsupported && !layers.paints.is_empty()).then_some(layers.paints)
}

pub(super) struct Bitmap<'a> {
    data: &'a [u8],
    size: (u32, u32),
    offset: (i16, i16),
    scale: f32,
}

impl<'a> Bitmap<'a> {
    pub(super) fn from_font(face: &'a Face<'_>, id: GlyphId, size: f32) -> Option<Self> {
        let image = face.glyph_raster_image(id, size.round().clamp(1.0, f32::from(u16::MAX)) as u16)?;
        if image.format != RasterImageFormat::PNG || image.pixels_per_em == 0 {
            return None;
        }
        let mut decoder = decoder(image.data);
        let header = decoder.read_header_info().ok()?;
        let (width, height) = header.size();
        if (width as usize).checked_mul(height as usize)? > MAX_BITMAP_PIXELS {
            return None;
        }
        Some(Self { data: image.data, size: (width, height), offset: (image.x, image.y), scale: size / f32::from(image.pixels_per_em) })
    }

    pub(super) fn rect(&self, position: Point) -> ab_glyph::Rect {
        let x = position.x + f32::from(self.offset.0) * self.scale;
        let y = position.y - (f32::from(self.offset.1) + self.size.1 as f32) * self.scale;
        ab_glyph::Rect {
            min: ab_glyph::point(x.floor(), y.floor()),
            max: ab_glyph::point((x + self.size.0 as f32 * self.scale).ceil(), (y + self.size.1 as f32 * self.scale).ceil()),
        }
    }

    pub(super) fn draw(&self, width: usize, height: usize, mut paint: impl FnMut(usize, usize, RgbaColor)) {
        let Ok(mut reader) = decoder(self.data).read_info() else { return };
        let Some(bytes) = reader.output_buffer_size() else { return };
        let mut pixels = vec![0; bytes];
        let Ok(frame) = reader.next_frame(&mut pixels) else { return };
        let channels = frame.color_type.samples();
        for y in 0..height {
            let v = nearest(y, height, frame.height as usize);
            for x in 0..width {
                let u = nearest(x, width, frame.width as usize);
                let start = v * frame.line_size + u * channels;
                let pixel = &pixels[start..start + channels];
                let color = match *pixel {
                    [l] => RgbaColor::new(l, l, l, 255),
                    [l, a] => RgbaColor::new(l, l, l, a),
                    [r, g, b] => RgbaColor::new(r, g, b, 255),
                    [r, g, b, a] => RgbaColor::new(r, g, b, a),
                    _ => unreachable!("PNG samples are normalized to 8-bit color"),
                };
                paint(x, y, color);
            }
        }
    }
}

fn nearest(index: usize, extent: usize, source: usize) -> usize {
    (((index as f64 + 0.5) * source as f64 / extent as f64) as usize).min(source - 1)
}

fn decoder(data: &[u8]) -> png::Decoder<Cursor<&[u8]>> {
    let mut decoder = png::Decoder::new_with_limits(Cursor::new(data), png::Limits { bytes: 32 * 1024 * 1024 });
    decoder.set_ignore_text_chunk(true);
    decoder.set_ignore_iccp_chunk(true);
    decoder.set_transformations(png::Transformations::normalize_to_color8());
    decoder
}

pub(super) fn composite(dst: &mut [u8], src: RgbaColor, coverage: u8) {
    const COVERAGE_MAX: u32 = 255 * 255;
    let front = u32::from(src.alpha) * u32::from(coverage);
    if front == 0 {
        return;
    }
    let back = (COVERAGE_MAX - front) * u32::from(dst[3]);
    let front = front * 255;
    let alpha = front + back;
    for (dst, src) in dst.iter_mut().zip([src.red, src.green, src.blue]) {
        *dst = ((front * u32::from(src) + back * u32::from(*dst) + alpha / 2) / alpha) as u8;
    }
    dst[3] = ((alpha + COVERAGE_MAX / 2) / COVERAGE_MAX) as u8;
}
