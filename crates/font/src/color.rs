use std::io::Cursor;

use ab_glyph::Point;
use rustybuzz::ttf_parser::colr::{ClipBox, CompositeMode, Paint, Painter};
use rustybuzz::ttf_parser::{Face, GlyphId, RasterGlyphImage, RasterImageFormat, RgbaColor, Tag, Transform};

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
    format: BitmapFormat,
    size: (u32, u32),
    offset: (i16, i16),
    scale: f32,
}

enum BitmapFormat {
    Png,
    Coverage { depth: usize, stride: usize },
    PremulBgra,
}

impl<'a> Bitmap<'a> {
    pub(super) fn matching(face: &Face<'a>, id: GlyphId, size: f32) -> Option<Self> {
        let ppem = size as u16;
        if ppem == 0 || f32::from(ppem) != size {
            return None;
        }
        let tables = face.tables();
        let bitmap = |image: RasterGlyphImage<'a>| (image.pixels_per_em == ppem).then(|| Self::new(image, size)).flatten();
        let sbix = tables.sbix.and_then(|table| {
            (0..table.strikes.len())
                .filter_map(|index| table.strikes.get(index))
                .filter(|strike| strike.pixels_per_em == ppem)
                .filter_map(|strike| strike.get(id))
                .find_map(bitmap)
        });
        sbix.or_else(|| [tables.bdat, tables.ebdt, tables.cbdt].into_iter().flatten().filter_map(|table| table.get(id, ppem)).find_map(bitmap))
    }

    pub(super) fn scaled_color(face: &'a Face<'_>, id: GlyphId, size: f32) -> Option<Self> {
        let image = face.glyph_raster_image(id, size.round().clamp(1.0, f32::from(u16::MAX)) as u16)?;
        if image.format != RasterImageFormat::PNG {
            return None;
        }
        Self::new(image, size)
    }

    fn new(image: RasterGlyphImage<'a>, size: f32) -> Option<Self> {
        use RasterImageFormat::*;

        if image.pixels_per_em == 0 {
            return None;
        }
        let mut dimensions = (u32::from(image.width), u32::from(image.height));
        let format = match image.format {
            PNG => {
                dimensions = decoder(image.data).read_header_info().ok()?.size();
                BitmapFormat::Png
            }
            BitmapPremulBgra32 => BitmapFormat::PremulBgra,
            format => {
                let (depth, packed) = match format {
                    BitmapMono => (1, false),
                    BitmapMonoPacked => (1, true),
                    BitmapGray2 => (2, false),
                    BitmapGray2Packed => (2, true),
                    BitmapGray4 => (4, false),
                    BitmapGray4Packed => (4, true),
                    BitmapGray8 => (8, false),
                    PNG | BitmapPremulBgra32 => unreachable!(),
                };
                let row_bits = dimensions.0 as usize * depth;
                let stride = if packed { row_bits } else { row_bits.next_multiple_of(8) };
                BitmapFormat::Coverage { depth, stride }
            }
        };
        let (width, height) = dimensions;
        let pixels = (width as usize).checked_mul(height as usize)?;
        if pixels == 0 || pixels > MAX_BITMAP_PIXELS {
            return None;
        }
        let bytes = match format {
            BitmapFormat::Png => 0,
            BitmapFormat::Coverage { stride, depth } => ((height as usize - 1) * stride + width as usize * depth).div_ceil(8),
            BitmapFormat::PremulBgra => pixels * 4,
        };
        if image.data.len() < bytes {
            return None;
        }
        Some(Self { data: image.data, format, size: dimensions, offset: (image.x, image.y), scale: size / f32::from(image.pixels_per_em) })
    }

    pub(super) fn rect(&self, position: Point) -> ab_glyph::Rect {
        let x = position.x + f32::from(self.offset.0) * self.scale;
        let y = position.y - (f32::from(self.offset.1) + self.size.1 as f32) * self.scale;
        let (width, height) = (self.size.0 as f32 * self.scale, self.size.1 as f32 * self.scale);
        if self.scale == 1.0 {
            let (x, y) = (x.round(), y.round());
            return ab_glyph::Rect { min: ab_glyph::point(x, y), max: ab_glyph::point(x + width, y + height) };
        }
        ab_glyph::Rect { min: ab_glyph::point(x.floor(), y.floor()), max: ab_glyph::point((x + width).ceil(), (y + height).ceil()) }
    }

    pub(super) fn draw(&self, width: usize, height: usize, mut paint: impl FnMut(usize, usize, Option<RgbaColor>, u8)) {
        match self.format {
            BitmapFormat::Png => self.draw_png(width, height, |x, y, color| paint(x, y, Some(color), color.alpha)),
            BitmapFormat::Coverage { depth, stride } => {
                let max = (1 << depth) - 1;
                for y in 0..height.min(self.size.1 as usize) {
                    for x in 0..width.min(self.size.0 as usize) {
                        let bit = y * stride + x * depth;
                        let value = usize::from(self.data[bit / 8]) >> (8 - depth - bit % 8) & max;
                        paint(x, y, None, (value * 255 / max) as u8);
                    }
                }
            }
            BitmapFormat::PremulBgra => {
                let row_bytes = self.size.0 as usize * 4;
                for (y, row) in self.data.chunks_exact(row_bytes).take(height.min(self.size.1 as usize)).enumerate() {
                    for (x, &[b, g, r, a]) in row.as_chunks::<4>().0.iter().take(width).enumerate() {
                        if a != 0 {
                            let alpha = u16::from(a);
                            let straight = |value| ((u16::from(value) * 255 + alpha / 2) / alpha).min(255) as u8;
                            paint(x, y, Some(RgbaColor::new(straight(r), straight(g), straight(b), a)), a);
                        }
                    }
                }
            }
        }
    }

    fn draw_png(&self, width: usize, height: usize, mut paint: impl FnMut(usize, usize, RgbaColor)) {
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
