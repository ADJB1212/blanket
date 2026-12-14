from __future__ import annotations

import struct
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from math import asinh, ceil, floor, sqrt
from typing import TYPE_CHECKING

import pytest
from helpers import assert_raises
from PIL import Image as PILImage, ImageFont as PILFont
from PIL.FontFile import FontFile

from blanket import Image, ImageDraw, ImageFont, ImageSequence, ImageText

if TYPE_CHECKING:
    from pathlib import Path


def test_justified_advance_stays_within_wrap_width(font: ImageFont.TrueTypeFont) -> None:
    scaled = font.font_variant(size=17)
    for width in (89, 90, 113, 125):
        text = ImageText.Text("AV AV AV AV AV AV AV AV", scaled)
        assert text.wrap(width) is None
        assert text.get_bbox(align="justify")[2] == width


def _u16(*values: int) -> bytes:
    return struct.pack(">" + "H" * len(values), *values)


@pytest.fixture(scope="module")
def font_data() -> bytes:
    """Generate an outline font with Unicode mappings, kerning, and a ligature."""
    return _font_data()


def _font_data(color: str | None = None, *, bitmap: tuple[int, int, bytes] | None = None, variable: bool = False, missing: str = "") -> bytes:
    chars = " AVfiéΩЖאב\u0633\u0644\u0627\u0645क\u0301😀"
    mapping = {ord(char): i + 1 for i, char in enumerate(chars)}
    count = len(chars) + 2
    advances = [600] * count
    advances[mapping[ord(" ")]] = 300
    advances[mapping[ord("i")]] = 250
    advances[-1] = 700
    outlines = []
    offsets = [0]
    for glyph in range(count):
        width = advances[glyph] - 120 - glyph * 5
        data = struct.pack(">5h", 1, 0, 0, width, 700) + _u16(3, 0) + bytes([1] * 4)
        data += struct.pack(">4h", 0, width, 0, -width) + struct.pack(">4h", 0, 0, 700, 0)
        if glyph == mapping[ord(" ")]:
            data = b""
        outlines.append(data)
        offsets.append(offsets[-1] + len(data))
    head = struct.pack(">IIIIHHqqhhhhHHhhh", 0x10000, 0x10000, 0, 0x5F0F3CF5, 0, 1000, 0, 0, 0, -200, 700, 800, 0, 8, 2, 1, 0)
    hhea = struct.pack(">IhhhH" + "h" * 11 + "H", 0x10000, 800, -200, 0, 700, 0, 0, 700, 1, 0, 0, 0, 0, 0, 0, 0, count)
    for char in missing:
        del mapping[ord(char)]
    groups = b"".join(struct.pack(">III", char, char, glyph) for char, glyph in sorted(mapping.items()))
    cmap = _u16(0, 1, 3, 10) + struct.pack(">I", 12) + _u16(12, 0) + struct.pack(">III", 16 + len(groups), 0, len(mapping)) + groups
    names = ["Blanket Test", "Regular"]
    strings = [name.encode("utf-16-be") for name in names]
    name = _u16(0, 2, 30)
    name += _u16(3, 1, 0x409, 1, len(strings[0]), 0) + _u16(3, 1, 0x409, 2, len(strings[1]), len(strings[0])) + b"".join(strings)
    kern = _u16(0, 1, 0, 20, 1, 1, 6, 0, 0, mapping[ord("A")], mapping[ord("V")]) + struct.pack(">h", -120)
    tables = {
        b"GSUB": _substitutions(mapping, count - 1),
        b"cmap": cmap,
        b"glyf": b"".join(outlines),
        b"head": head,
        b"hhea": hhea,
        b"hmtx": b"".join(_u16(advance, 0) for advance in advances),
        b"kern": kern,
        b"loca": b"".join(struct.pack(">I", offset) for offset in offsets),
        b"maxp": struct.pack(">IH", 0x10000, count) + _u16(*([4] * 13)),
        b"name": name,
        b"post": struct.pack(">I", 0x30000) + bytes(28),
    }
    if variable:
        tables[b"fvar"] = _u16(1, 0, 16, 2, 1, 20, 0, 8) + b"wght" + struct.pack(">IIIHH", 100 << 16, 400 << 16, 900 << 16, 0, 256)
        # Move the right edge and right phantom point of A by 100 units.
        deltas = bytes([7, 0, 100, 100, 0, 0, 100, 0, 0, 0x87])
        variation = _u16(1, 10, len(deltas), 0x8000, 0x4000) + deltas
        start = 20 + 4 * (count + 1)
        tables[b"gvar"] = struct.pack(">HHHHIHHI", 1, 0, 1, 0, start, count, 1, start)
        tables[b"gvar"] += b"".join(struct.pack(">I", len(variation) if i > mapping[ord("A")] else 0) for i in range(count + 1)) + variation
    if color == "colr":
        tables[b"COLR"] = struct.pack(">HHIIH", 0, 1, 14, 20, 2) + _u16(mapping[ord("A")], 0, 2)
        tables[b"COLR"] += _u16(mapping[ord("A")], 0, mapping[ord("i")], 1)
        tables[b"CPAL"] = struct.pack(">HHHHIH", 0, 2, 1, 2, 14, 0) + bytes([0, 0, 255, 255, 255, 0, 0, 128])
    elif color in ("sbix", "unsupported"):
        png = BytesIO()
        PILImage.new("RGBA", (4, 6), (0, 255, 0, 128)).save(png, format="PNG")
        glyph = struct.pack(">hh4s", 1, -2, b"png " if color == "sbix" else b"jpg ") + png.getvalue()
        start = 4 + 4 * (count + 1)
        offsets = [start + (len(glyph) if i > mapping[ord("A")] else 0) for i in range(count + 1)]
        strike = struct.pack(f">{count + 1}I", *offsets) + glyph
        empty_strike = _u16(16, 96) + struct.pack(f">{count + 1}I", *([start] * (count + 1)))
        tables[b"sbix"] = struct.pack(">HHIII", 1, 1, 2, 16, 16 + len(empty_strike)) + empty_strike + _u16(20, 96) + strike
    if bitmap is not None:
        tables.update(_bitmap_tables(mapping[ord("A")], mapping[ord("A")], *bitmap))
    return _sfnt(tables)


def test_variations_change_ink_and_advance() -> None:
    base = ImageFont.truetype(BytesIO(_font_data(variable=True)), 50)
    assert base.get_variation_axes() == {"wght": (100, 400, 900)}
    bold = base.font_variant(variations={"wght": 900})
    assert bold.getlength("A") == pytest.approx(base.getlength("A") + 5)
    assert bytes(bold.getmask("A")).count(255) > bytes(base.getmask("A")).count(255)
    assert bold.font_variant(size=100).getlength("A") == pytest.approx(2 * bold.getlength("A"))
    for axes in ({"wdth": 200}, {"wght": 1000}, {"wght": float("nan")}):
        with pytest.raises(ValueError, match="variation axis"):
            base.font_variant(variations=axes)


def test_fallback_shaping_and_ink(font: ImageFont.TrueTypeFont) -> None:
    primary = ImageFont.truetype(BytesIO(_font_data(missing="אבΩ")), 20)
    chain = primary.font_variant(fallbacks=[primary, font.font_variant(size=40)])
    for text in ("Ω", "אב AV", "AΩא"):
        assert bytes(chain.getmask(text)) == bytes(font.getmask(text))
        assert chain.getbbox(text) == font.getbbox(text)
        assert chain.getlength(text) == font.getlength(text)
        assert bytes(chain.getmask(text)) != bytes(primary.getmask(text))


def test_unicode_paragraphs(font: ImageFont.TrueTypeFont) -> None:
    text = ImageText.Text("日本語文\r\n日本\u2028語".encode(), font)
    assert text.wrap(24) is None
    assert text.text == "日本\n語文\n日本\n語".encode()
    with pytest.raises(ValueError, match="Word does not fit"):
        ImageText.Text("A\u00a0V", font).wrap(15)
    paragraph = ImageText.Text("אב A אב\nA V", font, direction="rtl")
    assert paragraph.wrap(50) is None
    assert paragraph.text == "אב A\nאב\nA V"
    assert paragraph.get_bbox(align="justify")[2] == 50
    canvas = Image.new("L", (60, 80))
    ImageDraw.Draw(canvas).text((0, 0), paragraph, 255, align="justify")
    expected = Image.new("L", (60, 80))
    draw = ImageDraw.Draw(expected)
    draw.text((0, 0), "A", 255, font)
    draw.text((26, 0), "אב", 255, font, direction="rtl")
    assert canvas.crop((0, 0, 60, 20)).tobytes() == expected.crop((0, 0, 60, 20)).tobytes()


def _substitutions(mapping: dict[int, int], fi: int) -> bytes:
    a, v, f, i = (mapping[ord(char)] for char in "AVfi")
    coverage = _u16(1, 1, a)
    # calt invokes the ss01 lookup only for A following V.
    contextual = _u16(3, 1, 18, 1, 24, 0, 1, 0, 3) + _u16(1, 1, v) + coverage
    alternates = _u16(1, 14, 1, 8, 2, f, i) + coverage
    ligature = _u16(1, 18, 1, 8, 1, 4, fi, 2, i, 1, 1, f)
    single = _u16(2, 8, 1, i) + coverage
    lookups = [(b"calt", 6, contextual), (b"cv01", 3, alternates), (b"liga", 4, ligature), (b"ss01", 1, single)]
    count = len(lookups)
    scripts = _u16(1) + b"DFLT" + _u16(8, 4, 0, 0, 0xFFFF, count, *range(count))
    records = _u16(count)
    features = lookup_data = b""
    offsets = _u16(count)
    for index, (tag, kind, data) in enumerate(lookups):
        records += tag + _u16(2 + 6 * count + len(features))
        features += _u16(0, 1, index)
        offsets += _u16(2 + 2 * count + len(lookup_data))
        lookup_data += _u16(kind, 0, 1, 8) + data
    header = _u16(1, 0, 10, 10 + len(scripts), 10 + len(scripts + records + features))
    return header + scripts + records + features + offsets + lookup_data


def _bitmap_tables(first: int, last: int, depth: int, image_format: int, pixels: bytes) -> dict[bytes, bytes]:
    metrics = struct.pack(">BBbbB", 2, 3, -1, 3, 12)
    if image_format == 6:
        metrics += bytes(3)
    glyph = metrics + pixels
    count = last - first + 1
    subtable = struct.pack(">HHI", 1, image_format, 4) + struct.pack(f">{count + 1}I", *(len(glyph) * i for i in range(count + 1)))
    index = struct.pack(">HHI", first, last, 8) + subtable
    strike = struct.pack(">IIII", 56, len(index), 1, 0) + bytes(24) + struct.pack(">HHBBBB", first, last, 20, 20, depth, 1)
    loc_tag, data_tag, version = (b"CBLC", b"CBDT", 0x30000) if depth == 32 else (b"EBLC", b"EBDT", 0x20000)
    location = struct.pack(">II", version, 1) + strike + index
    return {loc_tag: location, data_tag: struct.pack(">I", version) + glyph * count}


def _sfnt(tables: dict[bytes, bytes], signature: bytes = b"\x00\x01\x00\x00") -> bytes:
    offset = 12 + 16 * len(tables)
    directory = signature + struct.pack(">HHHH", len(tables), 0, 0, 0)
    payload = b""
    for tag, data in sorted(tables.items()):
        padded = data + bytes(-len(data) % 4)
        checksum = sum(struct.unpack(">" + "I" * (len(padded) // 4), padded)) & 0xFFFFFFFF
        directory += tag + struct.pack(">III", checksum, offset, len(data))
        payload += padded
        offset += len(padded)
    return directory + payload


@pytest.fixture
def font(font_data: bytes) -> ImageFont.TrueTypeFont:
    return ImageFont.truetype(BytesIO(font_data), 20)


@pytest.mark.parametrize(
    ("text", "features", "expected"),
    [
        ("VA", ["calt"], "Vi"),
        ("VA", ["-calt"], "VA"),
        ("VA", [], "Vi"),
        ("A", ["ss01"], "i"),
        ("A", ["+cv01"], "f"),
        ("A", ["cv01=2"], "i"),
        ("A", ["ss01", "-ss01"], "A"),
        ("A", ["ss20"], "A"),
        ("éAA", ["ss01[1]"], "éiA"),
        ("AΩAA", ["cv01[2:3]=2"], "AΩiA"),
        ("אבAA", ["ss01[3]"], "אבAi"),
        ("AVfiA", ["-calt", "ss01[4]", "liga", "kern"], "AVfii"),
    ],
)
def test_feature_selection(font: ImageFont.TrueTypeFont, text: str, features: list[str], expected: str) -> None:
    image = Image.new("L", (80, 32))
    draw = ImageDraw.Draw(image)
    reference = Image.new("L", image.size)
    plain = ["-calt"]
    xy = (40, 16)
    assert draw.textlength(text, font, features=features) == font.getlength(expected, features=plain)
    assert draw.textbbox(xy, text, font, anchor="mm", features=features) == draw.textbbox(xy, expected, font, anchor="mm", features=plain)
    assert bytes(font.getmask(text, features=features)) == bytes(font.getmask(expected, features=plain))
    draw.text(xy, text, 255, font, anchor="mm", features=features)
    ImageDraw.Draw(reference).text(xy, expected, 255, font, anchor="mm", features=plain)
    assert image.tobytes() == reference.tobytes()


@pytest.mark.parametrize("feature", ["", "-", "abc", "cv01=-1", "ss01[3:1]"])
def test_invalid_features(font: ImageFont.TrueTypeFont, feature: str) -> None:
    assert_raises(ValueError, lambda: font.getlength("A", features=[feature]))


def test_colr_layers_and_outline_fallback() -> None:
    font = ImageFont.truetype(BytesIO(_font_data("colr")), 20)
    image = Image.new("RGBA", (40, 24))
    draw = ImageDraw.Draw(image)
    styled = ImageText.Text("AV", font, mode="RGBA")
    styled.embed_color()
    draw.text((0, 17), styled, anchor="ls", fill="lime")
    assert image.getpixel((0, 5)) == (127, 0, 128, 255)
    assert image.getpixel((8, 5)) == (255, 0, 0, 255)
    assert image.getpixel((13, 5)) == (0, 255, 0, 255)
    assert draw.textlength("AV", font, embedded_color=True) == draw.textlength("AV", font)


def test_embedded_color_text_with_stroke() -> None:
    font = ImageFont.truetype(BytesIO(_font_data("colr")), 20)
    image = Image.new("RGBA", (40, 24))
    ImageDraw.Draw(image).text((3, 17), "AV", font=font, anchor="ls", fill="lime", stroke_width=2, stroke_fill="white", embedded_color=True)
    assert image.getbbox() == (1, 1, 24, 19)
    assert image.getpixel((1, 5)) == (255, 255, 255, 255)
    assert image.getpixel((3, 5)) == (127, 0, 128, 255)
    assert image.getpixel((16, 5)) == (0, 255, 0, 255)


def test_color_bitmap_strike_and_unsupported_format_fallback() -> None:
    image = Image.new("RGBA", (30, 25))
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype(BytesIO(_font_data("sbix")), 20)
    draw.text((3, 16), "A", font=font, anchor="ls", fill="red", embedded_color=True)
    assert image.getbbox() == (4, 12, 8, 18)
    assert image.getpixel((4, 12)) == (0, 255, 0, 128)
    assert draw.textbbox((3, 16), "A", font, anchor="ls", embedded_color=True) == (3, 12, 15, 18)
    mask, offset = font.getmask2("A", anchor="ls")
    assert offset == (0, -4)
    assert bytes(mask)[:6] == bytes([0, 128, 128, 128, 128, 0])
    assert font.font_variant(size=21).getbbox("A") == ImageFont.truetype(BytesIO(_font_data()), 21).getbbox("A")
    assert draw.textbbox((3, 16), "A", font.font_variant(size=40), anchor="ls", embedded_color=True) == (3, 8, 27, 20)

    unsupported = ImageFont.truetype(BytesIO(_font_data("unsupported")), 20)
    background = Image.new("RGB", (30, 25), "blue")
    ImageDraw.Draw(background).text((0, 17), "A", font=unsupported, anchor="ls", fill="red", embedded_color=True)
    assert background.getpixel((2, 5)) == (255, 0, 0)
    assert background.getpixel((20, 5)) == (0, 0, 255)


@pytest.mark.parametrize(
    ("depth", "image_format", "pixels", "coverage"),
    [(1, 1, b"\xa0\x40", [255, 0, 255, 0, 255, 0]), (2, 2, b"\x1b\x90", [0, 85, 170, 255, 170, 85]), (4, 1, b"\x05\xf0\xaf\x50", [0, 85, 255, 170, 255, 85]), (8, 1, bytes([0, 40, 255, 255, 120, 1]), [0, 40, 255, 255, 120, 1])],
)
def test_matching_bitmap_strike(depth: int, image_format: int, pixels: bytes, coverage: list[int]) -> None:
    font = ImageFont.truetype(BytesIO(_font_data(bitmap=(depth, image_format, pixels))), 20)
    outline = ImageFont.truetype(BytesIO(_font_data()), 20)
    mask, offset = font.getmask2("A", anchor="ls", start=(0.75, 0.75))
    assert mask.size == (12, 2)
    assert offset == (0, -2)
    assert bytes(mask) == bytes(coverage[:3] + [0] * 9 + coverage[3:] + [0] * 9)
    assert font.getbbox("A", anchor="ls") == (-1, -3, 12, -1)
    assert font.getlength("AV") == outline.getlength("AV")
    assert bytes(font.getmask("V")) == bytes(outline.getmask("V"))
    for size in (19, 20.25, 21):
        assert bytes(font.font_variant(size=size).getmask("A")) == bytes(outline.font_variant(size=size).getmask("A"))

    for embedded_color in (False, True):
        image = Image.new("RGBA", (20, 15))
        ImageDraw.Draw(image).text((4, 10), "A", font=font, anchor="ls", fill="red", embedded_color=embedded_color)
        assert list(image.getchannel("A").crop((3, 7, 6, 9)).getdata()) == coverage
        assert image.getpixel((3 + coverage.index(255) % 3, 7 + coverage.index(255) // 3)) == (255, 0, 0, 255)


def test_premultiplied_color_bitmap_strike() -> None:
    pixels = bytes([0, 128, 0, 128]) * 6
    font = ImageFont.truetype(BytesIO(_font_data(bitmap=(32, 6, pixels))), 20)
    assert bytes(font.getmask("A"))[:3] == b"\x80" * 3
    image = Image.new("RGBA", (20, 15))
    ImageDraw.Draw(image).text((4, 10), "A", font=font, anchor="ls", fill="red", embedded_color=True)
    assert image.getpixel((3, 7)) == (0, 255, 0, 128)


@pytest.mark.parametrize("curve", ["quadratic", "cubic"])
def test_text_on_path_measures_arc_length(font: ImageFont.TrueTypeFont, curve: str) -> None:
    path = ImageDraw.BezierPath()
    path.move_to(10, 40)
    if curve == "quadratic":
        path.quadratic_to(10, 40, 130, 40)
    else:
        path.cubic_to(10, 40, 10, 40, 130, 40)

    line = ImageDraw.BezierPath()
    line.move_to(30, 40)
    line.line_to(130, 40)
    image = Image.new("L", (140, 60))
    expected = image.copy()
    ImageDraw.Draw(image).text_on_path(path, b"AV fi", fill=255, font=font, start_offset=20.25)
    ImageDraw.Draw(expected).text_on_path(line, "AV fi", fill=255, font=font, start_offset=0.25)

    assert image.getbbox() is not None
    assert image.tobytes() == expected.tobytes()
    assert any(0 < pixel < 255 for pixel in image.tobytes())


def test_text_on_cubic_path_reverses_side_and_tangent(font: ImageFont.TrueTypeFont) -> None:
    path = ImageDraw.BezierPath()
    path.move_to(25, 30)
    path.cubic_to(70, 30, 70, 100, 25, 100)
    reversed_path = ImageDraw.BezierPath()
    reversed_path.move_to(25, 100)
    reversed_path.cubic_to(70, 100, 70, 30, 25, 30)

    image = Image.new("L", (100, 130))
    expected = image.copy()
    opposite = image.copy()
    draw = ImageDraw.Draw(image)
    draw.font = font
    draw.text_on_path(path, "A", fill=255, start_offset=40, side="right")
    ImageDraw.Draw(expected).text_on_path(reversed_path, "A", fill=255, font=font, start_offset=40)
    ImageDraw.Draw(opposite).text_on_path(path, "A", fill=255, font=font, start_offset=40)

    assert image.tobytes() == expected.tobytes()
    right = image.getbbox()
    left = opposite.getbbox()
    assert right is not None and left is not None
    assert right[2] < left[2]
    assert right[3] - right[1] < right[2] - right[0]


def test_text_on_quadratic_path_uses_the_tangent_at_the_advance_midpoint(font: ImageFont.TrueTypeFont) -> None:
    path = ImageDraw.BezierPath()
    path.move_to(20.25, 60.25)
    path.quadratic_to(60.25, 20.25, 100.25, 60.25)
    half_length = 20 * (sqrt(2) + asinh(1))
    half_advance = font.getlength("A") / 2
    line = ImageDraw.BezierPath()
    line.move_to(60.25 - half_advance, 40.25)
    line.line_to(100.25, 40.25)

    image = Image.new("L", (120, 80))
    expected = image.copy()
    ImageDraw.Draw(image).text_on_path(path, "A", fill=255, font=font, start_offset=half_length - half_advance)
    ImageDraw.Draw(expected).text_on_path(line, "A", fill=255, font=font)

    assert image.getbbox() is not None
    assert image.tobytes() == expected.tobytes()


def test_text_on_path_keeps_ligatures_and_clips_clusters(font: ImageFont.TrueTypeFont) -> None:
    path = ImageDraw.BezierPath()
    path.move_to(10, 30)
    path.line_to(19, 30)
    image = Image.new("L", (50, 50))
    split = image.copy()
    draw = ImageDraw.Draw(image)
    draw.text_on_path(path, "fi", fill=255, font=font, start_offset=1)
    ImageDraw.Draw(split).text_on_path(path, "fi", fill=255, font=font, start_offset=1, features=["-liga"])

    box = image.getbbox()
    split_box = split.getbbox()
    assert box is not None and split_box is not None
    assert box[2] > split_box[2]
    before = image.tobytes()
    draw.text_on_path(path, "AV", fill=255, font=font, start_offset=-100)
    draw.text_on_path(path, "AV", fill=255, font=font, start_offset=100)
    draw.text_on_path(ImageDraw.BezierPath(), "AV", fill=255, font=font)
    assert image.tobytes() == before


def test_text_on_path_places_rtl_text_across_disconnected_contours(font: ImageFont.TrueTypeFont) -> None:
    path = ImageDraw.BezierPath()
    path.move_to(10, 30)
    path.line_to(22, 30)
    path.move_to(50, 30)
    path.line_to(80, 30)

    image = Image.new("L", (90, 40))
    expected = image.copy()
    ImageDraw.Draw(image).text_on_path(path, "אב", fill=255, font=font, direction="rtl")
    draw = ImageDraw.Draw(expected)
    draw.text_on_path(path, "ב", fill=255, font=font)
    draw.text_on_path(path, "א", fill=255, font=font, start_offset=12)

    assert image.tobytes() == expected.tobytes()
    assert image.getpixel((52, 20)) == 255
    assert image.getpixel((30, 20)) == 0


def test_text_on_path_validates_inputs_and_supports_binary_ink(font: ImageFont.TrueTypeFont) -> None:
    path = ImageDraw.BezierPath()
    path.move_to(-3, 30)
    path.line_to(40, 30)
    image = Image.new("1", (40, 40))
    draw = ImageDraw.Draw(image)
    with pytest.raises(TypeError, match=r"ImageFont\.truetype"):
        draw.text_on_path(path, "A")
    with pytest.raises(ValueError, match="single line"):
        draw.text_on_path(path, "A\nV", font=font)
    with pytest.raises(ValueError, match="start_offset"):
        draw.text_on_path(path, "A", font=font, start_offset=float("inf"))
    with pytest.raises(ValueError, match="side"):
        draw.text_on_path(path, "A", font=font, side="top")
    with pytest.raises(ValueError, match="horizontal"):
        draw.text_on_path(path, "A", font=font, direction="ttb")
    assert image.getbbox() is None
    draw.text_on_path(path, "AV", fill=1, font=font)
    assert image.getbbox() is not None
    assert image.getpixel((0, 20)) != 0


def test_imagetext_metrics_and_drawing(font: ImageFont.TrueTypeFont) -> None:
    text = ImageText.Text(b"AV\nfi", font, spacing=7, features=["-kern"])
    text.stroke(2, "blue")
    xy = (40, 12)
    actual = Image.new("RGB", (80, 70))
    expected = actual.copy()
    draw = ImageDraw.Draw(actual)
    reference = ImageDraw.Draw(expected)

    box = reference.textbbox(xy, "AV\nfi", font, anchor="ma", spacing=7, features=["-kern"], stroke_width=2)
    assert text.get_bbox(xy, "ma") == box
    assert draw.textbbox(xy, text, anchor="ma") == box
    assert draw.multiline_textbbox(xy, text, anchor="ma") == box
    with pytest.raises(ValueError, match="multiline"):
        draw.textlength(text)

    text.embed_color()
    draw.multiline_text(xy, text, "red", anchor="ma")
    reference.text(xy, "AV\nfi", "red", font, anchor="ma", spacing=7, features=["-kern"], stroke_width=2, stroke_fill="blue")
    assert actual.tobytes() == expected.tobytes()

    text.text = b"AV"
    assert draw.textlength(text) == font.getlength("AV", features=["-kern"])
    with pytest.raises(ValueError, match="RGB and RGBA"):
        ImageText.Text("A", mode="L").embed_color()


def test_imagetext_justify_and_vertical_layout(font: ImageFont.TrueTypeFont) -> None:
    text = ImageText.Text("A V\nAV AV", font)
    xy = (90, 15)
    assert text.get_bbox(xy, anchor="ra", align="justify") == text.get_bbox(xy, anchor="ra")
    actual = Image.new("L", (100, 80))
    expected = actual.copy()
    ImageDraw.Draw(actual).text(xy, text, 255, anchor="ra", align="justify")
    draw = ImageDraw.Draw(expected)
    draw.text((xy[0] - font.getlength("AV AV"), xy[1]), "A", 255, font)
    draw.text(xy, "V", 255, font, anchor="ra")
    draw.text((xy[0], xy[1] + font.getbbox("A")[3] + text.spacing), "AV AV", 255, font, anchor="ra")
    assert actual.tobytes() == expected.tobytes()

    vertical = ImageText.Text("A\nV", font, direction="ttb")
    a = font.getbbox("A", direction="ttb")
    v = font.getbbox("V", direction="ttb")
    step = font.getbbox("A")[3] + vertical.spacing
    assert vertical.get_bbox() == (min(a[0], v[0] + step), min(a[1], v[1]), max(a[2], v[2] + step), max(a[3], v[3]))


@pytest.mark.parametrize("mode", ["1", "P", "I", "F"])
def test_imagetext_uses_binary_masks_in_noncoverage_modes(font: ImageFont.TrueTypeFont, mode: str) -> None:
    image = Image.new(mode, (40, 40))
    ImageDraw.Draw(image).text((3.5, 2.25), ImageText.Text("AV", font, mode=mode), 1)
    assert image.getbbox() is not None


def test_imagetext_wrap_preserves_style_and_overflow() -> None:
    text = ImageText.Text(b"alpha beta gamma", spacing=2)
    text.stroke(1, "blue")
    remainder = text.wrap(42, 21)
    assert text.text == b"alpha\nbeta"
    assert remainder is not None
    assert remainder.text == b" gamma"
    assert (remainder.font, remainder.spacing, remainder.stroke_width, remainder.stroke_fill) == (text.font, 2, 1, "blue")

    text = ImageText.Text(" A\n\n B  C")
    assert text.wrap(60) is None
    assert text.text == " A\n\n B  C"
    with pytest.raises(ValueError, match="Word does not fit"):
        ImageText.Text("alpha").wrap(39)


def test_imagetext_wrap_scales_outline_fonts(font: ImageFont.TrueTypeFont) -> None:
    text = ImageText.Text("AV", font)
    with pytest.raises(ValueError, match="could not be scaled"):
        text.wrap(13, 50, ("shrink", 19))
    assert text.text == "AV"
    assert text.font is font

    assert text.wrap(13, 50, "shrink") is None
    small_font = text.font
    assert isinstance(small_font, ImageFont.TrueTypeFont)
    assert small_font.size < font.size
    assert text.get_bbox()[2] <= 13

    assert text.wrap(25, 50, "grow") is None
    assert isinstance(text.font, ImageFont.TrueTypeFont)
    assert text.font.size > small_font.size
    assert text.get_bbox()[2] <= 25
    assert text.font.font_variant(size=text.font.size + 1).getbbox("AV")[2] > 25


def test_truetype_paths_streams_metrics_and_variants(font_data: bytes, tmp_path: Path) -> None:
    path = tmp_path / "font.ttf"
    path.write_bytes(font_data)
    font = ImageFont.truetype(path, 20)
    reference = PILFont.truetype(BytesIO(font_data), 20)
    assert font.getname() == reference.getname() == ("Blanket Test", "Regular")
    assert font.getmetrics() == reference.getmetrics() == (16, 4)
    assert font.getlength("AV", features=["-kern"]) == pytest.approx(24)
    assert font.getlength("AV") == pytest.approx(21.6)
    assert font.getlength("AV") < font.getlength("A") + font.getlength("V")
    assert font.getlength("fi") == pytest.approx(14)
    assert font.getlength("fi", features=["-liga"]) == pytest.approx(17)
    assert font.font_variant(size=40).getlength("AV") == pytest.approx(2 * font.getlength("AV"))
    assert ImageFont.truetype(bytes(path), 20).getlength("AV") == font.getlength("AV")
    assert ImageFont.truetype(BytesIO(font_data), 20, layout_engine=ImageFont.Layout.BASIC).getlength("AV") == font.getlength("AV")


@pytest.mark.parametrize("size", [20, 40, 1000])
@pytest.mark.parametrize("text", ["A", "i", "A i\u03a9"])
def test_generated_font_public_metrics_match_pillow_without_freetype_gate(font_data: bytes, size: int, text: str) -> None:
    font = ImageFont.truetype(BytesIO(font_data), size)
    reference = PILFont.truetype(BytesIO(font_data), size, layout_engine=PILFont.Layout.BASIC)
    assert font.getname() == reference.getname()
    assert font.getmetrics() == reference.getmetrics()
    assert font.getlength(text, features=["-kern", "-liga"]) == reference.getlength(text)


@pytest.mark.parametrize("format", ["PNG", "GIF", "WEBP"])
def test_drawn_sequence_interchange_preserves_frames_positions_and_metadata(font_data: bytes, format: str) -> None:
    frames = [Image.new("RGBA", (64, 32), (i * 60, 30, 40, 255)) for i in range(3)]
    source = Image.decode(frames[0].encode("PNG", save_all=True, append_images=frames[1:]))
    source.seek(1)
    draw = ImageDraw.Draw(source)
    draw.fontmode = "1"
    draw.text((1, 1), "AVfi", font=ImageFont.truetype(BytesIO(font_data), 20), fill="white")
    snapshots = ImageSequence.all_frames(source)
    assert source.tell() == 1
    assert snapshots[1].tobytes() != frames[1].tobytes()
    extra = Image.new("RGBA", source.size, "blue")
    durations = [20, 40, 60, 80]
    exif = Image.Exif()
    exif[270] = "Generated font animation"
    metadata = {"exif": exif.tobytes(), "icc_profile": b"test ICC profile"} if format != "GIF" else {}
    data = source.encode(format, save_all=True, append_images=[extra], duration=durations, loop=2, **({"lossless": True} if format == "WEBP" else {}), **metadata)
    assert source.tell() == 1
    assert source.tobytes() == snapshots[1].tobytes()
    for module in (Image, PILImage):
        decoded = module.open(BytesIO(data))
        assert decoded.n_frames == 4
        assert decoded.info["loop"] == 2
        for i, frame in enumerate([*snapshots, extra]):
            decoded.seek(i)
            decoded.load()
            assert decoded.convert("RGBA").tobytes() == frame.tobytes()
            assert decoded.info["duration"] == durations[i]
            if metadata:
                assert decoded.getexif()[270] == "Generated font animation"
                assert decoded.info["icc_profile"] == metadata["icc_profile"]
        decoded.close()
    tiff = snapshots[1].encode("TIFF", exif=exif, icc_profile=b"test ICC profile")
    for module in (Image, PILImage):
        with module.open(BytesIO(tiff)) as decoded:
            assert decoded.convert("RGBA").tobytes() == snapshots[1].tobytes()
            assert decoded.getexif()[270] == "Generated font animation"
            assert decoded.info["icc_profile"] == b"test ICC profile"


def test_otf_cff_loading() -> None:
    data = PILFont.load_default(size=20).font_bytes
    font = ImageFont.truetype(BytesIO(data), 20)
    assert font.getname() == ("Aileron", "Regular")
    assert any(bytes(font.getmask("Hello")))
    assert font.getlength("Hello") > 0


def test_cached_outline_layout_matches_fresh_fonts(font_data: bytes) -> None:
    from blanket._blanket import NativeFont

    shared = NativeFont(font_data, 0)
    for text in ("AVfi ", "AאבV", "سلام", "क\u0301", "", "\U0010ffff"):
        for direction in (None, "ltr", "rtl", "ttb"):
            for features in ([], ["-kern"], ["-liga"], ["kern", "-kern"], ["-kern", "kern"]):
                for size, start, language in ((20, (0, 0), None), (31, (0.5, 0.75), "ar"), (20, (0, 0), None)):
                    fresh = NativeFont(font_data, 0)
                    for render, advance_only in ((False, True), (False, False), (True, False)):
                        args = (text, size, direction, features, language, render, start, advance_only)
                        assert shared.layout(*args) == fresh.layout(*args)

    expected = shared.layout("AVfi", 20, None, [], None, True, (0.25, 0.5))
    for i in range(300):
        shared.layout(f"AVfi{i}", 20, None, [], None, False, (0, 0))
    assert shared.layout("AVfi", 20, None, [], None, True, (0.25, 0.5)) == expected


def test_font_collection_face_selection(font_data: bytes) -> None:
    collection = _font_collection(font_data, font_data)
    for index in (0, 1):
        font = ImageFont.truetype(BytesIO(collection), 20, index=index)
        assert font.getname() == ("Blanket Test", "Regular")
        assert any(bytes(font.getmask("AV")))
    assert_raises(OSError, lambda: ImageFont.truetype(BytesIO(collection), index=2))


def _font_collection(*fonts: bytes) -> bytes:
    offset = 12 + 4 * len(fonts)
    offsets = []
    payload = bytearray()
    for font in fonts:
        offsets.append(offset)
        face = bytearray(font)
        count = struct.unpack_from(">H", face, 4)[0]
        for entry in range(count):
            position = 12 + 16 * entry + 8
            table_offset = struct.unpack_from(">I", face, position)[0]
            struct.pack_into(">I", face, position, table_offset + offset)
        payload.extend(face)
        offset += len(face)
    return b"ttcf" + struct.pack(f">II{len(fonts)}I", 0x10000, len(fonts), *offsets) + payload


def test_bitmap_strike_in_cff_collection() -> None:
    outline_data = PILFont.load_default(size=20).font_bytes
    count = struct.unpack_from(">H", outline_data, 4)[0]
    tables = {}
    for entry in range(count):
        tag, _, offset, length = struct.unpack_from(">4sIII", outline_data, 12 + 16 * entry)
        tables[tag] = outline_data[offset : offset + length]
    glyph_count = struct.unpack_from(">H", tables[b"maxp"], 4)[0]
    tables.update(_bitmap_tables(0, glyph_count - 1, 1, 1, b"\xa0\x40"))
    collection = _font_collection(outline_data, _sfnt(tables, b"OTTO"))
    outline = ImageFont.truetype(BytesIO(collection), 20, index=0)
    bitmap = outline.font_variant(index=1)
    assert bitmap.getbbox("A", anchor="ls") == (-1, -3, ceil(outline.getlength("A")), -1)
    assert bytes(bitmap.getmask("A"))[:3] == bytes([255, 0, 255])
    assert bytes(bitmap.font_variant(size=21).getmask("A")) == bytes(outline.font_variant(size=21).getmask("A"))


@pytest.mark.parametrize(("text", "direction"), [("éΩЖ😀", None), ("אב", "rtl"), ("سلام", "rtl"), ("क", None), ("AאבV", "ltr"), ("AV", "ttb")])
def test_unicode_layout_and_bounds(font: ImageFont.TrueTypeFont, text: str, direction: str | None) -> None:
    assert font.getlength(text, direction=direction) > 0
    mask, offset = font.getmask2(text, direction=direction)
    box = font.getbbox(text, direction=direction)
    assert offset == box[:2]
    assert mask.size == (box[2] - box[0], box[3] - box[1])
    assert len(bytes(mask)) == mask.size[0] * mask.size[1]
    assert any(bytes(mask))


@pytest.mark.parametrize("text", ["é", "Ω", "Ж", "א", "س", "क", "😀"])
def test_unicode_uses_mapped_glyphs(font: ImageFont.TrueTypeFont, text: str) -> None:
    assert bytes(font.getmask(text)) != bytes(font.getmask("\U0010ffff"))


@pytest.mark.parametrize(("text", "direction", "visual"), [("אב", "rtl", "בא"), ("אב", None, "בא"), ("AאבV", "ltr", "AבאV")])
def test_bidirectional_visual_order(font: ImageFont.TrueTypeFont, text: str, direction: str | None, visual: str) -> None:
    actual = Image.new("L", (80, 30))
    expected = Image.new("L", actual.size)
    ImageDraw.Draw(actual).text((0, 0), text, font=font, direction=direction, fill=255)
    draw = ImageDraw.Draw(expected)
    for i, char in enumerate(visual):
        draw.text((i * 12, 0), char, font=font, fill=255)
    assert actual.tobytes() == expected.tobytes()


@pytest.mark.parametrize("anchor", ["la", "lt", "lm", "ls", "lb", "ld", "ma", "mm", "rs", "rd"])
def test_horizontal_anchors(font: ImageFont.TrueTypeFont, anchor: str) -> None:
    text = "AV"
    box = font.getbbox(text, anchor=anchor)
    mask, offset = font.getmask2(text, anchor=anchor)
    assert offset == box[:2]
    assert mask.size == (box[2] - box[0], box[3] - box[1])
    if anchor[1] == "t":
        assert box[1] == 0
    if anchor[1] == "b":
        assert box[3] == 0
    if anchor[1] == "s":
        assert box[1] < 0
        assert box[3] == 0


@pytest.mark.parametrize("anchor", ["lt", "mt", "rt", "st", "lm", "mb", "rb"])
def test_vertical_anchors(font: ImageFont.TrueTypeFont, anchor: str) -> None:
    box = font.getbbox("AV", anchor=anchor, direction="ttb")
    mask, offset = font.getmask2("AV", anchor=anchor, direction="ttb")
    assert offset == box[:2]
    assert mask.size == (box[2] - box[0], box[3] - box[1])
    assert mask.size[1] > mask.size[0]


@pytest.mark.parametrize("mode", ["1", "L", "LA", "RGB", "RGBA", "CMYK", "HSV", "YCbCr", "LAB", "I", "I;16", "I;16L", "I;16B", "F", "P", "PA"])
def test_native_font_drawing_modes(font: ImageFont.TrueTypeFont, mode: str) -> None:
    image = Image.new(mode, (80, 60))
    draw = ImageDraw.Draw(image)
    draw.fontmode = "1"
    draw.text((3, 2), "AV", font=font, fill=1 if mode in ("1", "I", "I;16", "I;16L", "I;16B", "F", "P", "PA") else "white", stroke_width=1)
    assert any(image.tobytes())


def test_antialiasing_stroke_fractional_origin_and_multiline(font: ImageFont.TrueTypeFont) -> None:
    mask, offset = font.getmask2("AV", start=(0.5, 0.75))
    assert any(0 < value < 255 for value in bytes(mask))
    binary = font.getmask("AV", mode="1")
    assert set(bytes(binary)) <= {0, 255}
    stroked, stroked_offset = font.getmask2("AV", start=(0.5, 0.75), stroke_width=2)
    assert stroked.size == (mask.size[0] + 4, mask.size[1] + 4)
    assert stroked_offset == (offset[0] - 2, offset[1] - 2)
    assert sum(bytes(stroked)) > sum(bytes(mask))
    for align in ("left", "center", "right"):
        image = Image.new("L", (100, 100))
        draw = ImageDraw.Draw(image)
        draw.font = font
        draw.multiline_text((50.5, 40.75), "AV\nA", anchor="mm", align=align, fill=100, stroke_width=2, stroke_fill=255)
        box = draw.multiline_textbbox((50.5, 40.75), "AV\nA", anchor="mm", align=align, stroke_width=2)
        ink = image.getbbox()
        assert ink is not None
        assert floor(box[0]) <= ink[0] < ink[2] <= ceil(box[2]) + 1
        assert floor(box[1]) <= ink[1] < ink[3] <= ceil(box[3]) + 1


def test_default_font_public_api_and_no_pillow_import() -> None:
    import subprocess
    import sys

    font = ImageFont.load_default()
    assert isinstance(font, ImageFont.ImageFont)
    assert font.getmetrics() == (8, 0)
    assert font.getlength("Hello") == 40
    assert font.getbbox("Hello") == (0, 0, 40, 8)
    assert ImageFont.load_default(14).getmetrics() == (16, 0)
    image = Image.new("L", (60, 20))
    ImageDraw.Draw(image).text((0, 0), "Hello", font=font, fill=255)
    implicit = Image.new("L", image.size)
    ImageDraw.Draw(implicit).text((0, 0), "Hello", fill=255)
    assert image.tobytes() == implicit.tobytes()
    subprocess.run([sys.executable, "-c", "import sys; from blanket import ImageFont; ImageFont.load_default().getmask('abc'); assert 'PIL' not in sys.modules"], check=True)


@pytest.mark.parametrize("size", [7, 14])
def test_default_font_repeated_and_fallback_glyphs(size: int) -> None:
    font = ImageFont.load_default(size)
    text = "aA\u00df\u03a9" * 10
    actual = font.getmask(text)
    expected = Image.new("L", actual.size)
    for position, char in enumerate("aA??" * 10):
        glyph = font.getmask(char)
        expected.paste(Image.frombytes("L", glyph.size, bytes(glyph)), (position * 8 * ((size + 7) // 8), 0))
    assert bytes(actual) == expected.tobytes()


@pytest.mark.parametrize("text", ["", " "])
def test_empty_and_whitespace(font: ImageFont.TrueTypeFont, text: str) -> None:
    for direction in (None, "ttb"):
        mask, offset = font.getmask2(text, direction=direction, stroke_width=2)
        box = font.getbbox(text, direction=direction, stroke_width=2)
        assert offset == box[:2]
        assert mask.size == (box[2] - box[0], box[3] - box[1])
        assert not any(bytes(mask))
        image = Image.new("L", (20, 20))
        ImageDraw.Draw(image).text((0, 0), text, font=font, fill=255, direction=direction, stroke_width=2)
        assert not any(image.tobytes())


@pytest.mark.parametrize("size", [0, -1, float("nan"), float("inf"), 1_000_001])
def test_invalid_sizes(font_data: bytes, size: float) -> None:
    assert_raises(ValueError, lambda: ImageFont.truetype(BytesIO(font_data), size))


def test_invalid_options_and_input(font: ImageFont.TrueTypeFont, font_data: bytes, monkeypatch: pytest.MonkeyPatch) -> None:
    assert_raises(OSError, lambda: ImageFont.truetype(BytesIO(b"invalid")))
    assert_raises(OSError, lambda: ImageFont.truetype(BytesIO(font_data), index=1))
    for kwargs in ({"direction": "bad"}, {"features": ["invalid-feature-name"]}, {"anchor": "zz"}, {"stroke_width": -1}, {"stroke_width": float("nan")}):
        assert_raises(ValueError, lambda: font.getbbox("A", **kwargs))
    assert_raises(ValueError, lambda: font.getbbox("A", anchor="la", direction="ttb"))
    assert_raises(ValueError, lambda: font.getmask("A", mode="RGBA"))
    assert_raises(ValueError, lambda: font.getmask2("A", start=(float("nan"), 0)))
    assert_raises(ValueError, lambda: font.getlength("A\nV"))
    assert_raises(ValueError, lambda: ImageFont.truetype(BytesIO(font_data), encoding="symb"))
    assert_raises(ValueError, lambda: ImageFont.truetype(BytesIO(font_data), index=-1))
    monkeypatch.setattr(ImageFont, "MAX_STRING_LENGTH", 2)
    assert_raises(ValueError, lambda: font.getlength("AVA"))
    assert font.getlength(b"AV") == font.getlength("AV")


def test_font_shared_between_threads(font: ImageFont.TrueTypeFont) -> None:
    texts = ["AV", "fi", "éΩЖ", "אב"]

    def render(text: str) -> bytes:
        return bytes(font.getmask(text))

    expected = [render(text) for text in texts]
    with ThreadPoolExecutor(max_workers=4) as executor:
        assert list(executor.map(render, texts)) == expected


@pytest.mark.parametrize("text", ["AVfi" * 20, "AאבV ΩЖ", "سلام", "", "   "])
@pytest.mark.parametrize("direction", [None, "ltr", "rtl", "ttb"])
def test_advance_only_matches_full_layout(font: ImageFont.TrueTypeFont, text: str, direction: str | None) -> None:
    for features in ([], ["-kern", "-liga"]):
        advance, _, _ = font._layout(text, direction, features, None, True)
        assert font.getlength(text, direction=direction, features=features) == advance


@pytest.mark.parametrize("suffix", [".png", ".gif", ".pbm"])
@pytest.mark.parametrize(("cache_pixels", "crop_count"), [(0, 41), (6, 2), (1024 * 1024, 2)])
def test_load_bitmap_font(tmp_path: Path, suffix: str, cache_pixels: int, crop_count: int, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "font.pil"
    glyphs = [(0,) * 10 for _ in range(256)]
    glyphs[ord("A")] = (4, 0, 0, 0, 3, 2, 0, 0, 3, 2)
    glyphs[ord(" ")] = (2, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    path.write_bytes(b"PILfont\n; test font\nDATA\n" + b"".join(struct.pack(">10h", *glyph) for glyph in glyphs))
    atlas = PILImage.frombytes("1", (3, 2), bytes([0xA0, 0xE0]))
    atlas.save(path.with_suffix(suffix))
    font = ImageFont.load(path)
    reference = PILFont.load(path)
    assert_raises(ValueError, lambda: font.getlength("A", direction="rtl"), match="left-to-right")
    with monkeypatch.context() as context:
        context.setattr(ImageFont, "_MAX_MASK_PIXELS", 1)
        assert_raises(ValueError, lambda: font.getmask("A"), match="too large")
    assert font.getlength("A A") == reference.getlength("A A")
    assert font.getbbox("A A") == reference.getbbox("A A")
    assert bytes(font.getmask("A A")) == bytes(reference.getmask("A A"))
    image = Image.new("L", (20, 10))
    ImageDraw.Draw(image).text((1, 1), "A A", font=font, fill=255)
    assert any(image.tobytes())
    assert_raises(UnicodeEncodeError, lambda: font.getlength("Ω"))
    crops = []
    crop = Image.Image.crop

    def track_crop(image: Image.Image, box: tuple[int, int, int, int]) -> Image.Image:
        crops.append(box)
        return crop(image, box)

    monkeypatch.setattr(Image.Image, "crop", track_crop)
    monkeypatch.setattr(ImageFont, "_MAX_GLYPH_CACHE_PIXELS", cache_pixels)
    text = "A A" * 20
    assert bytes(font.getmask(text)) == bytes(reference.getmask(text))
    assert len(crops) == crop_count
    font._atlas.paste(0, (0, 0, 3, 2))
    assert not any(bytes(font.getmask(text)))


def test_corrupt_bitmap_font(tmp_path: Path) -> None:
    path = tmp_path / "font.pil"
    for data in (b"invalid", b"PILfont\n", b"PILfont\nDATA\n123"):
        path.write_bytes(data)
        assert_raises(OSError, lambda: ImageFont.load(path))


@pytest.mark.parametrize("atlas", [None, b"P4\n1 1\n\0"])
def test_bitmap_font_rejects_missing_atlas_and_invalid_glyphs(tmp_path: Path, atlas: bytes | None) -> None:
    path = tmp_path / "invalid.pil"
    path.write_bytes(b"PILfont\nDATA\n" + struct.pack(">10h", 1, 0, 0, 0, 2, 2, 0, 0, 2, 2) * 256)
    if atlas is not None:
        path.with_suffix(".pbm").write_bytes(atlas)
    assert_raises(OSError, lambda: ImageFont.load(path), match=r"atlas not found|glyph bounds")


@pytest.mark.parametrize("data", [b"P1\n", b"P4\n", b"P4\n1 1 1\n", b"P4\na b\n", b"P4\n0 1\n", b"P4\n1 1\n"])
def test_invalid_pbm_font_atlas(data: bytes) -> None:
    assert_raises(OSError, lambda: ImageFont._load_pbm(BytesIO(data)), match="PBM")


@pytest.mark.parametrize("bounds", [(0, 0, 3, 2), (-1, -1, 2, 1), (1, 2, 4, 4)])
def test_pillow_compiled_bitmap_font(tmp_path: Path, bounds: tuple[int, int, int, int]) -> None:
    path = tmp_path / "compiled.pil"
    compiled = FontFile()
    atlas = PILImage.frombytes("1", (3, 2), bytes([0xA0, 0xE0]))
    compiled.glyph[ord("A")] = ((4, 0), bounds, (0, 0, 3, 2), atlas)
    compiled.save(path)
    font = ImageFont.load(path)
    reference = PILFont.load(path)
    assert font.getbbox("AA") == reference.getbbox("AA")
    assert bytes(font.getmask("AA")) == bytes(reference.getmask("AA"))
