from __future__ import annotations

import struct
import zlib
from io import BytesIO

import pytest
from helpers import assert_raises, image_buffer, png_chunk

from blanket import Image, ImageOps, PngImagePlugin
from blanket._exif import _orientation, _png_metadata, read_metadata, read_tiff_metadata, transpose_metadata
from blanket._resolution import parse_resolution


@pytest.mark.parametrize("kind", [b"tEXt", b"zTXt", b"iTXt", b"iCCP", b"eXIf"])
def test_png_metadata_ignores_chunks_after_iend(kind: bytes) -> None:
    output = image_buffer(Image.new("L", (1, 1)), "PNG")
    payload = {b"tEXt": b"key\0value", b"zTXt": b"key\0\0" + zlib.compress(b"value"), b"iTXt": b"key\0\1\0\0\0" + zlib.compress(b"value"), b"iCCP": b"key\0\0" + zlib.compress(b"value"), b"eXIf": b"II*\0\x08\0\0\0" + bytes(6)}[kind]
    data = output.getvalue() + png_chunk(kind, payload)
    assert read_metadata(data, "PNG") == {}
    assert Image.open(BytesIO(data)).info == {}


@pytest.mark.parametrize("kind", [b"tEXt", b"zTXt", b"iTXt", b"iCCP", b"eXIf"])
@pytest.mark.parametrize("repeated", [False, True])
def test_png_metadata_has_a_cumulative_budget(monkeypatch, kind: bytes, repeated: bool) -> None:
    monkeypatch.setattr("blanket._exif._MAX_PNG_METADATA_BYTES", 100)
    output = image_buffer(Image.new("L", (1, 1)), "PNG")
    chunks = []
    for i in range(10):
        key = b"key" if repeated else f"key{i}".encode()
        value = bytes([65 + i]) * 40
        payload = {b"tEXt": key + b"\0" + value, b"zTXt": key + b"\0\0" + zlib.compress(value), b"iTXt": key + b"\0\1\0\0\0" + zlib.compress(value), b"iCCP": key + b"\0\0" + zlib.compress(value), b"eXIf": value}[kind]
        chunks.append(png_chunk(kind, payload))
    data = output.getvalue()
    data = data[:33] + b"".join(chunks) + data[33:]
    info = read_metadata(data, "PNG")
    assert info
    assert sum(len(value) for value in info.values()) <= 100
    assert all(b"C" not in value if isinstance(value, bytes) else "C" not in value for value in info.values())


@pytest.mark.parametrize("key", ["", "k" * 80, "a\0b", "\u4e2d"])
def test_png_save_skips_info_keys_that_are_not_keywords(key: str) -> None:
    image = Image.new("L", (1, 1))
    image.info.update({key: "value", "Title": "kept"})
    assert Image.open(image_buffer(image, "PNG")).info == {"Title": "kept"}


@pytest.mark.parametrize(("mode", "key"), [("L", 0), ("RGB", (0, 0, 0))])
def test_png_full_text_budget_preserves_rendering_chunks(monkeypatch, mode, key):
    text = b"Title\0example"
    monkeypatch.setattr("blanket._exif._MAX_PNG_METADATA_BYTES", len(text))
    data = Image.new(mode, (1, 1)).encode("PNG", transparency=key, cicp=(9, 16, 0, 1))
    data = data[:33] + png_chunk(b"tEXt", text) + png_chunk(b"tEXt", b"more\0text") + data[33:]
    info = Image.inspect(BytesIO(data)).info
    assert info["Title"] == "example" and "more" not in info
    assert info["transparency"] == key
    assert info["cicp"] == (9, 16, 0, 1)
    assert Image.decode(data).convert("RGBA").getpixel((0, 0)) == (0, 0, 0, 0)


@pytest.mark.parametrize("kind", [b"zTXt", b"iTXt", b"iCCP"])
def test_png_metadata_retains_per_chunk_expansion_limit(kind: bytes) -> None:
    raw = zlib.compress(b"x" * (1024 * 1024 + 1))
    prefix = b"key\0\1\0\0\0" if kind == b"iTXt" else b"key\0\0"
    info = {}
    assert _png_metadata(info, kind, prefix + raw) == 0
    assert info == {}


@pytest.mark.parametrize(
    ("data", "format"),
    [
        (b"\xff\xd8\xff\xff", "JPEG"),
        (b"\xff\xd8\xff\xff\xff\xff", "JPEG"),
        (b"\xff\xd8\xff\xff\xe1\0", "JPEG"),
        (b"\xff\xd8\xff\xff\xd9\0", "JPEG"),
        (b"\xff\xd8\xff\x01\xff", "JPEG"),
        (b"\xff\xd8\xff\xd0\xff\xe1\0", "JPEG"),
        (b"\xff\xd8\xff\xe1\0\x01", "JPEG"),
        (b"\xff\xd8\xff\xe1\0\x10", "JPEG"),
        (b"\x89PNG\r\n\x1a\n\0\0\0\x20tEXt" + bytes(4), "PNG"),
        (b"\0\0\0\x0cJXL \r\n\x87\n\0\0\0\x01xml ", "JXL"),
        (b"\0\0\0\x0cJXL \r\n\x87\n\0\0\0\x04xml ", "JXL"),
        (b"RIFF\0\0\0\0WEBPEXIF\xff\xff\xff\xff", "WEBP"),
    ],
)
def test_truncated_metadata_containers(data: bytes, format: str) -> None:
    assert read_metadata(data, format) == {}


@pytest.mark.parametrize("tag", [34665, 34853])
def test_unread_malformed_exif_pointer_survives_edits(tag: int) -> None:
    image = Image.new("L", (2, 2))
    image.info["exif"] = b"Exif\0\0II*\0" + struct.pack("<IHHHIIHHIII", 8, 2, 274, 3, 1, 6, tag, 4, 1, 60000, 0)
    exif = image.getexif()
    for result in (image.copy(), image.resize((1, 1)), image.convert("RGB"), Image.open(image_buffer(image, "PNG"))):
        assert result.getexif()[274] == 6
    exif[274] = 1
    assert dict(image.copy().getexif()) == {274: 1, tag: 60000}
    exif.hide_offsets()
    assert tag not in exif


def test_jxl_extended_and_final_metadata_boxes() -> None:
    signature = b"\0\0\0\x0cJXL \r\n\x87\n"
    extended = struct.pack(">I4sQ", 1, b"xml ", 19) + b"xmp"
    assert read_metadata(signature + extended, "JXL") == {"xmp": b"xmp"}
    assert read_metadata(signature + struct.pack(">I4s", 0, b"xml ") + b"xmp", "JXL") == {"xmp": b"xmp"}


@pytest.mark.parametrize(("kind", "payload"), [(b"tEXt", b"\0value"), (b"zTXt", b"key\0\x01data"), (b"iTXt", b"key\0\x02\0\0\0data")])
def test_invalid_png_text_fields(kind: bytes, payload: bytes) -> None:
    info = {}
    _png_metadata(info, kind, payload)
    assert info == {}


@pytest.mark.parametrize(("lang", "tkey"), [("en\0US", "Title"), ("en", "Tit\0le")])
@pytest.mark.parametrize("compressed", [False, True])
def test_png_international_text_rejects_embedded_field_separators(lang, tkey, compressed):
    metadata = PngImagePlugin.PngInfo()
    with pytest.raises(ValueError, match="null"):
        metadata.add_itxt("Title", "caption", lang=lang, tkey=tkey, zip=compressed)
    assert metadata.chunks == []


def test_exif_entries_sharing_storage_have_a_decoded_budget() -> None:
    count, size = 200, 50000
    entries = b"".join(struct.pack("<HHII", 0xC000 + i, 7, size, 10 + count * 12 + 4) for i in range(count))
    exif = Image.Exif()
    exif.load(b"II*\0" + struct.pack("<IH", 8, count) + entries + bytes(4 + size))
    assert 1 <= sum(len(value) for value in exif.values() if isinstance(value, bytes)) // size <= 3


def test_split_xmp_orientation_is_removed_after_transpose():
    image = Image.new("L", (2, 1))
    image.info["xmp"] = (b"prefix tiff:Orient", b'ation="6" suffix')
    result = ImageOps.exif_transpose(image)
    assert result.size == (1, 2)
    assert b"".join(result.info["xmp"]) == b"prefix  suffix"
    assert ImageOps.exif_transpose(result).size == result.size
    assert image.info["xmp"][0] == b"prefix tiff:Orient"


def test_malformed_thumbnail_directory_keeps_primary_exif() -> None:
    exif = Image.Exif()
    exif.load(b"II*\0" + struct.pack("<IHHHIII", 8, 1, 274, 3, 1, 6, 60000))
    assert dict(exif) == {274: 6}
    assert exif.thumbnail is None
    reloaded = Image.Exif()
    reloaded.load(exif.tobytes())
    assert dict(reloaded) == {274: 6}


def test_raw_exif_profile_and_xmp_orientation() -> None:
    exif = Image.Exif()
    exif.load(b"")
    exif[274] = 6
    image = Image.new("L", (2, 1))
    image.info["Raw profile type exif"] = exif.tobytes().hex()
    assert image.getexif()[274] == 6
    assert ImageOps.exif_transpose(image).size == (1, 2)
    for value in ("invalid hex", b"", (b"<tiff:Orientation>6</tiff:Orientation>",)):
        info = {"Raw profile type exif": "invalid hex", "xmp": value}
        orientation, _ = transpose_metadata(info)
        assert orientation == (6 if isinstance(value, tuple) else 1)


@pytest.mark.parametrize("raw", [b"II\0\0\x08\0\0\0\0\0\0\0\0\0", b"II*\0\x08\0\0\0\x01\0\0\0\0\0"])
def test_orientation_ignores_invalid_tiff_headers(raw: bytes) -> None:
    assert transpose_metadata({"exif": raw}) == (1, {"exif": raw})


@pytest.mark.parametrize("endian", ["<", ">"])
@pytest.mark.parametrize("prefix", [b"", b"Exif\0\0"])
@pytest.mark.parametrize("kind", [3, 4])
def test_orientation_removal_preserves_external_offsets(endian: str, prefix: bytes, kind: int) -> None:
    header = (b"II" if endian == "<" else b"MM") + struct.pack(endian + "HIH", 42, 8, 2)
    value = struct.pack(endian + ("H2x" if kind == 3 else "I"), 6)
    entry = struct.pack(endian + "HHI", 274, kind, 1) + value
    software = struct.pack(endian + "HHII", 305, 2, 9, 38)
    raw = prefix + header + entry + software + bytes(4) + b"software\0"
    orientation, cleaned = _orientation(raw)
    assert orientation == 6 and len(cleaned) == len(raw)
    assert cleaned[len(prefix) + 38 :] == b"software\0"
    exif = Image.Exif()
    exif.load(cleaned)
    assert dict(exif) == {305: "software"}
    for length in range(len(prefix) + 38):
        truncated = raw[:length]
        assert _orientation(truncated) == (None, truncated)


@pytest.mark.parametrize("format", ["PNG", "JPEG", "BMP"])
def test_resolution_ignores_truncated_density_records(format: str) -> None:
    if format == "PNG":
        data = b"\x89PNG\r\n\x1a\n" + png_chunk(b"pHYs", struct.pack(">IIB", 10000, 5000, 1))
    elif format == "JPEG":
        data = b"\xff\xd8\xff\xe0\0\x10JFIF\0\x01\x01\x01" + struct.pack(">HH", 254, 127) + bytes(2)
    else:
        data = bytes(14) + struct.pack("<I", 40) + bytes(20) + struct.pack("<ii", 10000, 5000)
    assert parse_resolution(data, format, {}, "error").dpi == pytest.approx((254, 127))
    for length in range(len(data)):
        assert parse_resolution(data[:length], format, {}, "error").dpi is None


@pytest.mark.parametrize(("format", "options"), [("GIF", {"exif": b""}), ("JPEG", {"pnginfo": None})])
def test_metadata_options_reject_unsupported_containers(format: str, options: dict) -> None:
    assert_raises(TypeError, lambda: Image.new("RGB", (1, 1)).save(BytesIO(), format, **options))


def test_exif_mapping_stream_loading_and_signed_rationals() -> None:
    exif = Image.Exif()
    exif[274] = 1
    del exif[274]
    assert list(exif) == []
    exif[65000] = -0.5
    exif[65001] = b"opaque"
    data = exif.tobytes()[6:]
    loaded = Image.Exif()
    loaded.load_from_fp(BytesIO(data))
    assert loaded[65000] == -0.5
    loaded.load_from_fp(BytesIO(data), int.from_bytes(data[4:8], "big"))
    assert loaded[65000] == -0.5


@pytest.mark.parametrize("unit", [2, 3])
@pytest.mark.parametrize("xres,yres", [("bad", 72), (72, "bad"), ((72, 73), 72), (72, (72, 73))])
def test_tiff_ignores_invalid_resolution_values(unit: int, xres: object, yres: object) -> None:
    exif = Image.Exif()
    exif[282], exif[283], exif[296] = xres, yres, unit
    info = next(read_tiff_metadata(exif.tobytes()[6:], 1))
    assert "dpi" not in info
    assert "exif" in info


@pytest.mark.parametrize("resolution", [(), (72, 1, 2)])
def test_jpeg_invalid_resolution_count_uses_default_dpi(resolution: tuple[int, ...]) -> None:
    exif = Image.Exif()
    exif[282], exif[296] = resolution, 2
    payload = exif.tobytes()
    data = b"\xff\xd8\xff\xe1" + struct.pack(">H", len(payload) + 2) + payload + b"\xff\xd9"
    assert read_metadata(data, "JPEG")["dpi"] == (72, 72)


@pytest.mark.parametrize(("kind", "length", "field", "expected"), [(0, 1, 0, {}), (7, 10, 1000, {})])
def test_exif_unknown_types_and_truncated_values(kind, length, field, expected) -> None:
    raw = b"II*\0\x08\0\0\0" + struct.pack("<HHHII", 1, 65000, kind, length, field) + bytes(4)
    exif = Image.Exif()
    exif.load(raw)
    assert dict(exif) == expected


@pytest.mark.parametrize("tag", [330, 34665, 34853])
def test_malformed_tiff_pointer_keeps_page_metadata(tag: int) -> None:
    entries = [(282, 5, 1, 78), (283, 5, 1, 78), (296, 3, 1, 2), (700, 1, 4, int.from_bytes(b"<x/>", "little")), (tag, 4, 1, 60000)]
    entries = sorted(entries)
    data = b"II*\0" + struct.pack("<IH", 8, len(entries)) + b"".join(struct.pack("<HHII", *entry) for entry in entries) + bytes(4)
    info = next(read_tiff_metadata(data.ljust(78, b"\0") + struct.pack("<II", 300, 1), 1))
    assert info["dpi"] == (300, 300)
    assert info["xmp"] == b"<x/>"
    exif = Image.Exif()
    exif.load(info["exif"])
    assert exif[282] == 300 and tag not in exif


def test_exif_rejects_cycles_and_excessive_tags() -> None:
    exif = Image.Exif()
    nested = {}
    nested[34665] = nested
    exif[34665] = nested
    assert_raises(ValueError, exif.tobytes, match="cyclic")
    exif = Image.Exif()
    exif.update(dict.fromkeys(range(65536), 0))
    assert_raises(ValueError, exif.tobytes, match="too many")


def test_reading_absent_exif_does_not_add_metadata() -> None:
    image = Image.new("L", (1, 1))
    assert not image.getexif()
    assert image.copy().info == {}
    image.info["exif"] = b""
    assert image.copy().info == {"exif": b""}


@pytest.mark.parametrize("options", [{"append_images": 1}, {"default_image": 1}, {"default_image": True}, {"duration": "20"}])
def test_sequence_control_types(options: dict) -> None:
    assert_raises((TypeError, ValueError), lambda: Image.new("RGB", (1, 1)).save(BytesIO(), "PNG", save_all=True, **options))


def test_new_nested_exif_directories_are_saved() -> None:
    image = Image.new("L", (1, 1))
    exif = image.getexif()
    exif.get_ifd(34853)[1] = "N"
    exif.get_ifd(40965)[1] = "R98"
    saved = image.copy().getexif()
    assert saved.get_ifd(34853) == {1: "N"}
    assert saved.get_ifd(40965) == {1: "R98"}
    del saved.get_ifd(34665)[40965]
    reloaded = Image.Exif()
    reloaded.load(saved.tobytes())
    assert reloaded.get_ifd(34665) == {}
    del exif.get_ifd(34853)[1]
    saved = image.copy().getexif()
    del saved[34665]
    assert saved.get_ifd(40965) == {}
    assert dict(saved) == {}


def test_sequence_rejects_unsupported_mode() -> None:
    assert_raises(OSError, lambda: Image.new("HSV", (1, 1)).save(BytesIO(), "PNG", save_all=True), match="cannot write mode HSV")
    assert_raises(ValueError, lambda: Image.frombytes("L", (1, 1), b"\x01\0", bit_depth=16).save(BytesIO(), "GIF", save_all=True), match="high-bit-depth")


@pytest.mark.parametrize("value", [b"after", b"after\0", "after"])
def test_exif_ascii_tags_accept_bytes(value: bytes | str) -> None:
    exif = Image.Exif()
    exif[305] = "before"
    exif.load(exif.tobytes())
    exif[305] = value
    exif.load(exif.tobytes())
    assert exif[305] == "after"


def test_single_frame_animation_controls() -> None:
    output = image_buffer(Image.new("RGB", (1, 1), "red"), "GIF", duration=40)
    image = Image.open(output)
    assert image.n_frames == 1
    assert image.info["duration"] == 40
