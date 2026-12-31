from __future__ import annotations

import struct
import tracemalloc
from io import BytesIO

import pytest

from blanket import Image, ImageOps
from blanket._exif import read_metadata


@pytest.mark.parametrize("extra", [0, 8, 10])
def test_webp_ignores_metadata_outside_riff(extra):
    data = Image.new("L", (1, 1)).encode("WEBP")
    size = int.from_bytes(data[4:8], "little") + extra
    data = data[:4] + size.to_bytes(4, "little") + data[8:] + b"XMP " + (4).to_bytes(4, "little") + b"text"
    assert "xmp" not in read_metadata(data, "WEBP")


def test_webp_stores_exif_without_the_jpeg_prefix() -> None:
    exif = Image.Exif()
    exif[271] = "camera"
    data = Image.new("L", (1, 1)).encode("WEBP", exif=exif)
    start = data.index(b"EXIF") + 8
    assert data[start : start + 2] in (b"II", b"MM")
    assert Image.open(BytesIO(data)).getexif()[271] == "camera"


@pytest.mark.parametrize("unit,expected", [(2, (300, 200)), (3, (762, 508))])
def test_jpeg_exif_preserves_asymmetric_resolution(unit, expected):
    exif = Image.Exif()
    exif[282], exif[283], exif[296] = 300, 200, unit
    data = Image.new("L", (1, 1)).encode("JPEG", exif=exif)
    assert read_metadata(data, "JPEG")["dpi"] == pytest.approx(expected)


def test_getexif_reads_split_xmp_orientation():
    image = Image.new("L", (2, 1))
    image.info["xmp"] = (b"prefix tiff:Orient", b'ation="6" suffix')
    assert image.getexif()[274] == 6
    assert ImageOps.exif_transpose(image).size == (1, 2)


def test_tiff_save_bounds_exif_with_shared_nested_ifds() -> None:
    levels = [struct.pack("<H", 3) + struct.pack("<HHII", 34665, 4, 1, 8 + (level + 1) * 42) * 3 + bytes(4) for level in range(12)]
    exif = b"Exif\0\0II*\0\x08\0\0\0" + b"".join(levels) + bytes(6)
    with pytest.raises(OSError, match="shared values"):
        Image.new("L", (1, 1)).save(BytesIO(), "TIFF", exif=exif)


@pytest.mark.parametrize("tag", [700, 34675])
@pytest.mark.parametrize("lazy", [False, True])
def test_tiff_ignores_profiles_with_non_byte_samples(tag: int, lazy: bool) -> None:
    pixels = b"\x05\x07" + struct.pack("<d", 1.5)
    entries = [(256, 3, 1, 2), (257, 3, 1, 1), (258, 3, 1, 8), (259, 3, 1, 1), (262, 3, 1, 1), (273, 4, 1, 8), (277, 3, 1, 1), (278, 3, 1, 1), (279, 4, 1, 2), (tag, 12, 1, 10)]
    directory = struct.pack("<H", len(entries)) + b"".join(struct.pack("<HHII", *entry) for entry in entries) + bytes(4)
    data = struct.pack("<2sHI", b"II", 42, 8 + len(pixels)) + pixels + directory
    with Image.open(BytesIO(data), lazy=lazy) as image:
        assert image.tobytes() == b"\x05\x07"
        assert "xmp" not in image.info and "icc_profile" not in image.info


def test_jpeg_photoshop_does_not_publish_truncated_resource():
    header = b"Photoshop 3.0\0"
    block = b"8BIM\x04\x04\0\0\0\0\0\x04"
    payload = header + block + b"good" + block + b"no"
    data = b"\xff\xd8\xff\xed" + (len(payload) + 2).to_bytes(2, "big") + payload + b"\xff\xd9"
    assert read_metadata(data, "JPEG")["photoshop"] == {0x0404: b"good"}


def test_jpeg_metadata_joins_exif_fragments_in_marker_order():
    exif = Image.Exif()
    exif[305] = "fragmented" * 256
    raw = exif.tobytes()
    fragments = [raw[:6] + raw[i : i + 17] for i in range(6, len(raw), 17)]
    data = b"\xff\xd8" + b"".join(b"\xff\xe1" + (len(part) + 2).to_bytes(2, "big") + part for part in fragments) + b"\xff\xd9"
    assert read_metadata(data, "JPEG")["exif"] == raw


@pytest.mark.parametrize("parts", [[(2, 3), (1, 3), (3, 3)], [(1, 3), (3, 3)], [(1, 2), (1, 2)], [(1, 2), (2, 3)], [(0, 1)]])
def test_jpeg_icc_fragments_require_a_complete_consistent_set(parts):
    data = b"\xff\xd8"
    for part, count in parts:
        payload = b"ICC_PROFILE\0" + bytes((part, count)) + bytes((part,))
        data += b"\xff\xe2" + (len(payload) + 2).to_bytes(2, "big") + payload
    info = read_metadata(data + b"\xff\xd9", "JPEG")
    if parts == [(2, 3), (1, 3), (3, 3)]:
        assert info["icc_profile"] == b"\x01\x02\x03"
    else:
        assert "icc_profile" not in info


def test_exif_transpose_reload_uses_updated_metadata() -> None:
    image = Image.new("RGB", (3, 2), "red")
    image.info["xmp"] = b'<rdf:Description tiff:Orientation="3"/>'
    assert image.getexif()[274] == 3
    result = ImageOps.exif_transpose(image)
    result._reload_exif()
    assert 274 not in result.getexif()


@pytest.mark.parametrize("format", ["JPEG", "PNG", "JXL"])
def test_metadata_skips_large_pixel_payloads(format: str) -> None:
    exif = b"Exif\0\0II*\0\x08\0\0\0\0\0"
    if format == "JPEG":
        payload = b"x" * 60000
        segment = b"\xff\xe2" + (len(payload) + 2).to_bytes(2, "big") + payload
        data = b"\xff\xd8" + segment * 32 + b"\xff\xe1" + (len(exif) + 2).to_bytes(2, "big") + exif + b"\xff\xd9"
    elif format == "PNG":
        payload = b"x" * (2 * 1024 * 1024)
        data = b"\x89PNG\r\n\x1a\n" + len(payload).to_bytes(4, "big") + b"IDAT" + payload + bytes(4)
        data += (len(exif) - 6).to_bytes(4, "big") + b"eXIf" + exif[6:] + bytes(4)
    else:
        payload = b"x" * (2 * 1024 * 1024)
        data = b"\0\0\0\x0cJXL \r\n\x87\n" + (len(payload) + 8).to_bytes(4, "big") + b"jxlc" + payload
        data += (len(exif) + 6).to_bytes(4, "big") + b"Exif" + bytes(4) + exif[6:]
    tracemalloc.start()
    try:
        info = read_metadata(data, format)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert info == ({"exif": exif, "dpi": (72, 72)} if format == "JPEG" else {"exif": exif})
    assert peak < 32 * 1024


@pytest.mark.parametrize("kind", [b"eXIf", b"tEXt", b"iTXt", b"tRNS"])
def test_png_metadata_skips_oversized_uncompressed_payloads_before_copying(kind: bytes, monkeypatch) -> None:
    monkeypatch.setattr("blanket._exif._MAX_PNG_METADATA_BYTES", 100)
    prefix = b"key\0\0\0\0\0" if kind == b"iTXt" else b"key\0"
    payload = prefix + b"x" * (2 * 1024 * 1024)
    data = b"\x89PNG\r\n\x1a\n" + len(payload).to_bytes(4, "big") + kind + payload + bytes(4)
    data += (8).to_bytes(4, "big") + b"tEXt" + b"kept\0yes" + bytes(4)
    tracemalloc.start()
    try:
        info = read_metadata(data, "PNG")
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert info == {"kept": "yes"}
    assert peak < 32 * 1024
