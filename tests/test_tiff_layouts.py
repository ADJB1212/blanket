"""Interoperability and validation for TIFF layout controls."""

from __future__ import annotations

import struct
from fractions import Fraction
from io import BytesIO

import pytest
from PIL import Image as Pillow

from blanket import CodecResourceLimitError, Image, UnsupportedCodecError


@pytest.mark.parametrize("big", [False, True])
@pytest.mark.parametrize("compression,predictor,code", [("raw", "none", 1), ("tiff_lzw", "horizontal", 5), ("tiff_adobe_deflate", 2, 8)])
def test_tiled_tiff_interoperability(big: bool, compression: str, predictor: str | int, code: int) -> None:
    size = (53, 35)
    pixels = bytes((i * 87 + i // 13) % 256 for i in range(size[0] * size[1] * 4))
    image = Image.frombytes("RGBA", size, pixels)
    stream = BytesIO()
    image.save(stream, "TIFF", tile_size=(32, 16), big_tiff=big, compression=compression, predictor=predictor)
    data = stream.getvalue()
    endian = "<" if data[:2] == b"II" else ">"
    assert struct.unpack_from(endian + "H", data, 2)[0] == (43 if big else 42)
    if big:
        offset = struct.unpack_from(endian + "Q", data, 8)[0]
        assert offset % 8 == 0
    with Pillow.open(BytesIO(data)) as external:
        tags = external.tag_v2
        assert (tags[322], tags[323], tags[259], tags[317], tags[338]) == (32, 16, code, 1 if code == 1 else 2, (2,))
        assert len(tags[324]) == len(tags[325]) == 6
        assert 273 not in tags and 279 not in tags
        if big:
            assert all(offset % 8 == 0 for offset in tags[324])
        assert external.mode == "RGBA"
        assert external.tobytes() == pixels
    assert Image.inspect(BytesIO(data)).size == size
    with Image.open(BytesIO(data), lazy=True) as lazy:
        assert lazy.tobytes() == pixels
    assert Image.decode(data, progress=lambda _: True).tobytes() == pixels
    bounds = (23, 9, 53, 35)
    assert Image.open_region(BytesIO(data), bounds).tobytes() == image.crop(bounds).tobytes()


@pytest.mark.parametrize("depth", [10, 12, 16])
def test_tiff_horizontal_predictor_preserves_wide_samples(depth: int) -> None:
    size = (39, 21)
    maximum = (1 << depth) - 1
    values = [(i * 719 + i // 13) & maximum for i in range(size[0] * size[1])]
    image = Image.frombytes("L", size, struct.pack(f"<{len(values)}H", *values), bit_depth=depth)
    expected = struct.pack(f"<{len(values)}H", *((sample * 65535 + maximum // 2) // maximum for sample in values))
    data = image.encode("TIFF", big_tiff=True, tile_size=(16, 32), compression="tiff_lzw", predictor="horizontal")
    with Pillow.open(BytesIO(data)) as external:
        assert external.tobytes() == expected
    with Image.open(BytesIO(data)) as decoded:
        assert decoded.bit_depth == 16
        assert decoded.tobytes() == expected


@pytest.mark.parametrize("mode", ["F", "RGB;F", "RGBA;F"])
@pytest.mark.parametrize("tile_size", [None, (16, 16)])
def test_tiff_floating_point_predictor_preserves_sample_bits(mode: str, tile_size: tuple[int, int] | None) -> None:
    size = (25, 23)
    count = size[0] * size[1] * Image.getmodebands(mode)
    bits = [0, 0x80000000, 0x3FA00000, 0xBF900000, 0x7FC01234, 0x7F800000, 0xFF800000]
    pixels = struct.pack(f"<{count}I", *(bits[i % len(bits)] for i in range(count)))
    image = Image.frombytes(mode, size, pixels)
    data = image.encode("TIFF", big_tiff=True, tile_size=tile_size, compression="tiff_adobe_deflate", predictor="floating_point")
    with Image.open(BytesIO(data)) as decoded:
        assert decoded.mode == mode
        assert decoded.tobytes() == pixels
    if mode == "F":
        with Pillow.open(BytesIO(data)) as external:
            assert external.tag_v2[317] == 3
            assert external.tobytes() == pixels


@pytest.mark.parametrize("compression", ["raw", "jpeg"])
def test_bigtiff_strips_preserve_metadata(compression: str) -> None:
    image = Image.new("RGB", (29, 35), (10, 30, 70))
    exif = Image.Exif()
    exif.endian = ">"
    exif[305] = "Blanket"
    exif[34665] = {33434: Fraction(1, 125), 36867: "2025:03:04 05:06:07"}
    encoded = image.encode("TIFF", big_tiff=True, compression=compression, exif=exif, xmp=b"packet", icc_profile=b"test profile")
    with Pillow.open(BytesIO(encoded)) as external, Image.open(BytesIO(encoded)) as decoded:
        assert external.tag_v2[305] == decoded.getexif()[305] == "Blanket"
        assert decoded.getexif().get_ifd(34665)[36867] == "2025:03:04 05:06:07"
        assert decoded.getexif().get_ifd(34665)[33434] == pytest.approx(1 / 125)
        assert decoded.info["xmp"] == b"packet"
        assert external.info["icc_profile"] == decoded.info["icc_profile"] == b"test profile"
        assert 273 in external.tag_v2 and 324 not in external.tag_v2
        assert decoded.tobytes() == external.tobytes()
        tiled = decoded.encode("TIFF", big_tiff=True, tile_size=(16, 32))
        with Image.open(BytesIO(tiled)) as reopened:
            assert reopened.getexif()[305] == decoded.getexif()[305]
            assert reopened.getexif().get_ifd(34665) == decoded.getexif().get_ifd(34665)
            assert reopened.info["xmp"] == decoded.info["xmp"]
            assert reopened.info["icc_profile"] == decoded.info["icc_profile"]
            assert reopened.tobytes() == decoded.tobytes()


@pytest.mark.parametrize(
    "options,error,match",
    [
        ({"big_tiff": 1}, TypeError, "big_tiff"),
        ({"tile_size": 32}, TypeError, "tile_size"),
        ({"tile_size": (32, 17)}, ValueError, "multiples of 16"),
        ({"tile_size": (0, 32)}, ValueError, "tile width"),
        ({"tile_size": (2**16, 2**16)}, CodecResourceLimitError, "64 MiB"),
        ({"predictor": 4}, ValueError, "predictor"),
        ({"predictor": "horizontal"}, UnsupportedCodecError, "LZW or Deflate"),
        ({"compression": "jpeg", "tile_size": (16, 16)}, UnsupportedCodecError, "strip layout"),
        ({"compression": "tiff_lzw", "predictor": "floating_point"}, UnsupportedCodecError, "requires float samples"),
    ],
)
def test_tiff_layout_option_validation(options: dict[str, object], error: type[Exception], match: str) -> None:
    stream = BytesIO()
    with pytest.raises(error, match=match):
        Image.new("RGB", (20, 20)).save(stream, "TIFF", **options)
    assert stream.getvalue() == b""


def test_jpeg_tiff_honors_the_photometric_tag() -> None:
    stream = BytesIO()
    Pillow.new("RGB", (16, 16), (200, 50, 100)).save(stream, "TIFF", compression="jpeg", tiffinfo={262: 2})
    # Numbered component ids carry no hint that the samples are RGB.
    data = stream.getvalue().replace(b"\3R\x11\0G\x11\0B\x11\0", b"\3\1\x11\0\2\x11\0\3\x11\0").replace(b"\3R\0G\0B\0", b"\3\1\0\2\0\3\0")
    assert data != stream.getvalue()
    assert Image.open(BytesIO(data)).getpixel((3, 3)) == pytest.approx((200, 50, 100), abs=2)
    data = Image.new("L", (16, 16), 200).encode("TIFF", compression="jpeg")
    inverted = data.replace(struct.pack("<HHIH", 262, 3, 1, 1), struct.pack("<HHIH", 262, 3, 1, 0))
    assert inverted != data
    assert Image.open(BytesIO(inverted)).getpixel((3, 3)) == pytest.approx(55, abs=1)


def test_horizontal_tiff_predictor_rejects_float_samples() -> None:
    with pytest.raises(UnsupportedCodecError, match="requires integer samples"):
        Image.new("F", (4, 4)).encode("TIFF", compression="tiff_lzw", predictor=2)
