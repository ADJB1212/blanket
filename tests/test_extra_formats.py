from __future__ import annotations

import struct
import zlib
from base64 import b64decode, b85decode
from io import BytesIO
from typing import TYPE_CHECKING

import pytest
from helpers import assert_image_properties, assert_raises, image_buffer
from PIL import Image as PillowImage

from blanket import Image, ImageCms, UnidentifiedImageError

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize("format", ["TIFF", "WEBP"])
@pytest.mark.parametrize("mode", ["L", "RGB", "RGBA"])
@pytest.mark.parametrize("size", [(8, 6), (513, 257)])
def test_raster_interoperability(format: str, mode: str, size: tuple[int, int]) -> None:
    channels = {"L": 1, "RGB": 3, "RGBA": 4}[mode]
    raw = bytes((i * 17 + 31) % 256 for i in range(size[0] * size[1] * channels))
    source = Image.frombytes(mode, size, raw)
    options = {"lossless": True} if format == "WEBP" else {}
    output = image_buffer(source, format, **options)
    expected_mode = "RGB" if mode == "L" and format == "WEBP" else mode
    expected = source.convert(expected_mode).tobytes()
    loaded = Image.open(output, formats=[format])
    assert_image_properties(loaded, format=format, mode=expected_mode, size=size, pixels=expected)
    assert PillowImage.open(output).convert(expected_mode).tobytes() == expected

    external = image_buffer(PillowImage.frombytes(mode, size, raw), format, **options)
    assert Image.open(external).convert(expected_mode).tobytes() == expected
    assert_raises(UnidentifiedImageError, lambda: Image.open(output, formats=["PNG"]))


@pytest.mark.parametrize("extension", ["tif", "tiff", "webp"])
def test_extension_inference(tmp_path: Path, extension: str) -> None:
    path = tmp_path / f"image.{extension}"
    Image.frombytes("RGB", (2, 2), bytes([50, 100, 150] * 4)).save(path)
    assert Image.open(path).format == ("WEBP" if extension == "webp" else "TIFF")


def test_animated_jxl_opens_the_first_frame() -> None:
    # 8x8 frames, red then blue.
    data = b64decode("/wpBBAEIKC4JCAAqAAA4AEsYixWAXdZ/FClPTfwBCAAqBAA4AEsYixWAXdZ/jAFLTfwB")
    with Image.open(BytesIO(data)) as image:
        assert image.convert("RGB").getpixel((0, 0)) == (255, 0, 0)


def test_lossy_jxl_reports_the_decoded_color_profile() -> None:
    # A 64x64 image encoded in XYB from a custom RGB profile, which libjxl decodes to linear sRGB.
    encoded = "c-s5V<?q0CT_#|~fo+y|C7(E?=5x1ka|kmCvp;8N*PL*Y_q)?qzJ_;>lF8Ofn_g`bITBndXgW8LJ>uVK={K{dM*NG6%t#EsCi3*oc`okiDIZS+{Cayj^4sGUnclj&2iF__C}mrG@x}GWp@*1-S~?~y`p3_3V0Qqsas8Vu(n1W6p7qWaVt|2r6U3)@o@~63@bu6@1&@Y`7NL|$z9ARSC~&4%sJxiSv`WF;Vj{yw4%Ln?&s{gXICl1QA}3t)fphgoUPR7hX!yjdaUV$NJXe07+1X!Tr<dEzs{8nV{83YB%MJZsr!M}?%zy@XK|})^1A_^K|6nHjg})d7E-d|jXa2IS*Nh%_rf&SW>EkhN{U=k+`HD_F?Y;Nn$&$%_{<}(6ddIHXwPVMVM^R6sw3aT>nApLg>nnC(6I-)kcJiNFXL1;XJD3=DFl?RwK(*)Ww?hhw40;_sHpePH&N_CBfx*0f&4MDsc4rlb7GZ<yuTvNr4y9;$G5`R86|h?"
    with Image.open(BytesIO(zlib.decompress(b85decode(encoded)))) as image:
        source, target = ImageCms.ImageCmsProfile(BytesIO(image.info["icc_profile"])), ImageCms.createProfile("sRGB")
        converted = ImageCms.profileToProfile(image, source, target)
        assert converted is not None
        assert converted.getpixel((9, 9)) == pytest.approx((231, 90, 71), abs=3)


def test_lossy_webp() -> None:
    stream = image_buffer(Image.frombytes("RGB", (16, 16), bytes([50, 100, 150] * 256)), "WEBP", quality=90)
    result = Image.open(stream)
    assert result.size == (16, 16)
    assert max(abs(a - b) for a, b in zip(result.tobytes(), bytes([50, 100, 150] * 256), strict=False)) < 8


def test_packbits_tiff() -> None:
    source = PillowImage.frombytes("RGB", (8, 6), bytes(range(144)))
    stream = image_buffer(source, "TIFF", compression="packbits")
    assert Image.open(stream).tobytes() == source.tobytes()


@pytest.mark.parametrize("prefix", [b"", b"\xef\xbb\xbf \n", b'<?xml version="1.0"?><!-- test -->\n'])
@pytest.mark.parametrize("formats", [None, ["SVG"]])
def test_svg_read(prefix: bytes, formats: list[str] | None) -> None:
    data = (
        prefix
        + b"""<svg xmlns="http://www.w3.org/2000/svg" width="4" height="2">
      <rect width="2" height="2" fill="red" fill-opacity="0.5"/>
    </svg>"""
    )
    image = Image.open(BytesIO(data), formats=formats)
    assert_image_properties(image, format="SVG", mode="RGBA", size=(4, 2))
    assert image.getpixel((0, 0)) == (255, 0, 0, 128)
    assert image.getpixel((3, 0)) == (0, 0, 0, 0)


def make_dng(cfa: bool = False) -> bytes:
    """Generate an uncompressed 16-bit LinearRaw DNG without camera assets."""
    entries: list[tuple[int, int, int, bytes]] = []

    def shorts(tag: int, *values: int) -> None:
        entries.append((tag, 3, len(values), struct.pack("<" + "H" * len(values), *values)))

    def longs(tag: int, *values: int) -> None:
        entries.append((tag, 4, len(values), struct.pack("<" + "I" * len(values), *values)))

    longs(256, 16)
    longs(257, 16)
    shorts(258, *([16] if cfa else [16, 16, 16]))
    shorts(259, 1)
    shorts(262, 32803 if cfa else 34892)
    longs(273, 0)
    shorts(277, 1 if cfa else 3)
    longs(278, 16)
    longs(279, 16 * 16 * (1 if cfa else 3) * 2)
    shorts(284, 1)
    entries.extend(((50706, 1, 4, bytes([1, 4, 0, 0])), (50707, 1, 4, bytes([1, 1, 0, 0]))))
    longs(50717, *([65535] if cfa else [65535, 65535, 65535]))
    if cfa:
        shorts(33421, 2, 2)
        entries.append((33422, 1, 4, bytes([0, 1, 1, 2])))
    matrix = [1, 0, 0, 0, 1, 0, 0, 0, 1]
    entries.extend(((50721, 10, 9, b"".join(struct.pack("<ii", v, 1) for v in matrix)), (50728, 5, 3, struct.pack("<IIIIII", 1, 1, 1, 1, 1, 1))))
    shorts(50778, 21)
    entries.sort()
    payload_offset = 8 + 2 + len(entries) * 12 + 4
    payload = bytearray()
    directory = bytearray()
    pixel_offset = payload_offset + sum(len(value) for _, _, _, value in entries if len(value) > 4)
    for tag, kind, count, value in entries:
        if tag == 273:
            value = struct.pack("<I", pixel_offset)
        directory.extend(struct.pack("<HHI", tag, kind, count))
        if len(value) > 4:
            directory.extend(struct.pack("<I", payload_offset + len(payload)))
            payload.extend(value)
        else:
            directory.extend(value.ljust(4, b"\0"))
    if cfa:
        samples = [[16000, 24000, 24000, 32000][(y % 2) * 2 + x % 2] for y in range(16) for x in range(16)]
    else:
        samples = [16000, 24000, 32000] * 256
    pixels = struct.pack("<" + "H" * len(samples), *samples)
    return b"II*\0\x08\0\0\0" + struct.pack("<H", len(entries)) + directory + bytes(4) + payload + pixels


@pytest.mark.parametrize("cfa", [False, True])
@pytest.mark.parametrize("formats", [None, ["DNG"], ["TIFF"]])
def test_dng_is_unsupported(cfa: bool, formats: list[str] | None) -> None:
    assert_raises(UnidentifiedImageError, lambda: Image.open(BytesIO(make_dng(cfa)), formats=formats), match="cannot identify image file")


@pytest.mark.parametrize("data", [b"<svg", b"<html/>", b"RIFF\0\0\0\0WEBP", make_dng()[:32]])
def test_invalid_new_formats(data: bytes) -> None:
    assert_raises(UnidentifiedImageError, lambda: Image.open(BytesIO(data)))


@pytest.mark.parametrize("format", ["DNG"])
def test_unsupported_save_formats(format: str) -> None:
    assert_raises(ValueError, lambda: Image.frombytes("L", (1, 1), b"\0").save(BytesIO(), format), match="unsupported image format")
