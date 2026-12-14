from __future__ import annotations

from io import BytesIO
from typing import TYPE_CHECKING

import pytest
from helpers import assert_raises, encode_image, image_buffer
from PIL import Image as PillowImage

from blanket import Image, UnidentifiedImageError

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize("mode", ["L", "RGB", "RGBA"])
@pytest.mark.parametrize("writer", ["blanket", "pillow"])
def test_avif_interop(mode: str, writer: str) -> None:
    color = {"L": 120, "RGB": (60, 120, 180), "RGBA": (60, 120, 180, 150)}[mode]
    source = PillowImage.new(mode, (19, 13), color)
    if writer == "blanket":
        data = encode_image(Image.frombytes(mode, source.size, source.tobytes()), "AVIF", quality=95, effort=1)
    else:
        data = encode_image(source, "AVIF", quality=95, speed=10)
    actual = Image.open(BytesIO(data), formats=["AVIF"])
    expected = PillowImage.open(BytesIO(data)).convert("RGBA")
    assert actual.format == "AVIF"
    assert actual.size == expected.size == source.size
    assert actual.mode == expected.mode == "RGBA"
    # Independent AV1 decoders can round YUV conversions differently.
    assert max(abs(a - b) for a, b in zip(actual.tobytes(), expected.tobytes(), strict=False)) <= 3
    assert max(abs(a - b) for a, b in zip(actual.tobytes(), source.convert(actual.mode).tobytes(), strict=False)) <= 5
    assert_raises(UnidentifiedImageError, lambda: Image.open(BytesIO(data), formats=["HEIF"]))
    assert_raises(UnidentifiedImageError, lambda: Image.open(BytesIO(data[:32])))


@pytest.mark.parametrize("effort", [1, 10])
@pytest.mark.parametrize(("mode", "raw"), [("LA", bytes([20, 0, 128, 64, 250, 255])), ("RGBA", bytes([255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255]))])
def test_avif_single_row_preserves_color_and_alpha(mode: str, raw: bytes, effort: int) -> None:
    source = Image.frombytes(mode, (3, 1), raw)
    data = encode_image(source, "AVIF", quality=100, effort=effort)
    expected = source.convert("RGBA").tobytes()
    for reader in (Image, PillowImage):
        actual = reader.open(BytesIO(data)).convert("RGBA").tobytes()
        assert max(abs(a - b) for a, b in zip(actual, expected, strict=True)) <= 3


def test_avif_extension(tmp_path: Path) -> None:
    path = tmp_path / "image.AVIF"
    Image.frombytes("RGB", (8, 8), bytes([255, 0, 0]) * 64).save(path, effort=1)
    assert Image.open(path).format == "AVIF"


def test_avif_requires_explicit_eight_bit_conversion() -> None:
    source = Image.frombytes("L", (1, 1), b"\xff\x03", bit_depth=10)
    assert_raises(ValueError, lambda: source.save(BytesIO(), "AVIF"), match="8")


def test_avif_nonuniform_pixels_and_alpha() -> None:
    raw = bytes(value for i in range(19 * 13) for value in (i % 256, (i * 3) % 256, (i * 7) % 256, i % 256))
    output = image_buffer(Image.frombytes("RGBA", (19, 13), raw), "AVIF", quality=100, effort=1)
    actual = Image.open(BytesIO(output.getvalue()))
    expected = PillowImage.open(BytesIO(output.getvalue()))
    assert actual.mode == expected.mode == "RGBA"
    assert actual.size == expected.size == (19, 13)
    assert max(abs(a - b) for a, b in zip(actual.tobytes(), expected.tobytes(), strict=False)) <= 3
    assert max(abs(a - b) for a, b in zip(actual.tobytes()[3::4], raw[3::4], strict=False)) <= 1


@pytest.mark.parametrize(("options", "error"), [({"quality": 0}, ValueError), ({"quality": 101}, ValueError), ({"effort": 0}, ValueError), ({"effort": 11}, ValueError), ({"quality": True}, TypeError), ({"lossless": True}, TypeError)])
def test_avif_invalid_options(options: dict[str, object], error: type[Exception]) -> None:
    assert_raises(error, lambda: Image.frombytes("RGB", (8, 8), bytes(8 * 8 * 3)).save(BytesIO(), "AVIF", **options))
