"""Pillow 13.0.0 contracts; see PILLOW_TESTS.md."""

from __future__ import annotations

import pytest
from helpers import assert_raises
from pillow_helpers import hopper

from blanket import Image
from blanket._blanket import wide_histogram


@pytest.mark.parametrize("mode", ["L", "RGB"])
def test_wide_histogram_rejects_byte_samples(mode: str) -> None:
    with pytest.raises(ValueError, match="multi-byte samples"):
        wide_histogram(Image.new(mode, (3, 1)).im, None, (0, 65535))


def test_pillow_signed_histogram_span_wraps() -> None:
    image = Image.new("I", (3, 1))
    image.putdata([-(2**31), 0, 2**31 - 1])
    assert image.histogram() == [1] + [0] * 254 + [1]


def test_integer_histogram_with_extrema_inside_one_level() -> None:
    assert not any(Image.new("I", (3, 1)).histogram(extrema=(0.2, 0.7)))


def test_histogram() -> None:
    def histogram(mode: str) -> tuple[int, int, int]:
        h = hopper(mode).histogram()
        return len(h), min(h), max(h)

    assert histogram("1") == (256, 0, 10994)
    assert histogram("L") == (256, 0, 662)
    assert histogram("LA") == (512, 0, 16384)
    assert histogram("La") == (512, 0, 16384)
    assert histogram("I") == (256, 0, 662)
    assert histogram("F") == (256, 0, 662)
    assert histogram("P") == (256, 0, 1551)
    assert histogram("PA") == (512, 0, 16384)
    assert histogram("RGB") == (768, 4, 675)
    assert histogram("RGBA") == (1024, 0, 16384)
    assert histogram("CMYK") == (1024, 0, 16384)
    assert histogram("YCbCr") == (768, 0, 1908)


def test_histogram_masked() -> None:
    mask = Image.new("1", (128, 128), 0)
    crop_box = (0, 0, 128, 64)
    mask.paste(1, crop_box)

    def histogram(mode: str) -> tuple[int, int, int]:
        im = hopper(mode)
        h = im.histogram(mask)
        assert h == im.crop(crop_box).histogram()
        return len(h), min(h), max(h)

    assert histogram("1") == (256, 0, 5024)
    assert histogram("L") == (256, 0, 178)
    assert histogram("LA") == (512, 0, 8192)
    assert histogram("La") == (512, 0, 8192)
    assert histogram("P") == (256, 0, 797)
    assert histogram("PA") == (512, 0, 8192)
    assert histogram("RGB") == (768, 1, 174)
    assert histogram("RGBA") == (1024, 0, 8192)
    assert histogram("CMYK") == (1024, 0, 8192)
    assert histogram("YCbCr") == (768, 0, 1009)


@pytest.mark.parametrize("mode", ("I", "F"))
def test_histogram_masked_unsupported_mode(mode: str) -> None:
    mask = Image.new("1", (128, 128))
    assert_raises(ValueError, lambda: hopper(mode).histogram(mask), match="image has wrong mode")


def test_histogram_mask_size_mismatch() -> None:
    mask = Image.new("1", (1, 1))
    assert_raises(ValueError, lambda: hopper("L").histogram(mask), match="images do not match")


@pytest.mark.parametrize("mode", ("LA", "La", "I", "F", "P", "PA", "RGB", "RGBA", "CMYK", "YCbCr"))
def test_histogram_bad_mask_mode(mode: str) -> None:
    mask = Image.new(mode, (128, 128))
    assert_raises(ValueError, lambda: hopper("L").histogram(mask), match="bad transparency mask")
