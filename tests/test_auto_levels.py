"""Check automatic color and exposure adjustments."""

import pytest

from blanket import Image, ImageOps


@pytest.mark.parametrize("depth", [8, 10, 12, 16])
@pytest.mark.parametrize("method", ["gray-world", "white-patch"])
def test_balance_visible_samples(depth, method):
    scale = 1 << (depth - 8)
    maximum = (1 << depth) - 1
    image = Image.new("RGBA", (17, 1)).convert("RGBA", bit_depth=depth)
    hidden = (maximum, 0, maximum, 0)
    pixels = [(120 * scale, 60 * scale, 30 * scale, 1), (240 * scale, 120 * scale, 60 * scale, maximum)]
    image.putdata([hidden, *pixels * 8])
    image.info["custom"] = "source"
    result = ImageOps.auto_white_balance(image, method=method)
    target = (70 if method == "gray-world" else 120) * scale
    assert list(result.getdata()) == [hidden, *[(target, target, target, 1), (2 * target, 2 * target, 2 * target, maximum)] * 8]
    assert result.bit_depth == depth
    assert result.info["custom"] == "source"
    assert list(image.getdata()) == [hidden, *pixels * 8]


def test_balance_trims_highlights_and_saturates():
    image = Image.new("RGB", (4, 1))
    image.putdata([(120, 60, 30), (120, 60, 30), (60, 60, 30), (255, 255, 255)])
    assert ImageOps.auto_white_balance(image, method="white-patch").tobytes() == image.tobytes()
    assert ImageOps.auto_white_balance(image, method="white-patch", cutoff=25).getpixel((2, 0)) == (60, 120, 120)
    result = ImageOps.auto_white_balance(image, cutoff=25)
    assert result.getpixel((2, 0)) == (38, 63, 63)
    assert result.getpixel((3, 0)) == (162, 255, 255)


@pytest.mark.parametrize("mode", ["I;16", "I;16B", "I;16L", "I;16N"])
def test_levels_asymmetric_cutoff(mode):
    image = Image.new(mode, (5, 1))
    image.putdata([0, 1000, 2000, 3000, 50000])
    assert list(ImageOps.auto_levels(image, cutoff=(20, 20)).getdata()) == [0, 0, 32768, 65535, 65535]
    assert list(ImageOps.auto_levels(image, cutoff=(0, 20)).getdata()) == [0, 21845, 43690, 65535, 65535]


def test_default_levels_discard_one_percent_per_tail():
    image = Image.new("LA", (101, 1))
    image.putdata([(0, 255), (20, 1), *[(100, 255)] * 96, (180, 255), (255, 255), (240, 0)])
    result = ImageOps.auto_levels(image)
    assert list(result.getdata())[1:3] == [(0, 1), (128, 255)]
    assert list(result.getdata())[-3:] == [(255, 255), (255, 255), (240, 0)]
    assert ImageOps.auto_levels(image, cutoff=0).tobytes() == image.tobytes()


def test_levels_luma_and_channels():
    image = Image.new("RGB", (3, 1))
    image.putdata([(20, 20, 20), (140, 100, 80), (200, 200, 200)])
    assert ImageOps.auto_levels(image).getpixel((1, 0)) == (158, 118, 98)
    assert ImageOps.auto_levels(image, mode="channels").getpixel((1, 0)) == (170, 113, 85)


@pytest.mark.parametrize("depth", [8, 10, 12, 16])
def test_levels_transparency_key(depth):
    image = Image.new("L", (3, 1)).convert("L", bit_depth=depth)
    image.putdata([1, 10, 20])
    image.info["transparency"] = 1
    result = ImageOps.auto_levels(image)
    maximum = (1 << depth) - 1
    colors = 1 if depth == 8 else 3
    assert list(result.getdata()) == [(1,) * colors + (0,), (0,) * colors + (maximum,), (maximum,) * (colors + 1)]


@pytest.mark.parametrize("operation", [ImageOps.auto_levels, ImageOps.auto_white_balance])
def test_degenerate_images_and_controls(operation):
    flat = Image.new("RGB", (2, 1), (0, 40, 80))
    assert operation(flat).tobytes() == flat.tobytes()
    for image in (Image.new("RGB", (0, 0)), Image.new("RGBA", (1, 1)), Image.new("P", (1, 1))):
        with pytest.raises(ValueError):
            operation(image)
    for cutoff in (-1, 100, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="cutoff"):
            operation(flat, cutoff=cutoff)


def test_invalid_options():
    image = Image.new("L", (1, 1))
    with pytest.raises(ValueError, match="RGB"):
        ImageOps.auto_white_balance(image)
    with pytest.raises(ValueError, match="method"):
        ImageOps.auto_white_balance(image, method="unknown")
    with pytest.raises(ValueError, match="mode"):
        ImageOps.auto_levels(image, mode="unknown")
    with pytest.raises(ValueError, match="cutoff"):
        ImageOps.auto_levels(image, cutoff=(70, 30))
