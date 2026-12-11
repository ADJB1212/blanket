"""Perceptual color editing at the source sample depth."""

from math import atan2, degrees, hypot

import pytest

from blanket import Image, ImageOps
from blanket._css_color import _rgb_oklab


@pytest.mark.parametrize("depth", [8, 10, 12, 16])
@pytest.mark.parametrize("mode", ["RGB", "RGBA"])
def test_oklab_blend_matches_primary_midpoint(depth, mode):
    maximum = (1 << depth) - 1
    alpha = (maximum,) if mode == "RGBA" else ()
    red = Image.new(mode, (1, 1)).convert(mode, bit_depth=depth)
    blue = red.copy()
    red.putpixel((0, 0), (maximum, 0, 0, *alpha))
    blue.putpixel((0, 0), (0, 0, maximum, *alpha))
    red.info["label"] = "first"
    midpoint = ImageOps.blend_oklab(red, blue, 0.5)
    assert (midpoint.mode, midpoint.bit_depth, midpoint.info) == (mode, depth, red.info)
    pixel = midpoint.getpixel((0, 0))
    assert isinstance(pixel, tuple)
    rgb = tuple(v / maximum for v in pixel[:3])
    assert _rgb_oklab(rgb) == pytest.approx((0.5399845, 0.0962030, -0.0928409), abs=1 / maximum)
    assert ImageOps.blend_oklab(red, blue, 0).tobytes() == red.tobytes()
    assert ImageOps.blend_oklab(red, blue, 1).tobytes() == blue.tobytes()


@pytest.mark.parametrize("depth", [8, 10, 12, 16])
def test_oklch_rotation_and_gamut_boundary(depth):
    maximum = (1 << depth) - 1
    source = Image.new("RGBA", (1, 1)).convert("RGBA", bit_depth=depth)
    source.putpixel((0, 0), (maximum, 0, 0, 3))
    for factor in (0.25, 1e308):
        result = ImageOps.adjust_oklch(source, saturation=factor, hue=-270)
        assert (result.mode, result.bit_depth) == ("RGBA", depth)
        pixel = result.getpixel((0, 0))
        assert isinstance(pixel, tuple)
        r, g, b, alpha = pixel
        assert alpha == 3
        light, a, opponent_b = _rgb_oklab((r / maximum, g / maximum, b / maximum))
        assert light == pytest.approx(0.627955, abs=1 / maximum)
        assert degrees(atan2(opponent_b, a)) == pytest.approx(119.234, abs=300 / maximum)
        if factor == 0.25:
            assert hypot(a, opponent_b) == pytest.approx(0.257683 / 4, abs=1 / maximum)
        else:
            assert min(r, g, b) == 0
    assert ImageOps.adjust_oklch(source, hue=360).tobytes() == source.tobytes()


def test_oklab_linear_light_and_neutrals():
    red = Image.new("RGB", (1, 1), "red")
    assert ImageOps.adjust_oklch(red, saturation=0).getpixel((0, 0)) == (136, 136, 136)
    assert ImageOps.adjust_oklch(red, saturation=0, transfer="linear").getpixel((0, 0)) == (63, 63, 63)
    gray = Image.new("RGB", (1, 1), (117, 117, 117))
    assert ImageOps.adjust_oklch(gray, saturation=1e308, hue=30).tobytes() == gray.tobytes()


def test_transparent_colors_and_alpha_weights():
    left = Image.new("RGBA", (3, 1))
    right = left.copy()
    left.putdata([(255, 0, 0, a) for a in (0, 0, 255)])
    right.putdata([(0, 0, 255, a) for a in (0, 255, 85)])
    adjusted = ImageOps.adjust_oklch(left, saturation=0)
    assert list(adjusted.getdata()) == [(255, 0, 0, 0), (255, 0, 0, 0), (136, 136, 136, 255)]
    result = ImageOps.blend_oklab(left, right, 0.5)
    quarter = ImageOps.blend_oklab(left.convert("RGB"), right.convert("RGB"), 0.25)
    pixel = quarter.getpixel((2, 0))
    assert isinstance(pixel, tuple)
    assert list(result.getdata()) == [(255, 0, 0, 0), (0, 0, 255, 128), (*pixel, 170)]


def test_blend_expands_rgb_color_key():
    red = Image.new("RGB", (1, 1), "red")
    blue = Image.new("RGB", (1, 1), "blue")
    blue.info["transparency"] = (0, 0, 255)
    result = ImageOps.blend_oklab(red, blue, 0.5)
    assert result.getpixel((0, 0)) == (255, 0, 0, 128)
    assert "transparency" not in result.info


@pytest.mark.parametrize("options", [{"saturation": -1}, {"saturation": float("nan")}, {"hue": float("inf")}, {"transfer": "pq"}])
def test_invalid_adjustments(options):
    with pytest.raises(ValueError):
        ImageOps.adjust_oklch(Image.new("RGB", (1, 1)), **options)


def test_unsupported_and_mismatched_blends():
    rgb = Image.new("RGB", (1, 1))
    for other in (rgb.convert("RGBA"), rgb.convert("RGB", bit_depth=10), rgb.resize((2, 1))):
        with pytest.raises(ValueError, match="matching"):
            ImageOps.blend_oklab(rgb, other, 0.5)
    with pytest.raises(ValueError, match="fraction"):
        ImageOps.blend_oklab(rgb, rgb, float("nan"))
    with pytest.raises(ValueError, match="unsigned RGB"):
        ImageOps.adjust_oklch(rgb.convert("L"))
