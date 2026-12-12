"""Linear-light color grading contracts."""

import pytest
from helpers import image_buffer

from blanket import Image, ImageOps


def test_white_balance_bradford_preserves_sample_luminance_and_clips_linear_rgb():
    image = Image.new("RGB", (5, 1))
    image.putdata([(160, 120, 80), (50, 110, 190), (255, 255, 255), (255, 0, 0), (0, 0, 255)])
    result = ImageOps.white_balance(image, neutral=(0, 0), transfer="linear")
    assert list(result.getdata()) == [(126, 126, 126), (24, 113, 255), (187, 255, 255), (232, 2, 3), (0, 0, 255)]
    assert ImageOps.white_balance(image, neutral=(160, 120, 80), transfer="linear").tobytes() == result.tobytes()
    assert ImageOps.white_balance(image, neutral=(0, 0)).getpixel((0, 0)) == (128, 128, 128)


@pytest.mark.parametrize(
    "options, expected",
    [({"temperature": 2000}, (0, 141, 255)), ({"temperature": 3000}, (72, 135, 218)), ({"temperature": 6500}, (128, 128, 128)), ({"temperature": 25000}, (146, 127, 93)), ({"tint": -1}, (120, 131, 120)), ({"tint": 1}, (135, 125, 136))],
)
def test_white_balance_temperature_and_tint(options, expected):
    image = Image.new("RGB", (1, 1), (128, 128, 128))
    assert ImageOps.white_balance(image, **options).getpixel((0, 0)) == expected


@pytest.mark.parametrize("depth", [8, 10, 12, 16])
def test_white_balance_sample_depth_alpha_and_metadata(depth):
    image = Image.new("RGBA", (2, 1)).convert("RGBA", bit_depth=depth)
    maximum = (1 << depth) - 1
    sample = (maximum, maximum // 2, maximum // 4)
    image.putdata([(*sample, 1), (12, 34, 56, 0)])
    image.info["custom"] = 42
    before = image.tobytes()
    assert ImageOps.white_balance(image).tobytes() == before
    result = ImageOps.white_balance(image, neutral=sample)
    assert result.tobytes() == ImageOps.white_balance(image, neutral=(0, 0)).tobytes()
    assert (result.mode, result.size, result.bit_depth, result.info) == ("RGBA", (2, 1), depth, image.info)
    r, g, b, alpha = result.getpixel((0, 0))
    assert r == g == b and maximum // 2 < r < maximum and alpha == 1
    assert result.getpixel((1, 0)) == (12, 34, 56, 0)
    assert image.tobytes() == before
    with pytest.raises(ValueError, match="transparent"):
        ImageOps.white_balance(image, neutral=(1, 0))


def test_white_balance_samples_the_current_lazy_frame():
    first = Image.new("RGB", (2, 1), (0, 0, 0))
    second = Image.new("RGB", (2, 1), (160, 120, 80))
    stream = image_buffer(first, "PNG", save_all=True, append_images=[second], duration=20)
    with Image.open(stream, lazy=True) as image:
        image.seek(1)
        result = ImageOps.white_balance(image, neutral=(0, 0))
        assert result.getpixel((1, 0)) == (128, 128, 128)
        assert image.tell() == 1
        assert image.tobytes() == second.tobytes()


def test_white_balance_color_key_and_sample_bounds():
    image = Image.new("RGB", (2, 1), (40, 60, 80))
    image.putpixel((1, 0), (160, 120, 80))
    image.info["transparency"] = (40, 60, 80)
    result = ImageOps.white_balance(image, neutral=(-1, 0))
    assert list(result.getdata()) == [(40, 60, 80, 0), (128, 128, 128, 255)]
    assert "transparency" not in result.info
    with pytest.raises(ValueError, match="transparent"):
        ImageOps.white_balance(image, neutral=(0, 0))
    with pytest.raises(IndexError):
        ImageOps.white_balance(image, neutral=(2, 0))


def test_color_wheels_apply_lift_gamma_gain_in_order():
    image = Image.new("RGB", (3, 1))
    image.putdata([(0, 0, 0), (64, 64, 64), (255, 255, 255)])
    result = ImageOps.color_wheels(image, lift=(0.25, -0.5, 0.0), gamma=(2.0, 1.0, 1.0), gain=(0.5, 1.0, 2.0), transfer="linear")
    assert list(result.getdata()) == [(64, 0, 0), (84, 0, 128), (128, 255, 255)]


def test_color_wheels_default_decodes_and_encodes_srgb():
    image = Image.new("RGB", (1, 1), (128, 128, 128))
    assert ImageOps.color_wheels(image, gain=(0.5, 0.5, 0.5)).getpixel((0, 0)) == (92, 92, 92)
    assert ImageOps.color_wheels(image, gain=(0.5, 0.5, 0.5), transfer="linear").getpixel((0, 0)) == (64, 64, 64)


def test_split_tone_transitions_smoothly_and_is_neutral_at_the_pivot():
    image = Image.new("RGB", (7, 1))
    image.putdata([(v, v, v) for v in (0, 32, 64, 127, 128, 129, 255)])
    result = ImageOps.split_tone(image, shadows=(0.0, 0.0, 0.4), highlights=(0.0, -0.4, 0.0), pivot=128 / 255, transfer="linear")
    assert list(result.getdata()) == [(0, 0, 102), (32, 32, 118), (64, 64, 115), (127, 127, 127), (128, 128, 128), (129, 129, 129), (255, 153, 255)]


def test_split_tone_weights_use_original_rec709_luminance_in_linear_light():
    image = Image.new("RGB", (2, 1))
    image.putdata([(160, 0, 100), (0, 160, 100)])
    options = {"shadows": (0.0, 0.0, -0.1), "highlights": (0.0, 0.0, 0.1)}
    srgb = ImageOps.split_tone(image, **options, pivot=0.3)
    linear = ImageOps.split_tone(image, **options, pivot=0.3, transfer="linear")
    assert [p[2] for p in srgb.getdata()] == [61, 98]
    assert [p[2] for p in linear.getdata()] == [89, 104]


@pytest.mark.parametrize("depth", [8, 10, 12, 16])
@pytest.mark.parametrize("mode", ["RGB", "RGBA"])
@pytest.mark.parametrize("operation, options", [(ImageOps.color_wheels, {"lift": (0.25, 0.0, 0.0)}), (ImageOps.split_tone, {"shadows": (0.25, 0.0, 0.0)})])
def test_grading_preserves_depth_alpha_metadata_and_source(depth, mode, operation, options):
    image = Image.new(mode, (3, 1)).convert(mode, bit_depth=depth)
    maximum = (1 << depth) - 1
    colors = [(0, 0, 0), (0, 0, 0), (10, 20, 30)]
    if mode == "RGBA":
        colors = [(*color, alpha) for color, alpha in zip(colors, (1, maximum, 0), strict=False)]
    image.putdata(colors)
    image.info["custom"] = {"value": 1}
    before = image.tobytes()
    assert operation(image).tobytes() == before
    result = operation(image, **options, transfer="linear")
    assert (result.mode, result.size, result.bit_depth) == (mode, (3, 1), depth)
    for index in range(2):
        assert result.getpixel((index, 0)) == ((maximum + 1) // 4, 0, 0, *colors[index][3:])
    if mode == "RGBA":
        assert result.getpixel((2, 0)) == colors[2]
    assert result.info == image.info
    result.info["custom"] = {"value": 2}
    assert image.info["custom"] == {"value": 1}
    assert image.tobytes() == before


@pytest.mark.parametrize("depth", [8, 16])
def test_color_key_is_expanded_before_adjustment(depth):
    image = Image.new("RGB", (2, 1)).convert("RGB", bit_depth=depth)
    image.putdata([(0, 0, 0), (1, 1, 1)])
    image.info["transparency"] = (0, 0, 0)
    result = ImageOps.color_wheels(image, gain=(0.0, 0.0, 0.0))
    assert list(result.getdata()) == [(0, 0, 0, 0), (0, 0, 0, (1 << depth) - 1)]
    assert result.bit_depth == depth
    assert "transparency" not in result.info
    assert image.info["transparency"] == (0, 0, 0)


def test_split_tone_grades_only_the_current_lazy_frame():
    first = Image.new("RGB", (2, 1), (0, 0, 0))
    second = Image.new("RGB", (2, 1), (255, 255, 255))
    stream = image_buffer(first, "PNG", save_all=True, append_images=[second], duration=20)
    with Image.open(stream, lazy=True) as image:
        image.seek(1)
        result = ImageOps.split_tone(image, highlights=(0.0, 0.0, -1.0))
        assert result.getpixel((0, 0)) == (255, 255, 0)
        assert image.tell() == 1
        assert image.tobytes() == second.tobytes()
        image.seek(0)
        assert image.tobytes() == first.tobytes()


@pytest.mark.parametrize(
    "operation, options, message",
    [
        (ImageOps.color_wheels, {"lift": (2, 0, 0)}, "lift"),
        (ImageOps.color_wheels, {"gamma": (1, 0, 1)}, "gamma"),
        (ImageOps.color_wheels, {"gamma": (1, float("nan"), 1)}, "gamma"),
        (ImageOps.color_wheels, {"gain": (1, 1, -1)}, "gain"),
        (ImageOps.color_wheels, {"gain": (1, 1, float("inf"))}, "gain"),
        (ImageOps.split_tone, {"shadows": (0, 0, float("nan"))}, "shadows"),
        (ImageOps.split_tone, {"highlights": (0, 0, -2)}, "highlights"),
        (ImageOps.split_tone, {"pivot": 0}, "pivot"),
        (ImageOps.split_tone, {"pivot": 1}, "pivot"),
        (ImageOps.split_tone, {"pivot": float("nan")}, "pivot"),
        (ImageOps.split_tone, {"transfer": "pq"}, "transfer"),
        (ImageOps.white_balance, {"temperature": 1999}, "temperature"),
        (ImageOps.white_balance, {"temperature": 25001}, "temperature"),
        (ImageOps.white_balance, {"temperature": float("nan")}, "temperature"),
        (ImageOps.white_balance, {"tint": float("inf")}, "tint"),
        (ImageOps.white_balance, {"tint": -1.1}, "tint"),
        (ImageOps.white_balance, {"neutral": (0, 0)}, "neutral"),
        (ImageOps.white_balance, {"neutral": (-1, 1, 1)}, "neutral"),
        (ImageOps.white_balance, {"neutral": (256, 1, 1)}, "neutral"),
        (ImageOps.white_balance, {"neutral": (1, 1, 1), "temperature": 6500}, "neutral"),
        (ImageOps.white_balance, {"neutral": (1, 1, 1), "tint": 0.1}, "neutral"),
        (ImageOps.white_balance, {"transfer": "pq"}, "transfer"),
    ],
)
def test_grading_rejects_invalid_controls(operation, options, message):
    with pytest.raises(ValueError, match=message):
        operation(Image.new("RGB", (1, 1)), **options)


@pytest.mark.parametrize("operation", [ImageOps.color_wheels, ImageOps.split_tone, ImageOps.white_balance])
@pytest.mark.parametrize("mode", ["L", "P", "CMYK", "RGBa", "RGB;F"])
def test_grading_requires_unsigned_rgb_or_rgba(operation, mode):
    with pytest.raises(ValueError, match="unsigned RGB or RGBA"):
        operation(Image.new(mode, (1, 1)))
