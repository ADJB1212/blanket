"""Linear-light split toning and lift/gamma/gain contracts."""

import pytest
from helpers import image_buffer

from blanket import Image, ImageOps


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
    ],
)
def test_grading_rejects_invalid_controls(operation, options, message):
    with pytest.raises(ValueError, match=message):
        operation(Image.new("RGB", (1, 1)), **options)


@pytest.mark.parametrize("operation", [ImageOps.color_wheels, ImageOps.split_tone])
@pytest.mark.parametrize("mode", ["L", "P", "CMYK", "RGBa", "RGB;F"])
def test_grading_requires_unsigned_rgb_or_rgba(operation, mode):
    with pytest.raises(ValueError, match="unsigned RGB or RGBA"):
        operation(Image.new(mode, (1, 1)))
