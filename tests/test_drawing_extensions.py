from itertools import product
from math import hypot, sqrt
from struct import pack

import pytest

from blanket import Image, ImageDraw, ImageFilter


def test_gradient_fills_preserve_geometry_and_outline() -> None:
    image = Image.new("RGB", (7, 5))
    draw = ImageDraw.Draw(image)
    gradient = ImageDraw.LinearGradient((1, 1), (5, 1), ((0, "red"), (0.5, "lime"), (1, "blue")))
    draw.rectangle((1, 1, 5, 3), fill=gradient)
    assert [image.getpixel((x, 2)) for x in range(7)] == [(0, 0, 0), (255, 0, 0), (128, 128, 0), (0, 255, 0), (0, 128, 128), (0, 0, 255), (0, 0, 0)]
    radial = ImageDraw.RadialGradient((3, 2), 2, ((0, "white"), (1, "black")))
    draw.ellipse((1, 0, 5, 4), fill=radial, outline="red")
    assert image.getpixel((3, 2)) == (255, 255, 255)
    assert image.getpixel((4, 2)) == (128, 128, 128)
    assert image.getpixel((5, 2)) == (255, 0, 0)
    with pytest.raises(ValueError, match="strictly increasing"):
        draw.rectangle((0, 0, 1, 1), fill=ImageDraw.LinearGradient((0, 0), (1, 0), ((0, "blue"), (0, "red"))))


def test_pattern_and_reusable_group_clipping() -> None:
    image = Image.new("RGB", (5, 3))
    draw = ImageDraw.Draw(image, "RGBA")
    tile = Image.frombytes("RGBA", (2, 1), bytes([255, 0, 0, 255, 0, 255, 0, 128]))
    pattern = ImageDraw.ImagePattern(tile, (-1, 0))
    mask = Image.frombytes("L", image.size, bytes([0, 255, 255, 128, 0] * 3))
    with draw.clip(mask) as clipped:
        clipped.rectangle((0, 0, 4, 0), fill=pattern)
        clipped.line((0, 1, 4, 1), fill="blue")
        clipped.line((0, 1, 4, 1), fill="red")
    assert [image.getpixel((x, 0)) for x in range(5)] == [(0, 0, 0), (255, 0, 0), (0, 128, 0), (128, 0, 0), (0, 0, 0)]
    assert image.getpixel((3, 1)) == (128, 0, 0)
    with draw.clip(mask) as clipped:
        clipped.line((0, 2, 4, 2), fill="blue")
    assert image.getpixel((3, 2)) == (0, 0, 128)
    with pytest.raises(RuntimeError, match="discard"), draw.clip(mask) as clipped:
        clipped.rectangle((0, 0, 4, 2), fill="white")
        raise RuntimeError("discard")
    assert image.getpixel((3, 2)) == (0, 0, 128)


def test_gradient_inside_antialiased_evenodd_path() -> None:
    image = Image.new("L", (10, 10))
    path = ImageDraw.BezierPath()
    for near, far in ((0.5, 8.5), (3.5, 6.5)):
        path.move_to(near, near)
        path.line_to(far, near)
        path.line_to(far, far)
        path.line_to(near, far)
        path.close()
    gradient = ImageDraw.LinearGradient((0, 0), (9, 0), ((0, 100), (1, 200)))
    ImageDraw.Draw(image, antialias=True).path(path, fill=gradient, fill_rule="evenodd")
    assert image.getpixel((5, 5)) == 0
    assert image.getpixel((0, 0)) < 100
    assert image.getpixel((2, 2)) == 122


@pytest.mark.parametrize(("mode", "mixed"), [("multiply", 0.18), ("screen", 0.72), ("overlay", 0.36), ("soft_light", 0.3 + 0.2 * (sqrt(0.3) - 0.3))])
def test_blend_modes_mix_only_overlapping_alpha(mode: str, mixed: float) -> None:
    backdrop = Image.new("RGBA;F", (1, 1), (0.3, 0.3, 0.3, 0.25))
    source = Image.new("RGBA;F", (1, 1), (0.6, 0.6, 0.6, 0.75))
    alpha = 0.75 + 0.25 * 0.25
    channel = (0.75 * (0.75 * 0.6 + 0.25 * mixed) + 0.25 * 0.25 * 0.3) / alpha
    assert Image.alpha_composite(backdrop, source, blend_mode=mode).getpixel((0, 0)) == pytest.approx((channel, channel, channel, alpha))
    transparent = Image.new("RGBA;F", (1, 1), (1, 0, 1, 0))
    assert Image.alpha_composite(transparent, source, blend_mode=mode).getpixel((0, 0)) == pytest.approx((0.6, 0.6, 0.6, 0.75))


def test_blend_region_preserves_depth_and_uses_transfer() -> None:
    backdrop = Image.frombytes("RGBA", (3, 1), pack("<4H", 1500, 1500, 1500, 4095) * 3, bit_depth=12)
    source = Image.frombytes("RGBA", (2, 1), pack("<4H", 2500, 2500, 2500, 4095) * 2, bit_depth=12)
    expected = Image.alpha_composite(backdrop.crop((0, 0, 2, 1)), source, blend_mode="screen", linear_light=True)
    backdrop.alpha_composite(source, dest=(-1, 0), blend_mode="screen", linear_light=True)
    assert expected.bit_depth == backdrop.bit_depth == 12
    assert backdrop.getpixel((0, 0)) == expected.getpixel((0, 0))
    assert backdrop.getpixel((1, 0)) == (1500, 1500, 1500, 4095)
    with pytest.raises(ValueError, match="blend mode"):
        Image.alpha_composite(source, source, blend_mode="invalid")


@pytest.mark.parametrize("size", [(9, 5), (1, 10), (10, 1)])
def test_distance_field_matches_brute_force(size: tuple[int, int]) -> None:
    points = list(product(range(size[1]), range(size[0])))
    inside = {(y, x) for y, x in points if (x * 3 + y * 5) % 7 < 3}
    data = bytes(255 if point in inside else 0 for point in points)
    mask = Image.frombytes("L", size, data)
    field = ImageFilter.distance_field(mask)
    assert field.mode == "F"
    for y, x in points:
        foreground = (y, x) in inside
        distance = min(hypot(x - u, y - v) for v, u in points if ((v, u) in inside) != foreground) - 0.5
        assert field.getpixel((x, y)) == pytest.approx(distance if foreground else -distance)


@pytest.mark.parametrize("value", [0, 255])
def test_distance_field_with_one_opposite_pixel(value: int) -> None:
    width, height = 517, 149
    image = Image.new("L", (width, height), value)
    image.putpixel((3, 67), 255 - value)
    sign = 1 if value else -1
    expected = [sign * (hypot(x - 3, y - 67) - 0.5) for y in range(height) for x in range(width)]
    assert ImageFilter.distance_field(image).tobytes() == pack(f"<{width * height}f", *expected)


@pytest.mark.parametrize("value,sign", [(0, -1), (255, 1)])
def test_uniform_distance_field_uses_diagonal_and_explicit_cap(value: int, sign: int) -> None:
    image = Image.new("L", (300, 400), value)
    for limit in (None, 12.5):
        result = ImageFilter.distance_field(image, max_distance=limit)
        assert result.tobytes() == pack("<f", sign * (limit or 500)) * 120000


@pytest.mark.parametrize("depth", [8, 10, 12, 16])
@pytest.mark.parametrize("mode", ["L", "RGBA"])
def test_distance_field_repeated_runs_and_exact_cutoff(depth: int, mode: str) -> None:
    cutoff = (1 << depth) // 2
    samples = [cutoff - 1, 0, cutoff, cutoff, cutoff + 1, 0, 0, 0]
    pixels = [value for sample in samples for value in [0] * (len(mode) - 1) + [sample]]
    row = bytes(pixels) if depth == 8 else pack(f"<{len(pixels)}H", *pixels)
    expected = [-1.5, -0.5, 0.5, 1.5, 0.5, -0.5, -1.5, -2.5]
    for size, repeat in [((8, 1), 1), ((1, 8), 1), ((8, 17), 17)]:
        mask = Image.frombytes(mode, size, row * repeat, bit_depth=depth)
        field = ImageFilter.distance_field(mask, threshold=cutoff / ((1 << depth) - 1))
        assert field.tobytes() == pack("<8f", *expected) * repeat
        capped = ImageFilter.distance_field(mask, max_distance=0.5)
        assert capped.tobytes() == pack("<8f", *(0.5 if value > 0 else -0.5 for value in expected)) * repeat


def test_distance_field_alpha_and_uniform_masks() -> None:
    mask = Image.frombytes("RGBA", (3, 1), pack("<4H", 4095, 4095, 4095, 2047) * 3, bit_depth=12)
    mask.putpixel((1, 0), (0, 0, 0, 2048))
    result = ImageFilter.distance_field(mask, max_distance=0.25)
    assert [result.getpixel((x, 0)) for x in range(3)] == [-0.25, 0.25, -0.25]
    assert ImageFilter.distance_field(Image.new("1", (1, 1), 1), max_distance=9).getpixel((0, 0)) == 9
    assert ImageFilter.distance_field(Image.new("L", (1, 1)), max_distance=9).getpixel((0, 0)) == -9
    with pytest.raises(ValueError, match="threshold"):
        ImageFilter.distance_field(mask, threshold=float("nan"))
