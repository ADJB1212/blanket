import pytest
from helpers import assert_pixels_equal

from blanket import Image, ImageDraw


@pytest.mark.parametrize("mode", ["L", "RGB", "RGBA"])
@pytest.mark.parametrize("shape", ["polygon", "line", "ellipse"])
def test_drawing_clips_coordinates_across_the_i64_range(mode: str, shape: str) -> None:
    image = Image.new(mode, (3, 3))
    draw = ImageDraw.Draw(image)
    low, high = -(1 << 63), (1 << 63) - 1
    if shape == "polygon":
        draw.polygon([(low, low), (high, low), (high, high), (low, high)], fill="white")
    elif shape == "line":
        draw.line([(low, 1), (high, 1)], fill="white", width=3)
    else:
        draw.ellipse((low, low, high, high), fill="white")
    assert_pixels_equal(image, Image.new(mode, image.size, "white"))


@pytest.mark.parametrize("origin", [-(1 << 63), (1 << 63) - 11])
def test_ellipse_outside_canvas_with_extreme_origin_and_width(origin: int) -> None:
    image = Image.new("L", (3, 3))
    ImageDraw.Draw(image).ellipse((origin, origin, origin + 10, origin + 10), outline=255, width=(1 << 63) - 1)
    assert image.tobytes() == bytes(9)


@pytest.mark.parametrize("antialias", [False, True])
def test_path_limits_coordinates_to_the_rasterizer_range(antialias: bool) -> None:
    def square(size: float) -> ImageDraw.BezierPath:
        path = ImageDraw.BezierPath()
        path.move_to(-size, -size)
        for point in ((size, -size), (size, size), (-size, size)):
            path.line_to(*point)
        path.close()
        return path

    image = Image.new("L", (30, 20))
    draw = ImageDraw.Draw(image, antialias=antialias)
    with pytest.raises(ValueError, match="between -1e8 and 1e8"):
        square(2e8)
    with pytest.raises(ValueError, match="at most 1e8"):
        draw.path(square(5), outline=255, width=2e8)
    with pytest.raises(ValueError, match="between -1e8 and 1e8"):
        draw.path(square(1e8), fill=255, outline=255, width=1000)
    assert image.tobytes() == bytes(600)
    draw.path(square(1e8), fill=255)
    assert image.tobytes() == b"\xff" * 600


def test_curve_rejects_unrepresentable_extents_without_panicking() -> None:
    image = Image.new("L", (3, 3))
    low, high = -(1 << 63), (1 << 63) - 1
    with pytest.raises(ValueError, match="ellipse bounds are too large"):
        ImageDraw.Draw(image).arc((low, low, high, high), 0, 90, fill=255)


def test_ellipse_extreme_stroke_width_matches_filled_ellipse() -> None:
    actual = Image.new("L", (7, 7))
    expected = actual.copy()
    ImageDraw.Draw(actual).ellipse((1, 1, 5, 5), outline=255, width=(1 << 63) - 1)
    ImageDraw.Draw(expected).ellipse((1, 1, 5, 5), fill=255)
    assert_pixels_equal(actual, expected)
