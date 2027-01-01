from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from itertools import pairwise

import pytest
from helpers import assert_drawing_equal, assert_raises, new_pair
from PIL import Image as PILImage, ImageDraw as PILDraw, ImageFont as PILFont

from blanket import Image, ImageDraw
from blanket._blanket import draw_path


@pytest.mark.parametrize("sides", [3, 4, 7, 32])
@pytest.mark.parametrize("rotation", [-721.5, -45, 0, 22.5, 450])
@pytest.mark.parametrize("circle", [(2.675, -0.125, 0.135), (-7.25, 11.125, 23.675)])
def test_native_polygon_vertices_preserve_decimal_rounding(circle, sides, rotation):
    assert ImageDraw._compute_regular_polygon_vertices(circle, sides, rotation) == PILDraw._compute_regular_polygon_vertices(circle, sides, rotation)


def test_native_outline_curves_preserve_position_and_transform():
    outline = ImageDraw.Outline()
    outline.move(-3.25, 2.75)
    outline.curve(-5.5, 10.25, 8.5, -4.75, 12.25, 6.5)
    assert len(outline.edges) == 32
    assert outline.edges[0][0] == (-3, 2)
    assert outline.edges[-1][1] == (12, 7)
    assert (outline.x, outline.y) == (12.75, 7.0)
    outline.curve(17.5, -3.25, 20.5, 17.5, 21.25, 9.75)
    assert len(outline.edges) == 64
    assert outline.edges[32][0] == (12, 7)
    outline.transform((0.5, -0.25, 2.5, 0.25, 1.5, -1))
    assert (outline.x, outline.y, outline.x0, outline.y0) == (10, 19, 0, 2)
    outline.close()
    assert outline.edges[-1] == ((10, 19), (0, 2))


@pytest.mark.parametrize(("points", "midpoint"), [([(4, 16), (16, 0), (28, 16)], (16, 8)), ([(4, 16), (4, 0), (28, 0), (28, 16)], (16, 4))])
@pytest.mark.parametrize("antialias", [False, True])
def test_bezier_strokes(points, midpoint, antialias):
    image = Image.new("L", (33, 25))
    ImageDraw.Draw(image, antialias=antialias).bezier(points, fill=255, width=3)

    for point in (points[0], midpoint, points[-1]):
        assert image.getpixel(point) == 255
    assert image.getpixel((16, 16)) == 0
    assert any(0 < pixel < 255 for pixel in image.tobytes()) == antialias


def test_bezier_fractional_coordinates_clip_and_blend_once():
    image = Image.new("RGB", (10, 8))
    draw = ImageDraw.Draw(image, "RGBA")
    draw.bezier((-4.0, 3.75, 24.0, 3.75, -4.0, 3.75), fill=(255, 0, 0, 128))

    assert [image.getpixel((x, 4)) for x in range(10)] == [(128, 0, 0)] * 10
    assert image.getpixel((0, 3)) == (0, 0, 0)


@pytest.mark.parametrize("points", [[], [(2, 3)] * 5, [(0, 0), (float("nan"), 0), (3, 3)]])
def test_bezier_rejects_invalid_geometry(points):
    image = Image.new("L", (8, 8))
    with pytest.raises(ValueError):
        ImageDraw.Draw(image).bezier(points)
    assert image.getbbox() is None


def test_bezier_path_connects_curves_and_closes_only_the_fill():
    path = ImageDraw.BezierPath()
    path.move_to(4, 22)
    path.quadratic_to(4, 6, 16, 6)
    path.cubic_to(24, 6, 28, 12, 28, 22)
    image = Image.new("RGB", (33, 28))
    drawing = ImageDraw.Draw(image, antialias=True)
    drawing.path(path, fill="red", outline="white", width=3)
    assert image.getpixel((16, 6)) == (255, 255, 255)
    assert image.getpixel((16, 18)) == (255, 0, 0)
    assert image.getpixel((16, 22))[1] == 0
    assert image.getpixel((16, 25)) == (0, 0, 0)

    path.close()
    drawing.path(path, outline="white", width=3)
    assert image.getpixel((16, 22)) == (255, 255, 255)


@pytest.mark.parametrize(("rule", "reverse", "center"), [("nonzero", False, 255), ("nonzero", True, 0), ("evenodd", False, 0), ("evenodd", True, 0)])
def test_bezier_path_fill_rules(rule, reverse, center):
    path = ImageDraw.BezierPath()
    for points in [[(2, 2), (26, 2), (26, 26), (2, 26)], [(8, 8), (20, 8), (20, 20), (8, 20)][:: -1 if reverse else 1]]:
        path.move_to(*points[0])
        for point in points[1:]:
            path.line_to(*point)
        path.close()
    image = Image.new("L", (30, 30))
    ImageDraw.Draw(image).path(path, fill=255, fill_rule=rule)
    assert image.getpixel((4, 4)) == 255
    assert image.getpixel((14, 14)) == center
    assert image.getpixel((28, 28)) == 0


@pytest.mark.parametrize(("cap", "past_end", "corner"), [("butt", 0, 0), ("round", 255, 0), ("square", 255, 255)])
def test_bezier_path_caps(cap, past_end, corner):
    path = ImageDraw.BezierPath()
    path.move_to(8, 10)
    path.line_to(20, 10)
    image = Image.new("L", (28, 24))
    ImageDraw.Draw(image).path(path, outline=255, width=8, cap=cap)
    assert image.getpixel((5, 10)) == past_end
    assert image.getpixel((5, 7)) == corner


@pytest.mark.parametrize(("join", "miter_limit", "edge", "corner"), [("bevel", 4, 0, 0), ("round", 4, 255, 0), ("miter", 4, 255, 255), ("miter", 1, 0, 0)])
def test_bezier_path_joins(join, miter_limit, edge, corner):
    path = ImageDraw.BezierPath()
    path.move_to(6, 14)
    path.line_to(16, 14)
    path.line_to(16, 24)
    image = Image.new("L", (30, 30))
    ImageDraw.Draw(image).path(path, outline=255, width=8, join=join, miter_limit=miter_limit)
    assert image.getpixel((18, 11)) == edge
    assert image.getpixel((19, 11)) == corner


@pytest.mark.parametrize(("offset", "pixels"), [(0, [255, 0, 255]), (4, [0, 255, 0]), (-4, [0, 255, 0])])
def test_bezier_path_dash_phase_across_tiles(offset, pixels):
    path = ImageDraw.BezierPath()
    path.move_to(0, 6)
    path.line_to(1050, 6)
    path.move_to(0, 12)
    path.line_to(1050, 12)
    image = Image.new("L", (1050, 18))
    ImageDraw.Draw(image).path(path, outline=255, width=2, cap="butt", dash=[4], dash_offset=offset)
    for y in (6, 12):
        for tile in (0, 512, 1024):
            assert [image.getpixel((tile + x, y)) for x in (2, 6, 10)] == pixels


def test_bezier_path_dash_joins_at_closed_seam():
    path = ImageDraw.BezierPath()
    path.move_to(10, 10)
    path.line_to(30, 10)
    path.line_to(30, 30)
    path.line_to(10, 30)
    path.close()
    solid = Image.new("L", (40, 40))
    dashed = solid.copy()
    options = {"outline": 255, "width": 8, "join": "miter", "cap": "butt"}
    ImageDraw.Draw(solid).path(path, **options)
    ImageDraw.Draw(dashed).path(path, dash=(100, 3), **options)
    assert dashed.tobytes() == solid.tobytes()


def test_bezier_path_blends_once_at_overlapping_contours():
    path = ImageDraw.BezierPath()
    for x in (2, 5):
        path.move_to(x, 6)
        path.line_to(x + 8, 6)
    image = Image.new("RGB", (16, 14))
    ImageDraw.Draw(image, "RGBA").path(path, outline=(255, 0, 0, 128), width=4)
    assert image.getpixel((4, 6)) == image.getpixel((7, 6)) == (128, 0, 0)


@pytest.mark.parametrize("options", [{"join": "invalid"}, {"cap": "invalid"}, {"dash": [3, 0]}, {"dash_offset": float("inf")}, {"width": -1}, {"fill_rule": "invalid"}])
def test_bezier_path_invalid_style_leaves_image_unchanged(options):
    path = ImageDraw.BezierPath()
    with pytest.raises(ValueError, match="move_to"):
        path.line_to(1, 1)
    path.move_to(2, 2)
    with pytest.raises(ValueError, match="finite"):
        path.quadratic_to(float("nan"), 4, 5, 5)
    path.line_to(8, 2)
    path.line_to(8, 8)
    image = Image.new("L", (12, 12))
    with pytest.raises(ValueError):
        ImageDraw.Draw(image).path(path, fill=255, outline=255, **options)
    assert image.getbbox() is None


@pytest.mark.parametrize("bounds", [((1, 1, 6, 6), (8, 8, 13, 13)), ((1, 1, 13, 13), (4, 4, 10, 10))])
def test_shape_keeps_separate_outline_subpaths(bounds):
    actual, expected = new_pair("L", (16, 16), 0)
    for image, module in [(actual, ImageDraw), (expected, PILDraw)]:
        outline = module.Outline()
        for left, top, right, bottom in bounds:
            outline.move(left, top)
            outline.line(right, top)
            outline.line(right, bottom)
            outline.line(left, bottom)
            outline.close()
        module.Draw(image).shape(outline, fill=193)
    assert actual.tobytes() == expected.tobytes()


@pytest.mark.parametrize("blend", [False, True])
@pytest.mark.parametrize("offset", [-31, 0, 37])
def test_polygon_horizontal_edges_and_reused_scanlines_match_pillow(blend: bool, offset: int) -> None:
    points = [(2, -9), (27, -9), (27, 3), (8, 3), (8, 11), (25, 11), (25, 19), (2, 19), (2, 27), (30, 27), (30, 41), (1, 41)]
    points = [(x, y + offset) for x, y in points]
    actual, expected = new_pair("RGB", (33, 35), (11, 29, 47))
    ink = (171, 83, 39, 117) if blend else (171, 83, 39)
    assert_drawing_equal(actual, expected, "polygon", points, fill=ink, draw_mode="RGBA" if blend else None)


@pytest.mark.parametrize("bounds", [(1, -13, 31, 27), (1, 17, 31, 57), (1, 45, 31, 85)])
@pytest.mark.parametrize("filled", [False, True])
def test_ellipse_clipped_scanlines_match_pillow(bounds, filled: bool) -> None:
    actual, expected = new_pair("RGB", (33, 35), (11, 29, 47))
    options = {"fill" if filled else "outline": (171, 83, 39, 117)}
    assert_drawing_equal(actual, expected, "ellipse", bounds, **options, draw_mode="RGBA")


@pytest.mark.parametrize("style", ["fill", "outline", "line"])
@pytest.mark.parametrize("antialias", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
def test_sorted_path_edges_match_independently_clipped_bands(style: str, antialias: bool, reverse: bool) -> None:
    count = 129 if style == "fill" else 1025
    points = [((i * 71 % 31) - 4.375, (i * 53 % 173) - 24.125) for i in range(count)]
    if reverse:
        points.reverse()
    actual = Image.new("L", (23, 137), 23)
    draw_path(actual._native, points, 193, 3.0, style, False, antialias)
    expected = bytearray()
    for top in range(0, actual.height, 16):
        band = Image.new("L", (actual.width, min(16, actual.height - top)), 23)
        draw_path(band._native, [(x, y - top) for x, y in points], 193, 3.0, style, False, antialias)
        expected.extend(band.tobytes())
    assert actual.tobytes() == expected


@pytest.mark.parametrize("style", ["fill", "outline", "line"])
def test_path_scanlines_match_scalar_coverage(style, subtests: pytest.Subtests) -> None:
    for antialias in [False, True]:
        for width in [3, 7]:
            for points in [
                [(3.0, 4.0)],
                [(1.0, 2.0), (12.0, 2.0)],
                [(-100.5, -80.0), (100.0, -80.0), (100.0, 80.0), (-100.5, 80.0)],
                [(1.25, 1.5), (13.5, 10.25), (1.25, 10.25), (13.5, 1.5)],
                [(2.0, 2.0), (12.0, 2.0), (12.0, 2.0), (7.0, 6.0), (12.0, 10.0), (2.0, 10.0)],
                [((i * 71 % 23) - 4.375, (i * 53 % 19) - 3.125) for i in range(73)],
                [((i * 71 % 61) - 24.375, (i * 53 % 19) - 3.125) for i in range(97)],
            ]:
                with subtests.test(style=style, antialias=antialias, width=width, points=points):
                    actual = Image.new("L", (15, 13), 23)
                    draw_path(actual._native, points, 193, width, style, False, antialias)
                    edges = list(pairwise(points))
                    if style != "line":
                        edges.append((points[-1], points[0]))

                    def distance_squared(point, a, b):
                        dx, dy = b[0] - a[0], b[1] - a[1]
                        length = dx * dx + dy * dy
                        t = max(0.0, min(1.0, ((point[0] - a[0]) * dx + (point[1] - a[1]) * dy) / length)) if length else 0.0
                        return (point[0] - a[0] - t * dx) ** 2 + (point[1] - a[1] - t * dy) ** 2

                    def hit(point):
                        if style != "fill":
                            return any(distance_squared(point, a, b) < (width / 2) ** 2 + 1e-12 for a, b in edges)
                        inside = False
                        for a, b in edges:
                            if distance_squared(point, a, b) < 1e-12:
                                return True
                            if (b[1] > point[1]) != (a[1] > point[1]) and point[0] < (a[0] - b[0]) * (point[1] - b[1]) / (a[1] - b[1]) + b[0]:
                                inside = not inside
                        return inside

                    samples = 4 if antialias else 1
                    expected = bytearray()
                    for y in range(13):
                        for x in range(15):
                            count = sum(hit((x + (sx + 0.5) / samples - 0.5, y + (sy + 0.5) / samples - 0.5)) for sy in range(samples) for sx in range(samples))
                            coverage = (count * 255 + samples * samples // 2) // (samples * samples)
                            expected.append((23 * (255 - coverage) + 193 * coverage + 127) // 255)
                    assert actual.tobytes() == expected


@pytest.mark.parametrize(("mode", "ink"), [("L", 117), ("RGB", (23, 81, 157)), ("RGBA", (23, 81, 157, 91)), ("I", -100), ("F", 1.5), ("I;16", 500)])
def test_thin_lines_match_pillow(mode: str, ink: object, subtests: pytest.Subtests) -> None:
    for points in [[(1, 2), (12, 9)], [(12, 9), (1, 2)], [(-4, -3), (20, 10)], [(0, 0), (7, 14)], [(7, 14), (0, 0)], [(2, 2), (2, 2)], [(2, 2), (2, 9), (8, 9)]]:
        with subtests.test(points=points, mode=mode, ink=ink):
            actual, expected = new_pair(mode, (15, 15))
            assert_drawing_equal(actual, expected, "line", points, fill=ink)


@pytest.mark.parametrize("vertical", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
def test_short_line_segments_on_large_canvas(vertical: bool, reverse: bool) -> None:
    size = (3, 32769) if vertical else (32769, 3)
    points = [(i, i % 3) for i in range(-5, 257)] + [(32770, 1), (32780, 2)]
    if vertical:
        points = [(y, x) for x, y in points]
    if reverse:
        points.reverse()
    actual, expected = new_pair("RGB", size)
    assert_drawing_equal(actual, expected, "line", points, fill=(23, 81, 157, 91), draw_mode="RGBA")


@pytest.mark.parametrize(
    ("mode", "ink"),
    [
        ("1", 1),
        ("L", 117),
        ("LA", (117, 81)),
        ("RGB", (23, 81, 157)),
        ("RGBA", (23, 81, 157, 91)),
        ("HSV", (23, 81, 157)),
        ("YCbCr", (23, 81, 157)),
        ("LAB", (23, 81, 157)),
        ("CMYK", (23, 81, 157, 91)),
        ("P", 7),
        ("PA", (7, 81)),
        ("I", -123456),
        ("F", 1.5),
        ("I;16", 12000),
        ("I;16L", 12000),
        ("I;16B", 12000),
    ],
)
def test_geometry_supports_modes(mode: str, ink: object, subtests: pytest.Subtests) -> None:
    for operation in ["line", "polygon", "ellipse", "arc", "chord", "pieslice", "rounded_rectangle", "regular_polygon"]:
        with subtests.test(operation=operation, mode=mode, ink=ink):
            image = Image.new(mode, (19, 17))
            draw = ImageDraw.Draw(image)
            args = [(2, 2, 15, 13)]
            if operation in ("arc", "chord", "pieslice"):
                args += [20, 280]
            elif operation == "regular_polygon":
                args = [((9, 8), 6), 5]
            elif operation == "polygon":
                args = [[(2, 2), (15, 2), (9, 13)]]
            before = image.tobytes()
            getattr(draw, operation)(*args, fill=ink, width=2)
            assert image.tobytes() != before
            assert image.mode == mode
            assert image.size == (19, 17)


@pytest.mark.parametrize("operation", ["ellipse", "chord", "pieslice", "polygon", "rounded_rectangle", "regular_polygon"])
def test_fill_and_outline(operation: str) -> None:
    image = Image.new("L", (31, 31))
    args = [(3, 3, 27, 27)]
    if operation in ("chord", "pieslice"):
        args += [0, 270]
    elif operation == "regular_polygon":
        args = [((15, 15), 12), 6]
    elif operation == "polygon":
        args = [[(3, 3), (27, 3), (15, 27)]]
    ImageDraw.Draw(image).__getattribute__(operation)(*args, fill=71, outline=201, width=3)
    assert 71 in image.tobytes()
    assert 201 in image.tobytes()
    assert image.getpixel((0, 0)) == 0


@pytest.mark.parametrize("mode", ["L", "RGB", "RGBA"])
@pytest.mark.parametrize("operation", ["line", "ellipse", "polygon", "rounded_rectangle"])
def test_antialias_produces_coverage(mode: str, operation: str) -> None:
    image = Image.new(mode, (24, 24))
    draw = ImageDraw.Draw(image, antialias=True)
    coords = [(3, 3), (20, 8), (7, 20)] if operation == "polygon" else (3, 3, 20, 20)
    kwargs = {"radius": 5} if operation == "rounded_rectangle" else {}
    getattr(draw, operation)(coords, fill=255 if mode == "L" else "white", **kwargs)
    assert any(0 < sample < 255 for sample in image.tobytes())


@pytest.mark.parametrize("mode", ["1", "P", "PA", "I", "F", "I;16", "I;16L", "I;16B"])
def test_antialias_rejects_noncoverage_modes(mode: str) -> None:
    image = Image.new(mode, (10, 10))
    before = image.tobytes()
    assert_raises(ValueError, lambda: ImageDraw.Draw(image, antialias=True).ellipse((1, 1, 8, 8), fill=1), match="anti-aliasing")
    assert image.tobytes() == before


def test_clipping_and_single_alpha_blend() -> None:
    image = Image.new("RGB", (10, 10), (0, 0, 100))
    draw = ImageDraw.Draw(image, "RGBA")
    draw.polygon([(-10, -10), (20, -10), (20, 20), (-10, 20)], fill=(200, 0, 0, 128))
    assert image.getpixel((5, 5)) == (100, 0, 50)
    assert len(set(image.tobytes()[::3])) == 1


@pytest.mark.parametrize(("mode", "ink"), [("L", 117), ("RGB", (23, 81, 157)), ("RGBA", (23, 81, 157, 91)), ("I", -100), ("F", 1.5), ("I;16B", 500)])
def test_filled_circle_matches_pillow(mode: str, ink: object) -> None:
    actual, expected = new_pair(mode, (15, 15))
    assert_drawing_equal(actual, expected, "ellipse", (2, 2, 12, 12), fill=ink)


def test_curved_shape_interiors_and_selected_corners() -> None:
    chord = Image.new("L", (25, 25))
    pie = Image.new("L", chord.size)
    ImageDraw.Draw(chord).chord((2, 2, 22, 22), 0, 90, fill=255)
    ImageDraw.Draw(pie).pieslice((2, 2, 22, 22), 0, 90, fill=255)
    assert chord.getpixel((12, 12)) == 0
    assert pie.getpixel((12, 12)) == 255
    assert chord.getpixel((18, 18)) == pie.getpixel((18, 18)) == 255
    assert pie.getpixel((6, 6)) == 0
    rounded = Image.new("L", chord.size)
    ImageDraw.Draw(rounded).rounded_rectangle((2, 2, 22, 22), radius=5, corners=(False, True, True, True), fill=255)
    assert rounded.getpixel((2, 2)) == 255
    assert rounded.getpixel((22, 2)) == 0
    assert rounded.getpixel((12, 12)) == 255


def test_polygon_fill_includes_edges() -> None:
    actual, expected = new_pair("L", (15, 15))
    coords = [(2, 2), (12, 2), (12, 12), (2, 12)]
    assert_drawing_equal(actual, expected, "polygon", coords, fill=255, outline=100, width=1)


@pytest.mark.parametrize(("mode", "ink", "draw_mode"), [("L", 117, None), ("RGB", (23, 81, 157), None), ("RGBA", (23, 81, 157, 91), None), ("RGB", (23, 81, 157, 91), "RGBA"), ("I", -123456, None), ("I;16B", 12000, None)])
@pytest.mark.parametrize("width", [2, 3, 7, 20])
def test_outline_spans_match_pillow(mode, ink, draw_mode, width, subtests):
    polygons = [[(2, 2), (26, 2), (26, 22), (2, 22)], [(-9, 3), (14, -8), (40, 17), (5, 30)], [(1, 1), (27, 1), (27, 22), (18, 22), (18, 8), (9, 8), (9, 22), (1, 22)], [(1, 1), (27, 22), (1, 22), (27, 1)], [(2, 2), (2, 2), (26, 2), (14, 22)]]
    for coords in polygons:
        with subtests.test(coords=coords):
            actual, expected = new_pair(mode, (29, 25))
            assert_drawing_equal(actual, expected, "polygon", coords, outline=ink, width=width, draw_mode=draw_mode)
    for bounds in [(2, 2, 26, 22), (-10, -10, 20, 20), (10, 10, 40, 40), (-20, -20, -2, -2)]:
        with subtests.test(bounds=bounds):
            actual, expected = new_pair(mode, (29, 25))
            assert_drawing_equal(actual, expected, "rectangle", bounds, outline=ink, width=width, draw_mode=draw_mode)


@pytest.mark.parametrize("operation", ["arc", "chord", "pieslice"])
def test_zero_sweep_draws_nothing(operation: str) -> None:
    image = Image.new("L", (10, 10))
    getattr(ImageDraw.Draw(image), operation)((1, 1, 8, 8), 30, 30, fill=255)
    assert image.tobytes() == bytes(100)


@pytest.mark.parametrize("border", [None, 200])
@pytest.mark.parametrize("threshold", [0, 3, 10])
def test_floodfill_matches_pillow(border: int | None, threshold: int) -> None:
    raw = bytes([200] * 7 + [200, 10, 11, 14, 19, 30, 200] * 5 + [200] * 7)
    actual = Image.frombytes("L", (7, 7), raw)
    expected = PILImage.frombytes("L", actual.size, raw)
    ImageDraw.floodfill(actual, (2, 2), 100, border=border, thresh=threshold)
    PILDraw.floodfill(expected, (2, 2), 100, border=border, thresh=threshold)
    assert actual.tobytes() == expected.tobytes()


def test_floodfill_starts_from_a_border_seed() -> None:
    raw = bytes([0, 0, 7, 0, 7, 0])
    actual, expected = Image.frombytes("L", (6, 1), raw), PILImage.frombytes("L", (6, 1), raw)
    ImageDraw.floodfill(actual, (2, 0), 9, border=7)
    PILDraw.floodfill(expected, (2, 0), 9, border=7)
    assert actual.tobytes() == expected.tobytes() == bytes([9, 9, 9, 9, 7, 0])


@pytest.mark.parametrize(("mode", "fill"), [("L", 100), ("RGB", (10, 20, 30)), ("RGBA", (10, 20, 30, 40))])
@pytest.mark.parametrize("border", [False, True])
def test_floodfill_connected_region_and_holes(mode: str, fill: object, border: bool) -> None:
    actual, expected = new_pair(mode, (97, 89), 0)
    for image, module in ((actual, ImageDraw), (expected, PILDraw)):
        draw = module.Draw(image)
        draw.rectangle((0, 0, 96, 88), outline="white")
        for x in range(5, 90, 7):
            draw.line([(x, 3), (x, 80)], fill="white")
        module.floodfill(image, (1, 1), fill, border=image.getpixel((0, 0)) if border else None)
    assert actual.tobytes() == expected.tobytes()


@pytest.mark.parametrize(("mode", "value", "background"), [("RGB", (1, 2, 3), (1, 2, 4)), ("RGBA", (1, 2, 3, 4), (1, 2, 3, 5)), ("I", -7, -8), ("F", 1.25, 1.5), ("I;16B", 1000, 1001), ("P", 7, 8)])
def test_floodfill_modes_and_diagonal_separation(mode: str, value: object, background: object) -> None:
    image = Image.new(mode, (3, 3), background)
    image.putpixel((0, 0), value)
    image.putpixel((1, 1), value)
    ImageDraw.floodfill(image, (0, 0), background)
    assert image.getpixel((0, 0)) == background
    assert image.getpixel((1, 1)) == value
    ImageDraw.floodfill(image, (-1, 0), value)
    ImageDraw.floodfill(image, (3, 3), value)
    assert image.getpixel((2, 2)) == background


@pytest.mark.parametrize(("mode", "value"), [("L", 117), ("LA", (117, 81)), ("RGB", (117, 81, 39)), ("RGBA", (117, 81, 39, 17)), ("I", -7), ("F", 1.25), ("I;16B", 1000), ("P", 7), ("PA", (7, 81))])
@pytest.mark.parametrize("border", [False, True])
def test_floodfill_scanlines_expand_merge_and_preserve_enclosed_regions(mode: str, value: object, border: bool) -> None:
    rows = ["####....#####", "##........###", "##..##..##.##", "##..##..##.##", "##.........##", "########..###", "...#####..###", "...#####....#", "#############"]
    image = Image.new(mode, (len(rows[0]), len(rows)))
    barrier = (255,) * len(image.getbands()) if len(image.getbands()) > 1 else 255
    for y, row in enumerate(rows):
        for x, cell in enumerate(row):
            if cell == "#":
                image.putpixel((x, y), barrier)
    # A prefilled pixel must not disconnect the surrounding eligible region.
    image.putpixel((5, 1), value)
    expected = image.copy()
    pending = [(4, 0)]
    visited = set(pending)
    while pending:
        x, y = pending.pop()
        if expected.getpixel((x, y)) != 0 and expected.getpixel((x, y)) != (0,) * len(image.getbands()):
            continue
        expected.putpixel((x, y), value)
        for neighbor in [(x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)]:
            if 0 <= neighbor[0] < image.width and 0 <= neighbor[1] < image.height and neighbor not in visited:
                pending.append(neighbor)
                visited.add(neighbor)
    ImageDraw.floodfill(image, (4, 0), value, border=barrier if border else None)
    assert image.tobytes() == expected.tobytes()


def test_drawing_independent_images_in_threads_matches_serial() -> None:
    def render(index: int) -> bytes:
        image = Image.new("RGBA", (73, 67))
        draw = ImageDraw.Draw(image)
        draw.point([(index, index), (2, 3)], fill="white")
        draw.rectangle((2, 2, 65, 61), fill="blue", outline="white", width=3)
        draw.ellipse((5, 5, 60, 57), fill="red")
        draw.polygon([(4, 4), (20, 60), (60, 20)], fill="green")
        draw.text((4, 4), "Ab", fill="white", stroke_width=2)
        return image.tobytes()

    expected = [render(index) for index in range(8)]
    with ThreadPoolExecutor(max_workers=4) as executor:
        assert list(executor.map(render, range(8))) == expected


@pytest.mark.parametrize("mode", ["1", "L", "RGB", "RGBA", "I", "F", "P"])
def test_default_bitmap_text(mode: str) -> None:
    image = Image.new(mode, (100, 40))
    draw = ImageDraw.Draw(image)
    draw.text((2, 2), "Hello 123!", fill=1 if mode in ("1", "I", "F", "P") else "white")
    assert any(image.tobytes())
    assert draw.textlength("Hello") == 40
    assert draw.textbbox((2, 2), "Hello") == (2, 2, 42, 10)
    assert draw.textbbox((20, 20), "A", anchor="mm") == (16, 16, 24, 24)
    draw.multiline_text((2, 15), "A\nBB", fill=1, align="right")
    assert draw.multiline_textbbox((2, 15), "A\nBB", align="right") == (2, 15, 18, 35)


@pytest.mark.parametrize("mode", ["L", "RGB", "RGBA"])
@pytest.mark.parametrize("anchor", [None, "la", "mm", "rs"])
def test_supplied_font_matches_pillow(mode: str, anchor: str | None) -> None:
    font = PILFont.load_default(size=13)
    actual, expected = new_pair(mode, (100, 40))
    for module, image in ((ImageDraw, actual), (PILDraw, expected)):
        draw = module.Draw(image)
        draw.text((40, 20), "Hello!", font=font, fill="white", anchor=anchor)
    assert actual.tobytes() == expected.tobytes()
    draw = ImageDraw.Draw(actual)
    reference = PILDraw.Draw(expected)
    assert draw.textlength("Hello!", font=font) == reference.textlength("Hello!", font=font)
    assert draw.textbbox((40, 20), "Hello!", font=font, anchor=anchor) == reference.textbbox((40, 20), "Hello!", font=font, anchor=anchor)


@pytest.mark.parametrize("anchor", [None, "la", "mm", "rd", "ms"])
@pytest.mark.parametrize("align", ["left", "center", "right"])
def test_multiline_text_layout_and_stroke_bounds(anchor: str | None, align: str) -> None:
    font = PILFont.load_default(size=13)
    actual, expected = new_pair("L", (100, 60))
    draw = ImageDraw.Draw(actual)
    reference = PILDraw.Draw(expected)
    draw.multiline_text((40, 25), "Hello\nWorld!", fill=255, font=font, align=align, anchor=anchor, spacing=6)
    reference.multiline_text((40, 25), "Hello\nWorld!", fill=255, font=font, align=align, anchor=anchor, spacing=6)
    assert actual.tobytes() == expected.tobytes()
    assert draw.multiline_textbbox((40, 25), "Hello\nWorld!", font=font, align=align, anchor=anchor, spacing=6) == reference.multiline_textbbox((40, 25), "Hello\nWorld!", font=font, align=align, anchor=anchor, spacing=6)
    default = Image.new("L", (30, 20))
    ImageDraw.Draw(default).text((3, 3), "A", fill=100, stroke_width=2, stroke_fill=255)
    assert {0, 100, 255} <= set(default.tobytes())
    assert ImageDraw.Draw(default).textbbox((3, 3), "A", stroke_width=2) == (1, 1, 13, 13)


@pytest.mark.parametrize(("mode", "draw_mode"), [("L", None), ("RGB", None), ("RGBA", None), ("RGB", "RGBA")])
@pytest.mark.parametrize("stroke_fill", [None, "red"])
def test_supplied_font_stroke_and_fractional_position(mode: str, draw_mode: str | None, stroke_fill: str | None) -> None:
    font = PILFont.load_default(size=15)
    actual, expected = new_pair(mode, (100, 40), 37)
    for module, image in ((ImageDraw, actual), (PILDraw, expected)):
        module.Draw(image, draw_mode).text((20.5, 10.75), "Ab!", font=font, fill="white", stroke_fill=stroke_fill, stroke_width=2)
    assert actual.tobytes() == expected.tobytes()


@pytest.mark.parametrize("mode", ["1", "P"])
def test_supplied_font_binary_masks_match_pillow(mode: str) -> None:
    font = PILFont.load_default(size=15)
    actual, expected = Image.new(mode, (50, 30)), PILImage.new(mode, (50, 30))
    for module, image in ((ImageDraw, actual), (PILDraw, expected)):
        module.Draw(image).text((3.5, 3), "Ab!", font=font, fill=1)
    assert actual.tobytes() == expected.tobytes()
    for fontmode in ("1", "L"):
        mask, _ = font.getmask2("Ab!", fontmode)
        assert ImageDraw._mask_bytes(mask) == bytes(mask)


def test_point_coordinates_truncate_and_reject_malformed_input() -> None:
    image = Image.new("L", (10, 10))
    draw = ImageDraw.Draw(image)
    draw.point((2, 3), fill=9)
    draw.point([2.7, -0.5, 4, 4], fill=7)
    draw.point([[1, 1], (5.9, 5.1)], fill=5)
    draw.point(((x, 9 - x) for x in range(2)), fill=3)
    draw.point([], fill=2)
    expected = {(2, 3): 9, (2, 0): 7, (4, 4): 7, (1, 1): 5, (5, 5): 5, (0, 9): 3, (1, 8): 3}
    assert {(x, y): image.getpixel((x, y)) for x in range(10) for y in range(10) if image.getpixel((x, y))} == expected
    for coords, error in (([1, 2, 3], ValueError), ([(1, 2, 3)], ValueError), ([(1,)], ValueError), ([float("nan"), 0], ValueError), ([float("inf"), 0], OverflowError), (["a", "b"], TypeError)):
        assert_raises(error, lambda coords=coords: draw.point(coords, fill=1))


def test_native_outline_exposes_float_positions_and_edge_copies() -> None:
    outline = ImageDraw.Outline()
    assert (outline.x, outline.y, outline.x0, outline.y0, outline.edges) == (0.0, 0.0, 0.0, 0.0, [])
    outline.move(1, 2)
    outline.line(4.5, 6.5)
    outline.edges.clear()
    assert outline.edges == [((1, 2), (4, 6))]
    assert (outline.x, outline.y, outline.x0, outline.y0) == (4.5, 6.5, 1.0, 2.0)
    outline.close()
    assert outline.edges[-1] == ((4, 6), (1, 2))
    assert_raises(ValueError, lambda: outline.line(float("nan"), 0))
    assert outline.edges[-1] == ((4, 6), (1, 2))


@pytest.mark.parametrize("background", [(30, 80, 110, 91), (30, 80, 110, 0), (30, 80, 110, 255)])
def test_translucent_rgba_font_masks_match_pillow(background: tuple[int, ...]) -> None:
    font = PILFont.load_default(size=15)
    actual, expected = new_pair("RGBA", (50, 30), background)
    for module, image in ((ImageDraw, actual), (PILDraw, expected)):
        module.Draw(image).text((3, 3), "Ab", fill=(211, 20, 141, 128), font=font)
    assert actual.tobytes() == expected.tobytes()


def test_invalid_geometry_and_text() -> None:
    draw = ImageDraw.Draw(Image.new("L", (10, 10)))
    assert_raises(ValueError, lambda: draw.regular_polygon((5, 5, -1), 4))
    assert_raises(ValueError, lambda: draw.polygon([(1, 1)]))
    assert_raises(ValueError, lambda: draw.ellipse((5, 5, 2, 2), fill=255))
    assert_raises(ValueError, lambda: draw.arc((0, 0, 5, 5), float("nan"), 90))
    assert_raises(ValueError, lambda: draw.textlength("A\nB"))
    assert_raises(ValueError, lambda: draw.multiline_text((0, 0), "A\nB", align="invalid"))
    assert_raises(ValueError, lambda: draw.text((0, 0), "A", stroke_width=-1))
    assert_raises(ValueError, lambda: ImageDraw.floodfill(draw.im, (0, 0), 1, thresh=-1))
