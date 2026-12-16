"""Bilateral smoothing and adaptive histogram equalization contracts."""

import math
import struct
from io import BytesIO

import pytest

from blanket import Image, ImageFilter


@pytest.mark.parametrize("size", [(5, 3), (4, 1), (1, 4)])
@pytest.mark.parametrize("border", ["clamp", "reflect", "wrap"])
def test_bilateral_matches_direct_gaussian_weights(size, border):
    width, height = size
    values = [(i * 719 % 154, i * 37 % 81, i * 53 % 139, i * 97 % 256) for i in range(width * height)]
    image = Image.frombytes("RGBA", size, bytes(channel for pixel in values for channel in pixel))
    result = ImageFilter.bilateral(image, 3, spatial_sigma=1.5, range_sigma=0.3, border=border)

    def index(coordinate, length):
        if border == "clamp":
            return min(max(coordinate, 0), length - 1)
        if border == "wrap":
            return coordinate % length
        return (list(range(length)) + list(reversed(range(length))))[coordinate % (2 * length)]

    expected = []
    for i, center in enumerate(values):
        y, x = divmod(i, width)
        neighbors = []
        weights = []
        for dy in range(-3, 4):
            for dx in range(-3, 4):
                neighbor = values[index(y + dy, height) * width + index(x + dx, width)]
                spatial_distance = (dx**2 + dy**2) / 1.5**2
                range_distance = sum(((a - b) / (255 * 0.3)) ** 2 for a, b in zip(neighbor[:3], center[:3], strict=True))
                neighbors.append(neighbor)
                weights.append(math.exp(-0.5 * (spatial_distance + range_distance)))
        rgb = tuple(math.floor(sum(p[c] * w for p, w in zip(neighbors, weights, strict=True)) / sum(weights) + 0.5) for c in range(3))
        expected.append((*rgb, center[3]))
    assert list(result.getdata()) == expected
    assert list(image.getdata()) == values


@pytest.mark.parametrize("border", ["clamp", "reflect", "wrap"])
def test_bilateral_byte_luma_matches_one_active_color_channel(border):
    values = bytes(range(256)) * 4 + b"\xff" * 65
    luma = Image.frombytes("L", (33, 33), values)
    alpha = Image.frombytes("L", luma.size, values[::-1])
    blank = Image.new("L", luma.size)
    rgb = Image.merge("RGB", (luma, blank, blank))
    la = Image.merge("LA", (luma, alpha))
    expected = ImageFilter.bilateral(rgb, 3, range_sigma=0.24, border=border).getchannel(0)
    assert ImageFilter.bilateral(luma, 3, range_sigma=0.24, border=border) == expected
    result = ImageFilter.bilateral(la, 3, range_sigma=0.24, border=border)
    assert result.split() == (expected, alpha)


@pytest.mark.parametrize("mapped", [False, True])
def test_bilateral_zero_radius_keeps_an_independent_snapshot(mapped):
    data = bytearray([4, 5, 6])
    source = Image.frombuffer("L", (3, 1), data) if mapped else Image.frombytes("L", (3, 1), bytes(data))
    result = ImageFilter.bilateral(source, 0)
    source.putpixel((0, 0), 22)
    data[1] = 42
    assert result.tobytes() == b"\x04\x05\x06"
    result.putpixel((2, 0), 0)
    assert source.getpixel((2, 0)) == 6


def test_bilateral_smooths_noise_and_preserves_step():
    image = Image.frombytes("L", (8, 1), bytes([36, 40, 44, 38, 210, 214, 218, 212]))
    result = ImageFilter.bilateral(image, range_sigma=0.08)
    assert 36 < result.getpixel((0, 0)) < 44
    assert result.getpixel((3, 0)) < 44
    assert result.getpixel((4, 0)) > 210
    assert result.getpixel((6, 0)) < 218
    for options in ({"radius": 0}, {"range_sigma": 5e-324}, {"spatial_sigma": 5e-324}):
        assert ImageFilter.bilateral(image, **options).tobytes() == image.tobytes()


def test_clahe_blends_uneven_tiles_in_both_directions():
    values = [10, 40, 40, 20, 50, 30, 40, 60, 40, 80, 40, 10, 40, 90, 90, 70, 50, 20, 40, 80, 80, 40, 10, 20, 40]
    image = Image.frombytes("L", (5, 5), bytes(values))
    result = ImageFilter.clahe(image, tiles=(2, 2), clip_limit=0)
    tiles = [[image.getpixel((x, y)) for y in ys for x in xs] for ys in (range(2), range(2, 5)) for xs in (range(2), range(2, 5))]
    expected = []
    for i, value in enumerate(values):
        y, x = divmod(i, 5)
        tx = min(max((x - 0.5) / 2.5, 0), 1)
        ty = min(max((y - 0.5) / 2.5, 0), 1)
        weights = [(1 - tx) * (1 - ty), tx * (1 - ty), (1 - tx) * ty, tx * ty]
        cumulative = [sum(sample <= value for sample in tile) / len(tile) for tile in tiles]
        expected.append(255 * sum(fraction * weight for fraction, weight in zip(cumulative, weights, strict=True)))
    assert list(result.getdata()) == [math.floor(value + 0.5) for value in expected]


def test_clahe_clip_limit_and_flat_tiles():
    source = [64] * 95 + [65] * 5
    image = Image.frombytes("L", (100, 1), bytes(source))
    assert set(ImageFilter.clahe(image, tiles=(1, 1), clip_limit=0).getdata()) == {242, 255}
    assert set(ImageFilter.clahe(image, tiles=(1, 1), clip_limit=2).getdata()) == {66, 69}
    flat = Image.new("LA", (5, 3), (80, 31))
    assert ImageFilter.clahe(flat).tobytes() == flat.tobytes()


@pytest.mark.parametrize("mode,depth", [("L", 10), ("L", 12), ("L", 16), ("I;16B", 16), ("I;16L", 16), ("I;16N", 16)])
def test_high_depth_filters_preserve_sub_byte_samples(mode, depth):
    source = [300, 303, 301, 305, 301, 304]
    endian = ">" if mode.endswith("B") else "=" if mode.endswith("N") else "<"
    image = Image.frombytes(mode, (6, 1), struct.pack(f"{endian}6H", *source), bit_depth=depth)
    smoothed = ImageFilter.bilateral(image)
    adjusted = ImageFilter.clahe(image, tiles=(1, 1), clip_limit=0)
    assert list(smoothed.getdata()) == [301, 302, 302, 303, 303, 303]
    assert len(set(adjusted.getdata())) == len(set(source))
    for result in [smoothed, adjusted]:
        assert (result.mode, result.bit_depth, result.size) == (mode, depth, image.size)
    assert list(image.getdata()) == source


@pytest.mark.parametrize("depth", [8, 10, 12, 16])
def test_clahe_preserves_rgb_ratios_and_alpha(depth):
    pixels = [(16, 32, 64, 0), (20, 40, 80, 1), (32, 64, 128, 88), (48, 96, 192, 255)]
    values = [channel for pixel in pixels for channel in pixel]
    data = bytes(values) if depth == 8 else struct.pack("<16H", *values)
    image = Image.frombytes("RGBA", (4, 1), data, bit_depth=depth)
    adjusted = ImageFilter.clahe(image, tiles=(1, 1), clip_limit=0)
    assert adjusted.mode == "RGBA"
    assert adjusted.bit_depth == depth
    for (r, g, b, a), (_, _, _, original_alpha) in zip(adjusted.getdata(), pixels, strict=True):
        assert abs(4 * r - b) <= 2
        assert abs(2 * g - b) <= 1
        assert a == original_alpha


@pytest.mark.parametrize("filter_image", [ImageFilter.bilateral, ImageFilter.clahe])
def test_restoration_preserves_current_frame_and_metadata(filter_image):
    first = Image.new("RGB", (9, 9), "red")
    second = Image.new("RGB", (9, 9), "blue")
    stream = BytesIO()
    first.save(stream, "PNG", save_all=True, append_images=[second])
    stream.seek(0)
    with Image.open(stream) as image:
        image.seek(1)
        image.info["test"] = [1, 2, 3]
        result = filter_image(image)
        assert result.tobytes() == second.tobytes()
        assert result.info["test"] == [1, 2, 3]
        assert result.info["test"] is not image.info["test"]
        assert image.tell() == 1


@pytest.mark.parametrize("filter_image", [ImageFilter.bilateral, ImageFilter.clahe])
def test_restoration_rejects_unsupported_inputs(filter_image):
    with pytest.raises(TypeError, match="Blanket Image"):
        filter_image(None)
    with pytest.raises(ValueError, match="nonempty"):
        filter_image(Image.new("L", (0, 1)))
    with pytest.raises(ValueError, match="unsigned"):
        filter_image(Image.new("P", (1, 1)))


@pytest.mark.parametrize("options,match", [({"radius": -1}, "radius"), ({"radius": 33}, "radius"), ({"range_sigma": 0}, "range_sigma"), ({"spatial_sigma": math.nan}, "spatial_sigma"), ({"border": "constant"}, "border")])
def test_bilateral_options(options, match):
    with pytest.raises(ValueError, match=match):
        ImageFilter.bilateral(Image.new("L", (1, 1)), **options)


@pytest.mark.parametrize("options,match", [({"tiles": (0, 2)}, "tile counts"), ({"tiles": (1, 65)}, "tile counts"), ({"clip_limit": -1}, "clip_limit"), ({"clip_limit": math.inf}, "clip_limit")])
def test_clahe_options(options, match):
    with pytest.raises(ValueError, match=match):
        ImageFilter.clahe(Image.new("L", (1, 1)), **options)
