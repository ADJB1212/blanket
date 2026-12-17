from __future__ import annotations

import random
import re
from array import array
from io import BytesIO
from typing import cast

import numpy as np
import pytest
from helpers import assert_image_properties, assert_raises, image_buffer, image_pair
from PIL import Image as PillowImage, ImageFilter as PillowFilter

from blanket import Image, ImageFilter


@pytest.mark.parametrize("operation", ["generate", "transform", "transform_with_normals"])
@pytest.mark.parametrize("channels", [3, 4])
def test_lut_checks_each_callback_result(operation: str, channels: int) -> None:
    lengths = iter([channels - 1, channels + 1] + [channels] * 6)

    def callback(*values: float) -> tuple[float, ...]:
        return (0.5,) * next(lengths)

    lut = ImageFilter.Color3DLUT.generate(2, lambda r, g, b: (r, g, b))
    with pytest.raises(ValueError, match=f"expected {channels} channels, got {channels - 1}"):
        if operation == "generate":
            ImageFilter.Color3DLUT.generate(2, callback, channels)
        else:
            lut.transform(callback, with_normals=operation == "transform_with_normals", channels=channels)


def test_box_blur_accepts_array_radii() -> None:
    compare("RGB", (11, 9), ImageFilter.BoxBlur(array("d", [1.5, 2])), PillowFilter.BoxBlur((1.5, 2)))


@pytest.mark.parametrize("name, args, parameter", [("inpaint", (None, None), "image"), ("richardson_lucy", (None, [[1]]), "image"), ("radon", (None, [0]), "image"), ("hough_lines", (None,), "edge_mask"), ("hough_circles", (None, [1]), "edge_mask")])
def test_invalid_filter_image(name: str, args: tuple[object, ...], parameter: str) -> None:
    with pytest.raises(TypeError, match=f"{parameter} must be a Blanket Image"):
        getattr(ImageFilter, name)(*args)


def test_invalid_inpaint_mask() -> None:
    with pytest.raises(TypeError, match="mask must be a Blanket Image"):
        ImageFilter.inpaint(Image.new("L", (3, 3)), cast("Image.Image", None))


@pytest.mark.parametrize("count", [8, 10])
def test_kernel_coefficient_count(count: int) -> None:
    with pytest.raises(ValueError, match=f"expected 9, got {count}"):
        ImageFilter.Kernel((3, 3), [1] * count)


def test_rank_filter_diagnostics() -> None:
    with pytest.raises(ValueError, match="positive and odd, got 2"):
        ImageFilter.RankFilter(2, 0)
    with pytest.raises(ValueError, match="positive and odd, got -3"):
        ImageFilter.RankFilter(-3, 0)
    with pytest.raises(ValueError, match="between 0 and 8, got 9"):
        ImageFilter.RankFilter(3, 9)
    operation = ImageFilter.RankFilter(3, 0)
    operation.size = 23171
    with pytest.raises(ValueError, match=r"filter size too large.*23171"):
        Image.new("L", (3, 3)).filter(operation)


def images(mode: str, size: tuple[int, int]) -> tuple[Image.Image, PillowImage.Image]:
    data = random.Random(71).randbytes(size[0] * size[1] * len(mode))
    return Image.frombytes(mode, size, data), PillowImage.frombytes(mode, size, data)


def compare(mode: str, size: tuple[int, int], actual_filter: ImageFilter.Filter, expected_filter: PillowFilter.Filter) -> None:
    image, pillow = images(mode, size)
    original = image.tobytes()
    image.info["test"] = pillow.info["test"] = "metadata"
    actual = image.filter(actual_filter)
    expected = pillow.filter(expected_filter)
    assert_image_properties(actual, mode=expected.mode, size=expected.size, format=expected.format, info=expected.info, pixels=expected.tobytes())
    assert image.tobytes() == original
    actual.close()
    assert image.tobytes() == original


@pytest.mark.parametrize("mode", ["L", "RGB", "RGBA"])
def test_rank_histogram_groups_and_replicated_edges(mode: str, subtests: pytest.Subtests) -> None:
    for size in ((1, 1), (1, 17), (19, 1), (23, 19)):
        for rank in (0, 1, 12, 23, 24):
            with subtests.test(size=size, rank=rank):
                compare(mode, size, ImageFilter.RankFilter(5, rank), PillowFilter.RankFilter(5, rank))


@pytest.mark.parametrize("mode", ["1", "L", "LA", "PA", "RGB", "RGBA", "HSV", "CMYK", "YCbCr", "LAB"])
def test_small_rank_simd_matches_pillow_bands(mode: str, subtests: pytest.Subtests) -> None:
    for window, rank in [(3, 0), (3, 4), (3, 8), (5, 0), (5, 24)]:
        with subtests.test(mode=mode, window=window, rank=rank):
            for size in ((19, 17), (513, 137)):
                with subtests.test(size=size):
                    image = Image.new(mode, size)
                    channels = len(image.getbands())
                    rng = random.Random(87)
                    if channels == 1:
                        image.putdata([rng.choice((0, 255)) if mode == "1" else rng.randrange(256) for _ in range(size[0] * size[1])])
                    else:
                        image.putdata([tuple(rng.randrange(256) for _ in range(channels)) for _ in range(size[0] * size[1])])
                    result = image.filter(ImageFilter.RankFilter(window, rank))
                    for channel in range(channels):
                        band = image.getchannel(channel).convert("L")
                        reference = PillowImage.frombytes("L", size, band.tobytes())
                        expected = reference.filter(PillowFilter.RankFilter(window, rank))
                        assert result.getchannel(channel).convert("L").tobytes() == expected.tobytes()


@pytest.mark.parametrize("mode", ["L", "RGBA"])
def test_large_rank_column_histograms(mode: str) -> None:
    compare(mode, (17, 137), ImageFilter.MedianFilter(257), PillowFilter.MedianFilter(257))


@pytest.mark.parametrize("mode", ["L", "RGBA"])
def test_largest_rank_window_keeps_replicated_counts_in_range(mode: str) -> None:
    color = 157 if mode == "L" else (17, 81, 157, 239)
    image = Image.new(mode, (17, 137), color)
    result = image.filter(ImageFilter.MedianFilter(23169))
    assert result.tobytes() == image.tobytes()


@pytest.mark.parametrize("mode", ["L", "RGB", "RGBA"])
@pytest.mark.parametrize("name", ["MinFilter", "MaxFilter"])
def test_extrema_filters_cross_bands_and_large_windows(mode: str, name: str, subtests: pytest.Subtests) -> None:
    for size in ((1, 137), (43, 137), (137, 1)):
        for window in (3, 31, 129):
            with subtests.test(size=size, window=window):
                compare(mode, size, getattr(ImageFilter, name)(window), getattr(PillowFilter, name)(window))


@pytest.mark.parametrize("mode", ["1", "L", "LA", "PA", "RGB", "RGBA", "HSV", "CMYK", "YCbCr", "LAB"])
@pytest.mark.parametrize(("name", "args"), [("RankFilter", (3, 2)), ("MinFilter", (3,)), ("MaxFilter", (3,)), ("ModeFilter", (3,))])
def test_native_neighborhood_filters_do_not_split_bands(mode: str, name: str, args: tuple[int, ...], monkeypatch: pytest.MonkeyPatch) -> None:
    image = Image.new(mode, (7, 5))
    channels = len(image.getbands())
    if channels > 1:
        image.putdata([tuple((i * 11 + channel * 71) % 256 for channel in range(channels)) for i in range(35)])
    else:
        image.putdata([255 if i % 3 else 0 for i in range(35)] if mode == "1" else [i * 11 % 256 for i in range(35)])
    bands = [image.getchannel(channel) for channel in range(len(image.getbands()))]
    operation = getattr(ImageFilter, name)(*args)
    expected = [Image.Image(operation.filter(band._native)).tobytes() for band in bands]

    def split_error(_image: Image.Image) -> tuple[Image.Image, ...]:
        raise AssertionError("native neighborhood filters should receive the packed image")

    monkeypatch.setattr(Image.Image, "split", split_error)
    result = image.filter(operation)
    assert [result.getchannel(channel).tobytes() for channel in range(len(result.getbands()))] == expected


def test_rank_subclass_receives_independent_bands() -> None:
    class CustomRank(ImageFilter.RankFilter):
        def filter(self, image):
            assert image.mode == "L"
            return super().filter(image)

    image, reference = images("RGBA", (7, 5))
    custom = CustomRank(3, 4)
    operation = ImageFilter.RankFilter(3, 4)
    operation.filter = custom.filter
    expected = reference.filter(PillowFilter.RankFilter(3, 4)).tobytes()
    for filter in (custom, operation):
        assert image.filter(filter).tobytes() == expected


@pytest.mark.parametrize("operation", [ImageFilter.RankFilter(1, 0), ImageFilter.ModeFilter(1)])
def test_single_pixel_neighborhood_returns_independent_copy(operation: ImageFilter.Filter) -> None:
    image, _ = images("RGBA", (7, 5))
    result = image.filter(operation)
    assert result.tobytes() == image.tobytes()
    image.close()
    assert len(result.tobytes()) == 7 * 5 * 4


@pytest.mark.parametrize("size", [-3, -1, 0, 2, 4, 12])
def test_mode_filter_special_sizes(size: int) -> None:
    compare("RGB", (7, 5), ImageFilter.ModeFilter(size), PillowFilter.ModeFilter(size))


def test_mode_filter_ties_and_rare_values() -> None:
    for values in (bytes([1, 1, 1, 2, 2, 2, 9, 8, 7]), bytes(range(9))):
        image, pillow = image_pair("L", (3, 3), values)
        assert image.filter(ImageFilter.ModeFilter).tobytes() == pillow.filter(PillowFilter.ModeFilter).tobytes()


@pytest.mark.parametrize("mode", ["L", "RGB", "RGBA"])
@pytest.mark.parametrize("window", [3, 5, 12])
def test_mode_filter_candidates_enter_leave_and_tie(mode: str, window: int, subtests: pytest.Subtests) -> None:
    values = (0, 63, 64, 127, 128, 191, 192, 255)
    for size in ((1, 19), (19, 1), (23, 19), (513, 515)):
        with subtests.test(size=size):
            rng = random.Random(81)
            raw = bytes(rng.choice(values) for _ in range(size[0] * size[1] * len(mode)))
            image, reference = image_pair(mode, size, raw)
            assert image.filter(ImageFilter.ModeFilter(window)).tobytes() == reference.filter(PillowFilter.ModeFilter(window)).tobytes()


@pytest.mark.parametrize("name", ["BoxBlur", "GaussianBlur"])
@pytest.mark.parametrize("mode", ["L", "RGB", "RGBA"])
def test_blurs(name: str, mode: str, subtests: pytest.Subtests) -> None:
    for size in ((1, 1), (1, 7), (17, 13)):
        for radius in (0, 0.1, 0.5, 1, 1.3, 2, 10, 100.5, (0, 2), (2.5, 0), (0.3, 1.7), [1, 2]):
            with subtests.test(size=size, radius=radius):
                compare(mode, size, getattr(ImageFilter, name)(radius), getattr(PillowFilter, name)(radius))


@pytest.mark.parametrize("name", ["BoxBlur", "GaussianBlur"])
def test_uniform_blur_copies_independently_and_detects_a_different_tail(name: str) -> None:
    color = (19, 45, 81, 217)
    image, reference = image_pair("RGBA", (35, 17), bytes(color) * (35 * 17))
    blur = getattr(ImageFilter, name)((0.5, 7.25))
    result = image.filter(blur)
    assert result.tobytes() == reference.filter(getattr(PillowFilter, name)((0.5, 7.25))).tobytes()
    result.putpixel((0, 0), (0, 0, 0, 0))
    assert image.getpixel((0, 0)) == color
    image.putpixel((34, 16), (255, 255, 255, 255))
    reference.putpixel((34, 16), (255, 255, 255, 255))
    assert image.filter(blur).tobytes() == reference.filter(getattr(PillowFilter, name)((0.5, 7.25))).tobytes()


@pytest.mark.parametrize("mode", ["L", "RGB", "RGBA"])
def test_vertical_blur_band_boundaries(mode: str, subtests: pytest.Subtests) -> None:
    for name in ["BoxBlur", "GaussianBlur"]:
        for radius in [(0, 0.5), (0, 2), (0, 10.5), (2.5, 80.75), (0, 300)]:
            with subtests.test(name=name, mode=mode, radius=radius):
                # Cross row bands, including a partial final band and radii
                # extending beyond both image edges.
                compare(mode, (131, 137), getattr(ImageFilter, name)(radius), getattr(PillowFilter, name)(radius))


@pytest.mark.parametrize("mode", ["L", "RGB", "RGBA"])
def test_vertical_blur_parallel_bands(mode: str) -> None:
    compare(mode, (257, 1031), ImageFilter.GaussianBlur((1.5, 10.5)), PillowFilter.GaussianBlur((1.5, 10.5)))


@pytest.mark.parametrize("mode", ["L", "RGB", "RGBA"])
@pytest.mark.parametrize("args", [(), (0,), (0.5, 75, 0), (2, 150, 3), (3, -150, -1), (-2, 120, 5), (1, 0, 255)])
def test_unsharp(mode: str, args: tuple[float, ...]) -> None:
    compare(mode, (19, 13), ImageFilter.UnsharpMask(*args), PillowFilter.UnsharpMask(*args))


@pytest.mark.parametrize("mode", ["L", "LA", "RGB", "RGBA", "CMYK"])
@pytest.mark.parametrize("args", [(8, 0, -1), (8, 150, 255), (8, -150, 256), (0, 150, -1)])
def test_unsharp_identity_returns_independent_copy(mode: str, args: tuple[int, int, int]) -> None:
    image = Image.frombytes(mode, (19, 13), random.Random(71).randbytes(19 * 13 * len(mode)))
    original = image.tobytes()
    result = image.filter(ImageFilter.UnsharpMask(*args))
    assert_image_properties(result, mode=mode, size=image.size, pixels=original)
    result.putpixel((0, 0), 0 if mode == "L" else (0,) * len(mode))
    assert image.tobytes() == original


@pytest.mark.parametrize("radius", [float("inf"), float("nan"), 1e30])
@pytest.mark.parametrize(("percent", "threshold"), [(0, 0), (150, 255)])
def test_unsharp_identity_still_validates_radius(radius: float, percent: int, threshold: int) -> None:
    assert_raises(ValueError, lambda: Image.new("RGB", (3, 3)).filter(ImageFilter.UnsharpMask(radius, percent, threshold)), match="radius")


@pytest.mark.parametrize(
    ("name", "args"),
    [
        ("Kernel", ((2, 2), [1] * 4)),
        ("RankFilter", (3, 9)),
        ("RankFilter", (2, 1)),
        ("MedianFilter", (0,)),
        ("MedianFilter", (-1,)),
        ("MinFilter", (23171,)),
        ("ModeFilter", (1.5,)),
        ("BoxBlur", (-1,)),
        ("BoxBlur", ((1, -1),)),
        ("GaussianBlur", ((1, 2, 3),)),
        ("UnsharpMask", (1, 1.5)),
    ],
)
def test_invalid_parameters(name: str, args: tuple[object, ...]) -> None:
    image, pillow = images("RGB", (7, 7))
    with pytest.raises(Exception) as expected:
        pillow.filter(getattr(PillowFilter, name)(*args))
    assert_raises(type(expected.value), lambda: image.filter(getattr(ImageFilter, name)(*args)))


@pytest.mark.parametrize("size", [(0, 0), (0, 5), (5, 0)])
@pytest.mark.parametrize(("name", "args"), [("BLUR", ()), ("GaussianBlur", (2,)), ("BoxBlur", (3,)), ("UnsharpMask", ())])
def test_empty_images(size: tuple[int, int], name: str, args: tuple[object, ...]) -> None:
    compare("RGBA", size, getattr(ImageFilter, name)(*args), getattr(PillowFilter, name)(*args))


@pytest.mark.parametrize(("name", "args"), [("SMOOTH", ()), ("BLUR", ()), ("MedianFilter", (3,)), ("ModeFilter", (5,)), ("GaussianBlur", (2.1,)), ("BoxBlur", (1.75,)), ("UnsharpMask", ())])
def test_parallel_filters(name: str, args: tuple[object, ...]) -> None:
    compare("RGBA", (321, 289), getattr(ImageFilter, name)(*args), getattr(PillowFilter, name)(*args))


@pytest.mark.parametrize("mode", ["RGB", "RGBA"])
@pytest.mark.parametrize("size", [2, (3, 4, 5), 17])
@pytest.mark.parametrize("channels", [3, 4])
def test_color_lut(mode: str, size: int | tuple[int, int, int], channels: int) -> None:
    def callback(r, g, b):
        return (r * r + b * 0.2, 1.2 - g, b - r * 0.3) + ((r * g,) if channels == 4 else ())

    target = "RGBA" if channels == 4 else None
    actual = ImageFilter.Color3DLUT.generate(size, callback, channels, target)
    expected = PillowFilter.Color3DLUT.generate(size, callback, channels, target)
    assert (actual.size, actual.channels, actual.mode, actual.table) == (expected.size, expected.channels, expected.mode, expected.table)
    assert repr(actual) == repr(expected)
    compare(mode, (37, 29), actual, expected)


@pytest.mark.parametrize("storage", [list, tuple, lambda values: array("f", values), lambda values: np.array(values, dtype=np.float32), lambda values: np.array(values, dtype=np.float64).reshape(2, 2, 2, 3)])
def test_lut_storage_and_clipping(storage: type) -> None:
    values = [random.Random(29 + i).uniform(-4, 4) for i in range(24)]
    actual = ImageFilter.Color3DLUT(2, storage(values))
    expected = PillowFilter.Color3DLUT(2, storage(values))
    compare("RGB", (31, 27), actual, expected)


@pytest.mark.parametrize("channels", [3, 4])
def test_parallel_lut(channels: int) -> None:
    def callback(r: float, g: float, b: float) -> tuple[float, ...]:
        return (b, r * r, 1 - g) + ((r * b,) if channels == 4 else ())

    actual = ImageFilter.Color3DLUT.generate((3, 5, 7), callback, channels)
    expected = PillowFilter.Color3DLUT.generate((3, 5, 7), callback, channels)
    compare("RGBA", (321, 289), actual, expected)


@pytest.mark.parametrize("channels", [3, 4])
def test_lut_coordinate_tables_cover_every_sample(channels: int) -> None:
    raw = bytes(component for value in range(256) for component in (value, (value * 37) % 256, 255 - value, value))

    def callback(r: float, g: float, b: float) -> tuple[float, ...]:
        return (r * g, b * r, g * b) + ((1 - r,) if channels == 4 else ())

    source, reference = image_pair("RGBA", (256, 1), raw)
    actual = source.filter(ImageFilter.Color3DLUT.generate((2, 33, 65), callback, channels))
    expected = reference.filter(PillowFilter.Color3DLUT.generate((2, 33, 65), callback, channels))
    assert actual.tobytes() == expected.tobytes()


def test_kernel_coefficients_remain_mutable() -> None:
    coefficients = [0.0] * 9
    actual = ImageFilter.Kernel((3, 3), coefficients, 1)
    expected = PillowFilter.Kernel((3, 3), coefficients, 1)
    for position in (0, 4, 8):
        coefficients[:] = [0.0] * 9
        coefficients[position] = 1.0
        compare("RGB", (7, 9), actual, expected)


def test_native_filter_size_and_nonfinite_radii_are_safe() -> None:
    from blanket._blanket import filter_rank

    image, _ = images("RGB", (2, 2))
    assert_raises(ValueError, lambda: filter_rank(image._native, 2**31 - 1, 0), match="filter size too large")
    for radius in (float("inf"), float("nan"), 1e30):
        for cls in (ImageFilter.GaussianBlur, ImageFilter.BoxBlur):
            assert_raises(ValueError, lambda: image.filter(cls(radius)), match="radius")


@pytest.mark.parametrize("dtype", [np.float32, np.float64, ">f4"])
def test_lut_reads_mutable_strided_array(dtype) -> None:
    source = Image.new("RGB", (3, 1), (12, 53, 214))
    values = np.linspace(-0.25, 1.25, 48, dtype=dtype)[::2]
    lut = ImageFilter.Color3DLUT(2, values, _copy_table=False)
    for value in (0.25, 0.75):
        values[::3] = value
        expected = ImageFilter.Color3DLUT(2, values.tolist())
        assert source.filter(lut).tobytes() == source.filter(expected).tobytes()


def test_lut_axis_reuse_preserves_callback_order_and_mutability():
    calls = []

    def track(r, g, b):
        calls.append((r, g, b))
        return r, g, b

    first = ImageFilter.Color3DLUT.generate((2, 3, 4), track)
    first.table[0] = 1.0
    second = ImageFilter.Color3DLUT.generate((2, 3, 4), track)
    assert second.table[0] == 0.0
    second.transform(lambda r, g, b, *_: track(r, g, b), with_normals=True)
    assert calls == [(x, y / 2, z / 3) for z in range(4) for y in range(3) for x in range(2)] * 3


def test_lut_transform_copy_and_mutation() -> None:
    actual = ImageFilter.Color3DLUT.generate((2, 3, 4), lambda r, g, b: (r, g, b))
    expected = PillowFilter.Color3DLUT.generate((2, 3, 4), lambda r, g, b: (r, g, b))
    for normals in (False, True):

        def callback(*values):
            return (*tuple(1 - value for value in values[-3:]), 0.5)

        transformed = actual.transform(callback, normals, 4, "RGBA")
        reference = expected.transform(callback, normals, 4, "RGBA")
        assert transformed.table == reference.table
        assert repr(transformed) == repr(reference)
        compare("RGB", (13, 9), transformed, reference)
    values = [0.0] * 24
    copied = ImageFilter.Color3DLUT(2, values)
    shared = ImageFilter.Color3DLUT(2, values, _copy_table=False)
    assert copied.table is not values
    assert shared.table is values
    values[:] = [1.0] * 24
    image, _ = images("RGB", (2, 2))
    assert image.filter(shared).tobytes() == b"\xff" * 12
    shared.table[:] = [0.0] * 24
    assert image.filter(shared).tobytes() == b"\0" * 12


@pytest.mark.parametrize(("size", "table", "channels"), [(1, [0] * 3, 3), (66, [], 3), ((2, 3), [], 3), (2, [], 2), (2, [0] * 23, 3), (2, [(0, 0)] * 8, 3), (2, np.zeros((3, 8)), 3)])
def test_invalid_lut(size: object, table: object, channels: int) -> None:
    with pytest.raises(Exception) as expected:
        PillowFilter.Color3DLUT(size, table, channels)
    with pytest.raises(type(expected.value)) as actual:
        ImageFilter.Color3DLUT(size, table, channels)
    assert str(actual.value) == str(expected.value)


@pytest.mark.parametrize(("mode", "channels", "target"), [("L", 3, None), ("RGB", 4, None), ("RGB", 3, "RGBA"), ("RGBA", 4, "RGB")])
def test_lut_incompatible_modes(mode: str, channels: int, target: str | None) -> None:
    image, pillow = images(mode, (5, 5))
    for source, module in ((image, ImageFilter), (pillow, PillowFilter)):
        assert_raises(ValueError, lambda: source.filter(module.Color3DLUT(2, [0] * (8 * channels), channels, target)))


def test_custom_filters_and_errors() -> None:
    class CopyBand(ImageFilter.Filter):
        def filter(self, image: object) -> object:
            assert image.mode == "L"
            return image.copy()

    class CopyImage(ImageFilter.MultibandFilter):
        def filter(self, image: object) -> object:
            assert image.mode == "RGBA"
            return image.copy()

    image, _ = images("RGBA", (3, 4))
    for custom in (CopyBand, CopyBand(), CopyImage, CopyImage(), CopyBand):
        assert image.filter(custom).tobytes() == image.tobytes()
    for invalid in (None, 1, "blur", object()):
        assert_raises(TypeError, lambda: image.filter(invalid), match=re.escape("filter argument should be ImageFilter.Filter instance or class"))
    assert_raises(TypeError, ImageFilter.Filter)
    image.close()
    assert_raises(ValueError, lambda: image.filter(ImageFilter.BLUR), match="closed")


def test_opened_image_metadata_and_filename() -> None:
    payload = image_buffer(PillowImage.new("RGB", (5, 5)), "PNG")
    image = Image.open(payload)
    image.info["test"] = "value"
    result = image.filter(ImageFilter.BLUR)
    assert result.format is None
    assert result.filename == ""
    assert result.info == image.info
    assert result.info is not image.info
