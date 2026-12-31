from __future__ import annotations

import struct

import pytest
from helpers import assert_image_properties, assert_raises, image_pair
from PIL import Image as PillowImage

from blanket import Image


@pytest.mark.parametrize("mode", ["L", "LA", "RGB", "RGBA"])
def test_nearest_resize_contiguous_and_doubled_columns(mode: str) -> None:
    raw = bytes((i * 37 + i // 7) % 256 for i in range(67 * 49 * len(mode)))
    image, reference = image_pair(mode, (67, 49), raw)
    for size, box in [((63, 27), (2, 0, 65, 49)), ((134, 98), None)]:
        actual = image.resize(size, Image.Resampling.NEAREST, box)
        expected = reference.resize(size, PillowImage.Resampling.NEAREST, box)
        assert actual.tobytes() == expected.tobytes()


@pytest.mark.parametrize("mode,width", [(mode, width) for mode in ("L", "LA", "RGBA") for width in (1, 16, 17, 129)] + [(mode, 17) for mode in ("RGB", "HSV", "CMYK", "YCbCr", "LAB")])
def test_box_half_preserves_separate_pass_rounding(mode: str, width: int) -> None:
    channels = 3 if mode == "YCbCr" else len(mode)
    size = (width * 2, 34)
    raw = bytes((i * 37 + i // 7 * 19) % 256 for i in range(size[0] * size[1] * channels))
    actual, expected = image_pair(mode, size, raw)
    if mode in ("LA", "RGBA"):
        expected = expected.convert("La" if mode == "LA" else "RGBa")
    direct = expected.resize((width, 17), PillowImage.Resampling.BOX)
    if size[1] - 17 > (size[0] - width) * 2:
        expected = expected.resize((size[0], 17), PillowImage.Resampling.BOX).resize((width, 17), PillowImage.Resampling.BOX)
    else:
        expected = expected.resize((width, 34), PillowImage.Resampling.BOX).resize((width, 17), PillowImage.Resampling.BOX)
    assert expected.tobytes() == direct.tobytes()
    if mode in ("LA", "RGBA"):
        expected = expected.convert(mode)
    assert actual.resize((width, 17), Image.Resampling.BOX).tobytes() == expected.tobytes()
    assert actual.tobytes() == raw


@pytest.mark.parametrize("mode", ["L", "LA", "RGB", "RGBA"])
@pytest.mark.parametrize("method", [method for method in Image.Resampling if method != Image.Resampling.NEAREST])
def test_resize_single_axis_keeps_coefficients_and_rounding(mode: str, method: Image.Resampling, subtests: pytest.Subtests) -> None:
    raw = bytes((i * 37 + i // 7 * 19) % 256 for i in range(67 * 49 * len(mode)))
    image, reference = image_pair(mode, (67, 49), raw)
    for size in ((67, 7), (67, 83)):
        with subtests.test(size=size):
            actual = image.resize(size, method)
            expected = reference.resize(size, method)
            assert actual.tobytes() == expected.tobytes()


@pytest.mark.parametrize("mode", ["L", "LA", "RGB", "RGBA"])
@pytest.mark.parametrize("size", [(3, 2), (6, 4)])
def test_resize_copies_metadata_and_owns_pixels(mode: str, size: tuple[int, int]) -> None:
    raw = bytes(range(6 * len(mode)))
    image = Image.frombytes(mode, (3, 2), raw)
    image.info["custom"] = "retained"
    result = image.resize(list(size))
    assert result is not image
    assert result.info == image.info
    assert result.info is not image.info
    assert result.format is None
    image.close()
    expected = PillowImage.frombytes(mode, (3, 2), raw).resize(size)
    assert_image_properties(result, mode=mode, size=size, pixels=expected.tobytes())


@pytest.mark.parametrize("mode", ["L", "LA", "RGB", "RGBA", "HSV", "CMYK", "YCbCr", "LAB"])
def test_horizontal_resize_writes_output_directly_with_full_height(mode: str, subtests: pytest.Subtests) -> None:
    channels = 3 if mode == "YCbCr" else len(mode)
    raw = bytes((i * 37 + i // 7 * 19) % 256 for i in range(67 * 49 * channels))
    actual, expected = image_pair(mode, (67, 49), raw)
    for method in Image.Resampling:
        if method == Image.Resampling.NEAREST:
            continue
        for box in (None, (1.25, 0, 61.75, 49)):
            for width in (1, 13, 513):
                with subtests.test(method=method, box=box, width=width):
                    assert actual.resize((width, 49), method, box).tobytes() == expected.resize((width, 49), method, box).tobytes()
    assert actual.tobytes() == raw


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"size": (0, 2)}, ValueError),
        ({"size": (-1, 2)}, ValueError),
        ({"size": (2.5, 2)}, TypeError),
        ({"size": (2,)}, TypeError),
        ({"resample": 8}, ValueError),
        ({"reducing_gap": 0.5}, ValueError),
        ({"box": (-1, 0, 2, 2)}, ValueError),
        ({"box": (0, 0, 4, 2)}, ValueError),
        ({"box": (2, 0, 1, 2)}, ValueError),
        ({"box": (0, 0, float("nan"), 2)}, ValueError),
        ({"box": (0, 0, 2)}, TypeError),
    ],
)
def test_resize_rejects_invalid_arguments(kwargs: dict, error: type[Exception]) -> None:
    image = Image.frombytes("L", (3, 2), bytes(6))
    assert_raises(error, lambda: image.resize(**({"size": (2, 2)} | kwargs)))


def test_resize_closed_image() -> None:
    image = Image.frombytes("L", (3, 2), bytes(6))
    image.close()
    assert_raises(ValueError, lambda: image.resize((3, 2)))


@pytest.mark.parametrize("mode", ["L", "RGB", "LA", "RGBA", "F"])
@pytest.mark.parametrize("box", [(5, 0, 5, 100), (0, 5, 100, 5)])
def test_reduction_rejects_empty_box(mode: str, box: tuple[int, int, int, int]) -> None:
    for image in image_pair(mode, (100, 100), bytes(40000 if mode == "F" else 10000 * len(mode))):
        assert image.resize((1, 10), Image.Resampling.BILINEAR, box).size == (1, 10)
        with pytest.raises(ValueError, match="empty"):
            image.resize((1, 10), Image.Resampling.BILINEAR, box, 1.0)


@pytest.mark.parametrize("mode", ["F", "I"])
def test_scalar_nearest_accumulates_coordinates(mode: str) -> None:
    for width in (2, 3, 24, 37):
        actual, expected = image_pair(mode, (width, 1), b"".join(struct.pack("=f" if mode == "F" else "=i", i) for i in range(width)))
        for target in range(1, 90):
            assert actual.resize((target, 1), 0).tobytes() == expected.resize((target, 1), 0).tobytes()


@pytest.mark.parametrize("mode", ["LA", "RGBA"])
@pytest.mark.parametrize(("size", "target"), [((2, 1024), (1, 5)), ((1024, 2), (5, 1)), ((67, 49), (1, 1))])
def test_alpha_resize_reduction_extreme_shapes(mode: str, size: tuple[int, int], target: tuple[int, int]) -> None:
    raw = bytes((i * 37 + i // 7 * 19) % 256 for i in range(size[0] * size[1] * len(mode)))
    actual, expected = image_pair(mode, size, raw)
    assert actual.resize(target, Image.Resampling.LANCZOS, reducing_gap=2.0).tobytes() == expected.resize(target, PillowImage.Resampling.LANCZOS, reducing_gap=2.0).tobytes()
