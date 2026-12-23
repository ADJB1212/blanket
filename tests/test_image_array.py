"""Passing Pillow 13.0.0 contracts; see PILLOW_TESTS.md."""

from __future__ import annotations

from typing import Any

import pytest
from helpers import assert_raises
from pillow_helpers import hopper

from blanket import Image

numpy = pytest.importorskip("numpy", reason="NumPy not installed")

im = hopper().resize((128, 100))

TYPE_CHECKING = False


def test_fromarray() -> None:
    class Wrapper:
        """Class with API matching Image.fromarray"""

        def __init__(self, img: Image.Image, arr_params: dict[str, Any]) -> None:
            self.img = img
            self.__array_interface__ = arr_params

        def tobytes(self) -> bytes:
            return self.img.tobytes()

    def test(mode: str) -> tuple[str, tuple[int, int], bool]:
        i = im.convert(mode)
        a = numpy.array(i)
        # Make wrapper instance for image, new array interface
        wrapped = Wrapper(
            i,
            {
                "shape": a.shape,
                "typestr": a.dtype.str,
                "version": 3,
                "data": a.data,
                "strides": 1,  # pretend it's non-contiguous
            },
        )
        out = Image.fromarray(wrapped)
        return out.mode, out.size, i.get_flattened_data() == out.get_flattened_data()

    # assert test("1") == ("1", (128, 100), True)
    assert test("L") == ("L", (128, 100), True)
    assert test("I") == ("I", (128, 100), True)
    assert test("F") == ("F", (128, 100), True)
    assert test("LA") == ("LA", (128, 100), True)
    assert test("RGB") == ("RGB", (128, 100), True)
    assert test("RGBA") == ("RGBA", (128, 100), True)
    assert test("RGBX") == ("RGBA", (128, 100), True)

    # Test mode is None with no "typestr" in the array interface
    wrapped = Wrapper(hopper("L"), {"shape": (100, 128)})
    assert_raises(TypeError, lambda: Image.fromarray(wrapped))


@pytest.mark.parametrize("mode,depth", [("RGB", 8), ("L", 10), ("RGB", 12), ("RGBA", 16), ("L", 16), ("I;16B", 16), ("RGB;F", 32)])
def test_fromarray_matching_image_options_share_until_write(mode, depth):
    samples = 35 * Image.getmodebands(mode)
    raw = bytes(samples * ((depth + 7) // 8))
    source = Image.frombytes(mode, (7, 5), raw, bit_depth=depth)
    source.info["ignored"] = True
    result = Image.fromarray(source, mode, bit_depth=depth)
    assert (result.mode, result.bit_depth, result.info) == (mode, depth, {})
    assert numpy.shares_memory(source.array_view(), result.array_view())
    result.putpixel((0, 0), 1 if len(mode) == 1 or mode.startswith("I;") else (1,) * Image.getmodebands(mode))
    assert source.tobytes() == raw
    assert result.tobytes() != raw


@pytest.mark.parametrize("mode,depth", [("L", 16), ("RGB", 16), ("RGBA", 16), ("RGB", 10), ("I;16B", 16)])
def test_fromarray_inferred_image_layout_matches_numpy(mode, depth):
    data = bytes(35 * Image.getmodebands(mode) * 2)
    source = Image.frombytes(mode, (7, 5), data, bit_depth=depth)
    for requested in (None, depth):
        result = Image.fromarray(source, bit_depth=requested)
        expected = Image.fromarray(numpy.asarray(source), bit_depth=requested)
        assert (result.mode, result.bit_depth, result.tobytes()) == (expected.mode, expected.bit_depth, expected.tobytes())
        if (result.mode, result.bit_depth) == (mode, depth):
            assert numpy.shares_memory(source.array_view(), result.array_view())


@pytest.mark.parametrize("dtype,mode", [("f2", "LA"), ("f4", "RGBA"), ("i4", "CMYK"), ("u1", "RGB")])
@pytest.mark.parametrize("height", [0, 2])
def test_fromarray_rejects_incompatible_channel_counts(dtype, mode, height):
    pixels = numpy.ones((height, 3), dtype=dtype)
    with pytest.raises(ValueError, match="channel count"):
        Image.fromarray(pixels, mode)


@pytest.mark.parametrize("dtype", ["f2", "f4", "f8", "i4"])
def test_fromarray_checks_sample_type_even_without_pixels(dtype):
    with pytest.raises(ValueError, match="uint8 or uint16"):
        Image.fromarray(numpy.empty((0, 3), dtype=dtype), "L")


def test_fromarray_strides_without_tobytes() -> None:
    class Wrapper:
        def __init__(self, arr_params: dict[str, Any]) -> None:
            self.__array_interface__ = arr_params

    with pytest.raises(ValueError):
        wrapped = Wrapper({"shape": (1, 1), "strides": (1, 1), "typestr": "|u1"})
        Image.fromarray(wrapped, "L")
