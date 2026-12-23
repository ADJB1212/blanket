from __future__ import annotations

import struct
from io import BytesIO

import numpy as np
import pytest
from helpers import assert_pixels_equal, assert_raises, image_buffer
from PIL import Image as PillowImage

from blanket import Image


@pytest.mark.parametrize("mode", ["1", "L", "LA", "P", "PA", "RGB", "RGBA", "HSV", "CMYK", "YCbCr", "LAB", "I", "I;16", "I;16L", "I;16B", "F"])
def test_array_conversion_matches_pillow(mode):
    expected = PillowImage.new(mode, (9, 3))
    channels = len(expected.getbands())
    values = [i * 9 % 256 if channels == 1 else tuple((i * 9 + c * 47) % 256 for c in range(channels)) for i in range(27)]
    if mode == "I":
        values = [-(1 << 20), 1 << 20, -1] * 9
    elif mode == "F":
        values = [-1.5, float("nan"), float("inf")] * 9
    elif mode.startswith("I;16"):
        values = [0, 32768, 65535] * 9
    expected.putdata(values)
    actual = Image.frombytes(mode, expected.size, expected.tobytes())
    result = np.asarray(actual)
    reference = np.asarray(expected)
    assert result.shape == reference.shape
    assert result.dtype == reference.dtype
    np.testing.assert_array_equal(result, reference)
    assert not result.flags.writeable


def test_big_endian_array_import_across_parallel_chunks() -> None:
    values = np.full((701, 1001, 3), 0x123, dtype=">u2")
    values[-1, -1] = [0, 1, 4095]
    image = Image.fromarray(values, bit_depth=12)
    assert image.tobytes() == values.astype("<u2").tobytes()
    values[-1, -1, -1] = 4096
    with pytest.raises(ValueError, match="outside bit_depth range"):
        Image.fromarray(values, bit_depth=12)


@pytest.mark.parametrize("mode,channels", [("L", 1), ("RGB", 3), ("RGBA", 4)])
@pytest.mark.parametrize("depth", [10, 12, 16])
def test_high_depth_array_conversion_retains_samples(mode, channels, depth):
    maximum = (1 << depth) - 1
    values = np.arange(6 * channels, dtype="<u2").reshape((2, 3) if channels == 1 else (2, 3, channels))
    values.flat[-1] = maximum
    image = Image.frombytes(mode, (3, 2), values.tobytes(), bit_depth=depth)
    result = np.asarray(image)
    assert result.dtype == np.dtype("<u2")
    np.testing.assert_array_equal(result, values)


@pytest.mark.parametrize("mode,channels", [("RGB;F", 3), ("RGBA;F", 4)])
def test_float_color_array_conversion(mode, channels):
    values = np.linspace(-2, 3, 6 * channels, dtype="<f4").reshape(2, 3, channels)
    values[0, 0, :3] = [float("nan"), float("inf"), -float("inf")]
    image = Image.frombytes(mode, (3, 2), values.tobytes(), bit_depth=32)
    result = np.asarray(image)
    assert result.dtype == np.dtype("<f4")
    np.testing.assert_array_equal(result, values)


def test_array_snapshots_survive_mutation_and_close():
    image = Image.new("RGB", (3, 2), (10, 20, 30))
    snapshot = np.asarray(image)
    copied = np.array(image)
    converted = np.asarray(image, dtype=np.float32)
    assert copied.flags.writeable
    assert converted.dtype == np.float32
    copied[0, 0] = 0
    image.load()[0, 0] = (40, 50, 60)
    np.testing.assert_array_equal(np.asarray(image)[0, 0], [40, 50, 60])
    image.close()
    np.testing.assert_array_equal(snapshot, np.full((2, 3, 3), [10, 20, 30], dtype=np.uint8))
    np.testing.assert_array_equal(converted, snapshot)
    assert_raises(ValueError, lambda: np.asarray(image), match="closed")


@pytest.mark.parametrize("mode", ["1", "RGB", "I;16B", "RGB;F"])
@pytest.mark.parametrize("size", [(0, 3), (3, 0)])
def test_empty_array_conversion(mode, size):
    image = Image.frombytes(mode, size, b"", bit_depth=32 if mode == "RGB;F" else 8)
    result = np.asarray(image)
    shape = (size[1], size[0], 3) if mode in ("RGB", "RGB;F") else (size[1], size[0])
    assert result.shape == shape
    assert result.size == 0


def test_array_interface_exposes_immutable_bytes():
    image = Image.frombytes("I;16B", (2, 1), struct.pack(">2H", 1, 65535))
    interface = image.__array_interface__
    assert interface == {"version": 3, "shape": (1, 2), "typestr": ">u2", "data": b"\x00\x01\xff\xff"}


@pytest.mark.parametrize("lazy", [False, True])
def test_array_conversion_uses_current_frame(lazy):
    first = PillowImage.new("RGB", (3, 2), "red")
    stream = image_buffer(first, "TIFF", save_all=True, append_images=[PillowImage.new("L", (2, 4), 42)])
    image = Image.open(stream, lazy=lazy)
    first_array = np.asarray(image)
    image.seek(1)
    second_array = np.asarray(image)
    assert second_array.shape == (4, 2)
    np.testing.assert_array_equal(second_array, np.full((4, 2), 42, dtype=np.uint8))
    image.close()
    np.testing.assert_array_equal(first_array, np.full((2, 3, 3), [255, 0, 0], dtype=np.uint8))


@pytest.mark.parametrize("dtype", ["|u1", "<u2", ">u2", "<i4", "<f4", ">f4", "<f8", ">f8"])
@pytest.mark.parametrize("strided", [False, True])
def test_fromarray_snapshots_buffer_without_tobytes(dtype, strided):
    values = np.arange(35, dtype=dtype).reshape(5, 7)
    if strided:
        values = values[::-1, ::2]

    class ArrayBuffer:
        __array_interface__ = values.__array_interface__
        exports = 0

        def __buffer__(self, flags):
            self.exports += 1
            return memoryview(values)

    source = ArrayBuffer()
    image = Image.fromarray(source)
    assert source.exports == 1
    expected = values.astype("<f4").tobytes() if np.dtype(dtype).kind == "f" else values.tobytes()
    values[:] = 0
    assert image.tobytes() == expected


@pytest.mark.parametrize("dtype", ["|u1", "<u2", ">u2", "<i4", "<f2", ">f2", "<f4", ">f4", "<f8", ">f8"])
@pytest.mark.parametrize("step", [1, -1, 2, -2])
def test_fromarray_copies_padded_rows_once(dtype, step):
    channels = 1 if dtype == "<i4" else 3
    shape = (7, 139) if channels == 1 else (7, 139, channels)
    storage = bytearray(1 + np.prod(shape).item() * np.dtype(dtype).itemsize)
    values = np.ndarray(shape, dtype=dtype, buffer=storage, offset=1)
    values.flat[:] = np.arange(values.size) % 997
    rows = values[::step, 3:134]
    expected = Image.fromarray(rows.copy())

    class ArrayBuffer:
        __array_interface__ = rows.__array_interface__
        exports = 0

        def __buffer__(self, flags):
            self.exports += 1
            return memoryview(rows)

        def tobytes(self):
            raise AssertionError("expected a buffer snapshot")

    source = ArrayBuffer()
    result = Image.fromarray(source)
    assert source.exports == 1
    values.fill(0)
    assert_pixels_equal(result, expected)


@pytest.mark.parametrize("dtype", ["|u1", "<u2", "<i4", "<f4"])
@pytest.mark.parametrize("strided", [False, True])
def test_fromarray_snapshots_tobytes_without_buffer(dtype, strided):
    values = np.arange(35, dtype=dtype).reshape(5, 7)
    if strided:
        values = values[::-1, ::2]

    class ArrayBytes:
        __array_interface__ = values.__array_interface__

        def tobytes(self):
            return values.tobytes()

    expected = values.tobytes()
    image = Image.fromarray(ArrayBytes())
    values[:] = 0
    assert image.tobytes() == expected


@pytest.mark.parametrize("mode", [None, "LA"])
@pytest.mark.parametrize("strided", [False, True])
def test_fromarray_grayscale_alpha_matches_pillow(mode, strided):
    values = np.arange(70, dtype=np.uint8).reshape(5, 7, 2)
    if strided:
        values = values[::-1, ::2, ::-1]
    expected = PillowImage.fromarray(values)
    image = Image.fromarray(values, mode)
    assert image.mode == expected.mode == "LA"
    assert_pixels_equal(image, expected)
    np.testing.assert_array_equal(np.asarray(image), values)
    values[:] = 0
    assert image.tobytes() == expected.tobytes()


@pytest.mark.parametrize("mode", ["L", "LA", "RGB", "RGBA", "I", "I;16", "I;16B", "F", "RGB;F", "RGBA;F"])
def test_fromarray_image_snapshot_is_independent(mode):
    source = Image.new(mode, (3, 2))
    source.info["extra"] = "ignored"
    original = source.tobytes()
    result = Image.fromarray(source)
    assert np.shares_memory(source.array_view(), result.array_view())
    assert (result.mode, result.bit_depth, result.info, result.format) == (mode, source.bit_depth, {}, None)
    assert result.tobytes() == original
    source.putpixel((0, 0), 1 if len(source.getbands()) == 1 else (1,) * len(source.getbands()))
    assert result.tobytes() == original
    source.close()
    assert result.tobytes() == original


@pytest.mark.parametrize("mode,depth", [("P", 8), ("RGBX", 8), ("LAB", 8), ("L", 16), ("RGB", 10), ("RGBA", 12)])
def test_fromarray_image_retains_array_inference(mode, depth, monkeypatch):
    data = bytes(6 * Image.getmodebands(mode) * (2 if depth > 8 else 1))
    source = Image.frombytes(mode, (3, 2), data, bit_depth=depth)
    expected = Image.fromarray(np.asarray(source))
    with monkeypatch.context() as patch:
        if mode != "LAB":
            patch.setattr(Image, "image_tobytes", lambda *args: pytest.fail("unexpected intermediate bytes"))
        result = Image.fromarray(source)
    assert result == expected


@pytest.mark.parametrize("typestr", ["<f8", "=f8", ">f8"])
@pytest.mark.parametrize("trailing", [1, 7])
def test_fromarray_rejects_partial_float64_samples(typestr, trailing):
    class Array:
        def __init__(self):
            self.__array_interface__ = {"version": 3, "shape": (1, 1, 3), "typestr": typestr}

        def tobytes(self):
            return bytes(24 + trailing)

    with pytest.raises(ValueError, match="float64"):
        Image.fromarray(Array())


def test_fromarray_reads_array_interface_once():
    class Array:
        reads = 0

        @property
        def __array_interface__(self):
            self.reads += 1
            return {"version": 3, "shape": (1, 3), "typestr": "|u1"}

        def tobytes(self):
            return b"abc"

    source = Array()
    assert Image.fromarray(source).tobytes() == b"abc"
    assert source.reads == 1
