from __future__ import annotations

import gc
import operator
import tracemalloc
import weakref

import pytest
from helpers import assert_image_properties, assert_pixels_equal, assert_raises
from PIL import Image as PillowImage, ImageDraw as PillowDraw

from blanket import Image, ImageChops, ImageDraw, ImageMath, ImageOps, ImageStat

MAPPED_MODES = ["L", "P", "RGBX", "RGBA", "CMYK", "I;16", "I;16L", "I;16B"]


def test_mapped_exif_transpose_keeps_new_pixel_access_live():
    data = bytearray([1, 2, 3])
    image = Image.frombuffer("L", (3, 1), data)
    image.getexif()[274] = 6
    ImageOps.exif_transpose(image, in_place=True)
    access = image.load()
    image.putpixel((0, 0), 9)
    assert access[0, 0] == 9
    assert data == bytearray([1, 2, 3])
    assert not image.readonly


@pytest.mark.parametrize("read", ["load", "buffer_view", "array_view", "native", "mode"])
def test_mapped_read_retains_mapping_across_detach(monkeypatch, read):
    image = Image.frombuffer("L", (2, 1), bytearray([1, 2, 3]), "raw", "L", 3)
    cls = type(image)
    get = cls.__getattribute__

    def detach(self, name):
        value = get(self, name)
        if name == "_mapping" and value is not None:
            monkeypatch.setattr(cls, "__getattribute__", get)
            self.putpixel((0, 0), 9)
        return value

    monkeypatch.setattr(cls, "__getattribute__", detach)
    if read == "mode":
        assert image.mode == "L"
    elif read == "native":
        assert image._native.getpixel((0, 0)) == 1
    elif read == "load":
        assert image.load()[0, 0] == 1
    elif read == "buffer_view":
        assert image.buffer_view().tobytes() == bytes([1, 2, 3])
    else:
        assert image.array_view().tolist() == [[1, 2]]


@pytest.mark.parametrize("dtype", ["<u2", "<f4"])
@pytest.mark.parametrize("channels", [3, 4])
def test_unaligned_mapped_color_reads(dtype, channels):
    np = pytest.importorskip("numpy")
    size = 3 * 17 * channels
    data = bytearray(1 + size * np.dtype(dtype).itemsize)
    array = np.frombuffer(data, dtype=dtype, offset=1).reshape(3, 17, channels)
    image = Image.fromarray(array, copy=False)
    pixels = image.load()
    for y, x in [(0, 0), (1, 16), (-1, -1)]:
        array[y, x] = np.arange(channels) + 1023
        assert image.getpixel((x, y)) == pixels[x, y] == tuple(array[y, x])


@pytest.mark.parametrize("mode", ["L", "RGBA", "I;16B"])
@pytest.mark.parametrize("padding,orientation", [(0, 1), (0, -1), (3, 1), (3, -1)])
def test_packed_export_skips_native_snapshot(monkeypatch, mode, padding, orientation):
    from blanket._buffer import BufferMap

    data = bytearray(range(32))
    row = {"L": 3, "RGBA": 12, "I;16B": 6}[mode]
    stride = row + padding
    image = Image.frombuffer(mode, (3, 2), memoryview(data)[1:], "raw", mode, stride, orientation)

    def expected():
        rows = [data[start : start + row] for start in (1, 1 + stride)]
        return b"".join(rows[::orientation])

    def no_snapshot(*args, **kwargs):
        pytest.fail("packed export allocated a temporary raster")

    monkeypatch.setattr(BufferMap, "snapshot", no_snapshot)
    before = image.tobytes()
    original = expected()
    data[1] = 99
    assert before == original
    assert image.tobytes() == expected()


@pytest.mark.parametrize("mode", MAPPED_MODES)
@pytest.mark.parametrize("orientation", [1, -1])
def test_snapshot_skips_padding_and_accepts_unpadded_final_row(mode, orientation):
    width = 17 * (2 if mode.startswith("I;16") else Image.getmodebands(mode))
    stride = width + 13
    data = bytearray((i * 37) % 256 for i in range(1 + 3 * stride))
    view = memoryview(data)[1:]
    expected = b"".join(view[y * stride : y * stride + width] for y in range(3)[::orientation])
    mapped = Image.frombuffer(mode, (17, 3), view, "raw", mode, stride, orientation)
    snapshot = mapped.copy()
    packed = Image.frombytes(mode, (17, 3), view[:-13], "raw", mode, stride, orientation)
    with pytest.raises(ValueError, match="not enough image data"):
        Image.frombytes(mode, (17, 3), view[:-14], "raw", mode, stride, orientation)
    data[1] ^= 255
    assert snapshot.tobytes() == packed.tobytes() == expected
    assert mapped.tobytes() != expected


def test_repeated_inputs_share_one_snapshot_per_operation(monkeypatch):
    from blanket._buffer import BufferMap

    data = bytearray(range(24))
    image = Image.frombuffer("RGBA", (3, 2), data)
    gray = Image.frombuffer("L", (3, 2), data)
    other = Image.frombuffer("L", (3, 2), memoryview(data)[6:])
    snapshot = BufferMap.snapshot
    calls = []

    def record(mapping, palette):
        calls.append(mapping.mode)
        return snapshot(mapping, palette)

    monkeypatch.setattr(BufferMap, "snapshot", record)
    assert Image.merge("RGBA", (gray, other, gray, other)).getpixel((0, 0)) == (0, 6, 0, 6)
    assert calls == ["L", "L"]
    data[0] = 99
    assert Image.blend(image, image, 0.5).getpixel((0, 0)) == (99, 1, 2, 3)
    assert operator.eq(image, image)
    for linear in (False, True):
        Image.alpha_composite(image, image, linear_light=linear)
    assert calls[2:] == ["RGBA"] * 4
    target = Image.new("RGBA", image.size)
    calls.clear()
    target.paste(image, mask=image)
    target.alpha_composite(image)
    assert calls == ["RGBA", "RGBA"]
    calls.clear()
    image.paste(image, (1, 0), image)
    assert calls == ["RGBA"]
    assert image.readonly == 0
    assert data[4] == 4


def test_binary_operation_reuses_same_mapping(monkeypatch):
    from blanket._buffer import BufferMap

    data = bytearray(range(24))
    image = Image.frombuffer("L", (6, 4), data)
    snapshot = BufferMap.snapshot

    def snapshot_then_change(mapping, palette):
        result = snapshot(mapping, palette)
        data[0] += 1
        return result

    monkeypatch.setattr(BufferMap, "snapshot", snapshot_then_change)
    assert ImageChops.difference(image, image).getbbox() is None
    assert data[0] == 1
    assert ImageChops.add(image, image).getpixel((0, 0)) == 2
    assert ImageMath.lambda_eval(lambda args: args["x"] * args["x"], x=image).getpixel((0, 0)) == 4
    assert data[0] == 3


def test_mapped_histograms_read_repeated_operand_once(monkeypatch):
    from blanket._buffer import BufferMap

    image = Image.frombuffer("L", (16, 16), bytearray(range(256)))
    snapshot = BufferMap.snapshot
    calls = 0

    def record(mapping, palette):
        nonlocal calls
        calls += 1
        return snapshot(mapping, palette)

    monkeypatch.setattr(BufferMap, "snapshot", record)
    assert image.histogram(image) == [0] + [1] * 255
    assert image.entropy(image) > 7
    assert ImageStat.Stat(image, image).count == [255]
    assert ImageStat.histogram2d(image, image)[20][20] == 1
    ImageOps.equalize(image, image)
    ImageOps.autocontrast(image, mask=image)
    assert calls == 6


def test_mapped_alignment_reuses_corner_snapshot(monkeypatch):
    from random import Random

    from blanket._buffer import BufferMap

    image = Image.frombuffer("L", (96, 96), Random(42).randbytes(96 * 96))
    snapshot = BufferMap.snapshot
    calls = 0

    def record(mapping, palette):
        nonlocal calls
        calls += 1
        return snapshot(mapping, palette)

    monkeypatch.setattr(BufferMap, "snapshot", record)
    fit = ImageOps.match_homography(image, image, max_features=32)
    assert fit.transform_points([(10, 10)])[0] == pytest.approx((10, 10))
    assert calls == 1
    ImageOps.phase_correlate(image, image)
    ImageOps.color_transfer(image, image)
    assert calls == 3


@pytest.mark.parametrize("box", [None, (1, 1, 3, 2)])
def test_mapped_resize_without_scaling_snapshots_once(monkeypatch, box):
    from blanket._buffer import BufferMap

    data = bytearray(range(24))
    image = Image.frombuffer("L", (6, 4), data)
    snapshot = BufferMap.snapshot
    calls = 0

    def count_snapshot(mapping, palette):
        nonlocal calls
        calls += 1
        return snapshot(mapping, palette)

    monkeypatch.setattr(BufferMap, "snapshot", count_snapshot)
    result = image.resize(image.size if box is None else (2, 1), box=box)
    assert calls == 1
    assert result.tobytes() == (bytes(data) if box is None else bytes([7, 8]))


@pytest.mark.parametrize("orientation", [1, -1])
@pytest.mark.parametrize("offset", [0, 1, 7])
@pytest.mark.parametrize("storage", [bytes, bytearray])
def test_mapped_snapshots_preserve_sliced_buffer_layout(storage, offset, orientation) -> None:
    size = (17, 3)
    stride = size[0] * 4 + 3
    raw = bytes((i * 37 + i // 7) % 256 for i in range(stride * size[1]))
    data = storage(bytes(offset) + raw + bytes(5))
    view = memoryview(data)[offset : offset + len(raw)]
    image = Image.frombuffer("RGBA", size, view, "raw", "RGBA", stride, orientation)
    expected = PillowImage.frombuffer("RGBA", size, view, "raw", "RGBA", stride, orientation)
    snapshot = image.copy()
    assert_pixels_equal(snapshot, expected)
    image.close()
    if isinstance(data, bytearray):
        data[:] = bytes(len(data))
    assert snapshot.tobytes() == PillowImage.frombytes("RGBA", size, raw, "raw", "RGBA", stride, orientation).tobytes()


@pytest.mark.parametrize("mapped", [False, True])
@pytest.mark.parametrize("xy", [(1.9, 0.2), [-1.2, -1.0], [True, False]])
def test_getpixel_coordinate_conversion_matches_owned_images(mapped, xy) -> None:
    data = bytearray(range(6))
    image = Image.frombuffer("L", (3, 2), data) if mapped else Image.frombytes("L", (3, 2), data)
    reference = PillowImage.frombytes("L", (3, 2), data)
    assert image.getpixel(xy) == reference.getpixel(xy)
    data[1] = 99
    if mapped:
        assert image.getpixel((1.9, 0.2)) == 99


@pytest.mark.parametrize("mapped", [False, True])
@pytest.mark.parametrize(("xy", "message"), [(None, "argument must be a sequence"), ("00", "argument must be a sequence"), ([0], "argument must be sequence of length 2")])
def test_getpixel_coordinate_errors_match_owned_images(mapped, xy, message) -> None:
    data = bytearray(range(6))
    image = Image.frombuffer("L", (3, 2), data) if mapped else Image.frombytes("L", (3, 2), data)
    assert_raises(TypeError, lambda: image.getpixel(xy), match=message)


@pytest.mark.parametrize("mode", MAPPED_MODES)
@pytest.mark.parametrize("orientation", [1, -1])
def test_mapped_pixel_reads_use_bounded_memory(mode: str, orientation: int) -> None:
    size = (1024, 1024)
    channels = 2 if mode.startswith("I;16") else PillowImage.getmodebands(mode)
    stride = size[0] * channels + 3
    data = bytearray(stride * size[1])
    image = Image.frombuffer(mode, size, data, "raw", mode, stride, orientation)
    reference = PillowImage.frombuffer(mode, size, data, "raw", mode, stride, orientation)
    pixels = image.load()
    tracemalloc.start()
    try:
        for _ in range(100):
            assert image.mode == mode
            assert image.size == size
            assert (image.width, image.height) == size
            assert image.bit_depth == (16 if mode.startswith("I;16") else 8)
            assert image.format is None
            assert image.load()[0, 0] == (0 if channels == 2 or mode in ("L", "P") else (0, 0, 0, 0))
        for value in (19, 137, 251):
            data[0] = value
            data[-4] = 255 - value
            for xy in [(0, 0), (-1, -1), (1023, 0), (0, 1023)]:
                assert image.getpixel(xy) == reference.getpixel(xy)
                assert pixels[xy] == reference.getpixel(xy)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 32 * 1024
    for xy in [(1024, 0), (-1025, 0), (0, 1024), (0, -1025)]:
        assert_raises(IndexError, lambda: image.getpixel(xy))
        with pytest.raises(IndexError):
            pixels[xy]
    assert image.getpixel([0.5, 0]) == reference.getpixel((0, 0))
    image.close()
    assert_raises(ValueError, lambda: image.getpixel((0, 0)), match="closed")
    assert pixels[0, 0] == reference.getpixel((0, 0))


@pytest.mark.parametrize("mode", MAPPED_MODES)
@pytest.mark.parametrize("orientation", [1, -1])
@pytest.mark.parametrize("padding", [0, 3])
def test_frombuffer_observes_source_changes(mode: str, orientation: int, padding: int) -> None:
    size = (5, 3)
    channels = 2 if mode.startswith("I;16") else PillowImage.getmodebands(mode)
    stride = size[0] * channels + padding
    data = bytearray((i * 37 + i // 7) % 256 for i in range(stride * size[1]))
    actual = Image.frombuffer(mode, size, data, "raw", mode, stride, orientation)
    expected = PillowImage.frombuffer(mode, size, data, "raw", mode, stride, orientation)
    access, reference = actual.load(), expected.load()
    assert actual.readonly == expected.readonly == 1
    for value in (19, 137, 251):
        data[0] = value
        data[-1] = 255 - value
        assert_image_properties(actual, mode=expected.mode, pixels=expected.tobytes())
        assert actual.getdata() == list(expected.get_flattened_data())
        assert actual.getpixel((0, 0)) == expected.getpixel((0, 0))
        assert access[0, 0] == reference[0, 0]
        assert actual.transpose(Image.Transpose.FLIP_LEFT_RIGHT).tobytes() == expected.transpose(PillowImage.Transpose.FLIP_LEFT_RIGHT).tobytes()
    for pixels in (access, reference):
        with pytest.raises(ValueError, match="readonly"):
            pixels[0, 0] = 0


@pytest.mark.parametrize("mode", MAPPED_MODES)
@pytest.mark.parametrize("operation", ["putpixel", "putdata", "paste", "frombytes", "draw"])
def test_frombuffer_mutations_detach(mode: str, operation: str) -> None:
    size = (5, 3)
    channels = 2 if mode.startswith("I;16") else PillowImage.getmodebands(mode)
    data = bytearray((i * 37 + i // 7) % 256 for i in range(size[0] * size[1] * channels))
    actual = Image.frombuffer(mode, size, data, "raw", (mode, 0, 1))
    expected_data = bytearray(data)
    expected = PillowImage.frombuffer(mode, size, expected_data, "raw", (mode, 0, 1))
    before = bytes(data)
    access = actual.load()
    for image, drawing in ((actual, ImageDraw), (expected, PillowDraw)):
        if operation == "putpixel":
            image.putpixel((0, 0), 71)
        elif operation == "putdata":
            image.putdata([71] * 15)
        elif operation == "paste":
            image.paste(71, (0, 0, 2, 2))
        elif operation == "frombytes":
            image.frombytes(bytes(len(data)))
        else:
            drawing.Draw(image).rectangle((0, 0, 2, 2), fill=71)
    assert_pixels_equal(actual, expected)
    assert actual.readonly == expected.readonly == (1 if operation == "frombytes" else 0)
    assert data == expected_data
    assert bytes(data) == (bytes(len(data)) if operation == "frombytes" else before)
    data[:] = bytes([199]) * len(data)
    expected_data[:] = data
    assert_pixels_equal(actual, expected)
    assert access[0, 0] == PillowImage.frombuffer(mode, size, data).getpixel((0, 0))


@pytest.mark.parametrize("mode,rawmode,bits", [("RGB", "RGB", 24), ("RGB", "BGR", 24), ("P", "P;2L", 2), ("P", "P;4L", 4)])
def test_frombuffer_decodes_other_layouts_independently(mode: str, rawmode: str, bits: int) -> None:
    size = (9, 3)
    row = ((size[0] + 7) // 8 * bits) if rawmode in ("P;2L", "P;4L") else size[0] * bits // 8
    data = bytearray((i * 37 + i // 7) % 256 for i in range(row * size[1]))
    actual = Image.frombuffer(mode, size, data, "raw", rawmode, 0, 1)
    expected = PillowImage.frombuffer(mode, size, data, "raw", rawmode, 0, 1)
    data[:] = bytes(len(data))
    assert_pixels_equal(actual, expected)
    assert actual.readonly == expected.readonly == 0


def test_frombuffer_keeps_export_alive_and_releases_on_close() -> None:
    class Storage(bytearray):
        pass

    data = Storage(range(12))
    reference = weakref.ref(data)
    image = Image.frombuffer("L", (4, 3), data)
    del data
    gc.collect()
    assert reference() is not None
    assert image.getpixel((3, 2)) == 11
    image.close()
    gc.collect()
    assert reference() is None
    assert_raises(ValueError, image.tobytes, match="closed")


@pytest.mark.parametrize("length", [6, 7])
def test_mapped_buffer_requires_final_row_padding(length: int) -> None:
    for module in (Image, PillowImage):
        assert_raises(ValueError, lambda: module.frombuffer("L", (3, 2), bytes(length), "raw", "L", 4, 1), match="buffer is not large enough")


def test_frombuffer_preserves_palette_and_copies() -> None:
    data = bytearray([0, 1, 2, 0, 1, 2])
    actual = Image.frombuffer("P", (3, 2), data)
    expected = PillowImage.frombuffer("P", (3, 2), data)
    for image in (actual, expected):
        image.putpalette(bytes([10, 20, 30, 40, 50, 60, 70, 80, 90]))
        image.info["custom"] = "retained"
    copy = actual.copy()
    reference = expected.copy()
    data[0] = 2
    assert actual.convert("RGB").tobytes() == expected.convert("RGB").tobytes()
    assert copy.tobytes() == reference.tobytes()
    assert copy.getpalette() == reference.getpalette()
    assert copy.info == reference.info
    assert copy.readonly == 0


def test_frombuffer_aliasing_and_alpha_writes() -> None:
    for operation in ("paste", "alpha_composite", "putalpha"):
        data = bytearray(range(24))
        actual = Image.frombuffer("RGBA", (3, 2), data)
        expected = PillowImage.frombuffer("RGBA", (3, 2), data)
        for image in (actual, expected):
            if operation == "paste":
                image.paste(image, (0, 0))
            elif operation == "alpha_composite":
                image.alpha_composite(image)
            else:
                image.putalpha(123)
        assert actual.tobytes() == expected.tobytes()
        assert data == bytearray(range(24))


def test_frombuffer_readonly_bytes_and_mode_selection() -> None:
    for module in (Image, PillowImage):
        image = module.frombuffer("RGB", (2, 1), bytes(range(8)), "raw", "RGBA", 0, 1)
        assert image.mode == "RGBA"
        assert image.readonly == 1
        assert image.tobytes() == bytes(range(8))


def test_frombuffer_immutable_source_detaches_on_replace() -> None:
    data = bytes(range(8))
    image = Image.frombuffer("L", (4, 2), data)
    image.frombytes(bytes([71]) * 8)
    assert image.tobytes() == bytes([71]) * 8
    assert image.readonly == 0
    assert data == bytes(range(8))


def test_frombuffer_write_through_retains_padding_and_reverses_rows() -> None:
    data = bytearray([0, 0, 90, 0, 0, 91])
    image = Image.frombuffer("L", (2, 2), data, "raw", "L", 3, -1)
    image.frombytes(bytes([1, 2, 3, 4]))
    assert data == bytes([3, 4, 90, 1, 2, 91])
    assert image.tobytes() == bytes([1, 2, 3, 4])


@pytest.mark.parametrize("size", [(0, 0), (0, 3), (3, 0)])
def test_frombuffer_empty_images(size: tuple[int, int]) -> None:
    actual = Image.frombuffer("RGBA", size, b"")
    expected = PillowImage.frombuffer("RGBA", size, b"")
    assert actual.size == expected.size
    assert actual.tobytes() == expected.tobytes() == b""


def test_frombuffer_rejects_noncontiguous_views() -> None:
    data = memoryview(bytearray(range(16)))[::2]
    for module in (Image, PillowImage):
        assert_raises((BufferError, TypeError, ValueError), lambda: module.frombuffer("L", (4, 2), data))
