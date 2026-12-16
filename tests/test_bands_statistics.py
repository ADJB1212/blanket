"""Band extraction, integer reduction, and entropy parity."""

from __future__ import annotations

import math
import struct

import pytest
from helpers import assert_image_properties, assert_raises, image_pair, patterned_pair
from PIL import Image as PILImage

from blanket import Image


def test_nband_stack_preserves_modes_depths_and_pixel_snapshots() -> None:
    source = bytearray([12, 34])
    inputs = [
        Image.frombuffer("L", (2, 1), source),
        Image.new("1", (2, 1), 255),
        Image.frombytes("L", (2, 1), struct.pack("<2H", 900, 700), bit_depth=10),
        Image.frombytes("I;16B", (2, 1), struct.pack(">2H", 40123, 65432)),
        Image.frombytes("I", (2, 1), struct.pack("<2i", -2147483648, 2147483647)),
        Image.frombytes("F", (2, 1), struct.pack("<2f", -1.25, 2.5)),
    ]
    expected = [(plane.mode, plane.bit_depth, plane.tobytes()) for plane in inputs]
    stack = Image.stack(iter(inputs))
    assert stack.size == (2, 1)
    assert len(stack) == 6
    source[0] = 0
    inputs[2].putpixel((0, 0), 1)
    for plane in inputs:
        plane.close()

    for order, selected in [(range(6), stack), ([5, 2, 5], stack.select([5, 2, 5])), (range(5, -1, -1), stack.reorder(reversed(range(6))))]:
        assert [(plane.mode, plane.bit_depth, plane.tobytes()) for plane in selected.split()] == [expected[i] for i in order]

    extracted = stack.getchannel(5)
    extracted.putpixel((0, 0), 0.0)
    assert stack.getchannel(5).tobytes() == expected[5][2]
    repeated = stack.select([0, 0]).split()
    repeated[0].close()
    assert repeated[1].tobytes() == expected[0][2]


def test_nband_statistics_use_sample_values_in_band_order() -> None:
    size = (4, 1)
    stack = Image.stack(
        [
            Image.frombytes("1", size, b"\x90"),
            Image.frombytes("L", size, bytes([3, 8, 15, 23])),
            Image.frombytes("L", size, struct.pack("<4H", 1000, 1001, 1002, 1003), bit_depth=12),
            Image.frombytes("I;16B", size, struct.pack(">4H", 60000, 60001, 60002, 60003)),
            Image.frombytes("I", size, struct.pack("<4i", -2147483648, -3, 0, 2147483646)),
            Image.frombytes("F", size, struct.pack("<4f", -0.25, math.nan, math.inf, 1.75)),
        ]
    )
    mask = Image.frombytes("L", size, bytes([1, 0, 0, 128]))
    stats = stack.statistics(mask)
    assert [band.count for band in stats] == [2] * 6
    assert [band.extrema for band in stats] == [(255, 255), (3, 23), (1000, 1003), (60000, 60003), (-2147483648, 2147483646), (-0.25, 1.75)]
    assert [band.mean for band in stats] == [255, 13, 1001.5, 60001.5, -1, 0.75]
    assert [band.variance for band in stats] == pytest.approx([0, 100, 2.25, 2.25, 2147483647.0**2, 1])
    assert stack.statistics()[-1] == stats[-1]
    assert stack.select([5, 0]).statistics(mask) == (stats[5], stats[0])
    assert stack.statistics(Image.new("1", size)) == (Image.BandStatistics(0, None, None, None),) * 6
    assert Image.stack([Image.new("L", (0, 2))]).statistics() == (Image.BandStatistics(0, None, None, None),)


def test_nband_parallel_statistics_preserve_order_and_rounding() -> None:
    size = (513, 257)
    pixels = bytes(range(256)) * 515 + b"\x17"
    source = Image.frombytes("L", size, pixels)
    mask = Image.frombytes("L", size, pixels[::-1])
    bands = [source, source.convert("F"), source.convert("I"), source.point(lambda n: 255 - n)]
    stack = Image.stack(bands)
    for selection in (None, mask):
        expected = tuple(Image.stack([band]).statistics(selection)[0] for band in bands)
        assert stack.statistics(selection) == expected
        assert stack.select([3, 1, 1, 0]).statistics(selection) == (expected[3], expected[1], expected[1], expected[0])


def test_statistics_scan_repeated_snapshots_once(monkeypatch) -> None:
    from blanket import _bands

    stack = Image.stack(Image.new("L", (3, 2), value) for value in (17, 35))
    compute = _bands.stat_bands
    calls = []

    def tracked(planes, mask):
        calls.append(len(planes))
        return compute(planes, mask)

    monkeypatch.setattr(_bands, "stat_bands", tracked)
    selection = stack.select([1, 0, 1, 0]).reorder([0, 2, 1, 3])
    assert [band.mean for band in selection.statistics()] == [35, 35, 17, 17]
    assert calls == [2]


def test_nband_rejects_invalid_planes_indices_and_masks() -> None:
    plane = Image.new("L", (2, 1))
    for invalid in (Image.new("RGB", plane.size), Image.new("P", plane.size), Image.new("L", (1, 2))):
        assert_raises(ValueError, lambda: Image.stack([plane, invalid]))
    assert_raises(ValueError, lambda: Image.stack([]))
    stack = Image.stack([plane] * 5)
    assert_raises(ValueError, lambda: stack.select([]))
    assert_raises(ValueError, lambda: stack.select([-1]))
    assert_raises(ValueError, lambda: stack.getchannel(5))
    assert_raises(ValueError, lambda: stack.reorder([0, 1, 1, 3, 4]))
    assert_raises(ValueError, lambda: stack.reorder([0, 1]))
    wide_mask = Image.frombytes("L", plane.size, bytes(4), bit_depth=16)
    for mask in (Image.new("P", plane.size), Image.new("L", (1, 2)), wide_mask):
        assert_raises(ValueError, lambda: stack.statistics(mask))
    plane.close()
    assert_raises(ValueError, lambda: Image.stack([plane]), match="closed")


@pytest.mark.parametrize("mode,channels", [("RGB;F", 3), ("RGBA;F", 4)])
@pytest.mark.parametrize("count", [0, 1, 3, 65537])
def test_float_color_extrema_preserve_band_order_nan_and_signed_zero(mode: str, channels: int, count: int) -> None:
    patterns = [(math.nan, -0.0, 0.0), (math.nan, math.inf, -math.inf), (math.nan,), (17.0, -19.0, 0.5)]
    values = [patterns[c][i % len(patterns[c])] for i in range(count) for c in range(channels)]
    raw = struct.pack(f"<{len(values)}f", *values)
    image = Image.frombytes(mode, (count, 1), raw)
    actual = image.getextrema()
    if count == 0:
        assert actual is None
        return
    expected = [image.getchannel(c).getextrema() for c in range(channels)]
    assert actual is not None and len(actual) == channels
    for pair, reference in zip(actual, expected, strict=True):
        for value, target in zip(pair, reference, strict=True):
            if math.isnan(target):
                assert math.isnan(value)
            else:
                assert value == target and math.copysign(1, value) == math.copysign(1, target)
    assert image.tobytes() == raw
    image.close()
    assert_raises(ValueError, image.getextrema, match="closed")


@pytest.mark.parametrize("mode", ["L", "RGB", "RGBA"])
@pytest.mark.parametrize("depth", [10, 12, 16])
@pytest.mark.parametrize("count", [0, 131073])
def test_wide_merge_writes_interleaved_sample_bytes(mode: str, depth: int, count: int) -> None:
    maximum = (1 << depth) - 1
    channels = Image.getmodebands(mode)
    values = [[(i * 719 + c * 313) & maximum for i in range(count)] for c in range(channels)]
    bands = [Image.frombytes("L", (count, 1), struct.pack(f"<{count}H", *band), bit_depth=depth) for band in values]
    result = Image.merge(mode, bands)
    expected = struct.pack(f"<{count * channels}H", *(values[c][i] for i in range(count) for c in range(channels)))
    assert result.mode == mode and result.bit_depth == depth
    assert result.tobytes() == expected
    for band in bands:
        band.close()
    assert result.tobytes() == expected


@pytest.mark.parametrize("mode", ["L", "LA", "RGB", "RGBA", "PA"])
def test_split_band_metadata_and_lifetime_are_independent(mode: str) -> None:
    image, _ = patterned_pair(mode, (17, 13), divisor=7)
    image.info["custom"] = 42
    bands = image.split()
    pixels = [band.tobytes() for band in bands]
    for band in bands:
        assert band.info == image.info
        assert band.info is not image.info
    image.close()
    assert bands[0].tobytes() == pixels[0]
    if len(bands) > 1:
        bands[0].close()
        assert bands[1].tobytes() == pixels[1]


@pytest.mark.parametrize("mode", ["LA", "PA"])
@pytest.mark.parametrize("count", [0, 1, 1048577])
def test_two_band_split_preserves_parallel_tail(mode: str, count: int) -> None:
    raw = (bytes(range(256)) * (count * 2 // 256 + 1))[: count * 2]
    image = Image.frombytes(mode, (count, 1), raw)
    luma, alpha = image.split()
    assert luma.tobytes() == raw[::2]
    assert alpha.tobytes() == raw[1::2]
    assert image.tobytes() == raw


@pytest.mark.parametrize("mode", ["L", "RGB", "RGBA"])
def test_wide_split_and_getchannel_preserve_samples(mode: str, subtests: pytest.Subtests) -> None:
    for depth in [10, 12, 16]:
        for count in [0, 1, 17, 131073]:
            with subtests.test(mode=mode, depth=depth, count=count):
                maximum = (1 << depth) - 1
                values = [(i * 719 + i // 7) & maximum for i in range(count * len(mode))]
                raw = struct.pack(f"<{len(values)}H", *values)
                image = Image.frombytes(mode, (count, 1), raw, bit_depth=depth)
                for channel, band in enumerate(image.split()):
                    expected = struct.pack(f"<{count}H", *values[channel :: len(mode)])
                    assert_image_properties(band, bit_depth=depth, pixels=expected)
                    assert image.getchannel(channel).tobytes() == expected
                assert image.tobytes() == raw


def test_split_serializes_edited_exif_once(monkeypatch) -> None:
    image = Image.new("RGBA", (3, 2))
    exif = image.getexif()
    exif[305] = "Edited"
    serialize = Image.Exif.tobytes
    calls = []

    def tracked(self, *args, **kwargs):
        calls.append(self)
        return serialize(self, *args, **kwargs)

    monkeypatch.setattr(Image.Exif, "tobytes", tracked)
    bands = image.split()
    assert calls == [exif]
    for band in bands:
        assert band.getexif()[305] == "Edited"
        assert band.info is not image.info


@pytest.mark.parametrize("mode", ["L", "LA", "RGB", "RGBA"])
def test_reduce(mode: str, subtests: pytest.Subtests) -> None:
    for factor in [1, 2, 3, 4, 5, (1, 3), (1, 7), (1, 100), (3, 1), (2, 5), (100, 100)]:
        for box in [None, (1, 2, 16, 12), (0, 0, 16, 12)]:
            with subtests.test(mode=mode, factor=factor, box=box):
                image, reference = patterned_pair(mode, (17, 13), divisor=7)
                image.info["custom"] = 42
                result = image.reduce(factor, box)
                expected = reference.reduce(factor, box)
                assert_image_properties(result, size=expected.size, mode=expected.mode, pixels=expected.tobytes())
                assert result is not image
                assert result.info == image.info
                assert result.info is not image.info


@pytest.mark.parametrize("mode", ["L", "RGB", "RGBA"])
@pytest.mark.parametrize("mask_kind", [None, "empty", "partial", "full"])
def test_entropy(mode: str, mask_kind: str | None) -> None:
    image, reference = patterned_pair(mode, (17, 13), divisor=7)
    mask = pillow_mask = None
    if mask_kind is not None:
        raw = bytes((0 if mask_kind == "empty" else 255 if mask_kind == "full" else i % 3) for i in range(17 * 13))
        mask, pillow_mask = image_pair("L", image.size, raw)
    result = image.entropy(mask, extrema=(10, 20))
    expected = reference.entropy(pillow_mask, extrema=(10, 20))
    if math.isnan(expected):
        assert math.isnan(result)
    else:
        assert result == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize("mode", ["L", "RGB", "RGBA"])
def test_constant_entropy(mode: str) -> None:
    image = Image.frombytes(mode, (2, 2), bytes(4 * len(mode)))
    assert image.entropy() == pytest.approx(math.log2(len(mode)))


@pytest.mark.parametrize(("factor", "box"), [(0, None), (-1, None), ((2, 0), None), (2, (0, 0, 0, 2)), (2, (-1, 0, 2, 2)), (2, (0, 0, 100, 2))])
def test_invalid_reduce(factor: object, box: object) -> None:
    image, _ = patterned_pair("L", (17, 13), divisor=7)
    assert_raises(ValueError, lambda: image.reduce(factor, box))


def test_mask_validation_and_closed_images() -> None:
    image, _ = patterned_pair("RGB", (17, 13), divisor=7)
    for mask in (Image.frombytes("L", (1, 1), b"a"), image):
        assert_raises(ValueError, lambda: image.entropy(mask))
    image.close()
    for operation in (image.split, image.entropy, lambda: image.reduce(2)):
        assert_raises(ValueError, operation)
