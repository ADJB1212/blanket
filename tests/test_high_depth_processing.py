"""Native processing retains unsigned sample precision and storage modes."""

from __future__ import annotations

import math
import struct
from collections import Counter
from io import BytesIO

import pytest
from helpers import assert_image_properties, assert_raises, image_buffer
from PIL import Image as PillowImage, ImageFilter as PillowFilter

from blanket import Image, ImageChops, ImageEnhance, ImageFilter, ImageOps, ImageStat

FORMATS = [(mode, depth) for mode in ("L", "RGB", "RGBA") for depth in (10, 12, 16)] + [(mode, 16) for mode in ("I;16", "I;16L", "I;16B")]


@pytest.mark.parametrize("depth", [10, 12, 16])
@pytest.mark.parametrize("mode", ["L", "RGB", "RGBA"])
def test_float_and_integer_sources_share_high_depth_scaling(mode, depth):
    values = [0, 300, 4095, 65535]
    integer, floating = Image.new("I", (4, 1)), Image.new("F", (4, 1))
    integer.putdata(values)
    floating.putdata(values)
    assert floating.convert(mode, bit_depth=depth) == integer.convert(mode, bit_depth=depth)


def make_image(mode, depth, size=(7, 5), values=None):
    channels = {"RGB": 3, "RGBA": 4}.get(mode, 1)
    count = size[0] * size[1] * channels
    maximum = (1 << depth) - 1
    if values is None:
        values = [(i * 719 + i // 3 + 257) & maximum for i in range(count)]
    raw = struct.pack(f"{'>' if mode == 'I;16B' else '<'}{len(values)}H", *values)
    return Image.frombytes(mode, size, raw, bit_depth=depth if mode in ("L", "RGB", "RGBA") else 8)


def samples(image):
    raw = image.tobytes()
    return list(struct.unpack(f"{'>' if image.mode == 'I;16B' else '<'}{len(raw) // 2}H", raw))


@pytest.mark.parametrize("mode, depth", FORMATS)
def test_auto_retains_precision_and_alpha(mode, depth):
    maximum = (1 << depth) - 1
    channels = {"RGB": 3, "RGBA": 4}.get(mode, 1)
    values = []
    for i in range(17):
        values.extend([maximum // 10 + i] * min(channels, 3))
        if channels == 4:
            values.append(maximum - i)
    image = make_image(mode, depth, (17, 1), values)
    result = ImageEnhance.auto(image)
    assert (result.mode, result.bit_depth, result.size) == (mode, depth, image.size)
    adjusted = samples(result)
    assert max(adjusted) <= maximum and samples(image) == values
    assert adjusted[0] > values[0]
    assert len(set(adjusted[::channels])) == 17
    if channels == 4:
        assert adjusted[3::4] == values[3::4]


@pytest.mark.parametrize("mode, depth", FORMATS)
def test_auto_local_detail_at_native_depth(mode, depth):
    maximum = (1 << depth) - 1
    channels = {"RGB": 3, "RGBA": 4}.get(mode, 1)
    values = []
    for level in [120, 120, 140, 140] * 4:
        values.extend([level * maximum // 255] * min(channels, 3))
        if channels == 4:
            values.append(maximum)
    row = samples(ImageEnhance.auto(make_image(mode, depth, (16, 1), values)))
    field = samples(ImageEnhance.auto(make_image(mode, depth, (16, 16), values * 16)))
    assert field[18 * channels] - field[17 * channels] > row[2 * channels] - row[channels]
    if channels == 4:
        assert field[3::4] == [maximum] * 256


@pytest.mark.parametrize("mode, depth", FORMATS)
def test_brightness_black_preserves_only_alpha(mode, depth):
    image = make_image(mode, depth, size=(17, 1))
    raw = image.tobytes()
    expected = bytearray(len(raw))
    if mode == "RGBA":
        expected[6::8] = raw[6::8]
        expected[7::8] = raw[7::8]
    assert ImageEnhance.Brightness(image).degenerate.tobytes() == expected


@pytest.mark.parametrize("depth", [10, 12, 16])
@pytest.mark.parametrize("resample", [Image.Resampling.BOX, Image.Resampling.BICUBIC])
def test_rgba_resize_box_at_native_size_preserves_wide_samples(depth, resample):
    image = make_image("RGBA", depth, size=(3, 1), values=[0, 0, 0, 0, 13, 144, 240, 1, 951, 91, 17, 0])
    box = (1, 0, 3, 1)

    result = image.resize((2, 1), resample, box)

    assert (result.mode, result.bit_depth, result.size) == ("RGBA", depth, (2, 1))
    assert result.tobytes() == image.crop(box).tobytes()


@pytest.mark.parametrize("depth", [10, 12, 16])
@pytest.mark.parametrize("target_depth", [None, 8])
def test_wide_rgba_to_rgb_premultiplied_normalizes_before_multiplying(depth, target_depth):
    image = make_image("RGBA", depth)

    result = image.convert("RGBa", bit_depth=target_depth)

    assert (result.mode, result.bit_depth) == ("RGBa", 8)
    assert result.tobytes() == image.convert("RGBA", bit_depth=8).convert("RGBa").tobytes()


@pytest.mark.parametrize("mode", ["L", "RGB", "RGBA"])
@pytest.mark.parametrize("depth", [10, 12, 16])
@pytest.mark.parametrize("target", ["1", "LA"])
@pytest.mark.parametrize("width", [1, 15, 16, 17, 33])
def test_sample_grayscale_conversion_uses_full_precision(mode, depth, target, width):
    maximum = (1 << depth) - 1
    channels = {"L": 1, "RGB": 3, "RGBA": 4}[mode]
    values = [0, maximum, maximum // 2, maximum // 2 + 1, 1, maximum - 1]
    values = [values[i % len(values)] for i in range(width * channels)]
    image = make_image(mode, depth, (width, 1), values)
    original = image.tobytes()
    expected = bytearray()
    for i in range(0, len(values), channels):
        pixel = values[i : i + channels]
        gray = pixel[0] if channels == 1 else (pixel[0] * 19595 + pixel[1] * 38470 + pixel[2] * 7471 + 32768) >> 16
        if target == "1":
            expected.append(255 if gray > maximum // 2 else 0)
        else:
            alpha = pixel[3] if channels == 4 else maximum
            expected.extend(((gray * 255 + maximum // 2) // maximum, (alpha * 255 + maximum // 2) // maximum))
    reference = PillowImage.frombytes("L" if target == "1" else "LA", image.size, bytes(expected)).convert(target, dither=PillowImage.Dither.NONE)
    actual = image.convert(target, bit_depth=8, dither=Image.Dither.NONE)
    assert (actual.mode, actual.bit_depth, actual.size) == (target, 8, image.size)
    assert actual.tobytes() == reference.tobytes()
    assert image.tobytes() == original


@pytest.mark.parametrize(("mode", "depth"), [("L", 10), ("RGB", 12), ("RGBA", 16), ("I;16", 16), ("I;16L", 16), ("I;16B", 16)])
@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("position", [(-2, -1), (47, 31), (100, 100)])
def test_small_sample_paste_preserves_unaffected_rows(mode, depth, masked, position):
    image = make_image(mode, depth, (51, 35))
    source = make_image(mode, depth, (5, 3))
    original, source_original = image.tobytes(), source.tobytes()
    expected = samples(image)
    incoming = samples(source)
    channels = len(image.getbands())
    mask = Image.frombytes("L", source.size, bytes((i * 37) % 256 for i in range(15))) if masked else None
    for sy in range(3):
        for sx in range(5):
            x, y = position[0] + sx, position[1] + sy
            if not (0 <= x < 51 and 0 <= y < 35):
                continue
            alpha = ((sy * 5 + sx) * 37) % 256 if masked else 255
            for c in range(channels):
                dst, src = (y * 51 + x) * channels + c, (sy * 5 + sx) * channels + c
                expected[dst] = (expected[dst] * (255 - alpha) + incoming[src] * alpha + 127) // 255
    image.paste(source, position, mask)
    assert samples(image) == expected
    assert source.tobytes() == source_original
    if position == (100, 100):
        assert image.tobytes() == original


@pytest.mark.parametrize(("mode", "depth"), FORMATS)
def test_sample_pixel_writes(mode, depth):
    image = make_image(mode, depth)
    channels = len(image.getbands())
    maximum = (1 << depth) - 1
    value = tuple(maximum - c for c in range(channels)) if channels > 1 else maximum
    image.putpixel((-1, -1), value)
    assert image.getpixel((image.width - 1, image.height - 1)) == value
    if mode in ("L", "RGB", "RGBA"):
        original = samples(image)
        value = tuple(1000 + c for c in range(channels)) if channels > 1 else 1000
        image.putdata([value], scale=2, offset=-1)
        assert samples(image)[:channels] == [min(maximum, (1000 + c) * 2 - 1) for c in range(channels)]
        assert samples(image)[channels:] == original[channels:]
        image.putpixel((0, 0), tuple([-3] * channels) if channels > 1 else -3)
        assert samples(image)[:channels] == [0] * channels
        if channels > 1:
            before = image.tobytes()
            assert_raises((TypeError, ValueError), lambda: image.putpixel((0, 0), (10,)))
            assert image.tobytes() == before
    assert_raises(IndexError, lambda: image.putpixel((image.width, 0), value))


@pytest.mark.parametrize(("mode", "depth"), FORMATS)
def test_sample_chops_arithmetic(mode, depth, subtests: pytest.Subtests):
    for operation in ["difference", "multiply", "screen", "lighter", "darker", "add", "subtract", "add_modulo", "subtract_modulo", "soft_light", "hard_light", "overlay"]:
        with subtests.test(mode=mode, depth=depth, operation=operation):
            maximum = (1 << depth) - 1
            channels = {"RGB": 3, "RGBA": 4}.get(mode, 1)
            a = [0, 1, maximum // 2, maximum // 2 + 1, maximum - 1, maximum] * (6 * channels)
            b = [maximum, maximum // 2 + 1, maximum // 2, 1, maximum, 0] * (6 * channels)
            first = make_image(mode, depth, (9, 4), a)
            second = make_image(mode, depth, (6, 6), b)
            first.info["test"] = "metadata"

            def reference(x, y):
                if operation == "difference":
                    return abs(x - y)
                if operation == "multiply":
                    return x * y // maximum
                if operation == "screen":
                    return maximum - (maximum - x) * (maximum - y) // maximum
                if operation == "lighter":
                    return max(x, y)
                if operation == "darker":
                    return min(x, y)
                if operation == "add":
                    return min(maximum, x + y)
                if operation == "subtract":
                    return max(0, x - y)
                if operation == "add_modulo":
                    return (x + y) & maximum
                if operation == "subtract_modulo":
                    return (x - y) & maximum
                if operation == "soft_light":
                    return (maximum - x) * x * y // (maximum + 1) ** 2 + x * (maximum - (maximum - x) * (maximum - y) // maximum) // maximum
                selector = y if operation == "hard_light" else x
                return x * y // (maximum // 2) if selector < (maximum + 1) // 2 else maximum - (maximum - x) * (maximum - y) // (maximum // 2)

            result = getattr(ImageChops, operation)(first, second)
            expected = [reference(a[(y * 9 + x) * channels + c], b[(y * 6 + x) * channels + c]) for y in range(4) for x in range(6) for c in range(channels)]
            assert (result.size, result.mode, result.bit_depth, result.info) == ((6, 4), mode, depth, first.info)
            assert samples(result) == expected
            assert samples(first) == a
            assert samples(ImageChops.invert(first)) == [maximum - v for v in a]
            if mode in ("L", "RGB"):
                assert samples(ImageOps.invert(first)) == [maximum - v for v in a]
            assert samples(ImageChops.add(first, first, scale=2, offset=-1)) == [max(0, v - 1) for v in a]


def test_sample_chops_rejects_mismatched_depths():
    assert_raises(ValueError, lambda: ImageChops.add(make_image("RGB", 10), make_image("RGB", 12)), match="do not match")


@pytest.mark.parametrize(("mode", "depth"), FORMATS)
def test_rank_filters_use_samples_and_extend_edges(mode, depth, subtests: pytest.Subtests):
    for window, rank in [(1, 0), (3, 0), (3, 4), (3, 8), (5, 7), (9, 0), (9, 40), (9, 80)]:
        for size in [(7, 5), (65, 3)]:
            with subtests.test(mode=mode, depth=depth, window=window, rank=rank, size=size):
                image = make_image(mode, depth, size)
                image.info["test"] = "metadata"
                original = samples(image)
                channels = len(image.getbands())
                radius = window // 2
                expected = []
                for y in range(image.height):
                    for x in range(image.width):
                        for c in range(channels):
                            neighborhood = [original[(min(max(yy, 0), image.height - 1) * image.width + min(max(xx, 0), image.width - 1)) * channels + c] for yy in range(y - radius, y + radius + 1) for xx in range(x - radius, x + radius + 1)]
                            expected.append(sorted(neighborhood)[rank])
                result = image.filter(ImageFilter.RankFilter(window, rank))
                assert (result.mode, result.bit_depth, result.size, result.info) == (mode, depth, image.size, image.info)
                assert samples(result) == expected
                assert samples(image) == original


@pytest.mark.parametrize(("mode", "depth"), FORMATS)
def test_mode_filter_clips_edges_and_keeps_original_for_low_counts(mode, depth):
    channels = {"RGB": 3, "RGBA": 4}.get(mode, 1)
    values = [v for v in (301, 301, 700, 700, 700, 301, 901, 901, 901) for _ in range(channels)]
    image = make_image(mode, depth, (3, 3), values)
    expected = []
    for y in range(3):
        for x in range(3):
            for c in range(channels):
                counts = Counter(values[(yy * 3 + xx) * channels + c] for yy in range(max(0, y - 1), min(3, y + 2)) for xx in range(max(0, x - 1), min(3, x + 2)))
                count = max(counts.values())
                expected.append(min(v for v, n in counts.items() if n == count) if count > 2 else values[(y * 3 + x) * channels + c])
    assert samples(image.filter(ImageFilter.ModeFilter(3))) == expected


@pytest.mark.parametrize(("mode", "depth"), FORMATS)
def test_kernel_uses_sample_offsets_saturation_and_unchanged_borders(mode, depth, subtests: pytest.Subtests):
    for scale in [1, 4]:
        with subtests.test(mode=mode, depth=depth, scale=scale):
            image = make_image(mode, depth)
            values = samples(image)
            channels = len(image.getbands())
            result = image.filter(ImageFilter.Kernel((3, 3), [0, 0, 0, 0, 2, 0, 0, 0, 0], scale=scale, offset=-17))
            expected = values.copy()
            for y in range(1, image.height - 1):
                for x in range(1, image.width - 1):
                    for c in range(channels):
                        i = (y * image.width + x) * channels + c
                        expected[i] = min((1 << depth) - 1, max(0, int(values[i] * 2 / scale - 17 + 0.5)))
            assert samples(result) == expected
            flipped = image.filter(ImageFilter.Kernel((3, 3), [1, 0, 0, 0, 0, 0, 0, 0, 0], scale=1))
            assert flipped.getpixel((1, 1)) == image.getpixel((0, 2))


@pytest.mark.parametrize(("mode", "depth"), FORMATS)
def test_blur_and_unsharp_sample_reference(mode, depth):
    image = make_image(mode, depth)
    values = samples(image)
    channels = len(image.getbands())
    horizontal = values.copy()
    expected = values.copy()
    for y in range(image.height):
        for x in range(image.width):
            for c in range(channels):
                horizontal[(y * image.width + x) * channels + c] = (sum(values[(y * image.width + min(max(xx, 0), image.width - 1)) * channels + c] for xx in range(x - 1, x + 2)) + 1) // 3
    for y in range(image.height):
        for x in range(image.width):
            for c in range(channels):
                expected[(y * image.width + x) * channels + c] = (sum(horizontal[(min(max(yy, 0), image.height - 1) * image.width + x) * channels + c] for yy in range(y - 1, y + 2)) + 1) // 3
    assert samples(image.filter(ImageFilter.BoxBlur(1))) == expected
    blurred = samples(image.filter(ImageFilter.GaussianBlur((1.5, 1.5))))
    expected = [min((1 << depth) - 1, max(0, a + math.trunc((a - b) * 150 / 100))) if abs(a - b) > 17 else a for a, b in zip(values, blurred, strict=True)]
    assert samples(image.filter(ImageFilter.UnsharpMask(1.5, 150, 17))) == expected
    assert image.filter(ImageFilter.BoxBlur(0)).tobytes() == image.tobytes()


@pytest.mark.parametrize(("mode", "depth"), FORMATS)
def test_unsharp_identity_preserves_samples(mode, depth, subtests: pytest.Subtests):
    for radius, percent, threshold in [(20, 0, -1), (20, 150, 65535), (0, 150, -1)]:
        with subtests.test(mode=mode, depth=depth, radius=radius, percent=percent, threshold=threshold):
            image = make_image(mode, depth)
            image.info["test"] = "metadata"
            result = image.filter(ImageFilter.UnsharpMask(radius, percent, threshold))
            assert_image_properties(result, mode=mode, bit_depth=depth, info=image.info, pixels=image.tobytes())
            result.close()
            assert samples(image)[0] == 257


@pytest.mark.parametrize("mode", ["L", "RGB", "RGBA"])
@pytest.mark.parametrize("depth", [10, 12, 16])
def test_wide_resize_with_reducing_gap_uses_full_precision(mode, depth):
    image = make_image(mode, depth, size=(13, 11))
    expected = image.resize((2, 2))

    actual = image.resize((2, 2), reducing_gap=2.0)

    assert actual.bit_depth == depth
    assert actual.tobytes() == expected.tobytes()


@pytest.mark.parametrize(("mode", "depth"), FORMATS)
def test_enhancements_retain_precision_and_alpha(mode, depth, subtests: pytest.Subtests):
    for name in ("Brightness", "Color", "Contrast", "Sharpness"):
        with subtests.test(mode=mode, depth=depth, name=name):
            image = make_image(mode, depth)
            original = samples(image)
            channels = len(image.getbands())
            enhancer = getattr(ImageEnhance, name)(image)
            degenerate = samples(enhancer.degenerate)
            luma = [original[i] if channels == 1 else (original[i] * 19595 + original[i + 1] * 38470 + original[i + 2] * 7471 + 32768) >> 16 for i in range(0, len(original), channels)]
            mean = int(sum(luma) / len(luma) + 0.5)
            for i, value in enumerate(degenerate):
                if mode == "RGBA" and i % 4 == 3:
                    assert value == original[i]
                elif name == "Brightness":
                    assert value == 0
                elif name == "Color":
                    assert value == luma[i // channels]
                elif name == "Contrast":
                    assert value == mean
                elif name == "Sharpness":
                    pixel, c = divmod(i, channels)
                    y, x = divmod(pixel, image.width)
                    if x in (0, image.width - 1) or y in (0, image.height - 1):
                        assert value == original[i]
                    else:
                        total = sum(original[(yy * image.width + xx) * channels + c] for yy in range(y - 1, y + 2) for xx in range(x - 1, x + 2)) + 4 * original[i]
                        assert value == (total + 6) // 13
            for factor in (0, 0.5, 1, 2, -1):
                result = enhancer.enhance(factor)
                assert (result.mode, result.bit_depth) == (mode, depth)
                assert samples(result) == [min((1 << depth) - 1, max(0, int(a + factor * (b - a)))) for a, b in zip(degenerate, original, strict=True)]


@pytest.mark.parametrize(("mode", "depth"), FORMATS)
def test_statistics_use_full_sample_values_and_mask(mode, depth, subtests: pytest.Subtests):
    for masked in [False, True]:
        with subtests.test(mode=mode, depth=depth, masked=masked):
            image = make_image(mode, depth)
            mask = Image.frombytes("L", image.size, bytes(i % 3 for i in range(image.width * image.height))) if masked else None
            original = samples(image)
            channels = len(image.getbands())
            statistics = ImageStat.Stat(image, mask)
            for c in range(channels):
                values = [v for i, v in enumerate(original[c::channels]) if not masked or i % 3]
                counts = Counter(values)
                assert statistics.h[c * (1 << depth) : (c + 1) * (1 << depth)] == [counts[v] for v in range(1 << depth)]
                mean = sum(values) / len(values)
                assert statistics.count[c] == len(values)
                assert statistics.extrema[c] == (min(values), max(values))
                assert statistics.sum[c] == sum(values)
                assert statistics.sum2[c] == sum(v * v for v in values)
                assert statistics.mean[c] == mean
                assert statistics.median[c] == sorted(values)[len(values) // 2]
                variance = sum((v - mean) ** 2 for v in values) / len(values)
                assert statistics.var[c] == pytest.approx(variance)
                assert statistics.stddev[c] == pytest.approx(math.sqrt(variance))
                assert statistics.rms[c] == pytest.approx(math.sqrt(sum(v * v for v in values) / len(values)))
            assert len(statistics.h) == (1 << depth) * channels
            image.close()
            assert statistics.count == [len(values)] * channels


@pytest.mark.parametrize("depth", [10, 12, 16])
@pytest.mark.parametrize("mask_depth", [8, None])
def test_composite_paste_blend_and_putalpha(depth, mask_depth):
    maximum = (1 << depth) - 1
    background = make_image("RGBA", depth, (3, 2))
    foreground = make_image("RGBA", depth, (3, 2), list(reversed(samples(background))))
    mask_depth = depth if mask_depth is None else mask_depth
    mask_maximum = (1 << mask_depth) - 1
    mask_values = [0, 1, mask_maximum // 2, mask_maximum - 1, mask_maximum, 0]
    mask = Image.frombytes("L", (3, 2), bytes(mask_values)) if mask_depth == 8 else make_image("L", depth, (3, 2), mask_values)
    a, b = samples(background), samples(foreground)
    result = Image.composite(foreground, background, mask)
    assert samples(result) == [(x * (mask_maximum - mask_values[i // 4]) + y * mask_values[i // 4] + mask_maximum // 2) // mask_maximum for i, (x, y) in enumerate(zip(a, b, strict=True))]
    assert samples(Image.blend(background, foreground, 0.5)) == [(x + y) // 2 for x, y in zip(a, b, strict=True)]
    pasted = background.copy()
    pasted.paste(foreground, (-1, 1), mask)
    expected = a.copy()
    for x in range(2):
        for c in range(4):
            i, j = (3 + x) * 4 + c, (x + 1) * 4 + c
            alpha = mask_values[x + 1]
            expected[i] = (a[i] * (mask_maximum - alpha) + b[j] * alpha + mask_maximum // 2) // mask_maximum
    assert samples(pasted) == expected
    background.putalpha(mask)
    assert samples(background)[3::4] == [(v * maximum + mask_maximum // 2) // mask_maximum for v in mask_values]
    background.putalpha(maximum - 17)
    assert samples(background)[3::4] == [maximum - 17] * 6
    rgb = foreground.convert("RGB")
    rgb.putalpha(mask)
    assert rgb.mode == "RGBA" and rgb.bit_depth == depth
    assert samples(rgb)[3::4] == [(v * maximum + mask_maximum // 2) // mask_maximum for v in mask_values]


@pytest.mark.parametrize("depth", [10, 12, 16])
def test_alpha_composite_uses_straight_alpha_and_wide_intermediates(depth):
    maximum = (1 << depth) - 1
    first = [maximum - 1, 715, 1, maximum, 1, 3, maximum, maximum // 2, 1, 2, 3, 0, 617, 891, 71, 0]
    second = [1, 3, maximum, 0, maximum, 1, 3, maximum // 2, 731, 1, 2, maximum, 5, 6, 7, 0]
    background = make_image("RGBA", depth, (4, 1), first)
    overlay = make_image("RGBA", depth, (4, 1), second)
    expected = []
    for i in range(0, len(first), 4):
        a, b = first[i : i + 4], second[i : i + 4]
        alpha = b[3] * maximum + a[3] * (maximum - b[3])
        if b[3] == 0:
            expected.extend(a)
        else:
            expected.extend((b[c] * b[3] * maximum + a[c] * a[3] * (maximum - b[3]) + alpha // 2) // alpha for c in range(3))
            expected.append((alpha + maximum // 2) // maximum)
    result = Image.alpha_composite(background, overlay)
    assert samples(result) == expected
    assert result.bit_depth == depth
    background.alpha_composite(overlay)
    assert background.tobytes() == result.tobytes()
    background.alpha_composite(background)
    assert background.tobytes() == Image.alpha_composite(result, result).tobytes()


@pytest.mark.parametrize("depth", [10, 12, 16])
@pytest.mark.parametrize("mode", ["RGB", "RGBA"])
def test_color_lut_and_merge_retain_low_bits(depth, mode):
    image = make_image(mode, depth)
    lut = ImageFilter.Color3DLUT.generate(3, lambda r, g, b: (b, r, g))
    result = image.filter(lut)
    expected = [v for pixel in image.getdata() for v in ((pixel[2], pixel[0], pixel[1], pixel[3]) if mode == "RGBA" else (pixel[2], pixel[0], pixel[1]))]
    assert samples(result) == expected
    assert result.bit_depth == depth
    assert Image.merge(mode, image.split()).tobytes() == image.tobytes()
    stream = image_buffer(result.convert(mode, bit_depth=16), "PNG")
    reopened = Image.open(BytesIO(stream.getvalue()))
    assert reopened.tobytes() == result.convert(mode, bit_depth=16).tobytes()


@pytest.mark.parametrize("mode", ["RGB", "RGBA"])
def test_parallel_lut_preserves_band_order_and_partial_chunks(mode):
    image = make_image(mode, 12, (257, 193))
    lut = ImageFilter.Color3DLUT.generate(3, lambda r, g, b: (b, r, g))
    red, green, blue, *alpha = image.split()
    expected = Image.merge(mode, (blue, red, green, *alpha))
    assert image.filter(lut).tobytes() == expected.tobytes()


@pytest.mark.parametrize(("mode", "depth"), FORMATS)
def test_empty_and_closed_images(mode, depth):
    empty = make_image(mode, depth, (0, 0))
    assert ImageEnhance.auto(empty).tobytes() == b""
    for operation in (ImageFilter.Kernel((3, 3), [1] * 9), ImageFilter.MedianFilter(), ImageFilter.ModeFilter(), ImageFilter.BoxBlur(2), ImageFilter.GaussianBlur(2), ImageFilter.UnsharpMask()):
        assert empty.filter(operation).tobytes() == b""
    for name in ("Brightness", "Color", "Contrast", "Sharpness"):
        assert getattr(ImageEnhance, name)(empty).enhance(0.5).tobytes() == b""
    statistics = ImageStat.Stat(empty)
    channels = len(empty.getbands())
    assert statistics.extrema == [((1 << depth) - 1, 0)] * channels
    assert statistics.median == [(1 << depth) - 1] * channels
    assert statistics.mean == statistics.var == statistics.rms == [0.0] * channels
    empty.close()
    for operation in (lambda: empty.filter(ImageFilter.MedianFilter()), lambda: ImageStat.Stat(empty), lambda: ImageEnhance.Brightness(empty), lambda: Image.blend(empty, empty, 0)):
        assert_raises(ValueError, operation, match="closed")


def test_mismatches_fail_before_mutating_destination():
    image = make_image("RGBA", 16)
    original = image.tobytes()
    other = make_image("RGBA", 12)
    for operation in (
        lambda: image.paste(other),
        lambda: Image.blend(image, other, 0),
        lambda: Image.alpha_composite(image, other),
        lambda: image.putalpha(make_image("L", 12)),
        lambda: Image.composite(image, image, Image.new("L", (1, 1))),
        lambda: Image.merge("RGBA", [image.getchannel(0)] * 3 + [make_image("L", 12)]),
    ):
        assert_raises(ValueError, operation)
        assert image.tobytes() == original


def test_box_blur_weight_rounding_keeps_constant_images() -> None:
    # The window size rounds in single precision at this radius.
    image = Image.new("I;16", (5, 4), 1000)
    assert image.filter(ImageFilter.BoxBlur(1 << 23)).tobytes() == image.tobytes()


@pytest.mark.parametrize("name", ["BoxBlur", "GaussianBlur"])
def test_high_depth_blur_agrees_with_pillow_integer_samples(name):
    image = make_image("L", 16)
    pillow = PillowImage.new("L", image.size)
    pillow.putdata([v % 256 for v in samples(image)])
    image = make_image("L", 16, image.size, list(pillow.get_flattened_data()))
    actual = image.filter(getattr(ImageFilter, name)(1.5))
    expected = pillow.filter(getattr(PillowFilter, name)(1.5))
    assert samples(actual) == list(expected.get_flattened_data())


@pytest.mark.parametrize("depth", [10, 12, 16])
def test_high_depth_fills_and_rgba_masks(depth):
    maximum = (1 << depth) - 1
    image = make_image("RGBA", depth, (2, 1), [271, 301, 491, 0] * 2)
    image.paste((maximum, 0, 617), (0, 0, 2, 1), Image.new("L", (2, 1), 127))
    assert image.getdata() == [(maximum, 0, 617, (maximum * 127 + 127) // 255)] * 2
    image.paste("red", (0, 0, 2, 1))
    assert image.getdata() == [(maximum, 0, 0, maximum)] * 2
    image.paste((301, 617, maximum, 0), (0, 0, 2, 1))
    mask = make_image("RGBA", depth, (2, 1), [maximum, 0, 0, 0, 0, 0, 0, maximum])
    source = make_image("RGBA", depth, (2, 1), [maximum, 17, 301, maximum] * 2)
    image.paste(source, mask=mask)
    assert image.getdata() == [(301, 617, maximum, 0), (maximum, 17, 301, maximum)]
    gray = make_image("L", depth, (2, 1))
    gray.paste(maximum - 1, (0, 0, 2, 1))
    assert gray.getdata() == [maximum - 1] * 2
    image.paste(source.convert("RGB"), (0, 0))
    assert image.getdata() == [(maximum, 17, 301, maximum)] * 2


@pytest.mark.parametrize("mode", ["I;16", "I;16L", "I;16B"])
def test_integer16_masked_paste_uses_whole_samples(mode):
    size = (21, 1)
    image = make_image(mode, 16, size, [255, 65280, 65535] * 7)
    source = make_image(mode, 16, size, [256, 255, 0] * 7)
    mask = Image.frombytes("L", size, bytes([0, 128, 255]) * 7)
    image.paste(source, mask=mask)
    assert samples(image) == [255, (65280 * 127 + 255 * 128 + 127) // 255, 0] * 7
    assert image.mode == mode


@pytest.mark.parametrize("depth", [10, 12, 16])
def test_high_depth_blur_large_radii_and_validation(depth):
    maximum = (1 << depth) - 1
    image = make_image("RGBA", depth, (1, 1), [maximum, maximum - 1, 1, 0])
    for radius in ((0, 1.5), (1.5, 0), (0.25, 2.75), (100000, 100000)):
        for cls in (ImageFilter.BoxBlur, ImageFilter.GaussianBlur):
            result = image.filter(cls(radius))
            assert max(abs(a - b) for a, b in zip(samples(result), samples(image), strict=True)) <= 1
    for radius in (math.nan, math.inf):
        for cls in (ImageFilter.BoxBlur, ImageFilter.GaussianBlur):
            assert_raises(ValueError, lambda: image.filter(cls(radius)), match="radius")
    assert_raises(ValueError, lambda: image.filter(ImageFilter.BoxBlur(-1)), match="radius")
    assert image.filter(ImageFilter.GaussianBlur(-1)).tobytes() == image.filter(ImageFilter.GaussianBlur(1)).tobytes()
    assert ImageStat.Stat(image).var == [0.0] * 4
    image.paste((maximum, maximum, maximum, maximum), (0, 0, 1, 1))
    assert ImageStat.Stat(image).sum2 == [maximum * maximum] * 4
    assert Image.blend(image, image, math.nan).tobytes() == image.tobytes()


@pytest.mark.parametrize("depth", [10, 12, 16])
def test_high_depth_lut_generates_alpha_and_clips(depth):
    maximum = (1 << depth) - 1
    image = make_image("RGB", depth, (2, 1), [0, maximum, 301, maximum, 0, maximum])
    lut = ImageFilter.Color3DLUT.generate(2, lambda r, g, b: (-1, 2, b, r), channels=4, target_mode="RGBA")
    result = image.filter(lut)
    assert (result.mode, result.bit_depth) == ("RGBA", depth)
    assert result.getdata() == [(0, maximum, 301, 0), (0, maximum, maximum, maximum)]


def test_high_depth_processing_png_interoperability():
    image = make_image("L", 16)
    result = ImageEnhance.Brightness(image).enhance(0.5).filter(ImageFilter.MedianFilter())
    stream = image_buffer(result, "PNG")
    with PillowImage.open(BytesIO(stream.getvalue())) as pillow:
        assert list(pillow.get_flattened_data()) == result.getdata()


@pytest.mark.parametrize("count", [12345, 100001])
def test_high_depth_variance_avoids_cancellation(count):
    image = Image.new("I;16", (count, 1), 65535)
    statistics = ImageStat.Stat(image)
    assert statistics.var == statistics.stddev == [0.0]
    image.putpixel((0, 0), 65534)
    statistics = ImageStat.Stat(image)
    expected = (count - 1) / count**2
    assert statistics.var == pytest.approx([expected], rel=1e-12)
    assert statistics.stddev == pytest.approx([math.sqrt(expected)], rel=1e-12)


@pytest.mark.parametrize(("mode", "depth"), FORMATS)
def test_simd_enhancements_and_convolution_match_scalar_images(mode, depth, subtests: pytest.Subtests):
    for width in [15, 16, 17, 31, 32, 33]:
        with subtests.test(mode=mode, depth=depth, width=width):
            image = make_image(mode, depth, (width, 5))
            for cls in (ImageEnhance.Color, ImageEnhance.Brightness, ImageEnhance.Contrast, ImageEnhance.Sharpness):
                enhancer = cls(image)
                degenerate = enhancer.degenerate
                result = enhancer.enhance(0.5)
                assert samples(result) == [(a + b) // 2 for a, b in zip(samples(image), samples(degenerate), strict=True)]
            for kernel_size in (3, 5):
                weights = [1 if i % 3 == 0 else -0.5 for i in range(kernel_size**2)]
                operation = ImageFilter.Kernel((kernel_size, kernel_size), weights, scale=2, offset=0.25)
                result = image.filter(operation)
                radius = kernel_size // 2
                for x in range(radius, width - radius):
                    region = image.crop((x - radius, 0, x + radius + 1, 5))
                    expected = region.filter(operation)
                    assert result.getpixel((x, 2)) == expected.getpixel((radius, 2))


@pytest.mark.parametrize("depth", [10, 12, 16])
@pytest.mark.parametrize("mode", ["RGB", "RGBA"])
def test_simd_lut_and_alpha_composite_match_scalar_pixels(depth, mode):
    image = make_image(mode, depth, (33, 1))
    lut = ImageFilter.Color3DLUT.generate((3, 4, 5), lambda r, g, b: (r * g, g * b, b * r, (r + g + b) / 3), channels=4, target_mode="RGBA")
    result = image.filter(lut)
    for x in range(image.width):
        assert result.getpixel((x, 0)) == image.crop((x, 0, x + 1, 1)).filter(lut).getpixel((0, 0))
    overlay = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT).convert("RGBA")
    background = image.convert("RGBA")
    result = Image.alpha_composite(background, overlay)
    for x in range(image.width):
        expected = Image.alpha_composite(background.crop((x, 0, x + 1, 1)), overlay.crop((x, 0, x + 1, 1)))
        assert result.getpixel((x, 0)) == expected.getpixel((0, 0))
