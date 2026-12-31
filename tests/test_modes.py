from __future__ import annotations

import struct
from io import BytesIO
from math import isnan

import pytest
from helpers import assert_image_properties, assert_pixels_equal, assert_raises, image_buffer, image_pair, new_pair
from PIL import Image as PillowImage, ImageOps as PillowOps

from blanket import Image, ImageChops, ImageOps


@pytest.mark.parametrize(("depth", "expected"), [(8, 255), (10, 1023), (12, 4095), (16, 65535)])
@pytest.mark.parametrize("source", ["I", "I;16", "I;16B"])
def test_integer_to_color_uses_the_requested_depth(source: str, depth: int, expected: int) -> None:
    image = Image.new(source, (3, 1), 65535)
    for mode, channels in (("RGB", 3), ("RGBA", 4)):
        result = image.convert(mode, bit_depth=depth)
        assert result.bit_depth == depth
        assert result.getpixel((2, 0)) == (expected,) * channels
        assert_raises(ValueError, lambda: image.convert(mode, bit_depth=7), match="bit_depth")


@pytest.mark.parametrize(("mode", "fill", "raw", "pixel"), [("1", 1, b"\xff\x80", 255), ("LA", (47, 128), bytes([47, 128] * 9), (47, 128)), ("PA", (2, 128), bytes([2, 128] * 9), (2, 128))])
def test_new_modes_pixel_access_and_bytes(mode: str, fill: int | tuple[int, int], raw: bytes, pixel: int | tuple[int, int]) -> None:
    image = Image.new(mode, (9, 1), fill)
    assert image.mode == mode
    assert image.getpixel((0, 0)) == fill
    assert image.getbands() == PillowImage.new(mode, (9, 1)).getbands()
    assert image.tobytes() == raw
    image.putpixel((0, 0), pixel)
    assert image.getpixel((0, 0)) == pixel
    assert Image.frombytes(mode, image.size, raw).tobytes() == raw


@pytest.mark.parametrize("mode", ["1", "LA", "PA"])
def test_new_modes_crop_and_transpose(mode: str) -> None:
    raw = {"1": b"\xa0\x40", "LA": bytes(range(20)), "PA": bytes(range(20))}[mode]
    image, pillow = image_pair(mode, (5, 2), raw)
    for operation in (lambda im: im.crop((1, 0, 4, 2)), lambda im: im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)):
        assert operation(image).getdata() == list(operation(pillow).get_flattened_data())


def test_la_conversion_and_png_roundtrip() -> None:
    image = Image.frombytes("LA", (2, 1), bytes([40, 70, 210, 255]))
    assert image.convert("RGBA").getdata() == [(40, 40, 40, 70), (210, 210, 210, 255)]
    assert image.convert("L").getdata() == [40, 210]
    output = image_buffer(image, "PNG")
    assert Image.open(BytesIO(output.getvalue())).mode == "LA"
    assert Image.open(BytesIO(output.getvalue())).tobytes() == image.tobytes()


@pytest.mark.parametrize("mode", ["1", "LA"])
@pytest.mark.parametrize("destination", ["L", "RGB", "RGBA"])
def test_mode_conversion_matches_pillow_at_simd_boundaries(mode: str, destination: str) -> None:
    size = (37, 3)
    raw = bytes((i * 53 + 17) % 256 for i in range(size[1] * ((size[0] + 7) // 8 if mode == "1" else size[0] * 2)))
    blanket, pillow = image_pair(mode, size, raw)
    assert blanket.convert(destination).tobytes() == pillow.convert(destination).tobytes()


def test_pa_palette_alpha_conversion() -> None:
    image = Image.frombytes("PA", (2, 1), bytes([0, 128, 1, 255]))
    image.putpalette([255, 0, 0, 0, 0, 255])
    assert image.convert("RGBA").getdata() == [(255, 0, 0, 128), (0, 0, 255, 255)]
    assert image.convert("PA").getdata() == image.getdata()
    assert image.convert("P").getdata() == [0, 1]
    output = image_buffer(image, "PNG")
    assert Image.open(BytesIO(output.getvalue())).convert("RGBA").getdata() == image.convert("RGBA").getdata()


def test_pa_conversion_with_short_palette() -> None:
    image = Image.frombytes("PA", (3, 1), bytes([0, 128, 1, 200, 2, 255]))
    image.putpalette([255, 0, 0, 0, 0, 255])
    assert image.convert("L").getdata() == [76, 29, 0]
    assert image.convert("RGB").getdata() == [(255, 0, 0), (0, 0, 255), (0, 0, 0)]
    assert image.convert("RGBA").getdata() == [(255, 0, 0, 128), (0, 0, 255, 200), (0, 0, 0, 255)]
    assert image.convert("P").getdata() == [0, 1, 2]


def test_rgba_to_pa_retains_pixel_alpha() -> None:
    source = Image.frombytes("RGBA", (2, 1), bytes([255, 0, 0, 80, 0, 0, 255, 200]))
    result = source.convert("PA")
    assert result.mode == "PA"
    assert [pixel[1] for pixel in result.getdata()] == [80, 200]
    assert result.convert("RGBA").getdata() == source.getdata()


def test_pa_alpha_overrides_palette_alpha() -> None:
    image = Image.frombytes("PA", (1, 1), bytes([0, 128]))
    image.putpalette(bytes([255, 0, 0, 40]), "RGBA")
    assert image.convert("RGBA").getpixel((0, 0)) == (255, 0, 0, 128)
    palette_image = Image.frombytes("P", (1, 1), bytes([0]))
    palette_image.putpalette(bytes([255, 0, 0, 40]), "RGBA")
    assert palette_image.convert("PA").getpixel((0, 0)) == (0, 40)


@pytest.mark.parametrize("mode", ["LA", "PA"])
def test_two_channel_masked_paste(mode: str) -> None:
    target = Image.new(mode, (2, 1), (10, 20))
    source = Image.new(mode, (2, 1), (200, 240))
    mask = Image.frombytes("L", (2, 1), bytes([0, 255]))
    target.paste(source, (0, 0), mask)
    assert target.getdata() == [(10, 20), (200, 240)]


def test_la_resize_premultiplies_alpha() -> None:
    image, pillow = image_pair("LA", (2, 1), bytes([255, 0, 0, 255]))
    actual = image.resize((5, 1), Image.Resampling.BILINEAR)
    expected = pillow.resize((5, 1), PillowImage.Resampling.BILINEAR)
    assert actual.getdata() == list(expected.get_flattened_data())


@pytest.mark.parametrize("mode", ["1", "LA", "PA"])
def test_new_modes_reject_high_bit_depth(mode: str) -> None:
    assert_raises(ValueError, lambda: Image.frombytes(mode, (1, 1), bytes([0, 0]) * (2 if mode != "1" else 1), bit_depth=16), match="requires 8-bit")


def test_bilevel_png_and_logical_operations() -> None:
    first = Image.frombytes("1", (9, 1), b"\xa5\x80")
    second = Image.frombytes("1", (9, 1), b"\x3c\x00")
    pillow_first = PillowImage.frombytes("1", first.size, first.tobytes())
    pillow_second = PillowImage.frombytes("1", second.size, second.tobytes())
    from PIL import ImageChops as PillowChops

    for operation in ("logical_and", "logical_or", "logical_xor"):
        assert getattr(ImageChops, operation)(first, second).tobytes() == getattr(PillowChops, operation)(pillow_first, pillow_second).tobytes()
    output = image_buffer(first, "PNG")
    reopened = Image.open(BytesIO(output.getvalue()))
    assert_image_properties(reopened, mode="1", pixels=first.tobytes())


@pytest.mark.parametrize("widths", [(9, 9), (17, 11), (7, 19)])
def test_bilevel_logical_operations_with_different_widths(widths: tuple[int, int]) -> None:
    from PIL import ImageChops as PillowChops

    first = Image.frombytes("1", (widths[0], 3), bytes((i * 53 + 17) % 256 for i in range((widths[0] + 7) // 8 * 3)))
    second = Image.frombytes("1", (widths[1], 2), bytes((i * 41 + 29) % 256 for i in range((widths[1] + 7) // 8 * 2)))
    pillow_first = PillowImage.frombytes("1", first.size, first.tobytes())
    pillow_second = PillowImage.frombytes("1", second.size, second.tobytes())
    for operation in ("logical_and", "logical_or", "logical_xor"):
        expected = getattr(PillowChops, operation)(pillow_first, pillow_second)
        actual = getattr(ImageChops, operation)(first, second)
        assert_pixels_equal(actual, expected)


@pytest.mark.parametrize("mode", ["I", "F"])
@pytest.mark.parametrize("resample", [Image.Resampling.BILINEAR, Image.Resampling.BICUBIC, Image.Resampling.LANCZOS])
def test_scalar_resize_preserves_constant_precision(mode: str, resample: Image.Resampling) -> None:
    values = [-2147483648, -123456789, 0, 123456789, 2147483647] if mode == "I" else [-1e20, -123.125, 0.0, 1.0, 1e20]
    for value in values:
        blanket, pillow = new_pair(mode, (19, 13), value)
        actual = blanket.resize((7, 23), resample)
        expected = pillow.resize((7, 23), resample)
        assert_pixels_equal(actual, expected)


@pytest.mark.parametrize("mode", ["I", "I;16", "I;16L", "I;16B"])
def test_integer_modes_pixel_storage_and_geometry(mode: str) -> None:
    values = [-42, 258, 65535] if mode == "I" else [0, 258, 65535]
    blanket, pillow = new_pair(mode, (3, 1))
    pillow.putdata(values)
    blanket.putdata(values)
    assert blanket.mode == mode
    assert blanket.getbands() == pillow.getbands()
    assert blanket.getpixel((-1, 0)) == values[-1]
    assert blanket.getdata() == list(pillow.get_flattened_data())
    assert blanket.tobytes() == pillow.tobytes()
    assert Image.frombytes(mode, blanket.size, blanket.tobytes()).getdata() == values
    assert blanket.getextrema() == (min(values), max(values))
    assert list(blanket.to_pillow().get_flattened_data()) == values
    assert blanket.transpose(Image.Transpose.FLIP_LEFT_RIGHT).getdata() == list(pillow.transpose(PillowImage.Transpose.FLIP_LEFT_RIGHT).get_flattened_data())
    assert blanket.crop((1, 0, 3, 1)).getdata() == values[1:]
    blanket.putpixel((0, 0), values[-1])
    assert blanket.getpixel((0, 0)) == values[-1]


@pytest.mark.parametrize("mode", ["I", "I;16", "I;16L", "I;16B"])
def test_integer_mode_conversion_simd_boundaries(mode: str, subtests: pytest.Subtests) -> None:
    for count in [15, 16, 17, 37, 16387, 262147, 1400001]:
        with subtests.test(mode=mode, count=count):
            values = [-65536, -1, 0, 1, 254, 255, 256, 65535, 65536] if mode == "I" else [0, 1, 254, 255, 256, 32767, 32768, 65534, 65535]
            values = (values * ((count + len(values) - 1) // len(values)))[:count]
            format = "i" if mode == "I" else "H"
            raw = struct.pack(f"{'>' if mode == 'I;16B' else '<'}{count}{format}", *values)
            blanket, pillow = image_pair(mode, (count, 1), raw)
            for destination in ("L", "RGB", "RGBA", "I"):
                assert blanket.convert(destination).tobytes() == pillow.convert(destination).tobytes()


@pytest.mark.parametrize("mode", ["I", "I;16", "I;16L", "I;16B"])
@pytest.mark.parametrize("filter", [Image.Resampling.NEAREST, Image.Resampling.BILINEAR])
def test_integer_mode_resize_matches_pillow(mode: str, filter: Image.Resampling) -> None:
    values = [-10, 1000] if mode == "I" else [0, 65535]
    blanket, pillow = new_pair(mode, (2, 1))
    blanket.putdata(values)
    pillow.putdata(values)
    assert blanket.resize((3, 1), filter).getdata() == list(pillow.resize((3, 1), filter).get_flattened_data())


def test_big_endian_integer_bilinear_resize_matches_pillow_byte_order() -> None:
    values = [1, 258, 1025, 32767]
    blanket, pillow = new_pair("I;16B", (4, 1))
    blanket.putdata(values)
    pillow.putdata(values)
    assert blanket.resize((7, 1), Image.Resampling.BILINEAR).tobytes() == pillow.resize((7, 1), PillowImage.Resampling.BILINEAR).tobytes()


@pytest.mark.parametrize("mode", ["I", "F", "I;16", "I;16L", "I;16B"])
def test_scalar_resize_uses_only_crop_rows(mode: str, subtests: pytest.Subtests) -> None:
    for resample in [Image.Resampling.BILINEAR, Image.Resampling.BICUBIC, Image.Resampling.LANCZOS]:
        for box, crop in [((1.25, 129.5, 8.25, 133.75), (0, 113, 9, 153)), ((0, 0, 9, 3), (0, 0, 9, 40)), ((0, 254, 9, 257), (0, 217, 9, 257)), ((2, 130, 2, 130), (0, 113, 9, 153))]:
            with subtests.test(mode=mode, resample=resample, box=box, crop=crop):
                values = [((y * 103 + x * 29) % 65536) for y in range(257) for x in range(9)]
                code = "i" if mode == "I" else "f" if mode == "F" else "H"
                raw = struct.pack((">" if mode == "I;16B" else "<") + f"{len(values)}{code}", *values)
                image = Image.frombytes(mode, (9, 257), raw)
                actual = image.resize((13, 7), resample, box=box)
                local_box = (box[0], box[1] - crop[1], box[2], box[3] - crop[1])
                expected = image.crop(crop).resize((13, 7), resample, box=local_box)
                assert actual.tobytes() == expected.tobytes()
                assert image.tobytes() == raw


@pytest.mark.parametrize("mode", ["L", "LA", "RGB", "RGBA", "HSV", "CMYK", "YCbCr", "LAB"])
def test_vertical_reduce_reuses_sums_without_carrying_previous_rows(mode: str, subtests: pytest.Subtests) -> None:
    for factor in [2, 7, 37]:
        with subtests.test(mode=mode, factor=factor):
            size = (13, 137)
            channels = 3 if mode == "YCbCr" else len(mode)
            raw = bytes((i * 71 + i // 13) % 256 for i in range(size[0] * size[1] * channels))
            blanket, pillow = image_pair(mode, size, raw)
            actual = blanket.reduce((1, factor), box=(1, 3, 12, 134))
            expected = pillow.reduce((1, factor), box=(1, 3, 12, 134))
            assert_pixels_equal(actual, expected)


@pytest.mark.parametrize(("mode", "value"), [("I", -1024), ("I;16", 1024), ("I;16L", 1024), ("I;16B", 1024)])
def test_integer_mode_new_fills_full_sample(mode: str, value: int) -> None:
    blanket, pillow = new_pair(mode, (37, 3), value)
    assert blanket.tobytes() == pillow.tobytes()


@pytest.mark.parametrize("dtype", ["<i4", "<u2", ">u2"])
def test_integer_mode_fromarray(dtype: str) -> None:
    import numpy as np

    values = np.array([[0, 258, 65535]], dtype=dtype)
    blanket = Image.fromarray(values)
    pillow = PillowImage.fromarray(values)
    assert blanket.mode == pillow.mode
    assert blanket.getdata() == list(pillow.get_flattened_data())


@pytest.mark.parametrize("mode", ["I", "I;16", "I;16L", "I;16B"])
def test_integer_array_conversion_owns_pixels(mode: str, subtests: pytest.Subtests) -> None:
    for dtype in ["<i4", "<u2", ">u2"]:
        for layout in ["contiguous", "strided", "fortran", "readonly", "empty"]:
            with subtests.test(dtype=dtype, mode=mode, layout=layout):
                import numpy as np

                values = (np.arange(323).reshape(17, 19) * 197).astype(dtype)
                if layout == "strided":
                    values = values[::-1, ::2]
                elif layout == "fortran":
                    values = np.asfortranarray(values)
                elif layout == "readonly":
                    values.flags.writeable = False
                elif layout == "empty":
                    values = values[:0]
                expected = Image.new(mode, (values.shape[1], values.shape[0]))
                expected.putdata(values.ravel().tolist())
                image = Image.fromarray(values, mode)
                if values.flags.writeable:
                    values[:] = 0
                assert image.tobytes() == expected.tobytes()


@pytest.mark.parametrize("mode", ["I", "I;16", "I;16L", "I;16B"])
def test_integer_mode_png_save_preserves_sample_values(mode: str) -> None:
    values = [-1, 258, 65536] if mode == "I" else [0, 258, 65535]
    image = Image.new(mode, (3, 1))
    image.putdata(values)
    output = image_buffer(image, "PNG")
    reopened = PillowImage.open(BytesIO(output.getvalue()))
    expected = [max(0, min(65535, value)) for value in values]
    assert list(reopened.get_flattened_data()) == expected


def test_signed_integer_to_uint16_clips_out_of_range_values() -> None:
    image = Image.new("I", (3, 1))
    image.putdata([-1, 258, 70000])
    assert image.convert("I;16").getdata() == [0, 258, 65535]


@pytest.mark.parametrize("mode", ["I", "I;16", "I;16L", "I;16B", "F"])
def test_scalar_to_wide_grayscale_keeps_saturation_and_byte_order(mode: str, subtests: pytest.Subtests) -> None:
    for count in [0, 1, 7, 8, 15, 16, 17, 131073]:
        with subtests.test(mode=mode, count=count):
            values = [-100, -0.5, 0, 1.5, 255, 256, 65535, 65536, float("nan"), float("inf"), -float("inf")] if mode == "F" else [-100, 0, 1, 255, 256, 65535, 65536]
            if mode not in ("I", "F"):
                values = [value & 65535 for value in values]
            values = [values[i % len(values)] for i in range(count)]
            code = "f" if mode == "F" else "i" if mode == "I" else "H"
            raw = struct.pack((">" if mode == "I;16B" else "<") + str(count) + code, *values)
            image = Image.frombytes(mode, (count, 1), raw)
            converted = image.convert("L", bit_depth=16)
            expected = [0 if isnan(value) else 65535 if value >= 65535 else 0 if value <= 0 else int(value) for value in values]
            assert_image_properties(converted, mode="L", bit_depth=16, pixels=struct.pack(f"<{count}H", *expected))
            assert image.tobytes() == raw


@pytest.mark.parametrize("source_mode", ["L", "RGB", "RGBA", "P", "PA"])
@pytest.mark.parametrize("destination", ["I", "I;16", "I;16L", "I;16B"])
def test_color_and_indexed_to_integer_owns_grayscale_samples(source_mode: str, destination: str) -> None:
    channels = {"L": 1, "RGB": 3, "RGBA": 4, "P": 1, "PA": 2}[source_mode]
    raw = bytes((i * 53 + 17) % 256 for i in range(37 * channels))
    image = Image.frombytes(source_mode, (37, 1), raw)
    if source_mode in ("P", "PA"):
        image.putpalette(bytes((i * 37 + 11) % 256 for i in range(768)))
    expected = list(image.to_pillow().convert("L").get_flattened_data())
    converted = image.convert(destination)
    assert converted.getdata() == expected
    assert image.tobytes() == raw
    image.putpixel((0, 0), 0 if channels == 1 else (0,) * channels)
    assert converted.getdata() == expected


@pytest.mark.parametrize("destination", ["I", "I;16", "I;16L", "I;16B"])
def test_wide_grayscale_to_integer_preserves_full_samples(destination: str, subtests: pytest.Subtests) -> None:
    for depth in [10, 12, 16]:
        for count in [5, 15, 16, 17, 16387, 262147]:
            with subtests.test(destination=destination, depth=depth, count=count):
                values = [0, 1, 255, 256, (1 << depth) - 1]
                values = (values * ((count + 4) // 5))[:count]
                raw = struct.pack(f"<{count}H", *values)
                image = Image.frombytes("L", (count, 1), raw, bit_depth=depth)
                assert image.convert(destination).getdata() == values
                assert image.tobytes() == raw


@pytest.mark.parametrize("mode", ["I", "I;16", "I;16B"])
def test_integer_mode_paste(mode: str) -> None:
    target = Image.new(mode, (3, 1), 10)
    source = Image.new(mode, (2, 1), 1000)
    target.paste(source, (1, 0))
    assert target.getdata() == [10, 1000, 1000]
    target.paste(42, (0, 0, 1, 1))
    reference = PillowImage.new(mode, (3, 1), 10)
    reference.paste(PillowImage.new(mode, (2, 1), 1000), (1, 0))
    reference.paste(42, (0, 0, 1, 1))
    assert target.tobytes() == reference.tobytes()


def test_signed_integer_masked_paste_matches_pillow() -> None:
    mode = "I"
    target, pillow_target = new_pair(mode, (3, 1), 10)
    source, pillow_source = new_pair(mode, (3, 1), 1000)
    mask, pillow_mask = image_pair("L", (3, 1), bytes([0, 128, 255]))
    target.paste(source, (0, 0), mask)
    pillow_target.paste(pillow_source, (0, 0), pillow_mask)
    assert target.getdata() == list(pillow_target.get_flattened_data())


def test_float_mode_storage_conversion_and_geometry() -> None:
    values = [-10.75, -1.5, -0.0, 0.25, 1.5, 254.9, 255.1, 300.5]
    blanket, pillow = new_pair("F", (len(values), 1))
    blanket.putdata(values)
    pillow.putdata(values)
    assert_image_properties(blanket, mode="F", bit_depth=32)
    assert blanket.getbands() == ("F",)
    assert blanket.tobytes() == pillow.tobytes()
    assert blanket.getdata() == list(pillow.get_flattened_data())
    assert blanket.getextrema() == pillow.getextrema()
    assert Image.frombytes("F", blanket.size, blanket.tobytes()).getdata() == blanket.getdata()
    for mode in ("L", "I", "RGB", "RGBA", "LA", "HSV"):
        assert blanket.convert(mode).tobytes() == pillow.convert(mode).tobytes()
    for operation in (lambda im: im.crop((1, 0, 7, 1)), lambda im: im.transpose(PillowImage.Transpose.FLIP_LEFT_RIGHT)):
        assert operation(blanket).getdata() == list(operation(pillow).get_flattened_data())
    assert blanket.resize((13, 1), Image.Resampling.BILINEAR).getdata() == pytest.approx(list(pillow.resize((13, 1), PillowImage.Resampling.BILINEAR).get_flattened_data()), abs=0.0001)
    blanket.putpixel((0, 0), 1.25)
    pillow.putpixel((0, 0), 1.25)
    assert blanket.getpixel((0, 0)) == pillow.getpixel((0, 0))
    assert blanket.to_pillow().tobytes() == blanket.tobytes()


@pytest.mark.parametrize("mode", ["I;16", "I;16L", "I;16B"])
@pytest.mark.parametrize("count", [1, 16, 17, 262147])
def test_float_to_uint16_saturation_and_byte_order(mode: str, count: int) -> None:
    values = [float("nan"), float("inf"), -float("inf"), -1.75, 0, 1.75, 255.9, 256.25, 65535, 65536]
    expected = [0, 65535, 0, 0, 0, 1, 255, 256, 65535, 65535]
    values = (values * ((count + 9) // 10))[:count]
    expected = (expected * ((count + 9) // 10))[:count]
    image = Image.frombytes("F", (count, 1), struct.pack(f"<{count}f", *values))
    converted = image.convert(mode)
    assert converted.getdata() == expected
    endian = ">" if mode == "I;16B" else "<"
    assert converted.tobytes() == struct.pack(f"{endian}{count}H", *expected)


@pytest.mark.parametrize("mode", ["I", "I;16", "I;16L", "I;16B"])
def test_integer_to_float_owns_converted_samples(mode: str, subtests: pytest.Subtests) -> None:
    for count in [6, 15, 16, 17, 16387, 262147]:
        with subtests.test(mode=mode, count=count):
            values = [-2147483648, 2147483647, -16777217, 16777217, -1, 0, 1, 65535] if mode == "I" else [0, 1, 255, 256, 32768, 65535]
            samples = (values * ((count + len(values) - 1) // len(values)))[:count]
            format = "i" if mode == "I" else "H"
            raw = struct.pack(f"{'>' if mode == 'I;16B' else '<'}{count}{format}", *samples)
            image = Image.frombytes(mode, (count, 1), raw)
            converted = image.convert("F")
            assert converted.tobytes() == image.to_pillow().convert("F").tobytes()
            image.putpixel((0, 0), 42)
            assert converted.tobytes() == struct.pack(f"<{count}f", *samples)


@pytest.mark.parametrize("count", [1, 16, 17, 262147])
def test_gray_to_float_preserves_samples_and_owns_output(count: int) -> None:
    raw = bytes((i * 37) % 256 for i in range(count))
    image = Image.frombytes("L", (count, 1), raw)
    converted = image.convert("F")
    assert converted.tobytes() == image.to_pillow().convert("F").tobytes()
    image.putpixel((0, 0), 42)
    assert converted.tobytes() == struct.pack(f"<{count}f", *raw)


@pytest.mark.parametrize("count", [3, 16, 17, 262147])
def test_float_to_l_saturation_and_parallel_tails(count: int) -> None:
    values = [float("nan"), float("inf"), -float("inf"), -1.75, -0.0, 0.0, 1.75, 254.9, 255.1, 1e30]
    expected = [0, 255, 0, 0, 0, 0, 1, 254, 255, 255]
    samples = (values * ((count + len(values) - 1) // len(values)))[:count]
    image = Image.frombytes("F", (count, 1), struct.pack(f"<{count}f", *samples))
    assert image.convert("L").tobytes() == bytes((expected * ((count + len(values) - 1) // len(values)))[:count])


def test_float_mode_fromarray_and_paste() -> None:
    import numpy as np

    values = np.array([[1.25, -2.5, 1000.5]], dtype=np.float32)
    blanket = Image.fromarray(values)
    pillow = PillowImage.fromarray(values)
    assert blanket.mode == pillow.mode == "F"
    assert blanket.tobytes() == pillow.tobytes()
    blanket.paste(Image.new("F", (1, 1), 3.25), (1, 0))
    pillow.paste(PillowImage.new("F", (1, 1), 3.25), (1, 0))
    assert blanket.tobytes() == pillow.tobytes()
    assert Image.frombytes("F", (2, 1), struct.pack("<ff", -0.0, 0.0)).getbbox() == (0, 0, 1, 1)


@pytest.mark.parametrize("dtype", ["<f4", ">f4", "<f8", ">f8"])
def test_float_mode_fromarray_byte_order_and_width(dtype: str) -> None:
    import numpy as np

    values = np.array([[1.25, -2.5]], dtype=dtype)
    assert Image.fromarray(values).tobytes() == PillowImage.fromarray(values).tobytes()


@pytest.mark.parametrize("dtype", ["<f4", ">f4", "<f8", ">f8"])
@pytest.mark.parametrize("strided", [False, True])
def test_float_array_owns_pixels(dtype: str, strided: bool) -> None:
    import numpy as np

    values = np.arange(323, dtype=np.float32).reshape(17, 19).astype(dtype)
    if strided:
        values = values[::-1, ::2]
    expected = PillowImage.fromarray(values).tobytes()
    image = Image.fromarray(values)
    values[:] = 0
    assert image.tobytes() == expected


@pytest.mark.parametrize("count", [3, 5, 300001])
def test_float_to_integer_saturation(count: int) -> None:
    values = [float("nan"), float("inf"), -float("inf"), 2147483648.0, -2147483648.0, -1.75, 1.75, -0.0]
    expected = [0, 2147483647, -2147483648, 2147483647, -2147483648, -1, 1, 0]
    values = (values * ((count + 7) // 8))[:count]
    image = Image.frombytes("F", (count, 1), struct.pack(f"<{count}f", *values))
    assert image.convert("I").tobytes() == struct.pack(f"<{count}i", *(expected * ((count + 7) // 8))[:count])


@pytest.mark.parametrize("factor", [2, 3, (2, 3), (1, 7)])
@pytest.mark.parametrize("box", [None, (1, 3, 518, 513)])
def test_float_reduce_simd_edges(factor: int | tuple[int, int], box: tuple[int, int, int, int] | None) -> None:
    import numpy as np

    values = np.random.default_rng(17).uniform(-1000, 1000, (515, 519)).astype(np.float32)
    actual = Image.fromarray(values).reduce(factor, box=box)
    expected = PillowImage.fromarray(values).reduce(factor, box=box)
    assert np.frombuffer(actual.tobytes(), dtype=np.float32) == pytest.approx(np.frombuffer(expected.tobytes(), dtype=np.float32), abs=0.0001)


def test_float_reduce_preserves_double_accumulation() -> None:
    values = [1e20, 1.0, 1e20, -1e20, -1e20, 4.0, 1.0, 4.0]
    image = Image.frombytes("F", (4, 2), struct.pack("<8f", *values))
    assert image.reduce(2).tobytes() == struct.pack("<2f", 1.0, 1.25)


def test_float_tiff_preserves_sample_bits() -> None:
    raw = struct.pack("<8I", 0, 0x80000000, 0x7F800000, 0xFF800000, 0x7FC00001, 1, 0x7F7FFFFF, 0xBF800000)
    image = Image.frombytes("F", (4, 2), raw)
    output = image_buffer(image, "TIFF")
    assert PillowImage.open(BytesIO(output.getvalue())).tobytes() == raw
    assert Image.open(BytesIO(output.getvalue())).tobytes() == raw


def test_float_mode_reduce_transform_and_tiff_roundtrip() -> None:
    values = [1.25, 2.5, -3.75, 100.0, 0.0, 9.5]
    blanket, pillow = new_pair("F", (3, 2))
    blanket.putdata(values)
    pillow.putdata(values)
    assert blanket.reduce(2).tobytes() == pillow.reduce(2).tobytes()
    assert blanket.point(lambda value: value * 2).tobytes() == pillow.point(lambda value: value * 2).tobytes()
    assert ImageOps.expand(blanket, 1, 2.5).tobytes() == PillowOps.expand(pillow, 1, 2.5).tobytes()
    for operation in (
        lambda im: im.transform((3, 2), PillowImage.Transform.AFFINE, (1, 0, 0.25, 0, 1, 0), resample=PillowImage.Resampling.BILINEAR, fillcolor=-2.5),
        lambda im: im.rotate(30, resample=PillowImage.Resampling.BILINEAR, fillcolor=-2.5),
        lambda im: im.transform((3, 2), PillowImage.Transform.QUAD, (0, 0, 0, 2, 3, 2, 3, 0)),
    ):
        assert operation(blanket).getdata() == pytest.approx(list(operation(pillow).get_flattened_data()), abs=0.0001)
    output = image_buffer(blanket, "TIFF")
    assert list(PillowImage.open(BytesIO(output.getvalue())).get_flattened_data()) == blanket.getdata()
    pillow_output = image_buffer(pillow, "TIFF")
    assert Image.open(BytesIO(pillow_output.getvalue())).getdata() == blanket.getdata()
    assert_raises(OSError, lambda: blanket.save(BytesIO(), "PNG"), match="cannot write mode F as PNG")


@pytest.mark.parametrize(("source", "destination"), [("RGB", "HSV"), ("RGBA", "HSV"), ("L", "HSV"), ("LA", "HSV"), ("HSV", "RGB"), ("HSV", "RGBA"), ("HSV", "L")])
def test_hsv_conversion_chunks_match_pillow(source: str, destination: str, subtests: pytest.Subtests) -> None:
    for count in [15, 16, 17, 257, 1800007]:
        with subtests.test(source=source, destination=destination, count=count):
            import random

            channels = len(source)
            raw = random.Random(42).randbytes(count * channels)
            blanket, pillow = image_pair(source, (count, 1), raw)
            assert blanket.convert(destination).tobytes() == pillow.convert(destination).tobytes()


def test_hsv_storage_conversion_and_geometry_match_pillow() -> None:
    raw = bytes(i * 17 % 256 for i in range(37 * 3))
    blanket, pillow = image_pair("HSV", (37, 1), raw)
    assert blanket.mode == "HSV"
    assert blanket.getbands() == ("H", "S", "V")
    assert blanket.getpixel((0, 0)) == pillow.getpixel((0, 0))
    assert blanket.tobytes() == pillow.tobytes()
    blanket.putpixel((1, 0), (10, 20, 30))
    pillow.putpixel((1, 0), (10, 20, 30))
    assert blanket.getpixel((1, 0)) == (10, 20, 30)
    for destination in ("L", "RGB", "RGBA", "I", "LA"):
        assert blanket.convert(destination).tobytes() == pillow.convert(destination).tobytes()
    rgb = Image.frombytes("RGB", blanket.size, bytes((i * 29 + 3) % 256 for i in range(37 * 3)))
    assert rgb.convert("HSV").tobytes() == PillowImage.frombytes("RGB", rgb.size, rgb.tobytes()).convert("HSV").tobytes()
    gray = Image.frombytes("L", (8, 1), bytes(range(0, 256, 32)))
    assert gray.convert("HSV").tobytes() == PillowImage.frombytes("L", gray.size, gray.tobytes()).convert("HSV").tobytes()
    la = Image.frombytes("LA", (2, 1), bytes([40, 10, 200, 255]))
    assert la.convert("HSV").tobytes() == PillowImage.frombytes("LA", la.size, la.tobytes()).convert("HSV").tobytes()
    rgba = Image.frombytes("RGBA", (2, 1), bytes([255, 0, 0, 80, 0, 255, 0, 10]))
    assert rgba.convert("HSV").tobytes() == PillowImage.frombytes("RGBA", rgba.size, rgba.tobytes()).convert("HSV").tobytes()
    assert Image.new("HSV", (1, 1), "red").getpixel((0, 0)) == PillowImage.new("HSV", (1, 1), "red").getpixel((0, 0))
    wide = Image.frombytes("RGB", (2, 1), b"".join(v.to_bytes(2, "little") for v in (0, 0, 65535, 65535, 0, 0)), bit_depth=16)
    assert wide.convert("HSV").tobytes() == wide.convert("RGB", bit_depth=8).convert("HSV").tobytes()
    assert blanket.resize((11, 2), Image.Resampling.BILINEAR).tobytes() == pillow.resize((11, 2), PillowImage.Resampling.BILINEAR).tobytes()
    assert blanket.crop((2, 0, 9, 1)).getdata() == list(pillow.crop((2, 0, 9, 1)).get_flattened_data())
    assert blanket.split()[2].getdata() == list(pillow.split()[2].get_flattened_data())
    assert Image.merge("HSV", blanket.split()).tobytes() == blanket.tobytes()
    assert_raises(OSError, lambda: blanket.save(BytesIO(), "PNG"), match="cannot write mode HSV")


@pytest.mark.parametrize("depth", [10, 12, 16])
def test_hsv_conversion_honors_requested_depth(depth: int) -> None:
    hsv = Image.new("HSV", (2, 1), (30, 100, 180))
    rgb = hsv.convert("RGB")
    expected = rgb.convert("RGB", bit_depth=depth)

    wide = hsv.convert("RGB", bit_depth=depth)

    assert wide.bit_depth == depth
    assert wide.tobytes() == expected.tobytes()
    assert_raises(ValueError, lambda: wide.convert("HSV", bit_depth=depth), match="requires 8-bit pixels")
