from __future__ import annotations

import struct

import numpy as np
import pytest
from helpers import assert_image_properties, assert_raises, image_pair
from PIL import Image as PillowImage

from blanket import Image


@pytest.mark.parametrize("mode,rawmode", [("RGB", ""), ("RGBA", ";L"), ("RGB", "RGB;"), ("L", "L;bogus"), ("1", "1;16"), ("P", "P;2Q"), ("RGBA", "RGBA;16Z")])
def test_invalid_raw_layouts_are_not_silently_reinterpreted(mode, rawmode):
    image = Image.new(mode, (1, 1))
    with pytest.raises(ValueError, match="unsupported raw mode"):
        image.tobytes("raw", rawmode)
    with pytest.raises(ValueError, match="unsupported raw mode"):
        Image.frombytes(mode, image.size, bytes(8), "raw", rawmode)


@pytest.mark.parametrize(
    "mode,rawmode",
    [
        ("1", "1;IR"),
        ("1", "L"),
        ("L", "L;16"),
        ("L", "L;16B"),
        ("LA", "LA;L"),
        ("P", "P;1"),
        ("P", "P;2"),
        ("P", "P;4"),
        ("PA", "PA;L"),
        ("RGB", "RGBX"),
        ("RGB", "XRGB"),
        ("RGB", "XBGR"),
        ("RGB", "RGB;L"),
        ("RGB", "G"),
        ("RGBA", "RGBA;L"),
        ("RGBA", "RGB"),
        ("RGBA", "ABGR"),
        ("RGBA", "BGRa"),
        ("RGBa", "BGRa"),
        ("RGBa", "aBGR"),
        ("RGBX", "RGBX;L"),
        ("RGBX", "BGRX"),
        ("CMYK", "CMYK;I"),
        ("CMYK", "CMYK;L"),
        ("YCbCr", "YCbCrX"),
        ("YCbCr", "YCbCrK"),
        ("LAB", "A"),
        ("HSV", "V"),
        ("I", "I;16B"),
        ("I", "I;32NS"),
        ("F", "F;32NF"),
    ],
)
def test_extended_raw_encoders_preserve_rows(mode: str, rawmode: str, subtests: pytest.Subtests) -> None:
    for width in [1, 7, 8, 9, 16, 17, 33]:
        with subtests.test(width=width, mode=mode, rawmode=rawmode):
            expected = PillowImage.new(mode, (width, 3))
            channels = len(expected.getbands())
            expected.putdata([i * 7 if channels == 1 else tuple((i * 7 + c * 31) % 256 for c in range(channels)) for i in range(width * 3)])
            actual = Image.frombytes(mode, expected.size, expected.tobytes())
            row = len(expected.tobytes("raw", rawmode)) // 3
            for orientation in (1, -1):
                assert actual.tobytes("raw", rawmode, row + 3, orientation) == expected.tobytes("raw", rawmode, row + 3, orientation)


@pytest.mark.parametrize(
    "mode,rawmode,bits",
    [
        ("1", "1;8", 8),
        ("L", "L;2IR", 2),
        ("L", "L;4R", 4),
        ("P", "P;2L", 2),
        ("P", "P;4L", 4),
        ("RGB", "RGB;15", 16),
        ("RGB", "BGR;16", 16),
        ("RGB", "RGB;4B", 16),
        ("RGB", "YCC;P", 24),
        ("RGB", "CMYK", 32),
        ("RGB", "RGBX", 32),
        ("RGBA", "LA;16B", 32),
        ("RGBA", "YCCA;P", 32),
        ("RGBA", "RGBa;16L", 64),
        ("RGBX", "RGBXXX", 48),
        ("RGBX", "XRGB", 32),
        ("LAB", "B", 8),
        ("I", "I;8S", 8),
        ("I", "I;16BS", 16),
        ("F", "F;32BS", 32),
        ("F", "F;64BF", 64),
        ("I;16", "I;12", 12),
    ],
)
def test_extended_raw_decoders_clip_to_rows(mode: str, rawmode: str, bits: int, subtests: pytest.Subtests) -> None:
    for width in [1, 7, 8, 9, 16, 17, 33]:
        with subtests.test(width=width, mode=mode, rawmode=rawmode, bits=bits):
            row = ((width + 7) // 8 * bits) if rawmode in ("P;2L", "P;4L") else (width * bits + 7) // 8
            stride = row + 3
            raw = bytes((i * 37 + i // 7) % 256 for i in range(stride * 3 - 3))
            for orientation in (1, -1):
                expected = PillowImage.frombytes(mode, (width, 3), raw, "raw", rawmode, stride, orientation)
                actual = Image.frombytes(mode, expected.size, raw, "raw", rawmode, stride, orientation)
                assert actual.tobytes() == expected.tobytes()
                assert_raises(ValueError, lambda: Image.frombytes(mode, expected.size, raw[:-1], "raw", rawmode, stride, orientation), match="not enough image data")


@pytest.mark.parametrize("mode", ["LA", "La", "PA", "RGB", "RGBA", "RGBa", "RGBX", "CMYK", "YCbCr", "HSV"])
@pytest.mark.parametrize("width", [0, 15, 16, 17, 33])
def test_planar_rows_preserve_channel_order(mode, width):
    channels = Image.getmodebands(mode)
    row = width * channels
    pixels = bytes(i % 256 for i in range(row * 2))
    rows = [pixels[row:], pixels[:row]]
    planar = b"\0\0".join(b"".join(data[c::channels] for c in range(channels)) for data in rows)
    args = ("raw", mode + ";L", row + 2, -1)
    image = Image.frombytes(mode, (width, 2), pixels)
    assert image.tobytes(*args) == planar + b"\0\0"
    assert Image.frombytes(mode, image.size, planar, *args).tobytes() == pixels


@pytest.mark.parametrize("mode", ["RGBA", "RGBX"])
def test_raw_rgb_uses_opaque_fourth_channel(mode):
    pixels = bytes(range(51))
    image = Image.frombytes(mode, (17, 1), pixels, "raw", "RGB")
    assert image.tobytes() == b"".join(pixels[i : i + 3] + b"\xff" for i in range(0, 51, 3))
    assert image.tobytes("raw", "RGB") == pixels


@pytest.mark.parametrize("mode", ["I;16", "I;16L", "I;16B", "I;16N", "I", "F"])
@pytest.mark.parametrize("width", [1, 2, 31, 32, 33])
def test_packed_12_bit_raw_rows(mode, width):
    values = [0, 4095, 2048, 1, 2047] * 7
    row = bytes.fromhex("".join(f"{value:03x}" for value in values[:width]) + ("f" if width % 2 else ""))
    image = Image.frombytes(mode, (width, 2), row + b"!" + row, "raw", "I;12", len(row) + 1)
    assert image.getdata() == values[:width] * 2


@pytest.mark.parametrize("width", [1, 15, 16, 17, 33])
@pytest.mark.parametrize("rawmode", ["ABGR", "ARGB", "GBAR", "BGRA"])
def test_rgba_channel_permutations(width, rawmode):
    pixels = bytes((i * 73) % 256 for i in range(width * 4))
    image = Image.frombytes("RGBA", (width, 1), pixels)
    expected = bytes(pixels[x * 4 + "RGBA".index(c)] for x in range(width) for c in rawmode)
    assert image.tobytes("raw", rawmode) == expected
    assert Image.frombytes("RGBA", image.size, expected, "raw", rawmode).tobytes() == pixels
    assert image.tobytes("raw", "A") == pixels[3::4]


@pytest.mark.parametrize("mode", ["RGB", "YCbCr"])
@pytest.mark.parametrize("suffix,order", [("16L", "<"), ("16B", ">")])
def test_wide_raw_padding_uses_channel_byte_order(mode, suffix, order):
    image = Image.new(mode, (1, 1), (10, 30, 70))
    rawmode = f"{mode}X;{suffix}"
    raw = image.tobytes("raw", rawmode)
    assert struct.unpack(order + "4H", raw) == (10 << 8, 30 << 8, 70 << 8, 255 << 8)
    assert Image.frombytes(mode, image.size, raw, "raw", rawmode) == image


@pytest.mark.parametrize("alpha", [0, 73, 255])
def test_inverted_rgba_preserves_alpha(alpha):
    image = Image.new("RGBA", (1, 1), (10, 30, 70, alpha))
    raw = bytes([245, 225, 185, alpha])
    assert image.tobytes("raw", "RGBA;I") == raw
    assert Image.frombytes("RGBA", image.size, raw, "raw", "RGBA;I") == image
    assert PillowImage.frombytes("RGBA", image.size, raw, "raw", "RGBA;I").tobytes() == image.tobytes()


@pytest.mark.parametrize("rawmode", ["La", "aL", "La;L", "La;16B", "La;16L"])
def test_premultiplied_grayscale_raw_layouts(rawmode):
    image = Image.frombytes("LA", (3, 1), bytes([255, 73, 255, 0, 15, 255]))
    premultiplied = image.convert("La")
    raw = image.tobytes("raw", rawmode)
    assert raw == premultiplied.tobytes("raw", rawmode)
    assert Image.frombytes("LA", image.size, raw, "raw", rawmode) == premultiplied.convert("LA")


@pytest.mark.parametrize("base", ["RGB", "BGR"])
@pytest.mark.parametrize("suffix", ["15", "4B"])
def test_packed_color_without_alpha_is_opaque(base, suffix):
    rawmode = f"{base};{suffix}"
    data = bytes([31, 0, 255, 127])
    expected = Image.frombytes("RGB", (2, 1), data, "raw", rawmode).convert("RGBA")
    assert Image.frombytes("RGBA", (2, 1), data, "raw", rawmode) == expected
    with_alpha = Image.frombytes("RGBA", (2, 1), data, "raw", f"{base}A;{suffix}")
    assert with_alpha.getpixel((0, 0))[3] == 0


@pytest.mark.parametrize(("mode", "rawmode"), [("LA", "L"), ("La", "L"), ("PA", "P"), ("RGBa", "RGB")])
def test_raw_missing_alpha_is_opaque(mode, rawmode):
    data = bytes(range(6))
    image = Image.frombytes(mode, (6 // len(rawmode), 1), data, "raw", rawmode)
    assert image.getchannel(mode[-1]).tobytes() == bytes([255]) * image.width
    assert image.tobytes("raw", rawmode) == data


@pytest.mark.parametrize("suffix", ["16L", "16B", "I", "R"])
def test_rgbx_modified_raw_roundtrip(suffix):
    image = Image.frombytes("RGBX", (17, 1), bytes(range(68)))
    rawmode = f"RGBX;{suffix}"
    raw = image.tobytes("raw", rawmode)
    assert Image.frombytes("RGBX", image.size, raw, "raw", rawmode) == image


@pytest.mark.parametrize("mode", ["LA", "PA"])
def test_inverted_raw_pairs_keep_alpha(mode):
    image = Image.frombytes(mode, (2, 1), bytes([92, 0, 33, 77]))
    rawmode = mode + ";I"
    raw = bytes([163, 0, 222, 77])
    assert image.tobytes("raw", rawmode) == raw
    assert Image.frombytes(mode, image.size, raw, "raw", rawmode).tobytes() == image.tobytes()


def test_repeated_raw_channels_use_last_value_and_fill_missing_channels():
    pixels = bytes(range(68))
    image = Image.frombytes("RGBA", (17, 1), pixels, "raw", "RRGB")
    assert image.tobytes() == b"".join(pixels[i + 1 : i + 4] + b"\xff" for i in range(0, 68, 4))


def test_extended_raw_parallel_rows_match_pillow():
    size = (1025, 129)
    pixels = (bytes(range(256)) * 2067)[: size[0] * size[1] * 4]
    image = Image.frombytes("RGBA", size, pixels)
    args = ("raw", "ABGR", size[0] * 4 + 3, -1)
    expected = PillowImage.frombytes("RGBA", size, pixels).tobytes(*args)
    assert image.tobytes(*args) == expected
    assert Image.frombytes("RGBA", size, expected[:-3], *args).tobytes() == pixels


def test_signed_to_unsigned_short_raw_export_saturates():
    values = [-2147483648, -1, 0, 1, 65535, 65536, 2147483647]
    image, reference = image_pair("I", (7, 1), struct.pack("<7i", *values))
    assert image.tobytes("raw", "I;16B") == reference.tobytes("raw", "I;16B")
    assert struct.unpack("<7H", image.tobytes("raw", "I;16L")) == (0, 0, 0, 1, 65535, 65535, 65535)


@pytest.mark.parametrize("mode", ["I", "I;16B"])
@pytest.mark.parametrize("order,suffix", [("<", "L"), (">", "B")])
@pytest.mark.parametrize("signed", ["", "S"])
def test_raw_integer_narrowing_avoids_float_rounding(mode, order, suffix, signed):
    data = struct.pack(order + "2Q", (1 << 57) + 15, (1 << 64) - 3)
    result = Image.frombytes(mode, (2, 1), data, "raw", "I;64" + suffix + signed)
    assert result.getdata() == [15, -3 if mode == "I" else 65533]


@pytest.mark.parametrize("bits", [2, 4])
@pytest.mark.parametrize("flags", ["", "IR"])
def test_packed_grayscale_export_is_monotonic(bits, flags):
    image = Image.frombytes("L", (257, 1), bytes(range(256)) + b"\xff")
    rawmode = f"L;{bits}{flags}"
    raw = image.tobytes("raw", rawmode)
    restored = Image.frombytes("L", image.size, raw, "raw", rawmode)
    levels = (1 << bits) - 1
    assert restored.getdata() == [round(value * levels / 255) * 255 // levels for value in image.getdata()]
    assert restored.tobytes() == PillowImage.frombytes("L", image.size, raw, "raw", rawmode).tobytes()


@pytest.mark.parametrize("flags", ["I", "R"])
def test_modified_premultiplied_raw_roundtrip(flags):
    image = Image.new("RGBA", (17, 2), (255, 0, 255, 73))
    rawmode = "RGBa;" + flags
    raw = image.tobytes("raw", rawmode)
    assert Image.frombytes("RGBA", image.size, raw, "raw", rawmode) == image


@pytest.mark.parametrize("qualifier", ["L", "S", "BS", "LS", "NS"])
def test_packed_12_rejects_unsupported_modifiers(qualifier):
    with pytest.raises(ValueError, match="unsupported raw mode"):
        Image.frombytes("I", (2, 1), bytes(3), "raw", "I;12" + qualifier)


def test_raw_rgbx_replaces_alpha_in_both_directions():
    pixels = bytes(range(68))
    opaque = bytearray(pixels)
    opaque[3::4] = b"\xff" * 17
    image = Image.frombytes("RGBA", (17, 1), pixels)
    assert image.tobytes("raw", "RGBX") == opaque
    assert Image.frombytes("RGBA", image.size, pixels, "raw", "RGBX").tobytes() == opaque


@pytest.mark.parametrize("mode,depth", [("L", 8), ("L", 16), ("RGB", 10), ("RGBA", 12), ("LAB", 8), ("I", 8), ("F", 8), ("I;16B", 8), ("RGB;F", 8)])
@pytest.mark.parametrize("decoder", ["hex", "packbits"])
@pytest.mark.parametrize("orientation,padding", [(1, 0), (-1, 3)])
def test_owned_decoders_preserve_layout_and_sample_storage(mode, depth, decoder, orientation, padding) -> None:
    size = (17, 3)
    sample_bytes = 4 if mode in ("I", "F", "RGB;F") else 2 if depth > 8 or mode == "I;16B" else 1
    row_bytes = size[0] * Image.getmodebands(mode) * sample_bytes
    raw = (bytes([0, 1]) * (row_bytes // 2 + 1))[:row_bytes] if depth > 8 else bytes((i * 71) % 256 for i in range(row_bytes))
    raw = (raw + bytes(padding)) * size[1]
    encoded = raw.hex().encode() if decoder == "hex" else b"".join(bytes([len(raw[i : i + 128]) - 1]) + raw[i : i + 128] for i in range(0, len(raw), 128))
    actual = Image.frombytes(mode, size, encoded, decoder, mode, row_bytes + padding, orientation, bit_depth=depth)
    expected = Image.frombytes(mode, size, raw, "raw", mode, row_bytes + padding, orientation, bit_depth=depth)
    assert actual.mode == expected.mode and actual.bit_depth == expected.bit_depth
    assert actual.tobytes() == expected.tobytes()
    actual.close()
    assert expected.tobytes()


@pytest.mark.parametrize("decoder,data", [("hex", b"01 02\n03ff"), ("packbits", bytes([2, 1, 2, 3, 0, 255]))])
def test_raw_byte_decoders(decoder: str, data: bytes) -> None:
    expected = PillowImage.frombytes("L", (4, 1), data, decoder, "L")
    actual = Image.frombytes("L", expected.size, data, decoder, "L")
    assert actual.tobytes() == expected.tobytes()
    actual.frombytes(data, decoder, "L")
    assert actual.tobytes() == expected.tobytes()


@pytest.mark.parametrize("columns", [2, 31, 32, 33, 63, 64, 65])
def test_wrapped_hex_blocks(columns: int) -> None:
    pixels = bytes(range(256))
    raw = pixels.hex().encode()
    wrapped = b"\r\n ".join(raw[i : i + columns] for i in range(0, len(raw), columns))
    assert Image.frombytes("L", (256, 1), wrapped, "hex").tobytes() == pixels
    with pytest.raises(ValueError, match="invalid hex"):
        Image.frombytes("L", (256, 1), wrapped + b"\nG", "hex")
    with pytest.raises(ValueError, match="not enough image data"):
        Image.frombytes("L", (256, 1), wrapped + b"\na", "hex")


@pytest.mark.parametrize("position", [0, 1, 31, 32, 33, 63, 64])
def test_hex_whitespace_and_invalid_digits(position):
    pixels = bytes(range(48))
    raw = pixels.hex().encode()
    prefix, suffix = raw[:position], raw[position:]
    assert Image.frombytes("L", (48, 1), prefix + b" \n\t" + suffix, "hex").tobytes() == pixels
    with pytest.raises(ValueError, match="invalid hex"):
        Image.frombytes("L", (48, 1), prefix + b"G" + suffix, "hex")
    with pytest.raises(ValueError, match="not enough image data"):
        Image.frombytes("L", (48, 1), prefix + suffix[1:], "hex")


@pytest.mark.parametrize("decoder,data", [("hex", b"010203"), ("packbits", bytes([2, 1, 2, 3]))])
def test_layered_raw_decoders_reject_truncated_planes(decoder: str, data: bytes) -> None:
    image = Image.new("P", (9, 1))
    assert_raises(ValueError, lambda: image.frombytes(data, decoder, "P;2L"), match="not enough image data")
    assert image.tobytes() == bytes(9)


@pytest.mark.parametrize("mode,rawmode", [("RGB", "RGB"), ("RGB", "BGR"), ("RGB", "BGRX"), ("RGBA", "RGBA"), ("RGBA", "BGRA")])
def test_raw_buffers_match_pillow(mode, rawmode, subtests: pytest.Subtests):
    for width in [1, 3, 15, 16, 17, 33]:
        for padding in [0, 1, 5]:
            for orientation in [1, -1]:
                with subtests.test(mode=mode, rawmode=rawmode, width=width, padding=padding, orientation=orientation):
                    size = (width, 3)
                    raw = bytes((i * 37 + i // 7) % 256 for i in range(width * 3 * len(mode)))
                    actual, expected = image_pair(mode, size, raw)
                    stride = width * len(rawmode) + padding
                    args = (rawmode, stride, orientation)
                    encoded = actual.tobytes("raw", *args)
                    assert isinstance(encoded, bytes)
                    assert encoded == expected.tobytes("raw", *args)
                    assert actual.tobytes("raw", args) == encoded
                    assert Image.frombytes(mode, size, encoded, "raw", *args).tobytes() == raw
                    assert Image.frombytes(mode, size, encoded, "raw", args).tobytes() == raw
                    assert PillowImage.frombytes(mode, size, encoded, "raw", *args).tobytes() == raw
                    assert actual.tobytes() == raw


@pytest.mark.parametrize("mode", ["1", "L", "LA", "P", "PA", "HSV", "CMYK", "YCbCr", "LAB", "I", "I;16", "I;16L", "I;16B", "F"])
def test_native_raw_modes_preserve_stride_and_orientation(mode, subtests: pytest.Subtests):
    for orientation in [1, -1]:
        with subtests.test(mode=mode, orientation=orientation):
            reference = PillowImage.new(mode, (9, 3))
            channels = len(reference.getbands())
            reference.putdata([i * 7 if channels == 1 else tuple((i * 7 + c * 31) % 256 for c in range(channels)) for i in range(27)])
            raw = reference.tobytes()
            actual = Image.frombytes(mode, reference.size, raw)
            stride = len(raw) // 3 + 3
            args = (mode, stride, orientation)
            encoded = actual.tobytes("raw", *args)
            assert encoded == reference.tobytes("raw", *args)
            assert Image.frombytes(mode, actual.size, encoded, "raw", *args).tobytes() == raw
            assert PillowImage.frombytes(mode, actual.size, encoded, "raw", *args).tobytes() == raw


@pytest.mark.parametrize("mode,channels,depth", [("L", 1, 10), ("RGB", 3, 12), ("RGBA", 4, 16), ("RGB;F", 3, 32), ("RGBA;F", 4, 32)])
def test_wide_raw_samples_are_not_reinterpreted(mode, channels, depth):
    values = [i / 4 - 3 if depth == 32 else (i * 71) % (1 << depth) for i in range(2 * 3 * channels)]
    raw = struct.pack(f"<{len(values)}{'f' if depth == 32 else 'H'}", *values)
    image = Image.frombytes(mode, (3, 2), raw, bit_depth=depth)
    row = len(raw) // 2
    stride = row + 5
    encoded = image.tobytes("raw", mode, stride, -1)
    assert encoded == raw[row:] + bytes(5) + raw[:row] + bytes(5)
    restored = Image.frombytes(mode, image.size, encoded, "raw", mode, stride, -1, bit_depth=depth)
    assert_image_properties(restored, pixels=raw, bit_depth=depth)


def test_raw_input_ignores_padding_and_does_not_require_final_padding():
    data = bytearray([1, 2, 3, 99, 4, 5, 6])
    image = Image.frombytes("RGB", (1, 2), data, "raw", "BGR", 4)
    assert image.tobytes() == bytes([3, 2, 1, 6, 5, 4])
    data[:] = bytes(7)
    assert image.tobytes() == bytes([3, 2, 1, 6, 5, 4])
    assert_raises(ValueError, lambda: Image.frombytes("RGB", (1, 2), bytes(6), "raw", "BGR", 4), match="not enough image data")


@pytest.mark.parametrize("strided", [False, True])
def test_frombytes_snapshots_numpy_buffer(strided: bool) -> None:
    values = np.arange(60, dtype=np.uint8).reshape(4, 5, 3)
    if strided:
        values = values[::-1, ::-1]
    expected = values.tobytes()
    image = Image.frombytes("RGB", (5, 4), values)
    values.fill(0)
    assert image.tobytes() == expected


@pytest.mark.parametrize("decoder", ["raw", "hex", "packbits"])
def test_frombytes_rejects_allocation_counts(decoder: str) -> None:
    class Count:
        def __index__(self) -> int:
            return 1

    image = Image.new("L", (1, 1), 123)
    for value in (1, True, Count()):
        with pytest.raises(TypeError, match="bytes-like"):
            image.frombytes(value, decoder)
        assert image.getpixel((0, 0)) == 123


def test_frombytes_honors_custom_bytes_on_buffer_objects() -> None:
    class PixelBuffer(bytearray):
        def __bytes__(self) -> bytes:
            return b"\x10\x20\x30"

    image = Image.frombytes("RGB", (1, 1), PixelBuffer(b"\x01\x02\x03"))
    assert image.getpixel((0, 0)) == (16, 32, 48)


@pytest.mark.parametrize("step", [-1, 2])
def test_strided_rows_snapshot_in_logical_order(step: int) -> None:
    values = np.arange(9 * 71 * 3, dtype=np.uint8).reshape(9, 71, 3)[::step]
    expected = values.tobytes()
    images = (Image.frombytes("RGB", (71, len(values)), values), Image.fromarray(values))
    values.fill(0)
    assert all(image.tobytes() == expected for image in images)


@pytest.mark.parametrize(
    "args,error",
    [
        (("RGB", -1), ValueError),
        (("RGB", 5), ValueError),
        (("RGB", 0, 0), ValueError),
        (("RGB", 0, 2), ValueError),
        (("RGB", 0, -2), ValueError),
        (("RGB", 1.5), TypeError),
        (("RGB", 0, 1.5), TypeError),
        ((None,), TypeError),
        (("unsupported",), ValueError),
        (("BGRA",), ValueError),
        (("RGB", 0, 1, 0), TypeError),
    ],
)
def test_invalid_raw_layouts_fail(args, error):
    image = Image.new("RGB", (2, 2))
    assert_raises(error, lambda: image.tobytes("raw", *args))
    assert_raises(error, lambda: Image.frombytes("RGB", (2, 2), bytes(12), "raw", *args))


@pytest.mark.parametrize("codec", ["png", "jpeg", ""])
def test_raw_methods_reject_other_codecs(codec):
    assert_raises(ValueError, lambda: Image.new("L", (1, 1)).tobytes(codec), match="only the raw")
    assert_raises(ValueError, lambda: Image.frombytes("L", (1, 1), b"\0", codec), match="only the raw")


def test_raw_rejects_size_overflow_and_closed_images():
    image = Image.new("RGB", (2, 2))
    assert_raises(ValueError, lambda: image.tobytes("raw", "RGB", (1 << 64) - 1), match="overflow")
    image.close()
    assert_raises(ValueError, lambda: image.tobytes("raw", "BGR", 8, -1), match="closed")


def test_bgr_layout_requires_8_bit_samples():
    image = Image.frombytes("RGB", (1, 1), bytes(6), bit_depth=16)
    assert_raises(ValueError, lambda: image.tobytes("raw", "BGR"), match="unsupported raw mode")
    assert_raises(ValueError, lambda: Image.frombytes("RGB", (1, 1), bytes(6), "raw", "BGR", bit_depth=16), match="unsupported raw mode")
