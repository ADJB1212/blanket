"""Public bit-plane diagnostics and explicit LSB payloads."""

from __future__ import annotations

import struct
from io import BytesIO

import pytest
from PIL import Image as Pillow

from blanket import Image, ImageOps


@pytest.mark.parametrize("mode,depth,endian", [("L", 8, "<"), ("LA", 8, "<"), ("RGB", 8, "<"), ("RGBA", 8, "<"), ("L", 10, "<"), ("RGB", 12, "<"), ("RGBA", 16, "<"), ("I;16", 16, "<"), ("I;16L", 16, "<"), ("I;16B", 16, ">"), ("I;16N", 16, "=")])
def test_bit_planes_and_payloads_preserve_sample_layout(mode: str, depth: int, endian: str) -> None:
    size = (9, 3)
    bands = Image.getmodebandnames(mode)
    samples = [(i * 719 + i // 3) % (1 << depth) for i in range(size[0] * size[1] * len(bands))]
    sample_format = endian + str(len(samples)) + ("B" if depth == 8 else "H")
    original = struct.pack(sample_format, *samples)
    image = Image.frombytes(mode, size, original, bit_depth=depth)
    image.info["example"] = 42
    channel = bands[-1]
    for bit in {0, depth // 2, depth - 1}:
        plane = ImageOps.bit_plane(image, bit, channel=channel)
        assert (plane.mode, plane.size, plane.bit_depth) == ("L", size, 8)
        assert plane.tobytes() == bytes(255 * ((sample >> bit) & 1) for sample in samples[len(bands) - 1 :: len(bands)])

    marked = ImageOps.embed_lsb(image, memoryview(bytes([0, 255, 0xA5])), channel=channel)
    assert (marked.mode, marked.size, marked.bit_depth) == (image.mode, size, depth)
    for i, bit in enumerate([0] * 8 + [1] * 8 + [1, 0, 1, 0, 0, 1, 0, 1]):
        offset = (i + 1) * len(bands) - 1
        samples[offset] = (samples[offset] & ~1) | bit
    assert marked.tobytes() == struct.pack(sample_format, *samples)
    assert marked.info == image.info and marked.info is not image.info
    assert image.tobytes() == original
    assert ImageOps.extract_lsb(marked, 3, channel=len(bands) - 1) == bytes([0, 255, 0xA5])


@pytest.mark.parametrize("depth", [8, 16])
def test_lsb_survives_sample_preserving_png(depth: int) -> None:
    source = Image.new("L" if depth == 8 else "I;16", (15, 8), 40)
    marked = ImageOps.embed_lsb(source, b"provenance")
    encoded = marked.encode("PNG")
    with Image.open(BytesIO(encoded)) as decoded, Pillow.open(BytesIO(encoded)) as external:
        assert ImageOps.extract_lsb(decoded, 10) == b"provenance"
        assert list(external.get_flattened_data()) == decoded.getdata()


def test_extract_known_bits_uses_most_significant_bit_first_across_rows() -> None:
    image = Image.frombytes("L", (3, 3), bytes([17, 18, 19, 20, 22, 23, 24, 25, 28]))
    assert ImageOps.extract_lsb(image, 1) == bytes([0xA5])
    assert ImageOps.extract_lsb(image, 0) == b""
    empty = Image.new("L", (0, 3))
    assert ImageOps.extract_lsb(empty, 0) == b""
    assert ImageOps.bit_plane(empty).size == (0, 3)
    assert ImageOps.embed_lsb(empty, b"").size == (0, 3)


def test_payload_across_chunk_boundaries() -> None:
    expected = bytes(range(256)) * 129 + b"\x85"
    samples = bytes((value >> bit) & 1 for value in expected for bit in reversed(range(8)))
    pixels = bytearray(3 * (len(samples) + 9))
    pixels[1 : len(samples) * 3 : 3] = samples
    image = Image.frombytes("RGB", (len(pixels) // 3, 1), bytes(pixels))
    assert ImageOps.extract_lsb(image, len(expected), channel="G") == expected
    marked = ImageOps.embed_lsb(Image.new("RGB", image.size, (17, 255, 42)), expected, channel="G")
    pixels = marked.tobytes()
    assert pixels[::3] == bytes([17]) * image.width
    assert pixels[1::3] == bytes(254 + value for value in samples) + b"\xff" * 9
    assert pixels[2::3] == bytes([42]) * image.width


def test_embed_accepts_strided_buffers_and_returns_an_independent_image() -> None:
    plane = bytearray(16)
    image = Image.frombuffer("L", (8, 2), plane)
    marked = ImageOps.embed_lsb(image, memoryview(b"AxBx")[::2])
    assert ImageOps.extract_lsb(marked, 2) == b"AB"
    copied = ImageOps.embed_lsb(image, b"")
    plane[0] = 255
    image.close()
    assert copied.tobytes() == bytes(16)
    assert ImageOps.extract_lsb(marked, 2) == b"AB"


@pytest.mark.parametrize("mode", ["1", "P", "I", "F", "La", "RGBa"])
def test_bit_plane_operations_reject_unsupported_modes(mode: str) -> None:
    image = Image.new(mode, (8, 1))
    with pytest.raises(ValueError, match="bit planes require"):
        ImageOps.bit_plane(image)
    with pytest.raises(ValueError, match="bit planes require"):
        ImageOps.extract_lsb(image, 1)
    with pytest.raises(ValueError, match="bit planes require"):
        ImageOps.embed_lsb(image, b"x")


def test_byte_payload_limits_use_native_capacity(monkeypatch):
    image = Image.new("L", (8, 2))
    with monkeypatch.context() as patch:
        patch.setattr(ImageOps, "_check_capacity", lambda *args: pytest.fail("duplicated native payload validation"))
        assert ImageOps.extract_lsb(ImageOps.embed_lsb(image, b"ab"), 2) == b"ab"
    for length in (3, 2**128):
        with pytest.raises(ValueError, match="capacity of 2 bytes"):
            ImageOps.extract_lsb(image, length)
    with pytest.raises(ValueError, match="capacity of 2 bytes"):
        ImageOps.embed_lsb(image, b"abc")


def test_bit_plane_operations_validate_bit_band_length_and_buffer() -> None:
    image = Image.new("RGB", (8, 1))
    with pytest.raises(ValueError, match="bit index"):
        ImageOps.bit_plane(image, 8)
    with pytest.raises(ValueError, match="bit index"):
        ImageOps.bit_plane(image, -1)
    with pytest.raises(ValueError, match="band index"):
        ImageOps.bit_plane(image, channel=3)
    with pytest.raises(ValueError, match="no channel"):
        ImageOps.extract_lsb(image, 1, channel="A")
    with pytest.raises(ValueError, match="nonnegative"):
        ImageOps.extract_lsb(image, -1)
    with pytest.raises(ValueError, match="capacity"):
        ImageOps.extract_lsb(image, 2)
    for payload in (b"ab", bytearray(b"ab")):
        with pytest.raises(ValueError, match="capacity"):
            ImageOps.embed_lsb(image, payload)
    with pytest.raises(TypeError, match="bytes-like"):
        ImageOps.embed_lsb(image, 1)
    image.close()
    with pytest.raises(ValueError, match="closed"):
        ImageOps.extract_lsb(image, 0)
