from __future__ import annotations

import struct
from io import BytesIO
from random import Random

import pytest
from helpers import assert_image_properties, assert_raises, image_buffer
from PIL import Image as PillowImage

from blanket import Image, UnidentifiedImageError
from blanket.Compressor import LosslessImageCompressor, LossyImageCompressor
from blanket.errors import UnsupportedCodecError


def test_png_compress_level_reports_invalid_value() -> None:
    image = Image.new("RGB", (1, 1))
    with pytest.raises(ValueError, match="compress_level must be between 0 and 9, got 10"):
        image.encode("PNG", compress_level=10)
    with pytest.raises(TypeError, match="compress_level must be an int, got True"):
        image.encode("PNG", compress_level=True)


@pytest.mark.parametrize("method", ["_repr_png_", "_repr_jpeg_"])
def test_jupyter_display_errors(method: str, monkeypatch: pytest.MonkeyPatch) -> None:
    image = Image.new("RGB", (1, 1))
    display = getattr(image, method)
    assert isinstance(display(), bytes)
    assert getattr(Image.new("F", (1, 1)), method)() is None

    def fail(*args: object, **kwargs: object) -> None:
        raise RuntimeError("unexpected encoder failure")

    monkeypatch.setattr(Image.Image, "encode", fail)
    with pytest.raises(RuntimeError, match="unexpected encoder failure"):
        display()


@pytest.mark.parametrize("mode", ["L", "LA", "RGB", "RGBA"])
@pytest.mark.parametrize("level", [0, 1, 6, 9])
def test_png_path_stream_matches_encoded_bytes(tmp_path, mode, level):
    size = (1025, 257)
    raw = Random(791).randbytes(size[0] * size[1] * len(mode))
    image = Image.frombytes(mode, size, raw)
    path = tmp_path / "streamed.png"
    image.save(path, compress_level=level)
    assert path.read_bytes() == image.encode("PNG", compress_level=level)
    with PillowImage.open(path) as decoded:
        assert decoded.mode == mode
        assert decoded.tobytes() == raw
    assert image.tobytes() == raw


def test_png_path_stream_preserves_path_errors_and_empty_images(tmp_path):
    image = Image.new("RGB", (1025, 257))
    path = tmp_path / "missing" / "image.png"
    with pytest.raises(FileNotFoundError) as error:
        image.save(path)
    assert error.value.filename == str(path)
    path = tmp_path / "empty.png"
    with pytest.raises(OSError):
        Image.new("RGB", (0, 0)).save(path)
    assert not path.exists()


@pytest.mark.parametrize("level", [1, 6, 9])
def test_png_streams_multiple_idat_chunks_without_changing_pixels(level):
    size = (1025, 1025)
    raw = Random(751).randbytes(size[0] * size[1] * 3)
    encoded = Image.frombytes("RGB", size, raw).encode("PNG", compress_level=level)
    position = 8
    idat_lengths = []
    while position < len(encoded):
        length = int.from_bytes(encoded[position : position + 4], "big")
        if encoded[position + 4 : position + 8] == b"IDAT":
            idat_lengths.append(length)
        position += length + 12
    assert len(idat_lengths) > 1
    assert max(idat_lengths) <= 1024 * 1024
    assert PillowImage.open(BytesIO(encoded)).tobytes() == raw
    assert Image.decode(encoded).tobytes() == raw


@pytest.mark.parametrize(
    "mode,format",
    [
        ("1", "PNG"),
        ("L", "PNG"),
        ("LA", "PNG"),
        ("P", "PNG"),
        ("PA", "PNG"),
        ("RGB", "PNG"),
        ("RGBA", "PNG"),
        ("RGB", "BMP"),
        ("RGB", "WEBP"),
        ("RGB", "JPEG"),
        ("CMYK", "JPEG"),
        ("YCbCr", "JPEG"),
        ("LAB", "TIFF"),
        ("I", "TIFF"),
        ("I;16", "PNG"),
        ("I;16L", "TIFF"),
        ("I;16B", "TIFF"),
        ("F", "TIFF"),
    ],
)
def test_encoded_bytes_match_streams(mode, format):
    source = Image.new(mode, (7, 5), 17)
    if mode in ("P", "PA"):
        source.putpalette(bytes(i * 31 % 256 for i in range(768)))
    stream = BytesIO()
    assert source.save(stream, format) is None
    encoded = source.encode(format)
    assert type(encoded) is bytes
    assert encoded == stream.getvalue()
    direct = Image.decode(encoded)
    reference = Image.open(BytesIO(encoded))
    assert direct.filename == ""
    assert_image_properties(direct, format=reference.format, mode=reference.mode, size=reference.size, bit_depth=reference.bit_depth, pixels=reference.tobytes(), info=reference.info)
    assert direct.getpalette() == reference.getpalette()
    with PillowImage.open(BytesIO(encoded)) as interoperable:
        assert interoperable.size == direct.size


@pytest.mark.parametrize("mode,channels,depth,format", [("L", 1, 10, "PNG"), ("RGB", 3, 12, "PNG"), ("RGBA", 4, 16, "PNG"), ("RGB;F", 3, 32, "TIFF"), ("RGBA;F", 4, 32, "TIFF")])
def test_encoded_bytes_preserve_sample_depth(mode, channels, depth, format):
    values = [i / 4 - 2 if depth == 32 else (i * 131) % (1 << depth) for i in range(6 * channels)]
    raw = struct.pack(f"<{len(values)}{'f' if depth == 32 else 'H'}", *values)
    source = Image.frombytes(mode, (3, 2), raw, bit_depth=depth)
    options = {"compression": "tiff_lzw"} if format == "TIFF" else {}
    encoded = source.encode(format, **options)
    reference = image_buffer(source, format, **options)
    assert encoded == reference.getvalue()
    decoded = Image.decode(encoded)
    assert_image_properties(decoded, bit_depth=depth, pixels=source.tobytes())


@pytest.mark.parametrize("format", ["PNG", "JPEG", "WEBP", "TIFF"])
def test_encoded_bytes_preserve_and_override_metadata(format):
    source = Image.new("RGB", (7, 5), "red")
    exif = Image.Exif()
    exif[305] = "Blanket bytes"
    source.info.update(exif=exif.tobytes(), xmp=b"packet", icc_profile=b"profile")
    options = {"xmp": source.info["xmp"]} if format == "JPEG" else {}
    if format == "JPEG":
        assert "xmp" not in Image.decode(source.encode(format)).info
    decoded = Image.decode(source.encode(format, **options))
    assert decoded.getexif()[305] == "Blanket bytes"
    assert decoded.info["xmp"] == b"packet"
    assert decoded.info["icc_profile"] == b"profile"
    stripped = Image.decode(source.encode(format, exif=None, xmp=None, icc_profile=None))
    assert 305 not in stripped.getexif()
    assert not stripped.info.get("xmp")
    assert not stripped.info.get("icc_profile")


@pytest.mark.parametrize("compressor", [LosslessImageCompressor(effort=1), LossyImageCompressor(effort=1)])
def test_byte_encoding_uses_jpeg_options_and_compressors(compressor):
    source = Image.new("RGB", (17, 9), (31, 73, 127))
    options = {"quality": 85, "subsampling": 0, "progressive": True, "optimize": True, "compressor": compressor}
    encoded = source.encode("jpg", **options)
    stream = image_buffer(source, "JPEG", **options)
    assert encoded == stream.getvalue()
    assert Image.decode(encoded, formats=["JPEG"]).format == "JPEG"
    assert PillowImage.open(BytesIO(encoded)).info["progressive"]


@pytest.mark.parametrize("lazy", [False, True])
@pytest.mark.parametrize("format", ["PNG", "GIF", "WEBP"])
def test_byte_sequences_preserve_frames_controls_and_positions(format, lazy):
    frames = [Image.new("RGBA", (7, 5), color) for color in ("red", "green", "blue")]
    options = {"save_all": True, "append_images": frames[1:], "duration": [20, 40, 60], "loop": 2}
    if format == "WEBP":
        options["lossless"] = True
    encoded = frames[0].encode(format, **options)
    stream = image_buffer(frames[0], format, **options)
    assert encoded == stream.getvalue()
    image = Image.decode(encoded, lazy=lazy, frame_cache_size=3)
    assert image.n_frames == 3
    image.seek(1)
    image.putpixel((0, 0), (10, 20, 30, 255))
    pixels = image.tobytes()
    current = Image.decode(image.encode("PNG"))
    assert_image_properties(current, n_frames=1, pixels=pixels)
    exported = Image.decode(image.encode(format, save_all=True, **({"lossless": True} if format == "WEBP" else {})))
    assert image.tell() == 1
    assert image.tobytes() == pixels
    assert exported.n_frames == 3
    for i, duration in enumerate((20, 40, 60)):
        exported.seek(i)
        assert exported.info["duration"] == duration
        assert exported.info["loop"] == 2
    exported.seek(1)
    assert exported.tobytes() == pixels
    image.close()
    assert_raises(ValueError, lambda: image.encode(format), match="closed")


def test_pdf_byte_encoding_matches_stream():
    first, second = Image.new("RGB", (7, 5), "red"), Image.new("L", (3, 9), 42)
    options = {"save_all": True, "append_images": [second]}
    stream = image_buffer(first, "PDF", **options)
    assert first.encode("PDF", **options) == stream.getvalue()


@pytest.mark.parametrize("lazy", [False, True])
@pytest.mark.parametrize("buffer_type", [bytes, bytearray, memoryview])
def test_decode_accepts_buffers_and_owns_mutable_input(lazy, buffer_type):
    first, second = Image.new("RGBA", (3, 2), "red"), Image.new("RGBA", (3, 2), "blue")
    storage = bytearray(first.encode("PNG", save_all=True, append_images=[second], duration=20))
    image = Image.decode(buffer_type(storage), lazy=lazy)
    storage[:] = bytes(len(storage))
    image.seek(1)
    assert image.tobytes() == second.tobytes()
    assert image.filename == ""


def test_decode_accepts_strided_buffer():
    encoded = Image.new("L", (3, 2), 42).encode("PNG")
    storage = bytearray(len(encoded) * 2)
    storage[::2] = encoded
    assert Image.decode(memoryview(storage)[::2]).getpixel((0, 0)) == 42


@pytest.mark.parametrize("data", [None, 100, "photo.png", [1, 2, 3], BytesIO(b"data")])
def test_decode_rejects_non_buffers(data):
    assert_raises(TypeError, lambda: Image.decode(data), match="bytes-like")


@pytest.mark.parametrize("data", [b"", b"not an image", b"\x89PNG\r\n\x1a\n"])
def test_decode_rejects_invalid_encoded_data(data):
    assert_raises(UnidentifiedImageError, lambda: Image.decode(data))


@pytest.mark.parametrize(
    "options,error", [({"formats": "PNG"}, TypeError), ({"lazy": 1}, TypeError), ({"frame_cache_size": True}, TypeError), ({"frame_cache_size": 1.5}, TypeError), ({"frame_cache_size": 0}, ValueError), ({"frame_cache_size": -1}, ValueError)]
)
def test_decode_validates_options(options, error):
    encoded = Image.new("L", (1, 1)).encode("PNG")
    assert_raises(error, lambda: Image.decode(encoded, **options))


def test_decode_enforces_format_allowlist_and_does_not_read_paths(tmp_path):
    encoded = Image.new("L", (1, 1)).encode("PNG")
    assert_raises(UnidentifiedImageError, lambda: Image.decode(encoded, formats=["JPEG"]))
    path = tmp_path / "image.png"
    path.write_bytes(encoded)
    assert_raises(UnidentifiedImageError, lambda: Image.decode(bytes(path)))


def test_encode_validates_format_options_and_image_state():
    image = Image.new("RGB", (3, 2))
    for format in (None, 1, b"PNG"):
        assert_raises(TypeError, lambda: image.encode(format), match="format must be a string")
    assert_raises(UnsupportedCodecError, lambda: image.encode("unknown"))
    assert_raises(TypeError, lambda: image.encode("PNG", quality=85), match="unsupported PNG save option")
    assert_raises(TypeError, lambda: image.encode("PNG", compressor=object()), match="compressor must")
    assert_raises(TypeError, lambda: image.save(None, "PNG"), match="path or binary stream")
    image.close()
    assert_raises(ValueError, lambda: image.encode("PNG"), match="closed")


def test_sequence_encoding_restores_position_on_failure():
    first = Image.new("RGBA", (3, 2), "red")
    encoded = first.encode("PNG", save_all=True, append_images=[Image.new("RGBA", (3, 2), "blue")])
    image = Image.decode(encoded, lazy=True, frame_cache_size=2)
    image.seek(1)
    pixels = image.tobytes()
    assert_raises(ValueError, lambda: image.encode("PNG", save_all=True, duration=[1]))
    assert image.tell() == 1
    assert image.tobytes() == pixels
    assert_raises(UnsupportedCodecError, lambda: image.encode("PNG", save_all=True, compressor=LosslessImageCompressor()))
