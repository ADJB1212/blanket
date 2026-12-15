from __future__ import annotations

from io import BytesIO
from typing import TYPE_CHECKING

import pytest
from helpers import encode_image, png_chunk
from PIL import Image as PillowImage

from blanket import CodecResourceLimitError, CorruptImageError, Image, ImageFile, ImageGpu, ImagePalette, Video, _blanket, config

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path


@pytest.fixture(autouse=True)
def restore_config() -> Iterator[None]:
    yield
    config.reset()


def test_decode_profile():
    assert config.get_decode_profile() == "permissive"
    config.set_decode_profile("strict")
    with pytest.raises(TypeError, match="profile"):
        config.set_decode_profile(True)
    with pytest.raises(ValueError, match="profile"):
        config.set_decode_profile("auto")
    assert config.get_decode_profile() == "strict"
    config.reset()
    assert config.get_decode_profile() == "permissive"


@pytest.mark.parametrize("fmt", ["JPEG", "PNG", "GIF", "WEBP", "TIFF"])
def test_strict_pillow_images(fmt):
    data = encode_image(PillowImage.new("RGB", (17, 9), "red"), fmt, progressive=True)
    expected = Image.decode(data)
    config.set_decode_profile("strict")
    for image in (Image.open(BytesIO(data)), Image.decode(memoryview(data))):
        assert image.format == fmt
        assert image.tobytes() == expected.tobytes()


@pytest.mark.parametrize("fmt", ["JPEG", "PNG", "GIF", "WEBP"])
@pytest.mark.parametrize("open_file", [False, True])
def test_strict_truncation(fmt, open_file, monkeypatch):
    data = Image.new("RGB", (8, 8), "red").encode(fmt)[:-1]
    monkeypatch.setattr(ImageFile, "LOAD_TRUNCATED_IMAGES", True)
    config.set_decode_profile("strict")
    with pytest.raises(CorruptImageError) as exc:
        if open_file:
            Image.open(BytesIO(data))
        else:
            Image.decode(data)
    assert (exc.value.format, exc.value.operation) == (fmt, "decode")
    assert ImageFile.LOAD_TRUNCATED_IMAGES
    if fmt == "JPEG":
        config.set_decode_profile("permissive")
        Image.decode(data).load()


@pytest.mark.parametrize("fmt", ["PNG", "JPEG", "WEBP"])
def test_unusual_chunks(fmt):
    data = Image.new("RGB", (8, 8), "red").encode(fmt)
    if fmt == "PNG":
        data = data[:-12] + png_chunk(b"vpAg", b"private") + data[-12:]
    elif fmt == "JPEG":
        data = data[:2] + b"\xff\xef\x00\x04ab" + data[2:]
    else:
        data += b"JUNK\x02\0\0\0ab"
        data = data[:4] + (len(data) - 8).to_bytes(4, "little") + data[8:]
    Image.open(BytesIO(data)).load()
    config.set_decode_profile("strict")
    with pytest.raises(CorruptImageError, match="unexpected"):
        Image.open(BytesIO(data))
    config.reset()
    Image.decode(data).load()


@pytest.mark.parametrize("mode", ["L", "RGB", "CMYK"])
def test_strict_jpeg_metadata(mode):
    data = encode_image(PillowImage.new(mode, (16, 16)), "JPEG", progressive=True, icc_profile=b"test profile")
    config.set_decode_profile("strict")
    assert Image.decode(data).info["icc_profile"] == b"test profile"
    with pytest.raises(CorruptImageError, match="junk"):
        Image.decode(data[:2] + b"junk" + data[2:])


def test_strict_png_metadata_and_checksums():
    data = Image.new("RGB", (8, 8)).encode("PNG")
    text = png_chunk(b"tEXt", b"Title\0Example")
    config.set_decode_profile("strict")
    assert Image.decode(data[:-12] + text + data[-12:]).info["Title"] == "Example"
    for chunk in (text[:-1] + bytes([text[-1] ^ 1]), png_chunk(b"tEXt", b"no separator"), png_chunk(b"pHYs", b"")):
        with pytest.raises(CorruptImageError):
            Image.decode(data[:-12] + chunk + data[-12:])
    with pytest.raises(CorruptImageError, match="trailing"):
        Image.open(BytesIO(data + b"extra"))


@pytest.mark.parametrize("fmt", ["PNG", "GIF", "WEBP"])
@pytest.mark.parametrize("lazy", [False, True])
def test_strict_animation(fmt, lazy):
    first = Image.new("RGB", (8, 8), "red")
    second = Image.new("RGB", first.size, "blue")
    data = first.encode(fmt, save_all=True, append_images=[second], duration=100)
    config.set_decode_profile("strict")
    with Image.decode(data, lazy=lazy) as image:
        assert image.n_frames == 2
        image.seek(1)
        image.load()
        image.seek(0)
    if fmt == "PNG":
        start = data.index(b"acTL") - 4
        invalid = data[:start] + png_chunk(b"acTL", bytes(8)) + data[start + 20 :]
        with pytest.raises(CorruptImageError, match="animation control"):
            Image.decode(invalid, lazy=lazy)
        config.set_decode_profile("permissive")
        with pytest.warns(UserWarning, match="Invalid APNG"):
            assert Image.decode(invalid, lazy=lazy).n_frames == 1


def test_toggle_determinism() -> None:
    initial = config.is_deterministic()
    config.disable_determinism()
    assert not config.is_deterministic()
    config.enable_determinism()
    assert config.is_deterministic()
    assert ImagePalette.random().palette == ImagePalette.random().palette
    config.disable_determinism()
    assert not config.is_deterministic()
    config.reset()
    assert config.is_deterministic() == initial


def test_image_limit() -> None:
    original = Image.MAX_IMAGE_PIXELS
    data = Image.new("RGB", (4, 4)).encode("PNG")
    config.set_max_image_pixels("10M")
    assert Image.MAX_IMAGE_PIXELS == 10_000_000
    config.set_max_image_pixels("1B")
    assert Image.MAX_IMAGE_PIXELS == 1_000_000_000
    config.set_max_image_pixels(15)
    with pytest.raises(CodecResourceLimitError):
        Image.decode(data)
    with pytest.raises(CodecResourceLimitError):
        _blanket.open_bytes(data, None)
    config.set_max_image_pixels("16")
    assert Image.decode(data).size == (4, 4)
    config.reset()
    assert original == Image.MAX_IMAGE_PIXELS


def test_gpu_limit() -> None:
    config.set_max_gpu_pixels(" 1k ")
    ImageGpu._validate((10, 100), "RGB")
    with pytest.raises(ValueError, match="dimensions"):
        ImageGpu._validate((11, 100), "RGB")
    config.reset()
    ImageGpu._validate((11, 100), "RGB")


@pytest.mark.parametrize("value,expected", [(123, 123), ("2GB", 2_000_000_000), ("2 GiB", 2 * 1024**3), ("500m", 500_000_000)])
def test_video_limit(value: int | str, expected: int) -> None:
    config.set_max_decoded_bytes(value)
    assert expected == Video.MAX_DECODED_BYTES


def test_video_decode_limit(tmp_path: Path) -> None:
    path = tmp_path / "budget.mp4"
    Video.write([Image.new("RGB", (64, 64))], path, codec="hevc")
    config.set_max_decoded_bytes("12KiB")
    assert len(Video.decode(path).frames) == 1
    config.set_max_decoded_bytes("12KB")
    with pytest.raises(CodecResourceLimitError, match="MAX_DECODED_BYTES"):
        Video.decode(path)
    assert len(list(Video.iter_frames(path))) == 1


@pytest.mark.parametrize("value", [0, -1, "", "-1", "0K", "1.2M", "1MB", "5B"])
def test_invalid_image_limit(value: int | str) -> None:
    original = Image.MAX_IMAGE_PIXELS
    with pytest.raises(ValueError):
        config.set_max_image_pixels(value)
    assert original == Image.MAX_IMAGE_PIXELS


def test_reject_bool() -> None:
    with pytest.raises(TypeError):
        config.set_max_decoded_bytes(True)
