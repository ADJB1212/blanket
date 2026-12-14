from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from blanket import CodecResourceLimitError, Image, ImageGpu, ImagePalette, Video, _blanket, config

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path


@pytest.fixture(autouse=True)
def restore_config() -> Iterator[None]:
    yield
    config.reset()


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
