"""GPU automatic enhancement against the CPU ImageEnhance.auto reference."""

from __future__ import annotations

import struct
from random import Random

import pytest
from gpu_helpers import runtime as metal_runtime
from pillow_helpers import hopper

from blanket import Image, ImageEnhance, ImageGpu

runtime = metal_runtime


def _gpu_auto(image: Image.Image, runtime: str, strength: float = 1.0) -> Image.Image:
    return ImageGpu.from_image(image, runtime=runtime).auto_enhance(strength).to_image()


def _difference(first: Image.Image, second: Image.Image) -> tuple[int, float]:
    pairs = list(zip(first.tobytes(), second.tobytes(), strict=True))
    errors = [abs(a - b) for a, b in pairs]
    return max(errors, default=0), sum(errors) / max(len(errors), 1)


def _scenes() -> dict[str, Image.Image]:
    photo = hopper("RGB")
    reference = photo.tobytes()
    rng = Random(7)
    noisy = bytes(rng.randrange(24, 41) if x < 24 else 169 + 12 * ((x // 4) % 2) for _ in range(64) for x in range(96))
    rgba = bytearray()
    for i in range(200 * 150):
        shade = 40 + 60 * (i % 200) // 200 + rng.randrange(20)
        rgba.extend((shade, shade + 10, shade + 25, 0 if i % 200 >= 180 else 255))
    return {
        "faded": Image.frombytes("RGB", photo.size, bytes(round(60 + 0.52 * v) for v in reference)),
        "gamma": Image.frombytes("RGB", photo.size, bytes(round(255 * (v / 255) ** 1.8) for v in reference)),
        "mixed": Image.frombytes("RGB", photo.size, bytes(round(0.48 * v) + (132 if i // 3 % photo.width >= photo.width // 2 else 0) for i, v in enumerate(reference))),
        "noisy": Image.frombytes("L", (96, 64), noisy),
        "alpha": Image.frombytes("RGBA", (200, 150), bytes(rgba)),
        "gray_alpha": hopper("LA"),
        "tiny": Image.frombytes("RGB", (3, 1), bytes((20, 10, 0, 128, 128, 128, 185, 175, 165))),
    }


@pytest.mark.parametrize("name", list(_scenes()))
def test_auto_matches_cpu(runtime, name):
    image = _scenes()[name]
    expected = ImageEnhance.auto(image)
    actual = _gpu_auto(image, runtime)
    assert actual.mode == image.mode and actual.size == image.size
    largest, mean = _difference(expected, actual)
    assert largest <= 4 and mean < 0.05, (largest, mean)


def test_auto_partial_strength_matches_cpu(runtime):
    image = _scenes()["faded"]
    largest, mean = _difference(ImageEnhance.auto(image, 0.5), _gpu_auto(image, runtime, 0.5))
    assert largest <= 2 and mean < 0.05
    assert _gpu_auto(image, runtime, 0).tobytes() == image.tobytes()


def test_auto_keeps_flat_graphics_uniform_and_hidden_pixels(runtime):
    stripe = bytes([110] * 8 + [125] * 8 + [220] * 16 + [35] * 16) * 2
    for mode in ("L", "RGB"):
        raw = b"".join(bytes([value] * len(mode)) for value in stripe) * 64
        assert _gpu_auto(Image.frombytes(mode, (96, 64), raw), runtime).tobytes() == raw
    for mode in ("L", "LA", "RGB", "RGBA"):
        for size in ((1, 1), (9, 7)):
            image = Image.frombytes(mode, size, bytes([42] * len(mode)) * (size[0] * size[1]))
            assert _gpu_auto(image, runtime).tobytes() == image.tobytes()
    visible = b"".join(bytes([value] * 3 + [alpha]) for value, alpha in [(30, 255), (60, 255), (255, 1)])
    hidden = bytes([255] * 3 + [0]) * 100
    result = _gpu_auto(Image.frombytes("RGBA", (103, 1), visible + hidden), runtime).tobytes()
    assert result[12:] == hidden and result[0] > 30


@pytest.mark.parametrize("mode", ["L", "RGB"])
def test_auto_avoids_transparency_key_collision(runtime, mode):
    raw = b"".join(bytes([v] * len(mode)) for v in range(20, 61, 10))
    image = Image.frombytes(mode, (5, 1), raw)
    key = ImageEnhance.auto(image).getpixel((0, 0))
    image.info["transparency"] = key
    adjusted = _gpu_auto(image, runtime)
    assert all(adjusted.getpixel((i, 0)) != key for i in range(5))
    assert adjusted.tobytes() == ImageEnhance.auto(image).tobytes()


def test_auto_unsigned_matches_cpu(runtime):
    photo = hopper("RGB")
    samples = [round(257 * (60 + 0.52 * v)) for v in photo.tobytes()]
    image = Image.frombytes("RGB", photo.size, struct.pack(f"{len(samples)}H", *samples), bit_depth=16)
    expected = struct.unpack(f"{len(samples)}H", ImageEnhance.auto(image).tobytes())
    gpu = ImageGpu.from_image(image, runtime=runtime).auto_enhance()
    result = gpu.to_image()
    assert result.bit_depth == 16
    actual = struct.unpack(f"{len(samples)}H", result.tobytes())
    errors = [abs(a - b) for a, b in zip(expected, actual, strict=True)]
    assert max(errors) <= 4 * 257 and sum(errors) / len(errors) < 2


def test_auto_validation_and_capabilities(runtime):
    gpu = ImageGpu.from_image(Image.new("L", (2, 2)), runtime=runtime)
    for strength in (-0.1, 1.1, float("nan")):
        with pytest.raises(ValueError, match=r"strength|finite"):
            gpu.auto_enhance(strength)
    with pytest.raises(ValueError, match="grayscale or RGB"):
        ImageGpu.from_image(Image.new("F", (2, 2)), runtime=runtime).auto_enhance()
    capabilities = ImageGpu.capabilities()
    assert "auto_enhance" in capabilities["operations"] and "auto_enhance" in capabilities["unsigned_operations"]
