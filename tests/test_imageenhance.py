"""Pillow 13.0.0 contracts and Blanket regressions; see PILLOW_TESTS.md."""

from __future__ import annotations

import inspect
from itertools import pairwise
from random import Random
from statistics import pstdev

import pytest
from helpers import assert_image_properties, assert_pillow_equal, image_pair, random_pair
from PIL import Image as PILImage, ImageEnhance as PILEnhance
from pillow_helpers import assert_image_equal, hopper

from blanket import Image, ImageEnhance

ENHANCERS = [name for name in ImageEnhance.__all__ if inspect.isclass(getattr(ImageEnhance, name))]


def test_auto_exposure_and_contrast():
    dark = bytes(range(10, 81, 10))
    bright = bytes(255 - value for value in dark)
    for raw in (dark, bright):
        image = Image.frombytes("L", (len(raw), 1), raw)
        adjusted = ImageEnhance.auto(image).tobytes()
        assert abs(sum(adjusted) / len(raw) - 127.5) < abs(sum(raw) / len(raw) - 127.5)
        assert max(adjusted) - min(adjusted) > max(raw) - min(raw)
        assert 0 < min(adjusted) < max(adjusted) < 255
        assert image.tobytes() == raw
    ramp = bytes(range(256))
    assert ImageEnhance.auto(Image.frombytes("L", (256, 1), ramp)).tobytes() == ramp


@pytest.mark.parametrize(("offset", "scale"), [(60, 0.52), (0, 0.46)])
def test_auto_restores_faded_and_underexposed_photo(offset, scale):
    photo = hopper("RGB")
    reference = photo.tobytes()
    degraded = bytes(round(offset + scale * v) for v in reference)
    restored = ImageEnhance.auto(Image.frombytes("RGB", photo.size, degraded)).tobytes()

    def squared_error(data: bytes) -> int:
        return sum((a - b) ** 2 for a, b in zip(data, reference, strict=True))

    assert squared_error(restored) < squared_error(degraded) / 4


@pytest.mark.parametrize(("width", "tolerance"), [(64, 8), (255, 3), (256, 3), (512, 3)])
def test_auto_keeps_smooth_illumination_ramp(width, tolerance):
    ramp = bytes(round(255 * i / (width - 1)) for i in range(width))
    result = ImageEnhance.auto(Image.frombytes("L", (width, 64), ramp * 64)).tobytes()
    for top in range(0, len(result), width):
        row = result[top : top + width]
        # Restored local contrast may reverse a quantization step.
        assert all(after >= before - 1 for before, after in pairwise(row))
        assert max(abs(after - before) for after, before in zip(row, ramp, strict=True)) <= tolerance


def test_auto_lifts_dark_half_of_mixed_light_photo():
    photo = hopper("RGB")
    reference = photo.tobytes()
    width = photo.width
    raw = bytes(round(0.48 * v) + (132 if i // 3 % width >= width // 2 else 0) for i, v in enumerate(reference))
    image = Image.frombytes("RGB", photo.size, raw)
    restored = ImageEnhance.auto(image)

    def squared_error(data: Image.Image, box: tuple[int, int, int, int]) -> int:
        return sum((a - b) ** 2 for a, b in zip(data.crop(box).tobytes(), photo.crop(box).tobytes(), strict=True))

    dark = (0, 0, width // 2, photo.height)
    veiled = (width // 2, 0, width, photo.height)
    assert squared_error(restored, dark) < 0.75 * squared_error(image, dark)
    # A veil over part of the frame is not removed, but keeps its contrast.
    assert pstdev(restored.crop(veiled).tobytes()) >= pstdev(image.crop(veiled).tobytes())


def test_auto_reopens_compressed_shadows():
    photo = hopper("RGB")
    reference = photo.tobytes()
    raw = bytes(round(255 * (v / 255) ** 1.8) for v in reference)
    after = ImageEnhance.auto(Image.frombytes("RGB", photo.size, raw)).tobytes()
    error = sum(abs(a - b) for a, b in zip(after, reference, strict=True))
    assert error < sum(abs(a - b) for a, b in zip(raw, reference, strict=True)) * 2 / 3


@pytest.mark.parametrize("cast", [0.14, -0.14])
def test_auto_uses_edge_colors_for_strong_casts(cast):
    rng = Random(42)
    levels = [rng.randrange(36, 224) for _ in range(96 * 64)]
    raw = bytes(round(v * scale) for v in levels for scale in (1 + cast, 1, 1 - cast))
    after = ImageEnhance.auto(Image.frombytes("RGB", (96, 64), raw)).tobytes()

    def imbalance(data: bytes) -> int:
        return sum(abs(r - b) for r, b in zip(data[::3], data[2::3], strict=True))

    assert imbalance(after) < 0.65 * imbalance(raw)


def _roughness(image: Image.Image, box: tuple[int, int, int, int]) -> float:
    """Mean absolute difference between vertically adjacent samples."""
    region = image.crop(box)
    data = region.tobytes()[:: len(image.getbands())]
    width = region.width
    return sum(abs(a - b) for a, b in zip(data, data[width:], strict=False)) / (len(data) - width)


def test_auto_smooths_noisy_shadows_while_enhancing_clean_detail():
    rng = Random(7)
    raw = bytes(rng.randrange(24, 41) if x < 24 else 169 + 12 * ((x // 4) % 2) for _ in range(64) for x in range(96))
    image = Image.frombytes("L", (96, 64), raw)
    result = ImageEnhance.auto(image)
    shade = (3, 3, 21, 61)
    stripes = (32, 3, 91, 61)
    assert _roughness(result, shade) < 0.7 * _roughness(image, shade)
    assert pstdev(result.crop(stripes).tobytes()) > pstdev(image.crop(stripes).tobytes())


def test_auto_color_noise_at_constant_luminance():
    rng = Random(42)
    # The two patches have nearly identical luma but distinct hues.
    raw = bytearray()
    for _ in range(64):
        for x in range(64):
            shift = rng.randrange(-5, 6)
            red = (90 if x < 32 else 166) + 2 * shift
            green = (147 if x < 32 else 109) - shift
            raw.extend((red, green, 128))
    image = Image.frombytes("RGB", (64, 64), bytes(raw))
    result = ImageEnhance.auto(image)
    means = []
    for box in [(4, 4, 28, 60), (36, 4, 60, 60)]:
        after = result.crop(box).tobytes()[::3]
        assert _roughness(result, box) < 0.5 * _roughness(image, box)
        means.append(sum(after) / len(after))
    # Smoothing must not mix the hues.
    assert means[1] - means[0] >= 76


def test_auto_leaves_flat_graphics_unchanged():
    stripe = bytes([110] * 8 + [125] * 8 + [220] * 16 + [35] * 16) * 2
    for mode in ("L", "RGB"):
        raw = b"".join(bytes([value] * len(mode)) for value in stripe) * 64
        assert ImageEnhance.auto(Image.frombytes(mode, (96, 64), raw)).tobytes() == raw


def test_auto_enhances_texture_without_ringing_at_hard_edges():
    rng = Random(3)
    raw = bytes((70 if x < 48 else 170) + rng.randrange(-6, 7) for _ in range(64) for x in range(96))
    result = ImageEnhance.auto(Image.frombytes("L", (96, 64), raw)).tobytes()
    columns = [sum(result[x::96]) / 64 for x in range(96)]
    for side in (columns[8:48], columns[48:88]):
        # Each plateau stays level up to the edge.
        assert max(side) - min(side) < 12
    assert columns[48] - columns[47] > 100


def test_auto_backlit_tones_preserve_endpoints():
    raw = bytes((0, 10, 20, 30, 225, 235, 245, 255))
    out = ImageEnhance.auto(Image.frombytes("L", (8, 1), raw)).tobytes()
    assert out[0] == 0 and out[-1] == 255
    assert out[2] > 20 and out[5] < 235
    assert sorted(set(out)) == list(out)


@pytest.mark.parametrize("mid", [(110, 100, 90), (90, 100, 110), (100, 110, 100)])
def test_auto_consistent_cast_across_midtones_and_highlights(mid):
    rng = Random(11)
    levels = [rng.randrange(40, 228) for _ in range(96 * 64)]
    raw = bytes(round(level * value / 100) for level in levels for value in mid)
    result = ImageEnhance.auto(Image.frombytes("RGB", (96, 64), raw)).tobytes()

    def cast(data: bytes, bright: bool) -> float:
        pixels = [data[3 * i : 3 * i + 3] for i, level in enumerate(levels) if (level >= 134) == bright]
        return sum(max(pixel) - min(pixel) for pixel in pixels) / len(pixels)

    for bright in (False, True):
        assert cast(result, bright) < 0.8 * cast(raw, bright)


def test_auto_conflicting_casts_preserve_color():
    image = Image.frombytes("RGB", (2, 1), bytes((110, 100, 90, 180, 200, 220)))
    r, _, b, red, _, blue = ImageEnhance.auto(image).tobytes()
    assert r - b >= 20 and blue - red >= 40


def test_auto_smooths_noise_without_softening_edges():
    rng = Random(7)
    raw = bytes(rng.randrange(120, 136) for _ in range(64 * 64))
    denoised = ImageEnhance.auto(Image.frombytes("L", (64, 64), raw)).tobytes()
    assert pstdev(denoised) < pstdev(raw)
    for low, high in [(120, 140), (30, 220)]:
        stripe = bytes((low, low, high, high)) * 16
        row = ImageEnhance.auto(Image.frombytes("L", (64, 1), stripe)).tobytes()
        field = ImageEnhance.auto(Image.frombytes("L", (64, 64), stripe * 64)).tobytes()
        # Edges keep their contrast and stripes stay level.
        assert field[66] - field[65] >= row[2] - row[1] >= high - low
        assert max(field[2::4]) - min(field[2::4]) <= 8 and max(field[1::4]) - min(field[1::4]) <= 8


@pytest.mark.parametrize("name", ["Color", "Contrast", "Brightness"])
def test_adjusted_pixels_drop_the_color_key(name):
    image = Image.new("RGB", (2, 1), (10, 20, 30))
    image.info.update(transparency=(10, 20, 30), label="kept")
    enhancer = getattr(ImageEnhance, name)(image)
    assert enhancer.enhance(0.5).info == {"label": "kept"}
    assert enhancer.enhance(1).info == image.info


def test_auto_vibrance_strength_and_metadata():
    raw = bytes((20, 10, 0, 128, 128, 128, 185, 175, 165))
    image = Image.frombytes("RGB", (3, 1), raw)
    image.info["label"] = "retained"
    image.getexif()[305] = "edited"
    full = ImageEnhance.auto(image)
    assert full is not image and full.info is not image.info
    assert full.info["label"] == "retained" and full.getexif()[305] == "edited"
    r, g, b = full.tobytes()[:3]
    assert r > g > b and r - b > 20
    assert len(set(full.tobytes()[3:6])) == 1
    half = ImageEnhance.auto(image, strength=0.5)
    for before, after, middle in zip(raw, full.tobytes(), half.tobytes(), strict=True):
        assert abs(middle - (before + after) / 2) <= 1
    assert ImageEnhance.auto(image, 0).tobytes() == image.tobytes() == raw


def test_auto_hidden_colors_do_not_affect_local_detail():
    image = _half_transparent_image()
    original = image.tobytes()
    changed = image.copy()
    changed.paste((255, 0, 255, 0), (image.width // 2, 0, image.width, image.height))
    first = ImageEnhance.auto(image)
    second = ImageEnhance.auto(changed)
    visible = (0, 0, image.width // 2, image.height)
    assert first.crop(visible).tobytes() == second.crop(visible).tobytes()
    assert first.crop(visible).tobytes() != image.crop(visible).tobytes()
    assert second.getpixel((image.width - 1, 0)) == (255, 0, 255, 0)
    assert image.tobytes() == original


@pytest.mark.parametrize("mode", ["LA", "RGBA"])
def test_auto_ignores_hidden_pixels_and_weights_alpha(mode):
    bands = len(mode) - 1
    visible = b"".join(bytes([value] * bands + [alpha]) for value, alpha in [(30, 255), (60, 255), (255, 1)])
    hidden = bytes([255] * bands + [0]) * 100
    image = Image.frombytes(mode, (103, 1), visible + hidden)
    result = ImageEnhance.auto(image)
    assert result.mode == mode and result.size == image.size
    assert result.tobytes() == ImageEnhance.auto(Image.frombytes(mode, (3, 1), visible)).tobytes() + hidden
    assert result.tobytes()[0] > 30
    assert result.getchannel("A").tobytes() == image.getchannel("A").tobytes()


def test_auto_transparency_key_and_outliers():
    raw = bytes((30, 50)) * 100
    image = Image.frombytes("L", (201, 1), raw + b"\xff")
    result = ImageEnhance.auto(image).tobytes()
    assert result[-1] == 255 and result[0] > 30
    image.info["transparency"] = 255
    keyed = ImageEnhance.auto(image)
    assert keyed.info["transparency"] == 255
    assert keyed.tobytes() == ImageEnhance.auto(Image.frombytes("L", (200, 1), raw)).tobytes() + b"\xff"


@pytest.mark.parametrize("mode", ["L", "RGB"])
def test_auto_avoids_transparency_key_collision(mode):
    raw = b"".join(bytes([v] * len(mode)) for v in range(20, 61, 10))
    image = Image.frombytes(mode, (5, 1), raw)
    key = ImageEnhance.auto(image).getpixel((0, 0))
    image.info["transparency"] = key
    adjusted = ImageEnhance.auto(image)
    assert adjusted.info["transparency"] == key
    assert all(adjusted.getpixel((i, 0)) != key for i in range(5))


def test_auto_parallel_is_deterministic_and_keeps_hidden_pixels():
    rng = Random(5)
    raw = bytearray()
    for i in range(512 * 512):
        shade = 40 + 60 * (i % 512) // 512 + rng.randrange(20)
        raw.extend((shade, shade + 10, shade + 25, 0 if i % 512 >= 500 else 255))
    large = Image.frombytes("RGBA", (512, 512), bytes(raw))
    result = ImageEnhance.auto(large).tobytes()
    assert result == ImageEnhance.auto(large).tobytes()
    assert result != bytes(raw)
    hidden = [4 * i for i in range(512 * 512) if i % 512 >= 500]
    assert all(result[i : i + 4] == raw[i : i + 4] for i in hidden)


@pytest.mark.parametrize("mode", ["L", "LA", "RGB", "RGBA"])
@pytest.mark.parametrize("size", [(0, 0), (1, 1), (9, 7)])
def test_auto_uniform(mode, size):
    image = Image.frombytes(mode, size, bytes([42] * len(mode)) * (size[0] * size[1]))
    assert ImageEnhance.auto(image).tobytes() == image.tobytes()


@pytest.mark.parametrize("strength", [-0.1, 1.1, float("nan"), float("inf")])
def test_auto_invalid_strength(strength):
    with pytest.raises(ValueError, match="strength"):
        ImageEnhance.auto(Image.new("L", (1, 1)), strength)


def test_auto_invalid_image():
    with pytest.raises(ValueError, match="grayscale or RGB"):
        ImageEnhance.auto(Image.new("F", (2, 2)))
    image = Image.new("RGB", (1, 1))
    image.close()
    with pytest.raises(ValueError, match="closed"):
        ImageEnhance.auto(image)


def _half_transparent_image() -> Image.Image:
    # returns an image, half transparent, half solid
    im = hopper("RGB")

    transparent = Image.new("L", im.size, 0)
    solid = Image.new("L", (im.size[0] // 2, im.size[1]), 255)
    transparent.paste(solid, (0, 0))
    im.putalpha(transparent)

    return im


def _check_alpha(im: Image.Image, original: Image.Image, op: str, amount: float) -> None:
    assert im.getbands() == original.getbands()
    assert_image_equal(im.getchannel("A"), original.getchannel("A"), f"Diff on {op}: {amount}")


@pytest.mark.parametrize("op", ("Color", "Brightness", "Contrast", "Sharpness"))
def test_alpha(op: str) -> None:
    # Issue https://github.com/python-pillow/Pillow/issues/899
    # Is alpha preserved through image enhancement?

    original = _half_transparent_image()

    for amount in [0, 0.5, 1.0]:
        _check_alpha(getattr(ImageEnhance, op)(original).enhance(amount), original, op, amount)


def test_public_classes_match_pillow() -> None:
    expected = {name for name, value in vars(PILEnhance).items() if not name.startswith("_") and inspect.isclass(value) and value.__module__ == PILEnhance.__name__}
    assert set(ENHANCERS) == expected
    assert set(ImageEnhance.__all__) == expected | {"auto"}


@pytest.mark.parametrize("name", ["Brightness", "Sharpness"])
@pytest.mark.parametrize("factor", [0.0, 0.5, 2.0])
def test_grayscale_alpha_enhancement_keeps_original_alpha(name, factor):
    image, reference = random_pair("LA", (19, 5), seed=84)
    result = getattr(ImageEnhance, name)(image).enhance(factor)
    expected = getattr(PILEnhance, name)(reference).enhance(factor)

    assert_pillow_equal(result, expected, tolerance=1)
    assert result.getchannel("A").tobytes() == image.getchannel("A").tobytes()


@pytest.mark.parametrize("name", ["Color", "Contrast"])
def test_hsv_enhancement_uses_luminance(name):
    raw = bytes((16, 255, 200, 200, 255, 210, 0, 0, 25))
    image, reference = image_pair("HSV", (3, 1), raw)
    enhancer = getattr(ImageEnhance, name)(image)
    expected = getattr(PILEnhance, name)(reference)

    assert enhancer.enhance(0).tobytes() == expected.enhance(0).tobytes()
    assert enhancer.enhance(0.5).tobytes() == expected.enhance(0.5).tobytes()


@pytest.mark.parametrize("name", ENHANCERS)
@pytest.mark.parametrize("factor", [0.0, 0.5, 1.0, 2.0])
def test_indexed_alpha_enhancement_uses_palette_colors(name, factor):
    image = Image.frombytes("PA", (3, 3), bytes((0, 40, 1, 80, 2, 255)) * 3)
    image.putpalette(bytes((240, 23, 109, 29, 135, 44, 53, 111, 233)))
    image.info["label"] = "retained"
    rgba = image.convert("RGBA")
    operation = getattr(ImageEnhance, name)

    result = operation(image).enhance(factor)

    assert result.mode == "PA"
    assert result.convert("RGBA").tobytes() == operation(rgba).enhance(factor).tobytes()
    assert result.info == image.info
    if factor == 1:
        assert result.tobytes() == image.tobytes()
        assert result.getpalette() == image.getpalette()


@pytest.mark.parametrize("mode", ["L", "RGB", "RGBA"])
@pytest.mark.parametrize("name", ENHANCERS)
def test_small_images_match_pillow(mode: str, name: str, subtests: pytest.Subtests) -> None:
    channels = len(mode)
    for size in ((0, 0), (1, 1), (1, 4), (2, 2), (3, 2), (3, 3)):
        with subtests.test(size=size):
            raw = bytes((i * 37 + 11) % 256 for i in range(size[0] * size[1] * channels))
            blanket, pillow = image_pair(mode, size, raw)
            actual = getattr(ImageEnhance, name)(blanket)
            expected = getattr(PILEnhance, name)(pillow)
            assert_pillow_equal(actual.degenerate, expected.degenerate, tolerance=3)
            assert_pillow_equal(actual.enhance(1.75), expected.enhance(1.75), tolerance=3)


@pytest.mark.parametrize("mode", ["L", "RGB", "RGBA"])
@pytest.mark.parametrize("name", ENHANCERS)
def test_parallel_enhancers_match_pillow(mode: str, name: str) -> None:
    blanket, pillow = random_pair(mode, (521, 509), seed=84)
    actual = getattr(ImageEnhance, name)(blanket)
    expected = getattr(PILEnhance, name)(pillow)
    assert_pillow_equal(actual.degenerate, expected.degenerate, tolerance=3)
    assert_pillow_equal(actual.enhance(1.75), expected.enhance(1.75), tolerance=3)


@pytest.mark.parametrize("name", ENHANCERS)
def test_enhance_returns_fresh_image_with_source_metadata(name: str) -> None:
    blanket, pillow = random_pair("RGBA", seed=84)
    blanket.info["custom"] = pillow.info["custom"] = "retained"
    actual = getattr(ImageEnhance, name)(blanket).enhance(1)
    expected = getattr(PILEnhance, name)(pillow).enhance(1)
    assert_pillow_equal(actual, expected, tolerance=3)
    assert actual is not blanket
    assert actual.info == blanket.info
    assert actual.info is not blanket.info


@pytest.mark.parametrize("name", ENHANCERS)
def test_enhance_preserves_metadata_edits_after_construction(name: str) -> None:
    image = Image.new("RGB", (3, 3), (40, 80, 120))
    enhancer = getattr(ImageEnhance, name)(image)
    image.getexif()[305] = "edited"
    image.info["custom"] = "edited"
    result = enhancer.enhance(1.5)
    assert result.getexif()[305] == "edited"
    assert result.info["custom"] == "edited"
    result.getexif()[305] = "result"
    assert image.getexif()[305] == "edited"


@pytest.mark.parametrize("mode", ["L", "LA", "RGB", "RGBA", "CMYK"])
@pytest.mark.parametrize("size", [(0, 0), (16385, 1), (521, 509)])
def test_blend_initializes_output_across_vector_and_parallel_boundaries(mode: str, size: tuple[int, int]) -> None:
    first, reference = random_pair(mode, size, seed=84)
    raw = first.tobytes()
    reversed_raw = raw[::-1]
    second, second_reference = image_pair(mode, size, reversed_raw)
    actual = Image.blend(first, second, 0.5)
    assert_image_properties(actual, pixels=PILImage.blend(reference, second_reference, 0.5).tobytes(), mode=mode, size=size, bit_depth=8)
    assert first.tobytes() == raw
    assert second.tobytes() == reversed_raw
