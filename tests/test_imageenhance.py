"""Pillow 13.0.0 contracts and Blanket regressions; see PILLOW_TESTS.md."""

from __future__ import annotations

import inspect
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


@pytest.mark.parametrize("width", [64, 255, 256, 512])
def test_auto_preserves_smooth_illumination_ramp(width):
    ramp = bytes(round(255 * i / (width - 1)) for i in range(width))
    image = Image.frombytes("L", (width, 64), ramp * 64)
    assert ImageEnhance.auto(image).tobytes() == image.tobytes()


def test_auto_balances_mixed_light_across_photo():
    photo = hopper("RGB")
    reference = photo.tobytes()
    width = photo.width
    raw = bytes(round(0.48 * v) + (132 if i // 3 % width >= width // 2 else 0) for i, v in enumerate(reference))
    image = Image.frombytes("RGB", photo.size, raw)
    restored = ImageEnhance.auto(image)
    for left in (0, width // 2):
        box = (left, 0, left + width // 2, photo.height)
        expected = photo.crop(box).tobytes()
        before = image.crop(box).tobytes()
        after = restored.crop(box).tobytes()
        error = sum((a - b) ** 2 for a, b in zip(after, expected, strict=True))
        assert error < 0.75 * sum((a - b) ** 2 for a, b in zip(before, expected, strict=True))


def test_auto_reopens_compressed_shadows():
    photo = hopper("RGB")
    reference = photo.tobytes()
    raw = bytes(round(255 * (v / 255) ** 1.8) for v in reference)
    after = ImageEnhance.auto(Image.frombytes("RGB", photo.size, raw)).tobytes()
    error = sum(abs(a - b) for a, b in zip(after, reference, strict=True))
    assert error < sum(abs(a - b) for a, b in zip(raw, reference, strict=True)) / 2


@pytest.mark.parametrize("cast", [0.14, -0.14])
def test_auto_uses_edge_colors_for_strong_casts(cast):
    rng = Random(42)
    levels = [rng.randrange(36, 224) for _ in range(96 * 64)]
    raw = bytes(round(v * scale) for v in levels for scale in (1 + cast, 1, 1 - cast))
    after = ImageEnhance.auto(Image.frombytes("RGB", (96, 64), raw)).tobytes()

    def imbalance(data: bytes) -> int:
        return sum(abs(r - b) for r, b in zip(data[::3], data[2::3], strict=True))

    assert imbalance(after) < 0.65 * imbalance(raw)


def test_auto_smooths_noisy_shadows_while_enhancing_clean_detail():
    rng = Random(7)
    raw = bytes(rng.randrange(24, 41) if x < 24 else 169 + 12 * ((x // 4) % 2) for _ in range(64) for x in range(96))
    image = Image.frombytes("L", (96, 64), raw)
    result = ImageEnhance.auto(image)
    shade = (3, 3, 21, 61)
    stripes = (32, 3, 91, 61)
    assert pstdev(result.crop(shade).tobytes()) < 0.9 * pstdev(image.crop(shade).tobytes())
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
    for box in [(4, 4, 32, 60), (32, 4, 60, 60)]:
        before = image.crop(box).tobytes()[::3]
        after = result.crop(box).tobytes()[::3]
        assert pstdev(after) < 0.65 * pstdev(before)
        assert abs(sum(after) - sum(before)) < len(before)


def test_auto_enhances_broad_texture_without_ringing_at_hard_edges():
    stripe = bytes([110] * 8 + [125] * 8 + [220] * 16 + [35] * 16) * 2
    row = ImageEnhance.auto(Image.frombytes("L", (96, 1), stripe)).tobytes()
    field = ImageEnhance.auto(Image.frombytes("L", (96, 64), stripe * 64)).tobytes()
    middle = field[32 * 96 : 33 * 96]
    assert middle[58] - middle[53] > row[58] - row[53]
    assert middle[16:48] == row[16:48]


def test_auto_backlit_tones_preserve_endpoints():
    raw = bytes((0, 10, 20, 30, 225, 235, 245, 255))
    out = ImageEnhance.auto(Image.frombytes("L", (8, 1), raw)).tobytes()
    assert out[0] == 0 and out[-1] == 255
    assert out[2] > 20 and out[5] < 235
    assert sorted(set(out)) == list(out)


@pytest.mark.parametrize("mid", [(110, 100, 90), (90, 100, 110), (100, 110, 100)])
def test_auto_consistent_cast_across_midtones_and_highlights(mid):
    bright = tuple(2 * value for value in mid)
    image = Image.frombytes("RGB", (3, 1), bytes((*mid, *bright, 128, 128, 128)))
    result = ImageEnhance.auto(image).tobytes()
    for before, after in ((mid, result[:3]), (bright, result[3:6])):
        assert max(after) - min(after) < max(before) - min(before)
    assert len(set(result[6:])) == 1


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
        if low == 120:
            assert field[66] - field[65] > row[2] - row[1]
        else:
            assert field == row * 64


def test_auto_vibrance_strength_and_metadata():
    raw = bytes((70, 60, 50, 128, 128, 128, 185, 175, 165))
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


def test_auto_parallel_matches_repeated_small_image():
    raw = bytes((31, 63, 91, 255, 61, 74, 104, 255, 112, 124, 141, 255, 0, 0, 0, 0))
    small = Image.frombytes("RGBA", (4, 1), raw)
    repeats = 512 * 512 // 4
    large = Image.frombytes("RGBA", (512, 512), raw * repeats)
    assert ImageEnhance.auto(large).tobytes() == ImageEnhance.auto(small).tobytes() * repeats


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
