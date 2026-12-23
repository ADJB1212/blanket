from __future__ import annotations

from dataclasses import FrozenInstanceError
from io import BytesIO

import numpy as np
import pytest
from helpers import assert_raises, image_buffer
from PIL import Image as PillowImage

from blanket import Image, ImageHash, ImageMetrics

HASHERS = [ImageHash.average_hash, ImageHash.dhash, ImageHash.phash]


def bit_value(bits: np.ndarray) -> int:
    return int("".join("1" if bit else "0" for bit in bits.flat), 2)


@pytest.mark.parametrize("size", [8, 9, 16])
@pytest.mark.parametrize("algorithm,factor", [("average", 1), ("difference", 1), ("perceptual", 1), ("perceptual", 2)])
def test_hashes_match_independent_reference(size: int, algorithm: str, factor: int) -> None:
    width, height = (size + 1, size) if algorithm == "difference" else (size * factor, size * factor) if algorithm == "perceptual" else (size, size)
    pixels = np.random.default_rng(42).integers(0, 256, (height, width), dtype=np.uint8)
    image = Image.frombytes("L", (width, height), pixels.tobytes())
    if algorithm == "average":
        expected = pixels > pixels.mean()
        actual = ImageHash.average_hash(image, size)
    elif algorithm == "difference":
        expected = pixels[:, 1:] > pixels[:, :-1]
        actual = ImageHash.dhash(image, size)
    else:
        basis = np.cos(np.pi * np.arange(size)[:, None] * (2 * np.arange(width) + 1) / (2 * width))
        coefficients = basis @ pixels.astype(float) @ basis.T
        expected = coefficients > np.median(coefficients)
        actual = ImageHash.phash(image, size, factor)
    assert actual.value == bit_value(expected)
    assert len(actual) == size**2
    assert ImageHash.hex_to_hash(str(actual)) == actual


@pytest.mark.parametrize("hasher", HASHERS)
@pytest.mark.parametrize("value", [0, 1, 127, 255])
def test_constant_hashes_and_ties(hasher, value: int) -> None:
    image = Image.new("L", (33, 27), value)
    expected = 1 << 63 if hasher is ImageHash.phash and value else 0
    assert hasher(image).value == expected


@pytest.mark.parametrize("hasher", HASHERS)
def test_grayscale_resize_matches_pillow_preprocessing(hasher) -> None:
    pixels = np.random.default_rng(12).integers(0, 256, (39, 43, 3), dtype=np.uint8)
    source = Image.frombytes("RGB", (43, 39), pixels.tobytes())
    pillow = PillowImage.frombytes("RGB", source.size, pixels.tobytes()).convert("L")
    size = (9, 8) if hasher is ImageHash.dhash else (32, 32) if hasher is ImageHash.phash else (8, 8)
    thumbnail = pillow.resize(size, PillowImage.Resampling.LANCZOS)
    assert hasher(source) == hasher(Image.frombytes("L", size, thumbnail.tobytes()))


@pytest.mark.parametrize("hasher", HASHERS)
def test_uniform_brightness_shift_preserves_visual_fingerprint(hasher) -> None:
    pixels = np.random.default_rng(8).integers(32, 96, (48, 64), dtype=np.uint8)
    source = Image.frombytes("L", (64, 48), pixels.tobytes())
    brighter = Image.frombytes("L", (64, 48), (pixels + 40).tobytes())
    assert source.tobytes() != brighter.tobytes()
    assert hasher(source) - hasher(brighter) == 0


@pytest.mark.parametrize("hasher", HASHERS)
def test_alpha_is_discarded(hasher) -> None:
    pixels = np.random.default_rng(9).integers(0, 256, (19, 23, 4), dtype=np.uint8)
    transparent = Image.frombytes("RGBA", (23, 19), pixels.tobytes())
    pixels[:, :, 3] = 255
    opaque = Image.frombytes("RGBA", (23, 19), pixels.tobytes())
    assert hasher(transparent) == hasher(opaque)


@pytest.mark.parametrize(
    "hasher,mode",
    [(ImageHash.average_hash, mode) for mode in ("1", "L", "LA", "P", "PA", "RGB", "RGBA", "HSV", "CMYK", "YCbCr", "LAB", "I", "F", "I;16", "I;16L", "I;16B")]
    + [(hasher, mode) for hasher in (ImageHash.dhash, ImageHash.phash) for mode in ("L", "RGBA", "I;16B")],
)
def test_modes_use_explicit_eight_bit_grayscale(hasher, mode: str) -> None:
    source = Image.frombytes("RGB", (17, 13), bytes((i * 37 + i // 7) % 256 for i in range(17 * 13 * 3))).convert(mode)
    before = source.tobytes()
    assert hasher(source) == hasher(source.convert("L", bit_depth=8))
    assert source.tobytes() == before


@pytest.mark.parametrize("hasher", HASHERS)
@pytest.mark.parametrize("mode", ["RGB;F", "RGBA;F"])
def test_spatial_hashes_accept_float_color(hasher, mode: str) -> None:
    raw = bytes((i * 37 + i // 7) % 256 for i in range(17 * 13 * 3))
    source = Image.frombytes("RGB", (17, 13), raw).convert(mode)
    before = source.tobytes()
    assert hasher(source) == hasher(source.convert("RGB", bit_depth=8))
    assert source.tobytes() == before


@pytest.mark.parametrize("depth", [10, 12, 16])
@pytest.mark.parametrize("hasher", HASHERS)
def test_high_depth_is_normalized_to_eight_bits(hasher, depth: int) -> None:
    image = Image.frombytes("RGB", (17, 13), bytes(i % 256 for i in range(17 * 13 * 3))).convert("RGB", bit_depth=depth)
    assert hasher(image) == hasher(image.convert("L", bit_depth=8))


@pytest.mark.parametrize("hasher", HASHERS)
def test_current_frame_and_source_state(hasher) -> None:
    frames = [Image.new("L", (9, 8), 0), Image.frombytes("L", (9, 8), bytes(range(72)))]
    stream = image_buffer(frames[0], "PNG", save_all=True, append_images=frames[1:])
    image = Image.open(stream)
    image.seek(1)
    image.info["custom"] = "keep"
    before = image.tobytes(), image.info.copy()
    assert hasher(image) == hasher(frames[1])
    assert hasher(image) != hasher(frames[0])
    assert image.tell() == 1
    assert (image.tobytes(), image.info) == before
    image.close()
    assert_raises(ValueError, lambda: hasher(image), match="closed")


@pytest.mark.parametrize("text", ["", "a_b", "+ff", "0x1", "ff\n", "\uff10ff"])
def test_hex_hash_rejects_non_ascii_digits_and_integer_syntax(text):
    with pytest.raises(ValueError, match="hexadecimal digits"):
        ImageHash.hex_to_hash(text, 3)


def test_hash_values_serialization_distance_and_keys() -> None:
    first = ImageHash.ImageHash(0x0102)
    second = ImageHash.hex_to_hash("000000000000010F")
    assert str(first) == "0000000000000102"
    assert first - second == second - first == 3
    assert first - first == 0
    assert {first: "found"}[ImageHash.hex_to_hash(str(first))] == "found"
    assert first != 0x0102
    assert first != ImageHash.ImageHash(first.value, 9)
    with pytest.raises(FrozenInstanceError):
        first.value = 0
    with pytest.raises(ValueError, match="sizes"):
        _ = first - ImageHash.ImageHash(0, 9)
    with pytest.raises(TypeError):
        _ = first - 1
    assert str(ImageHash.ImageHash(1 << 8, 3)) == "100"
    assert ImageHash.hex_to_hash("100", 3) == ImageHash.ImageHash(256, 3)


@pytest.mark.parametrize("hash_size", [2, 8, 9, 64])
def test_nearest_neighbors_are_ranked_stably_and_keep_duplicates(hash_size: int) -> None:
    high_bit = 1 << (hash_size**2 - 1)
    query = ImageHash.ImageHash(high_bit, hash_size)
    hashes = [ImageHash.ImageHash(value, hash_size) for value in (0, high_bit | 3, high_bit, high_bit | 1, high_bit)]

    assert ImageHash.nearest_neighbors(query, iter(hashes), 1) == [(2, 0), (4, 0), (0, 1), (3, 1)]
    assert ImageHash.nearest_neighbors(query, hashes, 0) == [(2, 0), (4, 0)]
    assert ImageHash.nearest_neighbors(query, hashes, 1 << 100) == [(2, 0), (4, 0), (0, 1), (3, 1), (1, 2)]
    assert ImageHash.nearest_neighbors(query, hashes[:2], 0) == []
    assert ImageHash.nearest_neighbors(query, [], 1) == []


@pytest.mark.parametrize("count", [255, 256, 257, 2048])
@pytest.mark.parametrize("radius", [0, 17, 64])
def test_word_search_orders_distances_and_ties(count, radius):
    values = [(1 << (i * 19 % 65)) - 1 for i in range(count)]
    expected = sorted(((i, value.bit_count()) for i, value in enumerate(values) if value.bit_count() <= radius), key=lambda item: item[1])
    assert ImageHash.nearest_neighbors(ImageHash.ImageHash(0), map(ImageHash.ImageHash, values), radius) == expected


def test_search_preserves_full_word_values_and_byte_order():
    values = [0, 1 << 63, 1, (1 << 64) - 1, 1 << 63]
    hashes = [ImageHash.ImageHash(value) for value in values]
    assert ImageHash.nearest_neighbors(hashes[1], iter(hashes), 1) == [(1, 0), (4, 0), (0, 1)]
    assert ImageHash.group_hashes(iter(hashes), 0) == [[0], [1, 4], [2], [3]]


def test_group_hashes_connects_transitive_matches_in_input_order() -> None:
    hashes = [ImageHash.ImageHash(value, 2) for value in (0b0000, 0b1100, 0b0011, 0b0010, 0b1100, 0b0000, 0b1001)]

    assert hashes[0] - hashes[2] == 2
    assert ImageHash.group_hashes(iter(hashes), 1) == [[0, 2, 3, 5], [1, 4], [6]]
    assert ImageHash.group_hashes(hashes, 0) == [[0, 5], [1, 4], [2], [3], [6]]
    assert ImageHash.group_hashes(hashes, 4) == [[0, 1, 2, 3, 4, 5, 6]]
    assert ImageHash.group_hashes([], 1) == []


def test_cluster_images_retains_each_yielded_raster():
    def sources():
        image = Image.new("L", (32, 32), 0)
        yield image
        image.paste(255, (0, 0, 32, 32))
        yield image

    assert ImageHash.cluster_images(sources(), 64) == [[0], [1]]


def test_cluster_images_uses_one_mapped_snapshot(monkeypatch):
    from blanket._buffer import BufferMap

    raw = bytearray([40] * 1024)
    image = Image.frombuffer("L", (32, 32), raw)
    reference = Image.new("L", image.size, 40)
    snapshot = BufferMap.snapshot
    calls = []

    def read(mapping, palette):
        result = snapshot(mapping, palette)
        calls.append(mapping.mode)
        raw[:] = bytes([200] * 1024)
        return result

    monkeypatch.setattr(BufferMap, "snapshot", read)
    assert ImageHash.cluster_images([image, reference]) == [[0, 1]]
    assert calls == ["L"]
    assert image.getpixel((0, 0)) == 200


def test_cluster_images_verifies_collision_and_groups_transitive_matches() -> None:
    a, bridge, b, unrelated = (Image.new("RGB", (32, 24), (value,) * 3) for value in (80, 100, 120, 230))
    other_size = Image.new("RGB", (24, 32), (80,) * 3)
    assert ImageHash.phash(a) == ImageHash.phash(unrelated)
    assert ImageMetrics.ssim(a, b) < 0.95
    assert ImageHash.cluster_images(iter([a, unrelated, b, other_size, bridge, a]), 0) == [[0, 2, 4, 5], [1], [3]]


def test_cluster_images_requires_both_inclusive_thresholds() -> None:
    black, white = (Image.new("L", (32, 24), value) for value in (0, 255))
    floor = ImageMetrics.ssim(black, white)
    assert ImageHash.phash(black) - ImageHash.phash(white) == 1
    assert ImageHash.cluster_images([black, white], 0, min_score=floor) == [[0], [1]]
    assert ImageHash.cluster_images([black, white], 1, min_score=floor) == [[0, 1]]
    assert ImageHash.cluster_images([black, white], 1, min_score=floor + 1e-6) == [[0], [1]]
    assert ImageHash.cluster_images([black, white], 1 << 100, min_score=floor) == [[0, 1]]


def test_cluster_images_ssimulacra2_is_symmetric() -> None:
    raw = np.random.default_rng(8).integers(32, 192, (24, 32), dtype=np.uint8)
    a, b = Image.fromarray(raw), Image.fromarray(raw + 25)
    low, high = sorted((ImageMetrics.ssimulacra2(a, b), ImageMetrics.ssimulacra2(b, a)))
    assert low < high
    for images in ([a, b], [b, a]):
        assert ImageHash.cluster_images(images, 64, metric="ssimulacra2", min_score=low) == [[0, 1]]
        assert ImageHash.cluster_images(images, 64, metric="ssimulacra2", min_score=(low + high) / 2) == [[0], [1]]
    assert ImageHash.cluster_images([a, a], metric="ssimulacra2") == [[0, 1]]


def test_cluster_images_scores_original_high_depth_samples() -> None:
    a, b = (Image.new("I;16", (32, 24), value) for value in (256, 257))
    assert a.convert("L", bit_depth=8).tobytes() == b.convert("L", bit_depth=8).tobytes()
    assert ImageHash.cluster_images([a, b], 0, min_score=1) == [[0], [1]]


def test_cluster_images_uses_current_frame() -> None:
    frames = [Image.new("L", (24, 24), value) for value in (80, 230)]
    stream = image_buffer(frames[0], "PNG", save_all=True, append_images=frames[1:])
    with Image.open(stream) as image:
        image.seek(1)
        image.info["custom"] = "keep"
        before = image.tobytes(), image.info.copy()
        assert ImageHash.cluster_images([image, *frames], 0) == [[0, 2], [1]]
        assert image.tell() == 1
        assert (image.tobytes(), image.info) == before
    image.close()
    with pytest.raises(ValueError, match="closed"):
        ImageHash.cluster_images([image])


@pytest.mark.parametrize(
    "options,error,match",
    [
        ({"max_distance": -1}, ValueError, "max_distance"),
        ({"max_distance": True}, TypeError, "max_distance"),
        ({"metric": 1}, TypeError, "metric"),
        ({"metric": "ms_ssim"}, ValueError, "metric"),
        ({"min_score": True}, TypeError, "min_score"),
        ({"min_score": float("nan")}, ValueError, "finite"),
        ({"min_score": float("inf")}, ValueError, "finite"),
        ({"min_score": 1.01}, ValueError, "min_score"),
        ({"metric": "ssimulacra2", "min_score": 101}, ValueError, "min_score"),
    ],
)
def test_cluster_images_rejects_invalid_options(options, error, match) -> None:
    with pytest.raises(error, match=match):
        ImageHash.cluster_images([], **options)


def test_cluster_images_validates_inputs() -> None:
    tiny = Image.new("RGB", (8, 8))
    assert ImageHash.cluster_images([]) == []
    assert ImageHash.cluster_images([tiny], metric="ssimulacra2") == [[0]]
    with pytest.raises(ValueError, match="11x11"):
        ImageHash.cluster_images([tiny])
    with pytest.raises(ValueError, match="empty"):
        ImageHash.cluster_images([Image.new("L", (0, 24))])
    with pytest.raises(ValueError, match="convert explicitly"):
        ImageHash.cluster_images([Image.new("P", (24, 24))])
    with pytest.raises(TypeError, match="Blanket Image"):
        ImageHash.cluster_images([None])


def test_group_hashes_large_radius_one_search() -> None:
    # Tripled bits place unrelated hashes at least three bits apart.
    values = [value | (value << 16) | (value << 32) for value in range(1, 301)]
    values.extend((0, 1 << 63, (1 << 63) | (1 << 62), 0))
    hashes = [ImageHash.ImageHash(value) for value in values]
    assert ImageHash.group_hashes(hashes, 1) == [[i] for i in range(300)] + [[300, 301, 302, 303]]


@pytest.mark.parametrize("radius", [1, 2, 3, 4, 5, 6, 7, 8])
@pytest.mark.parametrize("mask_bits", [(1 << 64) - 1, 0x5555555555555555, 0xFFFFFFFF00000000])
def test_group_word_index_matches_exhaustive_components(radius, mask_bits):
    values = [int(v) for v in np.random.default_rng(77).bit_generator.random_raw(300)]
    mask = (1 << radius) - 1
    values += [values[4], values[0] ^ mask, values[0] ^ mask ^ (mask << 32), values[3] ^ (mask << (64 - radius))]
    values += list(range(65))
    values = [value & mask_bits for value in values]
    groups = list(range(len(values)))
    for i, value in enumerate(values):
        for j in range(i):
            if (value ^ values[j]).bit_count() <= radius and groups[i] != groups[j]:
                old, new = groups[i], groups[j]
                groups = [new if group == old else group for group in groups]
    expected = [[i for i, group in enumerate(groups) if group == key] for key in dict.fromkeys(groups)]
    assert ImageHash.group_hashes(map(ImageHash.ImageHash, values), radius) == expected


def test_group_hashes_full_radius_still_validates_input():
    hashes = [ImageHash.ImageHash(value) for value in (0, (1 << 64) - 1, 0)]
    assert ImageHash.group_hashes(iter(hashes), 64) == [[0, 1, 2]]
    with pytest.raises(ValueError, match="sizes"):
        ImageHash.group_hashes([*hashes, ImageHash.ImageHash(0, 9)], 1 << 100)


@pytest.mark.parametrize("radius", [1, 4])
def test_shared_hash_prefix_with_one_outlier(radius):
    values = [i << 32 for i in range(512)] + [(1 << 64) - 1, 0, 1 << 63]
    assert ImageHash.group_hashes(map(ImageHash.ImageHash, values), radius) == [[*range(512), 513, 514], [512]]


@pytest.mark.parametrize("size", [9, 64])
def test_wide_hash_radius_scans_keep_word_and_tail_matches(size: int) -> None:
    high_bit = 1 << (size**2 - 1)
    hashes = [ImageHash.ImageHash(value, size) for value in (0, high_bit, high_bit | 3, 255, 0)]
    assert ImageHash.nearest_neighbors(hashes[0], hashes, 2) == [(0, 0), (4, 0), (1, 1)]
    assert ImageHash.group_hashes(hashes, 2) == [[0, 1, 2, 4], [3]]


@pytest.mark.parametrize("max_distance,error", [(-1, ValueError), (True, TypeError), (1.0, TypeError)])
def test_hash_search_rejects_invalid_radii(max_distance, error) -> None:
    with pytest.raises(error, match="max_distance"):
        ImageHash.nearest_neighbors(ImageHash.ImageHash(0), [], max_distance)
    with pytest.raises(error, match="max_distance"):
        ImageHash.group_hashes([], max_distance)


def test_hash_search_rejects_invalid_hashes() -> None:
    query = ImageHash.ImageHash(0)
    with pytest.raises(TypeError, match="query"):
        ImageHash.nearest_neighbors(0, [], 0)
    with pytest.raises(TypeError, match="hashes"):
        ImageHash.nearest_neighbors(query, [query, 0], 0)
    with pytest.raises(TypeError, match="hashes"):
        ImageHash.group_hashes([query, 0], 0)

    mixed_sizes = [query, ImageHash.ImageHash(0, 9)]
    with pytest.raises(ValueError, match="sizes"):
        ImageHash.nearest_neighbors(query, mixed_sizes, 0)
    with pytest.raises(ValueError, match="sizes"):
        ImageHash.group_hashes(mixed_sizes, 0)


@pytest.mark.parametrize("text", ["", "xyz", " 00", "+00", "0x00", "0_0", "00000", "fff"])
def test_invalid_hex(text: str) -> None:
    assert_raises(ValueError, lambda: ImageHash.hex_to_hash(text))


@pytest.mark.parametrize("size", [0, 1, -1, 65, True, 8.0, "8"])
@pytest.mark.parametrize("hasher", HASHERS)
def test_invalid_hash_sizes(hasher, size) -> None:
    with pytest.raises(TypeError if isinstance(size, (bool, float, str)) else ValueError):
        hasher(Image.new("L", (2, 2)), size)


@pytest.mark.parametrize("factor", [0, -1, 33, True, 1.5, "4"])
def test_invalid_phash_factor(factor) -> None:
    with pytest.raises(TypeError if isinstance(factor, (bool, float, str)) else ValueError):
        ImageHash.phash(Image.new("L", (2, 2)), highfreq_factor=factor)


@pytest.mark.parametrize("value", [-1, 1 << 64, True, 1.5])
def test_invalid_hash_value(value) -> None:
    with pytest.raises(TypeError if isinstance(value, (bool, float)) else ValueError):
        ImageHash.ImageHash(value)


@pytest.mark.parametrize("hasher", HASHERS)
def test_empty_images_and_wrong_types(hasher) -> None:
    assert_raises(ValueError, lambda: hasher(Image.new("L", (0, 2))), match="empty")
    assert_raises(TypeError, lambda: hasher(None), match="Blanket Image")
