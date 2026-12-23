from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import FrozenInstanceError
from random import getstate

import pytest
from helpers import assert_pixels_equal

from blanket import Image, ImageBatch, ImageEnhance, ImageOps


@pytest.mark.parametrize("matrix", [(1, 0, float("inf"), 0, 1, 0), (1, float("nan"), 0, 0, 1, 0), (1e-320, 0, 0, 0, 1e-320, 0)])
def test_affine_replay_rejects_nonfinite_inverse(matrix):
    step = ImageBatch.AffineReplay(matrix, Image.Resampling.NEAREST, None)
    replay = ImageBatch.AugmentationReplay((2, 2), (2, 2), (step,))
    for count in (1, 64):
        with pytest.raises(ValueError, match="cannot be inverted"):
            replay.transform_keypoints([(1, 1)] * count)


def test_replay_list_pairs_at_native_threshold():
    step = ImageBatch.CropReplay((1, 1, 3, 3), (4, 4), Image.Resampling.NEAREST)
    replay = ImageBatch.AugmentationReplay((4, 4), (4, 4), (step,))
    for count in (63, 64):
        assert replay.transform_keypoints([[2, 2]] * count) == [(2, 2)] * count


def test_seeded_augmentations_compose_across_workers_and_calls(tmp_path):
    size = (32, 24)
    raw = bytes((offset * 37 + offset // 7) % 256 for offset in range(size[0] * size[1] * 3))
    source = Image.frombytes("RGB", size, raw)
    path = tmp_path / "source.png"
    source.save(path)
    steps = [
        ImageBatch.RandomResizedCrop((19, 17)),
        ImageBatch.RandomAffine(20, translate=(0.1, 0.2), scale=(0.8, 1.2), shear=10),
        ImageBatch.ColorJitter(brightness=0.3, contrast=0.2, saturation=0.4, hue=0.1),
        ImageBatch.RandomErase(probability=1),
        ImageOps.flip,
    ]
    pipeline = ImageBatch.Pipeline(steps, seed=43)
    inputs = [source, path] * 4
    random_state = getstate()
    serial = [result.tobytes() for result in pipeline.map(inputs, max_workers=1)]
    with closing(pipeline.iter(iter(inputs), max_workers=4)) as results:
        assert [result.tobytes() for result in results] == serial
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(pipeline.map, inputs, max_workers=2) for _ in range(2)]
        for future in futures:
            assert [result.tobytes() for result in future.result()] == serial
    assert pipeline(source).tobytes() == serial[0]
    assert ImageBatch.Pipeline(steps, seed=44)(source).tobytes() != serial[0]
    assert len(set(serial)) == len(inputs)
    assert getstate() == random_state
    assert source.tobytes() == raw


def test_resized_crop_falls_back_to_center_and_keeps_wide_samples():
    source = Image.frombytes("L", (8, 4), b"".join((i * 13).to_bytes(2, "little") for i in range(32)), bit_depth=10)
    step = ImageBatch.RandomResizedCrop((3, 3), scale=(1, 1), ratio=(1, 1))
    result = step(source, seed=3)
    assert result.bit_depth == 10
    assert_pixels_equal(result, source.resize((3, 3), Image.Resampling.BILINEAR, box=(2, 0, 6, 4)))


def test_affine_rotates_about_center_and_fills_exterior():
    source = Image.new("L", (5, 5), 40)
    source.putpixel((4, 2), 200)
    rotate = ImageBatch.RandomAffine((90, 90), resample=Image.Resampling.NEAREST)
    assert_pixels_equal(rotate(source, seed=7), source.transpose(Image.Transpose.ROTATE_90))

    shrink = ImageBatch.RandomAffine(scale=(0.5, 0.5), resample=Image.Resampling.NEAREST, fill=93)
    result = shrink(source, seed=3)
    assert result.getpixel((0, 0)) == 93
    assert result.getpixel((2, 2)) == 40


@pytest.mark.parametrize(("parameter", "enhancer"), [("brightness", ImageEnhance.Brightness), ("contrast", ImageEnhance.Contrast), ("saturation", ImageEnhance.Color)])
def test_fixed_color_factors_match_native_enhancement(parameter, enhancer):
    source = Image.frombytes("RGBA", (7, 5), bytes(offset * 17 % 256 for offset in range(7 * 5 * 4)))
    result = ImageBatch.ColorJitter(**{parameter: (0.4, 0.4)})(source, seed=4)
    assert_pixels_equal(result, enhancer(source).enhance(0.4))
    assert result.getchannel("A").tobytes() == source.getchannel("A").tobytes()


def test_hue_wraps_and_preserves_alpha_and_color_keys():
    step = ImageBatch.ColorJitter(hue=(-0.5, -0.5))
    source = Image.new("RGBA", (7, 5), (255, 0, 0, 7))
    result = step(source, seed=4)
    r, g, b, a = result.getpixel((0, 0))
    assert (r, a) == (0, 7)
    assert min(g, b) >= 250
    keyed = Image.new("RGB", (2, 2), (255, 0, 0))
    keyed.info["transparency"] = (255, 0, 0)
    result = step(keyed, seed=4)
    assert result.info["transparency"] == result.getpixel((0, 0))
    gray = Image.new("L", (2, 2), 80)
    assert_pixels_equal(step(gray, seed=4), gray)


def test_erase_fills_an_exact_rectangle_and_preserves_source():
    raw = (1200).to_bytes(2, "little") * 3 * 8 * 8
    source = Image.frombytes("RGB", (8, 8), raw, bit_depth=12)
    result = ImageBatch.RandomErase(probability=1, scale=(0.25, 0.25), ratio=(1, 1), fill=(0, 100, 3100))(source, seed=8)
    assert result.bit_depth == 12
    changed = {(x, y) for x in range(8) for y in range(8) if result.getpixel((x, y)) == (0, 100, 3100)}
    left, top = min(x for x, _ in changed), min(y for _, y in changed)
    assert changed == {(x, y) for x in range(left, left + 4) for y in range(top, top + 4)}
    assert source.tobytes() == raw


@pytest.mark.parametrize("step", [ImageBatch.RandomAffine(), ImageBatch.ColorJitter(), ImageBatch.RandomErase(probability=0), ImageBatch.RandomErase(probability=1, scale=(1, 1), ratio=(2, 2))])
def test_noop_keeps_source_pixels_and_returns_independent_image(step):
    source = Image.new("L", (4, 4), 10)
    result = step(source, seed=11)
    assert_pixels_equal(result, source)
    result.putpixel((0, 0), 255)
    assert source.getpixel((0, 0)) == 10


@pytest.mark.parametrize(
    ("step", "kwargs", "match"),
    [
        (ImageBatch.RandomResizedCrop, {"size": (0, 4)}, "size"),
        (ImageBatch.RandomResizedCrop, {"size": (4, 4), "scale": (0.2, 1.1)}, "scale"),
        (ImageBatch.RandomAffine, {"translate": (0.5, 1.1)}, "translate"),
        (ImageBatch.RandomAffine, {"shear": 90}, "shear"),
        (ImageBatch.RandomAffine, {"resample": Image.Resampling.LANCZOS}, "resample|supports"),
        (ImageBatch.ColorJitter, {"hue": 0.6}, "hue"),
        (ImageBatch.ColorJitter, {"contrast": float("nan")}, "contrast"),
        (ImageBatch.RandomErase, {"ratio": (2, 1)}, "ratio"),
        (ImageBatch.RandomErase, {"probability": -1}, "probability"),
    ],
)
def test_invalid_configuration_is_rejected_at_construction(step, kwargs, match):
    with pytest.raises(ValueError, match=match):
        step(**kwargs)


def test_configuration_is_immutable():
    scale = [0.2, 0.8]
    step = ImageBatch.RandomResizedCrop((4, 4), scale=scale)
    scale[0] = 0.4
    assert step.scale == (0.2, 0.8)
    with pytest.raises(FrozenInstanceError):
        step.scale = (0.5, 0.7)
