from __future__ import annotations

from contextlib import closing
from dataclasses import FrozenInstanceError
from functools import partial
from gc import collect
from threading import Barrier, Event, current_thread
from weakref import ref

import pytest
from helpers import assert_pixels_equal, image_buffer
from PIL import Image as PillowImage

from blanket import Image, ImageBatch, ImageOps


@pytest.mark.parametrize("mode", ["L", "RGB"])
def test_processing_plan_fuses_tone_and_point_in_order(mode, monkeypatch):
    from blanket import _processing_plan

    channels = Image.getmodebands(mode)
    raw = bytes((sample + 47 * band) % 256 for sample in range(513) for band in range(channels))
    source = Image.frombytes(mode, (513, 1), raw)
    source.info.update(transparency=source.getpixel((73, 0)), labels=["source"])
    source.getexif()[274] = 6
    first = [sample / 2 + 0.5 - 11 * band for band in range(channels) for sample in range(256)]
    last = [(sample - 25) * 3.5 + 41 * band for band in range(channels) for sample in range(256)]
    expected = ImageOps.posterize(ImageOps.invert(ImageOps.solarize(source.point(first), 63)), 5).point(last)
    plan = ImageBatch.ProcessingPlan(mode, [("point", {"lut": first}), ("solarize", {"threshold": 63}), ("invert", {}), ("posterize", {"bits": 5}), ("point", {"lut": last})])
    first[:] = [0] * len(first)
    last[:] = [0] * len(last)

    apply = _processing_plan.ops_apply_tone_table
    calls = []

    def count_apply(image, table, key):
        calls.append(len(table))
        return apply(image, table, key)

    monkeypatch.setattr(_processing_plan, "ops_apply_tone_table", count_apply)
    actual = plan.run(source)
    assert calls == [256 * channels]
    assert_pixels_equal(actual, expected)
    assert actual.info == expected.info
    assert actual.getexif()[274] == 6
    actual.info["labels"].append("result")
    assert source.info["labels"] == ["source"]
    assert source.tobytes() == raw


@pytest.mark.parametrize("mode", ["LA", "La", "RGBA", "RGBa", "RGBX", "HSV", "CMYK", "YCbCr", "LAB"])
def test_processing_plan_prepares_shared_lookups_once_and_reuses_them_in_batches(mode):
    calls = []

    def lookup(sample):
        calls.append(sample)
        return sample * 1.5

    plan = ImageBatch.ProcessingPlan(mode, [("point", {"lut": lookup}), ("point", {"lut": lambda sample: 207 - sample})])
    sources = [Image.new("RGB", size, "orange").convert(mode) for size in [(19, 17), (3, 7)]]
    pipeline = ImageBatch.Pipeline([ImageOps.flip, plan])
    results = pipeline.map(sources, max_workers=2)
    assert calls == list(range(256))
    for source, actual in zip(sources, results, strict=True):
        expected = ImageOps.flip(source).point(lambda sample: sample * 1.5).point(lambda sample: 207 - sample)
        assert_pixels_equal(actual, expected)


def test_processing_plan_empty_and_composed_identity_return_independent_images():
    source = Image.new("L", (1, 1), 19)
    source.info["transparency"] = 19
    for operations in ([], [("invert", {}), ("invert", {})]):
        actual = ImageBatch.ProcessingPlan("L", operations).run(source)
        assert actual.info == source.info
        assert_pixels_equal(actual, source)
        actual.putpixel((0, 0), 0)
        assert source.getpixel((0, 0)) == 19


def test_processing_plan_uses_the_selected_lazy_frame():
    with PillowImage.new("L", (3, 2), 40) as first, PillowImage.new("L", (5, 4), 98) as second:
        stream = image_buffer(first, "TIFF", save_all=True, append_images=[second])
    plan = ImageBatch.ProcessingPlan("L", [("invert", {}), ("posterize", {"bits": 5})])
    with Image.open(stream, lazy=True) as source:
        source.seek(1)
        actual = plan.run(source)
        assert source.tell() == 1
        assert_pixels_equal(actual, ImageOps.posterize(ImageOps.invert(source), 5))
        source.seek(0)
        assert actual.size == (5, 4)
        assert actual.getpixel((0, 0)) == 152


def test_processing_plan_validates_controls_and_input():
    with pytest.raises(ValueError, match="plan mode"):
        ImageBatch.ProcessingPlan("F", [])
    with pytest.raises(ValueError, match="plan operation"):
        ImageBatch.ProcessingPlan("RGBA", [("solarize", {})])
    with pytest.raises(ValueError, match="lut entries"):
        ImageBatch.ProcessingPlan("RGB", [("point", {"lut": [0] * 256})])
    with pytest.raises(ValueError, match="NaN"):
        ImageBatch.ProcessingPlan("RGB", [("point", {"lut": lambda _: float("nan")})])
    with pytest.raises(ValueError, match="bits"):
        ImageBatch.ProcessingPlan("L", [("posterize", {"bits": 0})])
    plan = ImageBatch.ProcessingPlan("L", [("invert", {})])
    with pytest.raises(ValueError, match="8-bit L"):
        plan.run(Image.frombytes("L", (1, 1), b"\x00\x00", bit_depth=12))
    with pytest.raises(ValueError, match="8-bit L"):
        plan.run(Image.new("RGB", (1, 1)))
    image = Image.new("L", (1, 1))
    image.close()
    with pytest.raises(ValueError, match="closed image"):
        plan.run(image)


@pytest.mark.parametrize("mode", ["1", "L", "LA", "RGB", "RGBA", "P", "PA", "I", "I;16", "I;16B", "F", "RGB;F", "RGBA;F"])
def test_pipeline_matches_serial_operations(mode):
    source = Image.frombytes("RGB", (17, 13), bytes((offset * 37 + offset // 7) % 256 for offset in range(17 * 13 * 3))).convert(mode)
    pipeline = ImageBatch.Pipeline([partial(ImageOps.crop, border=1), ImageOps.flip])
    expected = ImageOps.flip(ImageOps.crop(source, 1))
    results = pipeline.map([source, source], max_workers=2)
    for result in results:
        assert_pixels_equal(result, expected)


def test_replay_matches_seeded_pipeline_across_workers_and_paths(tmp_path):
    source = Image.frombytes("RGB", (17, 13), bytes(offset % 256 for offset in range(17 * 13 * 3)))
    path = tmp_path / "image.png"
    source.save(path)
    pipeline = ImageBatch.Pipeline(
        [
            ImageBatch.RandomResizedCrop((12, 10), scale=(0.3, 0.7)),
            ImageBatch.RandomAffine(20, translate=(0.2, 0.1), shear=15, scale=(0.75, 1.25)),
            ImageBatch.ColorJitter(brightness=0.5, contrast=0.5, saturation=0.5, hue=0.1),
            ImageBatch.RandomErase(probability=1, scale=(0.15, 0.3)),
        ],
        seed=25,
    )
    inputs = [path, source, source, path]
    baseline = pipeline.map(inputs, max_workers=1)
    serial = pipeline.map_with_replay(inputs, max_workers=1)
    parallel = pipeline.map_with_replay(inputs, max_workers=3)
    for expected, (_, serial_replay), (actual, replay) in zip(baseline, serial, parallel, strict=True):
        assert replay == serial_replay
        assert replay.source_size == source.size and replay.output_size == (12, 10)
        assert isinstance(replay.steps[0], ImageBatch.CropReplay)
        assert isinstance(replay.steps[1], ImageBatch.AffineReplay)
        assert {name for name, _ in replay.steps[2].adjustments} == {"brightness", "contrast", "saturation", "hue"}
        assert replay.steps[3].box is not None
        assert_pixels_equal(actual, expected)
        assert_pixels_equal(replay.apply(source), expected)
    first, first_replay = pipeline.apply_with_replay(source)
    assert first_replay == serial[0][1]
    assert_pixels_equal(first, baseline[0])


def test_replay_geometry_aligns_points_boxes_and_label_masks():
    nearest = Image.Resampling.NEAREST
    mask = Image.new("L", (3, 3))
    mask.putpixel((0, 0), 7)
    pipeline = ImageBatch.Pipeline([ImageBatch.RandomResizedCrop((6, 6), scale=(1, 1), ratio=(1, 1), resample=nearest), ImageBatch.RandomAffine((90, 90), resample=nearest)], seed=8)
    image, replay = pipeline.apply_with_replay(mask)
    assert replay.steps[0].box == (0, 0, 3, 3)
    assert replay.transform_keypoints([(0.5, 0.5)])[0] == pytest.approx((1, 5))
    assert replay.transform_boxes([(0, 0, 1, 1)])[0] == pytest.approx((0, 4, 2, 6))
    result = replay.transform_mask(mask)
    assert_pixels_equal(result, image)
    assert result.getbbox() == (0, 4, 2, 6)
    assert set(result.tobytes()) == {0, 7}
    with pytest.raises(ValueError, match="source size"):
        replay.transform_mask(Image.new("L", (1, 1)))


def test_replay_encloses_boxes_after_all_affines_and_can_erase_mask_labels():
    source = Image.new("L", (10, 10), 7)
    pipeline = ImageBatch.Pipeline([ImageBatch.RandomAffine((45, 45)), ImageBatch.RandomAffine((-45, -45)), ImageBatch.RandomErase(probability=1, scale=(1, 1), ratio=(1, 1), fill=99)], seed=4)
    image, replay = pipeline.apply_with_replay(source)
    box = (2, 3, 7, 9)
    assert replay.transform_boxes([box])[0] == pytest.approx(box)
    assert replay.transform_mask(source).getpixel((5, 5)) == 7
    assert replay.transform_mask(source, erase_fill=42).getpixel((5, 5)) == 42
    assert image.getpixel((5, 5)) == 99
    assert source.getpixel((5, 5)) == 7


def test_replay_keypoint_blocks_match_scalar_composition_and_tail():
    source = Image.new("L", (39, 33))
    steps = [ImageBatch.RandomResizedCrop((31, 27), scale=(0.4, 0.7)), ImageBatch.RandomAffine((27, 27), scale=(0.7, 0.9), shear=12), ImageBatch.RandomResizedCrop((61, 17), scale=(0.6, 0.9))]
    _, replay = ImageBatch.Pipeline(steps, seed=42).apply_with_replay(source)
    points = [(i * 0.17 - 5, i * 3.13 % 20) for i in range(131)]
    expected = [replay.transform_keypoints([point])[0] for point in points]
    assert replay.transform_keypoints(iter(points)) == expected
    boxes = [(x, y, x + 5, y + 3) for x, y in points]
    assert replay.transform_boxes(boxes) == [replay.transform_boxes([box])[0] for box in boxes]


def test_replay_rejects_unrecorded_steps_and_handles_empty_pipeline():
    source = Image.new("L", (2, 3))
    pipeline = ImageBatch.Pipeline([ImageOps.flip])
    with pytest.raises(TypeError, match="step 0"):
        pipeline.iter_with_replay([source])
    image, replay = ImageBatch.Pipeline().apply_with_replay(source)
    assert image is not source and replay.steps == ()
    assert replay.transform_boxes([]) == []
    assert replay.transform_mask(source) is not source


@pytest.mark.parametrize("depth", [10, 12, 16])
def test_sample_depth_preserved(depth):
    raw = b"".join(((offset * 37 + 13) % (1 << depth)).to_bytes(2, "little") for offset in range(11 * 7 * 4))
    source = Image.frombytes("RGBA", (11, 7), raw, bit_depth=depth)
    result = ImageBatch.Pipeline([ImageOps.flip]).map([source], max_workers=1)[0]
    assert result.bit_depth == depth
    assert_pixels_equal(result, ImageOps.flip(source))
    assert source.tobytes() == raw


def test_in_place_steps_work_on_independent_copies():
    source = Image.new("L", (3, 2), 10)
    source.info["label"] = "source"

    def edit(image):
        image.putpixel((0, 0), 99)
        image.info["label"] = "result"
        return image

    results = ImageBatch.Pipeline([edit]).map([source] * 4, max_workers=2)
    assert source.getpixel((0, 0)) == 10
    assert source.info["label"] == "source"
    assert len({id(image) for image in results}) == 4
    assert all(image.getpixel((0, 0)) == 99 for image in results)
    results[0].close()
    assert results[1].getpixel((0, 0)) == 99
    assert source.getpixel((0, 0)) == 10


def test_nested_metadata_is_isolated_between_batch_items():
    source = Image.new("L", (3, 2), 10)
    source.info["custom"] = {"history": []}

    def edit(image):
        image.info["custom"]["history"].append("processed")
        return image

    results = ImageBatch.Pipeline([edit]).map([source] * 4, max_workers=2)
    assert source.info["custom"] == {"history": []}
    assert all(image.info["custom"] == {"history": ["processed"]} for image in results)
    assert len({id(image.info["custom"]) for image in results}) == 4


def test_configuration_is_captured_and_reusable():
    steps = [ImageOps.flip]
    pipeline = ImageBatch.Pipeline(steps)
    steps.clear()
    assert pipeline.steps == (ImageOps.flip,)
    with pytest.raises(FrozenInstanceError):
        pipeline.steps = ()
    source = Image.new("L", (2, 2), 3)
    assert pipeline(source).tobytes() == pipeline.map([source], max_workers=1)[0].tobytes()
    assert ImageBatch.Pipeline().map([], max_workers=1) == []


def test_parallel_execution_and_order():
    barrier = Barrier(2, timeout=10)
    second_finished = Event()

    def step(image):
        barrier.wait()
        if image.getpixel((0, 0)) == 0:
            assert second_finished.wait(10)
        else:
            second_finished.set()
        image.info["worker"] = current_thread().name
        return image

    sources = [Image.new("L", (1, 1), value) for value in (0, 1)]
    results = ImageBatch.Pipeline([step]).map(sources, max_workers=2)
    assert [image.getpixel((0, 0)) for image in results] == [0, 1]
    assert all(image.info["worker"].startswith("blanket-batch") for image in results)


def test_streaming_is_lazy_bounded_and_closes_early():
    consumed = []

    def sources():
        for value in range(20):
            consumed.append(value)
            yield Image.new("L", (1, 1), value)

    iterator = ImageBatch.Pipeline().iter(sources(), max_workers=2)
    assert consumed == []
    with closing(iterator):
        first = next(iterator)
        assert consumed == [0, 1]
        second = next(iterator)
        assert consumed == [0, 1, 2]
    assert consumed == [0, 1, 2]
    assert list(iterator) == []
    assert first.getpixel((0, 0)) == 0
    assert second.getpixel((0, 0)) == 1


@pytest.mark.parametrize("count", [20, 200])
def test_streaming_does_not_retain_consumed_results(count):
    references = []

    def track(image):
        references.append(ref(image))
        return image

    source = Image.new("RGB", (64, 64), "red")
    pipeline = ImageBatch.Pipeline([track])
    # One worker finishes cleaning up each earlier task before publishing the next result.
    with closing(pipeline.iter((source for _ in range(count)), max_workers=1)) as results:
        for position, result in enumerate(results, 1):
            assert result.size == source.size
            if position == count // 2:
                collect()
                assert len(references) == position
                assert references[-1]() is result
                assert all(reference() is None for reference in references[:-1])
    collect()
    assert len(references) == count
    assert references[-1]() is result
    assert all(reference() is None for reference in references[:-1])


def test_close_waits_for_running_work_without_consuming_more_inputs(monkeypatch):
    started = Event()
    shutting_down = Event()
    finished = Event()
    consumed = []
    original_shutdown = ImageBatch.ThreadPoolExecutor.shutdown

    def shutdown(executor, wait=True, *, cancel_futures=False):
        shutting_down.set()
        return original_shutdown(executor, wait=wait, cancel_futures=cancel_futures)

    monkeypatch.setattr(ImageBatch.ThreadPoolExecutor, "shutdown", shutdown)

    def step(image):
        if image.getpixel((0, 0)) == 1:
            started.set()
            assert shutting_down.wait(10)
            finished.set()
        return image

    def sources():
        for value in range(10):
            consumed.append(value)
            yield Image.new("L", (1, 1), value)

    iterator = ImageBatch.Pipeline([step]).iter(sources(), max_workers=2)
    assert next(iterator).getpixel((0, 0)) == 0
    assert started.wait(10)
    iterator.close()
    assert finished.is_set()
    assert consumed == [0, 1]


@pytest.mark.parametrize("suffix", ["png", "tiff", "webp"])
def test_paths_and_images_can_be_mixed(tmp_path, suffix, monkeypatch):
    source = Image.new("RGB", (7, 5), (19, 87, 211))
    path = tmp_path / f"source.{suffix}"
    source.save(path, **({"lossless": True} if suffix == "webp" else {}))
    opened = []
    closed = []
    original_open = Image.open
    original_close = Image.Image.close

    def track_open(path):
        image = original_open(path)
        opened.append(image)
        return image

    def track_close(image):
        closed.append(image)
        original_close(image)

    monkeypatch.setattr(Image, "open", track_open)
    monkeypatch.setattr(Image.Image, "close", track_close)
    pipeline = ImageBatch.Pipeline()
    results = pipeline.map([path, str(path), source], max_workers=1)
    for result in results:
        assert result.size == source.size
        assert result.tobytes() == source.tobytes()
    assert len(opened) == 2
    assert closed == opened
    assert pipeline(path).tobytes() == source.tobytes()


@pytest.mark.parametrize("lazy", [False, True])
def test_current_frame_and_navigation_are_preserved(tmp_path, lazy):
    path = tmp_path / "animation.png"
    frames = [Image.new("RGBA", (3, 2), color) for color in ("red", "blue")]
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=20)
    with Image.open(path, lazy=lazy) as source:
        source.seek(1)
        results = ImageBatch.Pipeline().map([source, source], max_workers=2)
        assert source.tell() == 1
        assert all(result.n_frames == 1 for result in results)
        assert all(result.tobytes() == source.tobytes() for result in results)
    assert results[0].tobytes() == frames[1].tobytes()
    assert ImageBatch.Pipeline()(path).tobytes() == frames[0].tobytes()


def test_worker_exception_is_preserved_in_input_order():
    failure = RuntimeError("step failed")

    def step(image):
        if image.getpixel((0, 0)) == 1:
            raise failure
        return image

    sources = [Image.new("L", (1, 1), value) for value in (0, 1, 2)]
    iterator = ImageBatch.Pipeline([step]).iter(sources, max_workers=2)
    assert next(iterator).getpixel((0, 0)) == 0
    with pytest.raises(RuntimeError) as caught:
        next(iterator)
    assert caught.value is failure
    assert list(iterator) == []


def test_input_iterator_error_is_preserved():
    def sources():
        yield Image.new("L", (1, 1))
        raise LookupError("input failed")

    with pytest.raises(LookupError, match="input failed"):
        ImageBatch.Pipeline().map(sources(), max_workers=2)


@pytest.mark.parametrize("workers", [0, -1])
def test_invalid_worker_counts(workers):
    with pytest.raises(ValueError, match="max_workers must be positive"):
        ImageBatch.Pipeline().iter([], max_workers=workers)


def test_invalid_configuration_and_inputs(tmp_path):
    with pytest.raises(TypeError, match="step 0 must be callable"):
        ImageBatch.Pipeline([None])
    with pytest.raises(TypeError):
        ImageBatch.Pipeline().iter([], max_workers=1.5)
    with pytest.raises(TypeError, match="expected an image or filesystem path"):
        ImageBatch.Pipeline().map([123], max_workers=1)
    with pytest.raises(FileNotFoundError):
        ImageBatch.Pipeline().map([tmp_path / "missing.png"], max_workers=1)
    with pytest.raises(TypeError, match="step 0 must return an image"):
        ImageBatch.Pipeline([lambda image: None]).map([Image.new("L", (1, 1))], max_workers=1)
