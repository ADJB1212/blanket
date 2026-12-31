import struct
from threading import Barrier

import pytest

from blanket import Image, ImageBatch, ImageGpu


@pytest.fixture(params=["metal", "cuda:0"])
def device(request):
    backend = request.param.split(":")[0]
    if not ImageGpu.capabilities(backend)["available"]:
        pytest.skip(f"{backend} required")
    return request.param


def test_pipeline_configuration(monkeypatch):
    for device in ("cuda:-1", "metal:1", "gpu", "cuda:"):
        with pytest.raises(ValueError, match="device"):
            ImageBatch.Pipeline(device=device)
    with pytest.raises(TypeError, match="step 0"):
        ImageBatch.Pipeline([lambda image: image], device="metal")
    with pytest.raises(ValueError, match="hue"):
        ImageBatch.Pipeline([ImageBatch.ColorJitter(hue=0.2)], device="metal")

    def unavailable(backend, device):
        raise RuntimeError(f"unavailable {backend}:{device}")

    monkeypatch.setattr(ImageGpu, "_require", unavailable)
    with pytest.raises(RuntimeError, match="unavailable cuda:3"):
        ImageBatch.Pipeline(device="cuda:3")


def test_cpu_model_steps():
    mean = [0.5, 0, 0]
    pipeline = ImageBatch.Pipeline([ImageBatch.Crop((-1, 0, 1, 1)), ImageBatch.Resize((4, 2), Image.Resampling.NEAREST), ImageBatch.Normalize(mean, [0.25, 1, 1])])
    mean.clear()
    output = pipeline(Image.new("RGB", (1, 1), "red"))
    assert output.mode == "RGB;F" and output.size == (4, 2)
    assert output.getpixel((0, 0)) == (-2, 0, 0)
    assert output.getpixel((3, 1)) == (2, 0, 0)
    with pytest.raises(ValueError, match="std"):
        ImageBatch.Normalize(std=[0])
    with pytest.raises(ValueError, match="mean"):
        ImageBatch.Normalize(mean=[float("nan")])
    with pytest.raises(ValueError, match="crop"):
        ImageBatch.Crop((0, 0, 0, 1))
    with pytest.raises(ValueError, match="size"):
        ImageBatch.Resize((1, 0))


@pytest.mark.parametrize(("mode", "depth"), [("L", 8), ("RGB", 8), ("RGBA", 8), ("L", 10), ("RGB", 12), ("RGBA", 16), ("F", 32), ("RGB;F", 32), ("RGBA;F", 32)])
def test_normalize(device, mode, depth):
    channels = Image.getmodebands(mode)
    count = 7 * 5 * channels
    code = {8: "B", 32: "f"}.get(depth, "H")
    values = [i / 10 - 2 if depth == 32 else (i * 107) % (1 << depth) for i in range(count)]
    source = Image.frombytes(mode, (7, 5), struct.pack(f"{count}{code}", *values), bit_depth=depth)
    step = ImageBatch.Normalize([i / 5 for i in range(channels)], [0.5 + i for i in range(channels)])
    expected = step(source)
    actual = ImageBatch.Pipeline([step], device=device)(source)
    assert actual.mode == expected.mode
    assert struct.unpack(f"{count}f", actual.tobytes()) == pytest.approx(struct.unpack(f"{count}f", expected.tobytes()), abs=2e-6)


def test_seeded_gpu_batch_replay(device, tmp_path):
    source = Image.frombytes("RGB", (17, 13), bytes(i % 256 for i in range(17 * 13 * 3)))
    path = tmp_path / "input.png"
    source.save(path)
    steps = [ImageBatch.RandomResizedCrop((16, 8), resample=Image.Resampling.NEAREST), ImageBatch.ColorJitter(brightness=0.3, contrast=0.2, saturation=0.3)]
    pipeline = ImageBatch.Pipeline(steps, seed=42, device=device)
    inputs = [source, path, source]
    baseline = ImageBatch.Pipeline(steps, seed=42).map_with_replay(inputs)
    serial = pipeline.map(inputs, max_workers=1)
    parallel = pipeline.map_with_replay(inputs, max_workers=2)
    assert pipeline.apply_with_replay(source)[1] == parallel[0][1]
    for (expected, sample), single, (actual, record) in zip(baseline, serial, parallel, strict=True):
        assert record == sample
        assert actual.tobytes() == single.tobytes()
        assert list(actual.tobytes()) == pytest.approx(list(expected.tobytes()), abs=3)


@pytest.mark.parametrize(("mode", "depth"), [("L", 8), ("RGBA", 8), ("RGB", 12), ("RGB;F", 32)])
@pytest.mark.parametrize("resample", list(Image.Resampling)[:6])
@pytest.mark.parametrize("size", [(16, 8), (61, 47), (5, 40)])
def test_random_resized_crop_samples_neighbors(device, mode, depth, resample, size):
    count = 47 * 39 * Image.getmodebands(mode)
    code = {8: "B", 32: "f"}.get(depth, "H")
    values = [(i * i * 31 + i * 7) % 251 for i in range(count)]
    values = [v / 251 for v in values] if depth == 32 else [v * ((1 << depth) - 1) // 251 for v in values]
    source = Image.frombytes(mode, (47, 39), struct.pack(f"{count}{code}", *values), bit_depth=depth)
    step = ImageBatch.RandomResizedCrop(size, scale=(0.1, 0.5), resample=resample)
    for seed in range(3):
        expected = ImageBatch.Pipeline([step], seed=seed)(source)
        actual = ImageBatch.Pipeline([step], seed=seed, device=device)(source)
        samples = size[0] * size[1] * Image.getmodebands(mode)
        tolerance = 2e-5 if depth == 32 else 1
        assert struct.unpack(f"{samples}{code}", actual.tobytes()) == pytest.approx(struct.unpack(f"{samples}{code}", expected.tobytes()), abs=tolerance)


def test_gpu_batch_residency_and_overlap(device, monkeypatch):
    barrier = Barrier(2, timeout=15)
    uploads, downloads = [], []
    upload = ImageGpu.from_image
    download = ImageGpu.GpuImage.to_image

    def track_upload(image, **kwargs):
        uploads.append(image.size)
        return upload(image, **kwargs)

    def track_download(image):
        downloads.append(image.size)
        barrier.wait()
        return download(image)

    monkeypatch.setattr(ImageGpu, "from_image", track_upload)
    monkeypatch.setattr(ImageGpu.GpuImage, "to_image", track_download)
    pipeline = ImageBatch.Pipeline([ImageBatch.Crop((0, 0, 3, 3)), ImageBatch.Resize((5, 7)), ImageBatch.ColorJitter(brightness=(0.5, 0.5)), ImageBatch.Normalize()], device=device)
    sources = [Image.new("L", (size, size), size * 10) for size in (4, 6)]
    sources[0].info["custom"] = [1]
    results = pipeline.map(sources, max_workers=2)
    assert sorted(uploads) == [(4, 4), (6, 6)]
    assert downloads == [(5, 7)] * 2
    assert [image.getpixel((0, 0)) for image in results] == pytest.approx([20 / 255, 30 / 255])
    results[0].info["custom"].append(2)
    assert sources[0].info["custom"] == [1]


def test_gpu_batch_ordered_failure(device):
    pipeline = ImageBatch.Pipeline([ImageBatch.Normalize(mean=[0.5])], device=device)
    results = pipeline.iter([Image.new("L", (3, 3)), Image.new("RGB", (4, 4))], max_workers=2)
    assert next(results).mode == "F"
    with pytest.raises(ValueError, match="mean"):
        next(results)
