import pytest

from blanket import ImageGpu

torch = pytest.importorskip("torch")


@pytest.fixture(params=["mps", "cuda"])
def device(request):
    backend = "metal" if request.param == "mps" else "cuda"
    available = torch.backends.mps.is_available() if backend == "metal" else torch.cuda.is_available()
    if not available or not ImageGpu.capabilities(backend)["available"]:
        pytest.skip(f"{backend} required")
    return request.param


@pytest.mark.parametrize("dtype", [torch.uint8, torch.float16, torch.float32])
@pytest.mark.parametrize(("layout", "output_layout", "channels"), [("NCHW", "NHWC", 1), ("NHWC", "NCHW", 3), ("NCHW", "NCHW", 4), ("NHWC", "NHWC", 2)])
def test_fused_batch(device, dtype, layout, output_layout, channels, monkeypatch):
    data = torch.arange(2 * channels * 5 * 7, dtype=torch.float32).reshape(2, channels, 5, 7)
    data = data.to(dtype) if dtype == torch.uint8 else (data / 64 - 1).to(dtype)
    source = data.to(device)
    if layout == "NHWC":
        source = source.permute(0, 2, 3, 1)
    boxes = [(1, 1, 5, 5), (2, 0, 7, 3)]
    affines = [(-1, 0, 9, 0, 1, 0), (1, 0, 0, 0, 1, 0)]
    mean = [c / 10 for c in range(channels)]
    std = [0.5 + c for c in range(channels)]

    def unexpected_transfer(*args, **kwargs):
        raise AssertionError("unexpected host transfer")

    with monkeypatch.context() as patch:
        for method in ("cpu", "numpy", "tolist"):
            patch.setattr(torch.Tensor, method, unexpected_transfer)
        output = ImageGpu.augment_batch(source, (9, 6), layout=layout, output_layout=output_layout, boxes=boxes, affines=affines, mean=mean, std=std)
    assert output.device == source.device and output.dtype == torch.float32 and output.is_contiguous()
    assert output.data_ptr() != source.data_ptr()
    del source
    expected = []
    for i, (left, top, right, bottom) in enumerate(boxes):
        crop = data[i : i + 1, :, top:bottom, left:right].float()
        resized = torch.nn.functional.interpolate(crop, (6, 9), mode="bilinear", align_corners=False)
        expected.append(resized if i else resized.flip(-1))
    batch = torch.cat(expected).permute(0, 2, 3, 1)
    if dtype == torch.uint8:
        batch /= 255
    batch = (batch - torch.tensor(mean)) / torch.tensor(std)
    if output_layout == "NCHW":
        batch = batch.permute(0, 3, 1, 2)
    torch.testing.assert_close(output.cpu(), batch, atol=2e-5, rtol=1e-5)


def test_batch_defaults(device):
    source = torch.arange(210, dtype=torch.float32).reshape(2, 3, 5, 7)
    result = ImageGpu.augment_batch(source.to(device), (7, 5))
    torch.testing.assert_close(result.cpu(), source)


def test_batch_offset_and_affine(device):
    source = torch.arange(7, device=device, dtype=torch.float32)[1:].reshape(1, 1, 2, 3)
    result = ImageGpu.augment_batch(source, (3, 2), affines=[(0, 1, 0.5, 1, 0, -1)])
    torch.testing.assert_close(result.cpu(), torch.tensor([[[[1.5, 1.5, 4.5], [2.5, 2.5, 5.5]]]]))


def test_batch_requires_gpu():
    with pytest.raises(ValueError, match="MPS or CUDA"):
        ImageGpu.augment_batch(torch.zeros(1, 1, 3, 4), (3, 4))


def test_batch_cuda_stream_ordering():
    if not torch.cuda.is_available() or not ImageGpu.capabilities("cuda")["available"]:
        pytest.skip("CUDA required")
    from blanket import _gpu_cuda

    producer = torch.cuda.Stream()
    consumer = torch.cuda.Stream()
    with torch.cuda.stream(producer), _gpu_cuda.cupy().cuda.Stream(non_blocking=True):
        source = torch.full((8, 3, 31, 29), 127, device="cuda", dtype=torch.uint8)
        output = ImageGpu.augment_batch(source, (17, 19))
        del source
    consumer.wait_stream(producer)
    with torch.cuda.stream(consumer):
        actual = output.clone()
    consumer.synchronize()
    torch.testing.assert_close(actual.cpu(), torch.full((8, 3, 19, 17), 127 / 255))


@pytest.mark.parametrize("kwargs", [{"boxes": []}, {"boxes": [(0, 0, 8, 3)]}, {"affines": [(1,) * 5]}, {"affines": [(float("nan"),) * 6]}, {"mean": [0, 1]}, {"std": [0]}, {"std": [1e-50]}, {"layout": "HW"}])
def test_invalid_batch(device, kwargs):
    with pytest.raises(ValueError):
        ImageGpu.augment_batch(torch.zeros(1, 1, 3, 4, device=device), (2, 2), **kwargs)
