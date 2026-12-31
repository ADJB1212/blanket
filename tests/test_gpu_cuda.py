import inspect
import itertools
import math
import os
import struct
from pathlib import Path

import pytest
import test_gpu_color as color_contracts
import test_gpu_geometry as geometry_contracts
import test_gpu_operations as operation_contracts
import test_gpu_precision as precision_contracts
import test_gpu_unsigned as unsigned_contracts
from helpers import assert_raises

from blanket import Image, ImageGpu, _gpu_cuda as cuda_runtime


def contract_cases():
    """Run the same numeric contracts on CUDA as on native Metal and MPS."""
    for module in (color_contracts, geometry_contracts, operation_contracts, precision_contracts, unsigned_contracts):
        for name, function in vars(module).items():
            if not name.startswith("test_") or not callable(function) or "runtime" not in inspect.signature(function).parameters:
                continue
            marks = [mark for mark in getattr(function, "pytestmark", []) if mark.name == "parametrize"]
            combinations = itertools.product(*(mark.args[1] for mark in marks))
            cases = []
            for combination in combinations:
                arguments = {}
                for mark, values in zip(marks, combination, strict=True):
                    names = mark.args[0]
                    names = [name.strip() for name in names.split(",")] if isinstance(names, str) else list(names)
                    values = (values,) if len(names) == 1 else values
                    arguments.update(zip(names, values, strict=True))
                cases.append(arguments)
            yield pytest.param(function, cases, id=f"{module.__name__}/{name}")


@pytest.fixture
def cuda(monkeypatch):
    capability = ImageGpu.capabilities("cuda")
    if not capability["available"]:
        if os.environ.get("BLANKET_REQUIRE_CUDA") == "1":
            pytest.fail(f"NVIDIA hardware CI requires CUDA: {capability['diagnostic']}")
        pytest.skip(str(capability["diagnostic"]))
    original = ImageGpu.from_image

    def upload(image, *, runtime="native", backend="cuda", device=0):
        return original(image, backend="cuda", device=device)

    monkeypatch.setattr(ImageGpu, "from_image", upload)
    return cuda_runtime.cupy()


@pytest.mark.parametrize(("function", "cases"), list(contract_cases()))
def test_shared_metal_contracts_on_cuda(cuda, function, cases, subtests):
    for arguments in cases:
        with subtests.test(**arguments):
            function(runtime="cuda", **arguments)


def test_capability_diagnostics_without_cuda(monkeypatch):
    from blanket import _blanket

    monkeypatch.delattr(_blanket, "_gpu_cuda_fatbin", raising=False)
    capability = ImageGpu.capabilities("cuda")
    assert not capability["compiled"]
    assert not capability["available"]
    assert capability["compiled_operations"] == ()
    assert "gpu-cuda feature" in capability["diagnostic"]
    assert_raises(RuntimeError, lambda: ImageGpu.from_image(Image.new("L", (1, 1)), backend="cuda"), match="gpu-cuda feature")


def test_driver_diagnostics(monkeypatch):
    from blanket import _blanket

    monkeypatch.setattr(_blanket, "_gpu_cuda_fatbin", b"", raising=False)

    class Runtime:
        @staticmethod
        def getDeviceCount():
            raise RuntimeError("driver not found")

    class Cuda:
        runtime = Runtime

    class CuPy:
        cuda = Cuda

    monkeypatch.setattr(cuda_runtime, "cupy", lambda: CuPy)
    result = ImageGpu.capabilities("cuda")
    assert not result["available"]
    assert "driver not found" in result["diagnostic"]
    assert_raises(ValueError, lambda: cuda_runtime.require(-1), match="nonnegative")


def test_precompiled_module_loads_without_source_compilation(monkeypatch):
    from blanket import _blanket

    monkeypatch.setattr(_blanket, "_gpu_cuda_fatbin", b"test fatbinary", raising=False)
    paths = []
    names = []

    class Device:
        def __init__(self, device):
            assert device == 0

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

    class Module:
        def __init__(self, *, path):
            self.path = Path(path)
            assert self.path.read_bytes() == b"test fatbinary"
            paths.append(self.path)

        def get_function(self, name):
            assert self.path.exists()
            names.append(name)
            return lambda: name

    class Cuda:
        pass

    Cuda.Device = Device

    class CuPy:
        cuda = Cuda
        RawModule = Module

    monkeypatch.setattr(cuda_runtime, "cupy", lambda: CuPy)
    cuda_runtime.library.cache_clear()
    try:
        resolve = cuda_runtime.library(0)
        assert sorted(names) == [
            "augment_f16",
            "augment_f32",
            "augment_u8",
            "auto_f32",
            "auto_u8",
            "convert_f32_f32",
            "convert_f32_u8",
            "convert_u8_f32",
            "convert_u8_u8",
            "finish_statistics",
            "image_f32",
            "image_u8",
            "reduce_f32",
            "reduce_u8",
            "tile_f32",
            "tile_u8",
        ]
        for name in names:
            assert resolve(name)() == name
        assert all(not path.exists() for path in paths)
    finally:
        cuda_runtime.library.cache_clear()


@pytest.mark.parametrize("dtype", ["float16", "float32"])
def test_dlpack_views_ownership_and_streams(cuda, monkeypatch, dtype):
    import torch

    dtype = getattr(torch, dtype)
    producer = torch.cuda.Stream()
    consumer = torch.cuda.Stream()
    processing = cuda.cuda.Stream(non_blocking=True)
    with torch.cuda.stream(producer):
        tensor = (torch.arange(4 * 19 * 23, dtype=torch.float32, device="cuda").reshape(4, 19, 23) / 2048).to(dtype)
        view = tensor[:, 1:18, 2:21]
        original = tensor.clone()
        with processing:
            image = ImageGpu.from_torch(view, layout="CHW")
    assert image.to_torch(layout="CHW").data_ptr() == view.data_ptr()
    assert image.to_torch().dtype == dtype

    def no_staging(*args, **kwargs):
        raise AssertionError("unexpected CPU pixel staging")

    with monkeypatch.context() as patch:
        for name in ("cpu", "numpy", "tolist", "item", "__float__"):
            patch.setattr(torch.Tensor, name, no_staging)
        patch.setattr(cuda_runtime.CudaImage, "download", no_staging)
        patch.setattr(cuda, "asnumpy", no_staging)
        # Consume on a different CuPy stream, then export on a PyTorch stream.
        with cuda.cuda.Stream(non_blocking=True):
            result = image.resize((11, 13)).color(0.8).contrast(1.2).box_blur(1).rotate(12)
            reduction = result.statistics()
        with torch.cuda.stream(consumer):
            output = result.to_torch(layout="CHW").clone()
        image.close()
        del tensor, view
        result.synchronize()
        reduction.synchronize()
    consumer.synchronize()
    assert output.device.type == "cuda"
    assert output.dtype == torch.float32
    assert tuple(output.shape) == (4, 13, 11)
    assert torch.isfinite(output).all()
    assert torch.equal(original, (torch.arange(4 * 19 * 23, dtype=torch.float32, device="cuda").reshape(4, 19, 23) / 2048).to(dtype))


def test_dlpack_copy_and_export_lifetime(cuda):
    import torch

    tensor = torch.zeros((7, 9, 3), dtype=torch.uint8, device="cuda")
    borrowed = ImageGpu.from_torch(tensor, layout="HWC")
    copied = ImageGpu.from_torch(tensor, layout="HWC", copy=True)
    borrowed.synchronize()
    copied.synchronize()
    tensor.fill_(17)
    torch.cuda.current_stream().synchronize()
    assert borrowed.to_torch().data_ptr() == tensor.data_ptr()
    assert copied.to_torch().data_ptr() != tensor.data_ptr()
    output = borrowed.invert().to_torch()
    borrowed.close()
    del tensor
    assert torch.all(output == 238)
    assert torch.all(copied.to_torch() == 0)


@pytest.mark.parametrize("copy", [False, True])
def test_dlpack_resolves_negative_views(cuda, copy):
    import torch

    negative = torch._neg_view(torch.arange(3 * 4 * 3, dtype=torch.float32, device="cuda").reshape(3, 4, 3))
    image = ImageGpu.from_torch(negative, layout="HWC", mode="RGB;F", copy=copy)
    assert image.to_image().tobytes() == negative.cpu().contiguous().numpy().tobytes()


def test_explicit_device_and_cross_device_rejection(cuda):
    source = ImageGpu.from_image(Image.new("RGB", (3, 2), (1, 2, 3)), device=0)
    assert source.device == "cuda:0"
    assert_raises(ValueError, lambda: cuda_runtime.require(cuda.cuda.runtime.getDeviceCount()), match="unavailable")
    if cuda.cuda.runtime.getDeviceCount() > 1:
        other = ImageGpu.from_image(Image.new("RGB", (3, 2)), device=1)
        assert_raises(ValueError, lambda: source.blend(other, 0.5), match="execution context")


def test_cuda_allocation_error_has_device_context(cuda, monkeypatch):
    image = ImageGpu.from_image(Image.new("L", (3, 2)))

    def fail_allocation(*args, **kwargs):
        raise RuntimeError("out of device memory")

    monkeypatch.setattr(cuda, "empty", fail_allocation)
    assert_raises(RuntimeError, image.invert, match=r"CUDA dispatch failed on device 0.*out of device memory")


@pytest.mark.parametrize("mode", ["L", "LA", "RGB", "RGBA", "F", "RGB;F", "RGBA;F"])
def test_cuda_statistics_merge_large_images_and_preserve_counts(cuda, mode):
    channels = len(Image.new(mode, (1, 1)).getbands())
    pixels = 1031 * 17
    samples = [(i * 37 + i // 11) % 256 for i in range(pixels * channels)]
    data = struct.pack(f"<{len(samples)}f", *(v / 32 for v in samples)) if "F" in mode else bytes(samples)
    image = ImageGpu.from_image(Image.frombytes(mode, (1031, 17), data))
    statistics = image.statistics()
    histogram = None if "F" in mode else image.histogram()
    image.close()
    actual = statistics.to_cpu()
    counts = None if histogram is None else histogram.to_cpu()
    for band in range(channels):
        values = samples[band::channels]
        if counts is not None:
            expected = [0] * 256
            for value in values:
                expected[value] += 1
            assert counts[band] == expected
        values = [v / 32 for v in values] if "F" in mode else values
        assert actual[band]["count"] == pixels
        assert actual[band]["extrema"] == (min(values), max(values))
        assert actual[band]["moments"] == pytest.approx([sum(v**order for v in values) / pixels for order in range(1, 5)], rel=1e-5)


def test_cuda_statistics_propagate_nan_from_later_partitions(cuda):
    samples = [1.0] * 4099
    samples[3000] = math.nan
    image = ImageGpu.from_image(Image.frombytes("F", (4099, 1), struct.pack("<4099f", *samples)))
    result = image.statistics().to_cpu()[0]
    assert result["count"] == 4099
    assert all(math.isnan(v) for v in result["extrema"])
    assert all(math.isnan(v) for v in result["moments"])


def test_cuda_unary_dispatch_packs_noncontiguous_input_once(cuda, monkeypatch):
    torch = pytest.importorskip("torch")
    tensor = torch.arange(17 * 19 * 3, device="cuda").to(torch.uint8).reshape(17, 19, 3)[:, ::2]
    image = ImageGpu.from_torch(tensor, layout="HWC")
    original = cuda.ascontiguousarray
    calls = []

    def pack(array):
        calls.append(array)
        return original(array)

    monkeypatch.setattr(cuda, "ascontiguousarray", pack)
    result = image.invert()
    assert len(calls) == 1
    torch.testing.assert_close(result.to_torch(layout="HWC"), 255 - tensor)
