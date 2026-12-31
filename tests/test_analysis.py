from __future__ import annotations

from math import inf, log10, sqrt

import numpy as np
import pytest

from blanket import Image, ImageMetrics, ImageOps


@pytest.mark.parametrize("depth", [8, 10, 12, 16])
def test_morphology_and_local_mean(depth: int) -> None:
    data = np.zeros((5, 5), dtype=np.uint8 if depth == 8 else np.uint16)
    data[2, 2] = (1 << depth) - 1
    image = Image.fromarray(data, bit_depth=depth)
    expanded = ImageOps.dilate(image)
    assert expanded.bit_depth == depth
    assert expanded.getbbox() == (1, 1, 4, 4)
    assert ImageOps.erode(expanded).tobytes() == image.tobytes()
    assert ImageOps.opening(image).getbbox() is None
    assert ImageOps.closing(image).tobytes() == image.tobytes()
    assert ImageOps.adaptive_threshold(image).getbbox() == (2, 2, 3, 3)
    with pytest.raises(ValueError):
        ImageOps.erode(image, 2)


@pytest.mark.parametrize("dtype", [">u2", "i4", "f4"])
def test_threshold_clips_edges(dtype: str) -> None:
    samples = np.arange(35).reshape(5, 7).astype(dtype)
    image = Image.frombytes("I;16B", (7, 5), samples.tobytes()) if dtype == ">u2" else Image.fromarray(samples)
    for radius in (0, 1, 2, 10):
        mask = ImageOps.adaptive_threshold(image, 2 * radius + 1, offset=0.25)
        assert mask.mode == "L"
        for y, x in np.ndindex(samples.shape):
            window = samples[max(0, y - radius) : y + radius + 1, max(0, x - radius) : x + radius + 1]
            assert mask.getpixel((x, y)) == 255 * (samples[y, x] > window.mean() - 0.25)


@pytest.mark.parametrize("shape", [(1, 17), (17, 1), (40, 9), (23, 31)])
@pytest.mark.parametrize("radius", [1, 2, 7, 30])
def test_float_threshold_recovers_after_large_samples(shape: tuple[int, int], radius: int) -> None:
    samples = np.random.default_rng(7).normal(size=shape).astype(np.float32)
    samples.flat[samples.size // 3] = 1e30
    mask = np.asarray(ImageOps.adaptive_threshold(Image.fromarray(samples), 2 * radius + 1, 0))
    for y, x in np.ndindex(shape):
        window = samples[max(0, y - radius) : y + radius + 1, max(0, x - radius) : x + radius + 1].astype(np.float64)
        assert mask[y, x] == 255 * (samples[y, x] > window.mean())


@pytest.mark.parametrize("dtype", ["u1", ">u2"])
def test_threshold_matches_serial_columns_across_bands(dtype: str) -> None:
    pixels = np.random.default_rng(3).integers(0, 256, (531, 513), dtype=np.uint8).astype(dtype)
    if dtype == ">u2":
        pixels *= 257
    source = Image.frombytes("I;16B", (513, 531), pixels.tobytes()) if dtype == ">u2" else Image.fromarray(pixels)
    signed = Image.fromarray(pixels.astype(np.int32))
    for size in (1, 13, 53, 2001):
        expected = ImageOps.adaptive_threshold(signed, size, offset=-0.125)
        assert ImageOps.adaptive_threshold(source, size, offset=-0.125).tobytes() == expected.tobytes()


@pytest.mark.parametrize("connectivity", [4, 8])
@pytest.mark.parametrize("shape", [(1, 43), (39, 1), (33, 41)])
def test_component_labels_follow_raster_order(connectivity: int, shape: tuple[int, int]) -> None:
    height, width = shape
    foreground = np.random.default_rng(19).integers(0, 2, shape, dtype=np.uint8)
    labels = np.zeros(shape, dtype=np.int32)
    count = 0
    for seed in np.ndindex(shape):
        if not foreground[seed] or labels[seed]:
            continue
        count += 1
        labels[seed] = count
        pending = [seed]
        while pending:
            y, x = pending.pop()
            for ny in range(max(0, y - 1), min(height, y + 2)):
                for nx in range(max(0, x - 1), min(width, x + 2)):
                    if connectivity == 4 and ny != y and nx != x:
                        continue
                    if foreground[ny, nx] and not labels[ny, nx]:
                        labels[ny, nx] = count
                        pending.append((ny, nx))
    for mode in ("1", "L", "I;16B", "I", "F"):
        image = Image.fromarray(foreground * 255).convert(mode)
        result, actual_count = ImageOps.connected_components(image, connectivity)
        assert actual_count == count
        assert np.array_equal(np.asarray(result), labels)


def test_single_pixel_threshold_preserves_float_rounding_and_signed_zero() -> None:
    samples = np.array([[-0.0, 1.0, 1e30, 0.0, -1e30]], dtype=np.float32)
    image = Image.fromarray(samples)
    for offset in (-1, 0, 1e-25, 1):
        expected = samples > samples.astype(np.float64) - offset
        assert ImageOps.adaptive_threshold(image, 1, offset).tobytes() == (expected * 255).astype(np.uint8).tobytes()
    assert ImageOps.connected_components(image)[0].get_flattened_data() == (0, 1, 1, 0, 2)


@pytest.mark.parametrize("index", [0, 15, 16, 31, 32])
def test_segmentation_rejects_nonfinite_blocks_and_tails(index: int) -> None:
    samples = np.zeros((1, 33), dtype=np.float32)
    samples[0, index] = np.nan
    image = Image.fromarray(samples)
    with pytest.raises(ValueError, match="finite"):
        ImageOps.adaptive_threshold(image, 1)
    with pytest.raises(ValueError, match="finite"):
        ImageOps.connected_components(image)


def test_component_labels() -> None:
    image = Image.fromarray(np.array([[1, 0, 2], [0, -1, 2], [0, 0, 0]], dtype=np.int32))
    labels, count = ImageOps.connected_components(image, 4)
    assert (labels.mode, count) == ("I", 2)
    assert np.asarray(labels).tolist() == [[1, 0, 2], [0, 2, 2], [0, 0, 0]]
    assert ImageOps.connected_components(image, 8)[1] == 1
    assert ImageOps.connected_components(Image.new("1", (2, 2)))[1] == 0
    with pytest.raises(ValueError, match="connectivity"):
        ImageOps.connected_components(image, 6)
    with pytest.raises(ValueError):
        ImageOps.adaptive_threshold(image, 0)
    for operation in (ImageOps.connected_components, ImageOps.adaptive_threshold):
        with pytest.raises(ValueError):
            operation(Image.new("F", (1, 1), float("nan")))
        with pytest.raises(ValueError):
            operation(Image.new("RGB", (2, 1)))


@pytest.mark.parametrize("metric", [ImageMetrics.mse, ImageMetrics.ssim, ImageMetrics.difference_map])
def test_repeated_metric_operand_takes_one_snapshot(metric, monkeypatch):
    image = Image.frombuffer("L", (16, 16), bytearray(256))
    snapshot = type(image)._native
    calls = []

    def read(source):
        calls.append(source)
        return snapshot.__get__(source)

    monkeypatch.setattr(type(image), "_native", property(read))
    metric(image, image)
    assert len(calls) == 1


@pytest.mark.parametrize("mode", ["L", "LA", "RGB", "RGBA"])
def test_byte_error_rounding_and_order(mode: str) -> None:
    samples = bytes(range(256)) * len(mode)
    source = Image.frombytes(mode, (16, 16), samples)
    other = Image.frombytes("L", source.size, bytes(reversed(range(256))))
    absolute = squared = 0.0
    errors = []
    for i in range(256):
        for c in range(3):
            sample = samples[i * len(mode) + (c if len(mode) >= 3 else 0)]
            error = abs(sample / 255 - (255 - i) / 255)
            absolute += error
            squared += error * error
            errors.append(error)
    assert ImageMetrics.mae(source, other) == absolute / len(errors)
    assert ImageMetrics.mse(source, other) == squared / len(errors)
    assert ImageMetrics.difference_map(source, other).tobytes() == np.array(errors, dtype="<f4").tobytes()


@pytest.mark.parametrize("metric", [ImageMetrics.mae, ImageMetrics.mse, ImageMetrics.difference_map])
def test_repeated_metric_operand_validates_float_color(metric):
    image = Image.new("F", (17, 3), float("nan"))
    with pytest.raises(ValueError, match="finite"):
        metric(image, image)


@pytest.mark.parametrize("mode", ["L", "RGB"])
def test_packed_byte_errors_match_alpha_path_exactly(mode):
    rng = np.random.default_rng(37)
    pixels = [Image.frombytes(mode, (257, 131), rng.bytes(257 * 131 * len(mode))) for _ in range(2)]
    alpha = [image.convert(mode + "A") for image in pixels]
    for metric in (ImageMetrics.mae, ImageMetrics.mse):
        assert metric(*pixels) == metric(*alpha)
    assert ImageMetrics.difference_map(*pixels).tobytes() == ImageMetrics.difference_map(*alpha).tobytes()


def test_difference_map_chunk_offsets_and_validation() -> None:
    size = (257, 193)
    data = np.random.default_rng(11).random((193, 257, 4), dtype=np.float32)
    data[:, :, 3] = np.nan
    gray = Image.new("I;16B", size, 65535)
    diff = ImageMetrics.difference_map(gray, Image.fromarray(data))
    assert diff.tobytes() == (1.0 - data[:, :, :3].astype(float)).astype("<f4").tobytes()
    data[-1, -1, 1] = np.inf
    with pytest.raises(ValueError, match="finite"):
        ImageMetrics.difference_map(gray, Image.fromarray(data))


def test_normalized_errors() -> None:
    reference = Image.frombytes("I;16B", (1, 1), bytes([0, 1]))
    other = Image.new("RGBA", (1, 1), (255, 0, 0, 0))
    low = 1 / 65535
    squared = ((1 - low) ** 2 + 2 * low**2) / 3
    assert ImageMetrics.mse(reference, other) == pytest.approx(squared)
    assert ImageMetrics.rmse(reference, other) == pytest.approx(sqrt(squared))
    assert ImageMetrics.mae(reference, other) == pytest.approx((1 + low) / 3)
    assert ImageMetrics.psnr(reference, other) == pytest.approx(-10 * log10(squared))
    assert ImageMetrics.psnr(other, Image.new("RGB", (1, 1), "red")) == inf
    diff = ImageMetrics.difference_map(reference, other)
    assert diff.mode == "RGB;F"
    assert diff.getpixel((0, 0)) == pytest.approx((1 - low, low, low))
    with pytest.raises(ValueError):
        ImageMetrics.mse(reference, Image.new("F", (1, 1), inf))
    with pytest.raises(ValueError):
        ImageMetrics.difference_map(reference, Image.new("L", (2, 1)))
