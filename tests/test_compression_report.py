from __future__ import annotations

import io
import math
import random

import pytest

from blanket import Image, ImageMetrics, OperationCancelledError
from blanket.Compressor import CompressionCandidate, CompressionReport, LosslessImageCompressor, LossyImageCompressor


@pytest.mark.parametrize("format", ["PNG", "JPEG", "WEBP", "JXL", "HEIF", "TIFF", "SVG"])
def test_lossless_compression_report(format):
    image = Image.new("RGB", (19, 21), (40, 100, 180))
    compressor = LosslessImageCompressor(effort=2, return_report=True)
    encoded, report = image.encode(format, compressor=compressor)

    assert isinstance(report, CompressionReport)
    assert report.format == format
    assert report.elapsed_seconds >= 0
    assert report.target_size is None
    assert report.baseline_size == len(image.encode(format)) == report.candidates[0].size
    assert report.output_size == report.selected.size == len(encoded)
    assert report.selected.eligible is True
    assert report.selected.rmse == 0
    assert isinstance(report.candidates[report.selected_index], CompressionCandidate)
    assert report.candidates[report.selected_index] == report.selected
    assert encoded == image.encode(format, compressor=LosslessImageCompressor(effort=2))
    if format == "TIFF":
        assert len(report.candidates) == 1
    else:
        assert len(report.candidates) > 1


@pytest.mark.parametrize("format", ["JPEG", "PNG"])
def test_report_measures_winning_lossy_trial(format):
    rng = random.Random(105)
    pixels = rng.randbytes(65 * 33 * 3) if format == "JPEG" else bytes(rng.randrange(120, 128) for _ in range(65 * 33 * 3))
    image = Image.frombytes("RGB", (65, 33), pixels)
    options = {"max_rmse": 120 if format == "JPEG" else 4, "effort": 3, "metric": "ssim", "min_score": -1}
    compressor = LossyImageCompressor(**options, return_report=True)
    encoded, report = image.encode(format, compressor=compressor)
    baseline = Image.decode(image.encode(format)).convert("RGB")
    decoded = Image.decode(encoded).convert("RGB")
    squared_error = sum((a - b) ** 2 for a, b in zip(baseline.tobytes(), decoded.tobytes(), strict=True))

    assert encoded == image.encode(format, compressor=LossyImageCompressor(**options))
    assert report.metric == "ssim"
    assert report.selected.size == len(encoded)
    assert report.selected.rmse == pytest.approx(math.sqrt(squared_error / len(pixels)))
    assert 0 < report.selected.rmse <= compressor.max_rmse
    assert report.selected.score == pytest.approx(ImageMetrics.ssim(baseline, decoded))
    if format == "JPEG":
        assert report.selected.quality < report.candidates[0].quality
    else:
        assert report.selected.png_bin_width >= 2
        assert report.selected.png_quantization in {"centroid", "uniform"}


def test_report_records_error_for_rejected_quality_trial():
    image = Image.frombytes("RGB", (19, 21), random.Random(9).randbytes(19 * 21 * 3))
    compressor = LossyImageCompressor(max_rmse=0.0001, effort=2, return_report=True)
    _, report = image.encode("JPEG", compressor=compressor)
    [trial] = [candidate for candidate in report.candidates if candidate.strategy == "quality"]
    assert trial.eligible is False
    assert trial.size > 0
    assert trial.rmse > compressor.max_rmse
    assert report.selected.rmse == 0


def test_report_records_pruned_png_trial():
    image = Image.new("RGB", (129, 65), "red")
    _, report = image.encode("PNG", compress_level=0, compressor=LosslessImageCompressor(effort=7, return_report=True))
    assert report.selected.png_filter
    assert report.selected.png_bit_depth in {1, 2, 4, 8}
    assert any(candidate.size is None and candidate.eligible is None for candidate in report.candidates)


def test_save_report_and_png_fallback(tmp_path):
    image = Image.new("RGB", (17, 19), "red")
    compressor = LosslessImageCompressor(effort=1, target_size=500, return_report=True)
    path = tmp_path / "key.png"
    report = image.save(path, transparency=(255, 0, 0), compressor=compressor)
    output = io.BytesIO()
    stream_report = image.save(output, "PNG", transparency=(255, 0, 0), compressor=compressor)
    assert path.read_bytes() == output.getvalue()
    assert report.target_size == stream_report.target_size == 500
    assert report.selected.size == report.output_size == stream_report.output_size == len(output.getvalue())
    assert len(report.candidates) == 1
    assert image.save(output, "PNG", compressor=LosslessImageCompressor(effort=1)) is None


@pytest.mark.parametrize("compressor_type", [LosslessImageCompressor, LossyImageCompressor])
def test_compressor_return_report_option(compressor_type):
    assert compressor_type().return_report is False
    assert compressor_type(return_report=True).return_report is True
    with pytest.raises(TypeError, match="return_report must be a bool"):
        compressor_type(return_report=1)


def test_report_validation_and_target_failure():
    image = Image.new("RGB", (17, 19), "red")
    with pytest.raises(TypeError, match=r"unsupported PNG save option.*return_report"):
        image.encode("PNG", return_report=True)
    output = io.BytesIO(b"original")
    with pytest.raises(TypeError, match=r"unsupported PNG save option.*return_report"):
        image.save(output, "PNG", return_report=True)
    with pytest.raises(ValueError, match="target_size"):
        image.save(output, "PNG", compressor=LosslessImageCompressor(target_size=1, return_report=True))
    with pytest.raises(OperationCancelledError):
        image.save(output, "PNG", compressor=LosslessImageCompressor(return_report=True), progress=lambda checkpoint: checkpoint < 1)
    assert output.getvalue() == b"original"
