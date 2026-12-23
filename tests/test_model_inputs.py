from __future__ import annotations

import numpy as np
import pytest

from blanket import Image, ImageBatch


def test_letterbox_geometry_survives_source_resize(monkeypatch):
    from blanket import _model_inputs

    image = Image.new("L", (2, 1))
    export = _model_inputs._letterbox_tensor

    def resize_during_export(*args):
        result = export(*args)
        image.thumbnail((1, 1))
        return result

    monkeypatch.setattr(_model_inputs, "_letterbox_tensor", resize_during_export)
    _, geometry = ImageBatch.Letterbox((4, 4)).to_numpy(image)
    assert geometry.source_size == (2, 1)
    assert geometry.scale == (2.0, 2.0)


def test_tile_shape_survives_mode_change(monkeypatch):
    from blanket import _model_inputs

    image = Image.new("RGB", (2, 1))
    export = _model_inputs._tile_export

    def replace_during_export(*args):
        result = export(*args)
        image.putalpha(255)
        return result

    monkeypatch.setattr(_model_inputs, "_tile_export", replace_during_export)
    assert ImageBatch.TilePlan(image.size, (1, 1)).to_numpy(image).shape == (2, 3, 1, 1)


@pytest.mark.parametrize("fill", [np.float32(0.25), np.full(3, 0.25)])
def test_letterbox_accepts_numpy_fill(fill):
    model = ImageBatch.Letterbox((2, 2), fill=fill)
    output, _ = model.to_numpy(Image.new("L", (2, 1)))
    np.testing.assert_array_equal(output[:, 1], 0.25)


def test_letterbox_fuses_color_conversion_geometry_and_normalization():
    image = Image.frombytes("L", (2, 1), b"\x00\xff")
    model = ImageBatch.Letterbox((3, 5), fill=(0.25, 0.5, 0.75), mean=(0.0, 0.5, 0.0), std=(1.0, 0.5, 1.0))
    result, geometry = model.to_numpy(image)
    expected = np.empty((3, 5, 3), dtype=np.float32)
    expected[:] = np.asarray([0.25, 0, 0.75])[:, None, None]
    expected[0, 1:3] = expected[2, 1:3] = [0.0, 0.5, 1.0]
    expected[1, 1:3] = [-1.0, 0.0, 1.0]
    assert geometry.source_size == (2, 1)
    assert geometry.content_box == (0, 1, 3, 3)
    assert geometry.scale == (1.5, 2.0)
    assert result.dtype == np.float32 and result.flags.c_contiguous
    np.testing.assert_allclose(result, expected)
    image.close()
    result[0, 0, 0] = 18
    assert result[0, 0, 0] == 18


@pytest.mark.parametrize("depth", [8, 10, 12, 16])
def test_letterbox_uses_sample_depth_and_drops_alpha(depth):
    ceiling = (1 << depth) - 1
    dtype = np.uint8 if depth == 8 else np.uint16
    pixels = np.array([[[ceiling, 0, 0, 0]], [[0, ceiling, 0, ceiling]]], dtype=dtype)
    image = Image.fromarray(pixels, mode="RGBA", bit_depth=depth)
    result, geometry = ImageBatch.Letterbox((5, 2), "L", resample=Image.Resampling.NEAREST).to_numpy(image)
    assert geometry.content_box == (2, 0, 3, 2)
    np.testing.assert_allclose(result[0, :, 2], [0.299, 0.587], rtol=1e-6)


def test_letterbox_palette_and_float_input():
    image = Image.new("P", (2, 1))
    image.putpalette([255, 0, 0, 0, 128, 255])
    image.putpixel((1, 0), 1)
    actual, _ = ImageBatch.Letterbox(image.size).to_numpy(image)
    np.testing.assert_allclose(actual, [[[1, 0]], [[0, 128 / 255]], [[0, 1]]])
    floating = Image.fromarray(np.array([[-2.5, 10.5]], dtype=np.float32))
    actual, _ = ImageBatch.Letterbox((1, 1), "L").to_numpy(floating)
    np.testing.assert_array_equal(actual, [[[4.0]]])


@pytest.mark.parametrize("method", list(Image.Resampling))
@pytest.mark.parametrize("size", [(13, 11), (41, 44)])
def test_letterbox_matches_float_resampling_across_row_bands(method, size):
    values = (np.arange(23 * 19, dtype=np.float32).reshape(23, 19) % 67 - 20) / 21
    image = Image.fromarray(values)
    actual, geometry = ImageBatch.Letterbox(size, "L", resample=method).to_numpy(image)
    left, top, right, bottom = geometry.content_box
    reference = image.resize((right - left, bottom - top), method).to_numpy(layout="HW")
    np.testing.assert_allclose(actual[0, top:bottom, left:right], reference, atol=1e-6)


@pytest.mark.parametrize(
    ("model", "image"),
    [
        (ImageBatch.Letterbox((2, 2), std=(1, 0, 1)), Image.new("L", (1, 1))),
        (ImageBatch.Letterbox((2, 2), fill=(1, 2)), Image.new("L", (1, 1))),
        (ImageBatch.Letterbox((2, 2)), Image.new("L", (0, 1))),
        (ImageBatch.Letterbox((2, 2)), Image.new("CMYK", (1, 1))),
        (ImageBatch.Letterbox((2**32 - 1, 2**32 - 1)), Image.new("RGB", (1, 1))),
    ],
)
def test_invalid_letterbox_configuration(model, image):
    with pytest.raises(ValueError):
        model.to_numpy(image)


@pytest.mark.parametrize("blend", ["hann", "feather"])
@pytest.mark.parametrize(("tile_size", "stride", "halo"), [((3, 2), None, (0, 0)), ((4, 3), (2, 1), (1, 2)), ((9, 7), (2, 2), (2, 0))])
def test_tiles_have_expected_halo_and_reconstruct_full_or_core_predictions(blend, tile_size, stride, halo):
    w, h = size = (7, 5)
    pixels = np.arange(w * h * 3, dtype=np.uint16).reshape(h, w, 3)
    image = Image.fromarray(pixels, mode="RGB", bit_depth=10)
    plan = ImageBatch.TilePlan(size, tile_size, stride, halo)
    tiles = plan.to_numpy(image, normalize=False, fill=-4)
    padded_width, padded_height = plan.padded_size
    assert tiles.shape == (len(list(plan.origins())), 3, padded_height, padded_width)
    assert tiles.dtype == np.float32 and tiles.flags.c_contiguous
    for tile, (left, top) in zip(tiles, plan.origins(), strict=True):
        for row in range(padded_height):
            for col in range(padded_width):
                x, y = left + col - halo[0], top + row - halo[1]
                expected = pixels[y, x] if 0 <= x < w and 0 <= y < h else [-4, -4, -4]
                np.testing.assert_array_equal(tile[:, row, col], expected)
    expected = pixels.transpose(2, 0, 1)
    np.testing.assert_array_equal(plan.stitch_numpy(tiles, blend=blend), expected)
    core = tiles[:, 1, halo[1] : halo[1] + tile_size[1], halo[0] : halo[0] + tile_size[0]]
    np.testing.assert_array_equal(plan.stitch_numpy(core, blend=blend), expected[1])


@pytest.mark.parametrize(("blend", "expected"), [("hann", [0, 0, 10 * (1 - 2**-0.5) / 2, 10 * (1 + 2**-0.5) / 2, 10, 10]), ("feather", [0, 0, 10 / 3, 20 / 3, 10, 10])])
def test_blend_weights_are_normalized_and_discard_halo(blend, expected):
    plan = ImageBatch.TilePlan((6, 1), (4, 1), (2, 1), (1, 1))
    predictions = np.full((2, 3, 6), -1000, dtype=np.float32)
    predictions[:, 1, 1:-1] = [[0] * 4, [10] * 4]
    np.testing.assert_allclose(plan.stitch_numpy(predictions, blend=blend), [expected])


def test_large_tiled_big_endian_round_trip():
    size = (341, 207)
    values = np.arange(size[0] * size[1], dtype=np.uint32).astype(">u2").reshape(size[1], size[0])
    image = Image.frombytes("I;16B", size, values.tobytes())
    plan = ImageBatch.TilePlan(size, (89, 63), stride=(53, 47), halo=(5, 3))
    tiles = plan.to_numpy(image)
    np.testing.assert_array_equal(plan.stitch_numpy(tiles), image.to_numpy(layout="CHW"))


def test_tiles_and_letterbox_torch_without_numpy(monkeypatch):
    import builtins

    import torch

    original_import = builtins.__import__

    def without_numpy(name, *args, **kwargs):
        if name == "numpy":
            raise ImportError("NumPy disabled")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_numpy)
    image = Image.new("L", (5, 4), 128)
    model, geometry = ImageBatch.Letterbox((6, 6), "L").to_torch(image)
    assert model.shape == (1, 6, 6) and model.dtype == torch.float32
    assert geometry.content_box == (0, 0, 6, 5)
    plan = ImageBatch.TilePlan(image.size, (3, 3), (1, 2), (1, 2))
    tiles = plan.to_torch(image, normalize=False, mean=(2,), std=(2,))
    image.close()
    prediction = tiles.to(torch.float64).requires_grad_()
    result = plan.stitch_torch(prediction)
    assert result.is_contiguous() and result.device.type == "cpu" and not result.requires_grad
    assert torch.equal(result, torch.full((1, 4, 5), 63.0))


def test_tile_validation():
    with pytest.raises(ValueError, match="stride"):
        ImageBatch.TilePlan((4, 4), (2, 2), (3, 1))
    plan = ImageBatch.TilePlan((4, 4), (2, 2))
    with pytest.raises(ValueError, match="match image size"):
        plan.to_numpy(Image.new("RGB", (2, 3)))
    with pytest.raises(ValueError, match="prediction shape"):
        plan.stitch_numpy(np.empty((2, 3, 2, 2)))
    with pytest.raises(ValueError, match="blend"):
        plan.stitch_numpy(np.empty((4, 3, 2, 2)), blend="unknown")
