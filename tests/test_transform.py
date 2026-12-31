"""Public geometric operations compared with Pillow."""

from __future__ import annotations

import struct

import pytest
from helpers import assert_image_properties, assert_raises, image_pair, patterned_pair
from PIL import Image as PILImage, ImageTransform

from blanket import Image


@pytest.mark.parametrize("mode", ["L", "RGB", "RGBA"])
@pytest.mark.parametrize(
    ("method", "data"),
    [
        (Image.AFFINE, (0.3, 0, -0.05, 0, -1.1, 210)),
        (Image.AFFINE, (0.7, 0.2, -2, -0.1, 1.2, 1)),
        (Image.EXTENT, (-2, 1, 280, 208)),
        (Image.PERSPECTIVE, (0.9, 0.1, -1, -0.1, 1.1, 1, 0.002, -0.001)),
        (Image.QUAD, (-1, 1, 2, 211, 277, 208, 280, -2)),
        (Image.MESH, [((0, 0, 259, 193), (-1, 1, 2, 211, 277, 208, 280, -2)), ((31, 17, 241, 181), (0, 0, 0, 211, 277, 211, 277, 0))]),
    ],
)
def test_transform_parallel_rows(mode: str, method: int, data: object, subtests: pytest.Subtests) -> None:
    size = (277, 211)
    raw = bytes((i * 37 + i // 7) % 256 for i in range(size[0] * size[1] * len(mode)))
    image, reference = image_pair(mode, size, raw)
    for resample in (0, 2, 3):
        with subtests.test(resample=resample):
            actual = image.transform((259, 193), method, data, resample, fillcolor=17)
            expected = reference.transform((259, 193), method, data, resample, fillcolor=17)
            assert actual.tobytes() == expected.tobytes()


@pytest.mark.parametrize("mode", ["L", "RGB", "RGBA"])
@pytest.mark.parametrize("method", list(Image.Transpose))
def test_transpose_metadata_and_lifetime_are_independent(mode: str, method: int) -> None:
    image, _ = patterned_pair(mode, (13, 9), divisor=7)
    image.info["test"] = 42
    result = image.transpose(method)
    pixels = result.tobytes()
    assert result.info == image.info
    assert result.info is not image.info
    image.close()
    assert result.tobytes() == pixels


@pytest.mark.parametrize("mode", ["L", "LA", "RGB", "RGBA"])
@pytest.mark.parametrize(
    ("method", "data"),
    [
        (Image.AFFINE, (1, 0, 0, 0, 1, 0)),
        (Image.AFFINE, (0.7, 0.2, -2, -0.1, 1.2, 1)),
        (Image.EXTENT, (-2, 1, 15, 8)),
        (Image.PERSPECTIVE, (0.9, 0.1, -1, -0.1, 1.1, 1, 0.02, -0.01)),
        (Image.QUAD, (-1, 1, 2, 10, 12, 8, 14, -2)),
        (Image.MESH, [((0, 0, 10, 8), (0, 0, 0, 9, 13, 9, 13, 0)), ((4, 3, 17, 12), (-2, -2, -2, 10, 14, 10, 14, -2))]),
        (Image.MESH, [((-2, -3, 8, 7), (0, 0, 0, 9, 13, 9, 13, 0))]),
        (Image.MESH, []),
    ],
)
def test_transform_parity(mode: str, method: int, data: object, subtests: pytest.Subtests) -> None:
    image, reference = patterned_pair(mode, (13, 9), divisor=7)
    image.info["test"] = 42
    for resample in (0, 2, 3):
        for fillcolor in (None, "#12345680", 17):
            for size in ((13, 9), (19, 14)):
                with subtests.test(resample=resample, fillcolor=fillcolor, size=size):
                    result = image.transform(size, method, data, resample, fillcolor=fillcolor)
                    expected = reference.transform(size, method, data, resample, fillcolor=fillcolor)
                    assert_image_properties(result, size=expected.size, mode=expected.mode, pixels=expected.tobytes(), info=image.info)
                    assert result.info is not image.info


@pytest.mark.parametrize("mode", ["L", "RGB", "RGBA"])
@pytest.mark.parametrize("fillcolor", [None, 17])
@pytest.mark.parametrize(
    ("method", "data"),
    [
        (Image.PERSPECTIVE, (0.87, 0.14, -1.3, -0.12, 1.06, 0.7, 0.015, -0.009)),
        (Image.QUAD, (-1.4, 0.8, 1.7, 9.3, 12.6, 8.1, 14.2, -1.6)),
        (Image.MESH, [((-3, -2, 22, 16), (-1.4, 0.8, 1.7, 9.3, 12.6, 8.1, 14.2, -1.6)), ((5, 4, 28, 19), (0.3, -0.8, -0.5, 9.4, 13.1, 8.2, 12.5, 0.7))]),
    ],
)
def test_nearest_warp_fractional_clipped(mode: str, fillcolor: object, method: int, data: object) -> None:
    image, reference = patterned_pair(mode, (13, 9), divisor=7)
    actual = image.transform((25, 18), method, data, Image.Resampling.NEAREST, fillcolor=fillcolor)
    expected = reference.transform((25, 18), method, data, PILImage.Resampling.NEAREST, fillcolor=fillcolor)
    assert actual.tobytes() == expected.tobytes()


@pytest.mark.parametrize("mode", ["L", "RGB", "RGBA", "F"])
@pytest.mark.parametrize("resample", [0, 2, 3])
@pytest.mark.parametrize("box", [(-4, 0, -1, 4), (9, 0, 12, 4), (0, -5, 4, -1), (-4, -2, 4, 5)])
def test_mesh_boxes_outside_canvas(mode: str, resample: int, box: tuple[int, int, int, int]) -> None:
    raw = b"".join(struct.pack("f", i * 3) for i in range(64)) if mode == "F" else bytes(range(64)) * len(mode)
    image, reference = Image.frombytes(mode, (8, 8), raw), PILImage.frombytes(mode, (8, 8), raw)
    data = [(box, (0, 0, 0, 8, 8, 8, 8, 0))]
    assert image.transform((8, 8), Image.MESH, data, resample).tobytes() == reference.transform((8, 8), PILImage.Transform.MESH, data, resample).tobytes()


@pytest.mark.parametrize("matrix", [(0.7, 0.2, -2, -0.1, 1.2, 1), (1 / 3, 0, 0, 0, 1 / 7, 0), (0.1, 0.3, 0.5, -0.3, 0.1, 6)])
def test_float_nearest_affine_matches_pillow(matrix: tuple[float, ...]) -> None:
    raw = struct.pack("169f", *range(169))
    actual = Image.frombytes("F", (13, 13), raw).transform((39, 41), Image.AFFINE, matrix)
    expected = PILImage.frombytes("F", (13, 13), raw).transform((39, 41), PILImage.Transform.AFFINE, matrix)
    assert actual.tobytes() == expected.tobytes()


def test_transform_getdata() -> None:
    image, reference = patterned_pair("RGB", (13, 9), divisor=7)
    method = ImageTransform.AffineTransform((1, 0, -2, 0, 1, 3))
    assert image.transform((8, 7), method).tobytes() == reference.transform((8, 7), method).tobytes()


def test_transform_handler() -> None:
    class Handler(Image.ImageTransformHandler):
        def transform(self, size, image, resample=0, fill=1):
            assert size == (8, 7)
            assert resample == 2
            assert fill == 0
            return image.crop((0, 0, *size))

    image, _ = patterned_pair("RGB", (13, 9), divisor=7)
    assert image.transform((8, 7), Handler(), resample=2, fill=0).size == (8, 7)


@pytest.mark.parametrize(("method", "data", "resample"), [(99, (), 0), (0, None, 0), (0, (1, 2), 0), (0, (1, 0, 0, 0, 1, 0), 1), (2, (float("nan"),) * 8, 0)])
def test_invalid_transform(method: int, data: object, resample: int) -> None:
    image, _ = patterned_pair("L", (13, 9), divisor=7)
    assert_raises(ValueError, lambda: image.transform((5, 5), method, data, resample))


@pytest.mark.parametrize("size", [(0, 3), (3, 0), (0, 0)])
def test_empty_extent_transform(size: tuple[int, int]) -> None:
    source = Image.new("RGB", (3, 3), "red")
    result = source.transform(size, Image.EXTENT, (0, 0, 3, 3))
    assert result.size == size
    assert result.mode == source.mode
    assert result.tobytes() == b""


def test_closed_and_invalid_transpose() -> None:
    image, _ = patterned_pair("L", (13, 9), divisor=7)
    assert_raises(ValueError, lambda: image.transpose(7))
    image.close()
    assert_raises(ValueError, lambda: image.transpose(Image.TRANSPOSE))
    assert_raises(ValueError, lambda: image.transform((5, 5), Image.AFFINE, (1, 0, 0, 0, 1, 0)))


@pytest.mark.parametrize("scale", [0.1, 0.2, 0.3, 1.1])
def test_nearest_fractional_boundaries(scale: float) -> None:
    image, reference = patterned_pair("L", (13, 9), divisor=7)
    data = (scale, 0, -0.05, 0, scale, 0)
    assert image.transform((80, 80), Image.AFFINE, data).tobytes() == reference.transform((80, 80), PILImage.Transform.AFFINE, data).tobytes()


@pytest.mark.parametrize("mode", ["L", "RGB", "RGBA"])
@pytest.mark.parametrize("extent", [(80.0, 60.0, 720.0, 540.0), (799.9, 599.9, 0.1, 0.1), (0.1, 0.1, 10.1, 10.1), (3.5, 2.5, 3.5, 2.5), (-10.0, -10.0, 810.0, 610.0)])
def test_nearest_extent_gather(mode: str, extent: tuple[float, float, float, float], subtests: pytest.Subtests) -> None:
    raw = bytes((i * 37 + i // 7) % 256 for i in range(800 * 600 * len(mode)))
    image, reference = image_pair(mode, (800, 600), raw)
    for target in ((15, 17), (16, 16), (33, 31), (400, 300), (800, 600)):
        with subtests.test(target=target):
            actual = image.transform(target, Image.EXTENT, extent, fillcolor=19)
            expected = reference.transform(target, PILImage.Transform.EXTENT, extent, fillcolor=19)
            assert actual.tobytes() == expected.tobytes()


@pytest.mark.parametrize("size", [(0, 5), (5, 0), (0, 0)])
def test_empty_affine_and_transpose(size: tuple[int, int]) -> None:
    image, _ = patterned_pair("L", (13, 9), divisor=7)
    result = image.transform(size, Image.AFFINE, (1, 0, 0, 0, 1, 0))
    assert_image_properties(result, size=size, pixels=b"")
    assert result.transpose(Image.TRANSPOSE).size == size[::-1]


@pytest.mark.parametrize("resample", [0, 2, 3])
def test_singular_perspective(resample: int) -> None:
    image, reference = patterned_pair("L", (13, 9), divisor=7)
    data = (1, 0, 0, 0, 1, 0, -2, 0)
    assert image.transform((5, 5), Image.PERSPECTIVE, data, resample).tobytes() == reference.transform((5, 5), PILImage.Transform.PERSPECTIVE, data, resample).tobytes()
