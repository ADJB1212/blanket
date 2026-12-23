from __future__ import annotations

from copy import copy, deepcopy
from typing import TYPE_CHECKING

import pytest
from helpers import assert_image_properties, assert_pixels_equal, assert_raises

from blanket import Image, ImageChops, ImageEnhance

if TYPE_CHECKING:
    from collections.abc import Callable


def test_deepcopy_preserves_metadata_dictionary_identity():
    image = Image.new("L", (1, 1))
    image.info["self"] = image.info
    result = deepcopy(image)
    assert result.info is not image.info
    assert result.info["self"] is result.info


@pytest.mark.parametrize("copier", [Image.Image.copy, copy, deepcopy])
def test_copy_pixels_and_metadata_lists_are_independent(copier: Callable[[Image.Image], Image.Image]) -> None:
    image = Image.new("RGBA", (3, 2), (12, 34, 56, 78))
    image.info["keywords"] = ["original"]
    image.getexif()[305] = "original"
    result = copier(image)
    assert_pixels_equal(result, image)
    result.info["keywords"].append("changed")
    result.getexif()[305] = "changed"
    result.putpixel((0, 0), (1, 2, 3, 4))
    assert image.info["keywords"] == ["original"]
    assert image.getexif()[305] == "original"
    assert image.getpixel((0, 0)) == (12, 34, 56, 78)


@pytest.mark.parametrize("copier", [Image.Image.copy, copy, deepcopy])
def test_copy_preserves_metadata_references_to_image(copier: Callable[[Image.Image], Image.Image]) -> None:
    image = Image.new("L", (2, 1), 30)
    image.info["source"] = image
    result = copier(image)
    assert result.info["source"] is (result if copier is deepcopy else image)


@pytest.mark.parametrize("operation", [ImageChops.invert, lambda im: ImageEnhance.Brightness(im).enhance(0.5)])
def test_operation_copies_metadata_and_serializes_pending_exif(operation):
    image = Image.new("RGB", (3, 2))
    image.getexif()[305] = "pending"
    assert operation(image).getexif()[305] == "pending"
    image.info["keywords"] = ["source"]
    result = operation(image)
    result.info["keywords"].append("result")
    assert image.info["keywords"] == ["source"]
    assert result.getexif()[305] == "pending"


def test_deepcopy_nested_metadata_is_independent() -> None:
    image = Image.new("L", (2, 1), 30)
    image.info["metadata"] = {"nested": [1, 2]}
    result = deepcopy(image)
    result.info["metadata"]["nested"].append(3)
    assert image.info["metadata"] == {"nested": [1, 2]}


def test_copy_retains_dictionary_metadata_references_like_pillow() -> None:
    image = Image.new("L", (2, 1), 30)
    image.info["metadata"] = {"nested": [1, 2]}
    result = image.copy()
    assert result.info["metadata"] is image.info["metadata"]


@pytest.mark.parametrize("copier", [Image.Image.copy, copy, deepcopy])
def test_copy_indexed_palette_is_independent(copier: Callable[[Image.Image], Image.Image]) -> None:
    image = Image.new("P", (3, 2), 0)
    image.putpalette([20, 40, 60, 100, 120, 140])
    result = copier(image)
    result.putpalette([10, 30, 50, 100, 120, 140])
    assert image.convert("RGB").getpixel((0, 0)) == (20, 40, 60)
    assert result.convert("RGB").getpixel((0, 0)) == (10, 30, 50)


def test_transform_copies_nested_metadata() -> None:
    image = Image.new("RGB", (3, 2))
    image.info["keywords"] = ["original"]
    transformed = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    transformed.info["keywords"].append("changed")
    assert image.info["keywords"] == ["original"]


@pytest.mark.parametrize("bit_depth", [10, 12, 16])
@pytest.mark.parametrize("copier", [Image.Image.copy, copy, deepcopy])
def test_copy_preserves_high_depth_samples(bit_depth: int, copier: Callable[[Image.Image], Image.Image]) -> None:
    image = Image.frombytes("RGBA", (3, 2), b"\x00\x02\x2c\x01\xbc\x02\x20\x03" * 6, bit_depth=bit_depth)
    result = copier(image)
    assert_image_properties(result, bit_depth=bit_depth, mode=image.mode, pixels=image.tobytes())


@pytest.mark.parametrize("copier", [Image.Image.copy, copy, deepcopy])
def test_copy_closed_image_raises(copier: Callable[[Image.Image], Image.Image]) -> None:
    image = Image.new("RGB", (1, 1))
    image.close()
    assert_raises(ValueError, lambda: copier(image), match="closed")
