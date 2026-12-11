"""
Pillow-compatible channel operations with native Rust pixel processing.

Arithmetic supports matching 8-bit `L`, `LA`, `RGB`, `RGBA`, `HSV`, `CMYK`,
`YCbCr`, `LAB`, and indexed `P`/`PA` images. All channels, including alpha,
participate. Binary arithmetic crops to the top-left overlap. Logical
operations accept bilevel mode `1` images.

Unsigned 10/12/16-bit L/RGB/RGBA and 16-bit scalar arithmetic retains sample
precision. Normalized operations use the depth's maximum instead of 255;
modulo operations wrap at that maximum plus one. Alpha participates.
"""

from __future__ import annotations

from contextlib import suppress

from . import Image
from ._blanket import chops_binary, chops_invert, chops_offset

__all__ = [
    "add",
    "add_modulo",
    "blend",
    "composite",
    "constant",
    "darker",
    "difference",
    "duplicate",
    "hard_light",
    "invert",
    "lighter",
    "logical_and",
    "logical_or",
    "logical_xor",
    "multiply",
    "offset",
    "overlay",
    "screen",
    "soft_light",
    "subtract",
    "subtract_modulo",
]


def _logical(image1: Image.Image, image2: Image.Image, operation: str) -> Image.Image:
    """Validate bilevel inputs and apply a native logical operation."""
    if image1.mode != "1" or image2.mode != "1":
        raise ValueError("image has wrong mode")
    result = Image.Image(chops_binary(image1._native, image2._native, operation, 1.0, 0))
    result.info.update(image1._metadata_info())
    return result


def logical_and(image1: Image.Image, image2: Image.Image) -> Image.Image:
    """
    Return the bitwise AND of two bilevel images.

    Args:
        image1: First mode 1 image; output uses the top-left overlap.
        image2: Second mode 1 image.

    Returns:
        A new mode 1 image of the top-left overlap.

    Raises:
        ValueError: Either image is not mode 1.

    Examples:
        ```python
        from blanket import Image, ImageChops

        white = Image.new("1", (2, 2), 1)
        black = Image.new("1", (2, 2), 0)
        assert ImageChops.logical_and(white, black).getpixel((0, 0)) == 0
        ```

    """
    return _logical(image1, image2, "and")


def logical_or(image1: Image.Image, image2: Image.Image) -> Image.Image:
    """
    Return the bitwise OR of two bilevel images.

    Args:
        image1: First mode 1 image; output uses the top-left overlap.
        image2: Second mode 1 image.

    Returns:
        A new mode 1 image of the top-left overlap.

    Raises:
        ValueError: Either image is not mode 1.

    Examples:
        ```python
        from blanket import Image, ImageChops

        white = Image.new("1", (2, 2), 1)
        black = Image.new("1", (2, 2), 0)
        assert ImageChops.logical_or(white, black).getpixel((0, 0)) == 255
        ```

    """
    return _logical(image1, image2, "or")


def logical_xor(image1: Image.Image, image2: Image.Image) -> Image.Image:
    """
    Return the bitwise XOR of two bilevel images.

    Args:
        image1: First mode 1 image; output uses the top-left overlap.
        image2: Second mode 1 image.

    Returns:
        A new mode 1 image of the top-left overlap.

    Raises:
        ValueError: Either image is not mode 1.

    Examples:
        ```python
        from blanket import Image, ImageChops

        white = Image.new("1", (2, 2), 1)
        assert ImageChops.logical_xor(white, white).getpixel((0, 0)) == 0
        ```

    """
    return _logical(image1, image2, "xor")


def _binary(image1: Image.Image, image2: Image.Image, operation: str, scale: float = 1.0, offset: int = 0) -> Image.Image:
    """Apply native channel arithmetic and copy metadata from the first image."""
    image1._ensure_loaded()
    image2._ensure_loaded()
    first = image1._native
    second = first if image1 is image2 else image2._native
    result = Image.Image(chops_binary(first, second, operation, scale, offset))
    result.info.update(image1._metadata_info())
    return result


def difference(image1: Image.Image, image2: Image.Image) -> Image.Image:
    """
    Return the absolute difference between corresponding channel values.

    Args:
        image1: First input image; modes and depths must match. Output uses the top-left overlap.
        image2: Second input image.

    Returns:
        A new image of the top-left overlap, in the input mode.

    Raises:
        ValueError: The images do not match in mode or depth.

    Examples:
        ```python
        from blanket import Image, ImageChops

        image = Image.new("RGB", (8, 8), (40, 100, 180))
        other = Image.new("RGB", image.size, "white")
        result = ImageChops.difference(image, other)
        ```

    """
    return _binary(image1, image2, "difference")


def multiply(image1: Image.Image, image2: Image.Image) -> Image.Image:
    """
    Multiply channel values and divide by the sample maximum (255 at 8 bits).

    Args:
        image1: First input image; modes and depths must match. Output uses the top-left overlap.
        image2: Second input image.

    Returns:
        A new image of the top-left overlap, in the input mode.

    Raises:
        ValueError: The images do not match in mode or depth.

    Examples:
        ```python
        from blanket import Image, ImageChops

        image = Image.new("RGB", (8, 8), (40, 100, 180))
        other = Image.new("RGB", image.size, "white")
        result = ImageChops.multiply(image, other)
        ```

    """
    return _binary(image1, image2, "multiply")


def screen(image1: Image.Image, image2: Image.Image) -> Image.Image:
    """
    Invert, multiply, and invert again to lighten the inputs.

    Args:
        image1: First input image; modes and depths must match. Output uses the top-left overlap.
        image2: Second input image.

    Returns:
        A new image of the top-left overlap, in the input mode.

    Raises:
        ValueError: The images do not match in mode or depth.

    Examples:
        ```python
        from blanket import Image, ImageChops

        image = Image.new("RGB", (8, 8), (40, 100, 180))
        other = Image.new("RGB", image.size, "white")
        result = ImageChops.screen(image, other)
        ```

    """
    return _binary(image1, image2, "screen")


def lighter(image1: Image.Image, image2: Image.Image) -> Image.Image:
    """
    Return the larger value in each channel.

    Args:
        image1: First input image; modes and depths must match. Output uses the top-left overlap.
        image2: Second input image.

    Returns:
        A new image of the top-left overlap, in the input mode.

    Raises:
        ValueError: The images do not match in mode or depth.

    Examples:
        ```python
        from blanket import Image, ImageChops

        image = Image.new("RGB", (8, 8), (40, 100, 180))
        other = Image.new("RGB", image.size, "white")
        result = ImageChops.lighter(image, other)
        ```

    """
    return _binary(image1, image2, "lighter")


def darker(image1: Image.Image, image2: Image.Image) -> Image.Image:
    """
    Return the smaller value in each channel.

    Args:
        image1: First input image; modes and depths must match. Output uses the top-left overlap.
        image2: Second input image.

    Returns:
        A new image of the top-left overlap, in the input mode.

    Raises:
        ValueError: The images do not match in mode or depth.

    Examples:
        ```python
        from blanket import Image, ImageChops

        image = Image.new("RGB", (8, 8), (40, 100, 180))
        other = Image.new("RGB", image.size, "white")
        result = ImageChops.darker(image, other)
        ```

    """
    return _binary(image1, image2, "darker")


def add(image1: Image.Image, image2: Image.Image, scale: float = 1.0, offset: int = 0) -> Image.Image:
    """
    Add channels, divide by scale, add offset, and clip to the sample range.

    Args:
        image1: First input image; modes and depths must match. Output uses the top-left overlap.
        image2: Second input image.
        scale: Divisor applied before the offset; must be nonzero.
        offset: Value added after scaling.

    Returns:
        A new image of the top-left overlap, clipped to the sample range.

    Raises:
        ValueError: The images do not match, or ``scale`` is zero.

    Examples:
        ```python
        from blanket import Image, ImageChops

        image = Image.new("RGB", (8, 8), (40, 100, 180))
        other = Image.new("RGB", image.size, "white")
        result = ImageChops.add(image, other)
        ```

    """
    return _binary(image1, image2, "add", scale, offset)


def subtract(image1: Image.Image, image2: Image.Image, scale: float = 1.0, offset: int = 0) -> Image.Image:
    """
    Subtract channels, divide by scale, add offset, and clip to the sample range.

    Args:
        image1: First input image; modes and depths must match. Output uses the top-left overlap.
        image2: Second input image.
        scale: Divisor applied before the offset; must be nonzero.
        offset: Value added after scaling.

    Returns:
        A new image of the top-left overlap, clipped to the sample range.

    Raises:
        ValueError: The images do not match, or ``scale`` is zero.

    Examples:
        ```python
        from blanket import Image, ImageChops

        image = Image.new("RGB", (8, 8), (40, 100, 180))
        other = Image.new("RGB", image.size, "white")
        result = ImageChops.subtract(image, other)
        ```

    """
    return _binary(image1, image2, "subtract", scale, offset)


def add_modulo(image1: Image.Image, image2: Image.Image) -> Image.Image:
    """
    Add channels with wraparound modulo 2 ** bit_depth (256 at 8 bits).

    Args:
        image1: First input image; modes and depths must match. Output uses the top-left overlap.
        image2: Second input image.

    Returns:
        A new image of the top-left overlap, in the input mode.

    Raises:
        ValueError: The images do not match in mode or depth.

    Examples:
        ```python
        from blanket import Image, ImageChops

        image = Image.new("RGB", (8, 8), (40, 100, 180))
        other = Image.new("RGB", image.size, "white")
        result = ImageChops.add_modulo(image, other)
        ```

    """
    return _binary(image1, image2, "add_modulo")


def subtract_modulo(image1: Image.Image, image2: Image.Image) -> Image.Image:
    """
    Subtract channels with wraparound modulo 2 ** bit_depth (256 at 8 bits).

    Args:
        image1: First input image; modes and depths must match. Output uses the top-left overlap.
        image2: Second input image.

    Returns:
        A new image of the top-left overlap, in the input mode.

    Raises:
        ValueError: The images do not match in mode or depth.

    Examples:
        ```python
        from blanket import Image, ImageChops

        image = Image.new("RGB", (8, 8), (40, 100, 180))
        other = Image.new("RGB", image.size, "white")
        result = ImageChops.subtract_modulo(image, other)
        ```

    """
    return _binary(image1, image2, "subtract_modulo")


def soft_light(image1: Image.Image, image2: Image.Image) -> Image.Image:
    """
    Combine images using Pillow's soft-light blend.

    Args:
        image1: First input image; modes and depths must match. Output uses the top-left overlap.
        image2: Second input image.

    Returns:
        A new image of the top-left overlap, in the input mode.

    Raises:
        ValueError: The images do not match in mode or depth.

    Examples:
        ```python
        from blanket import Image, ImageChops

        image = Image.new("RGB", (8, 8), (40, 100, 180))
        other = Image.new("RGB", image.size, "white")
        result = ImageChops.soft_light(image, other)
        ```

    """
    return _binary(image1, image2, "soft_light")


def hard_light(image1: Image.Image, image2: Image.Image) -> Image.Image:
    """
    Multiply or screen according to the second image's channel values.

    Args:
        image1: First input image; modes and depths must match. Output uses the top-left overlap.
        image2: Second input image.

    Returns:
        A new image of the top-left overlap, in the input mode.

    Raises:
        ValueError: The images do not match in mode or depth.

    Examples:
        ```python
        from blanket import Image, ImageChops

        image = Image.new("RGB", (8, 8), (40, 100, 180))
        other = Image.new("RGB", image.size, "white")
        result = ImageChops.hard_light(image, other)
        ```

    """
    return _binary(image1, image2, "hard_light")


def overlay(image1: Image.Image, image2: Image.Image) -> Image.Image:
    """
    Multiply or screen according to the first image's channel values.

    Args:
        image1: First input image; modes and depths must match. Output uses the top-left overlap.
        image2: Second input image.

    Returns:
        A new image of the top-left overlap, in the input mode.

    Raises:
        ValueError: The images do not match in mode or depth.

    Examples:
        ```python
        from blanket import Image, ImageChops

        image = Image.new("RGB", (8, 8), (40, 100, 180))
        other = Image.new("RGB", image.size, "white")
        result = ImageChops.overlay(image, other)
        ```

    """
    return _binary(image1, image2, "overlay")


def invert(image: Image.Image) -> Image.Image:
    """
    Subtract every channel, including alpha, from the sample maximum.

    Args:
        image: Input image.

    Returns:
        A new image with each channel inverted.

    Raises:
        ValueError: The image mode cannot be inverted.

    Examples:
        ```python
        from blanket import Image, ImageChops

        image = Image.new("RGB", (8, 8), (40, 100, 180))
        result = ImageChops.invert(image)
        ```

    """
    image._ensure_loaded()
    result = Image.Image(chops_invert(image._native))
    result.info.update(image._metadata_info())
    key = image.info.get("transparency")
    if key is not None and image.mode in ("1", "L", "RGB"):
        maximum = 1 if image.mode == "1" else (1 << image.bit_depth) - 1
        with suppress(TypeError, ValueError):
            samples = Image._png_key_samples(image.mode, key, maximum)
            result.info["transparency"] = tuple(maximum - sample for sample in samples) if image.mode == "RGB" else maximum - samples[0]
    return result


def offset(image: Image.Image, xoffset: int, yoffset: int | None = None) -> Image.Image:
    """
    Translate with wraparound; the vertical offset defaults to xoffset.

    Args:
        image: Input image.
        xoffset: Horizontal translation in pixels; pixels wrap around.
        yoffset: Vertical translation, or None to use the horizontal offset.

    Returns:
        A new image of the same size, with pixels wrapped around the edges.

    Examples:
        ```python
        from blanket import Image, ImageChops

        image = Image.new("RGB", (8, 8), (40, 100, 180))
        result = ImageChops.offset(image, xoffset=2, yoffset=1)
        ```

    """
    image._ensure_loaded()
    result = Image.Image(chops_offset(image._native, xoffset, xoffset if yoffset is None else yoffset))
    result.info.update(image._metadata_info())
    return result


def constant(image: Image.Image, value: int) -> Image.Image:
    """
    Return a constant L image with the input's dimensions.

    Args:
        image: Input image.
        value: Grayscale fill value from 0 through 255.

    Returns:
        A mode ``L`` image filled with ``value``.

    Examples:
        ```python
        from blanket import Image, ImageChops

        image = Image.new("RGB", (8, 8), (40, 100, 180))
        result = ImageChops.constant(image, value=128)
        ```

    """
    return Image.new("L", image.size, value)


def duplicate(image: Image.Image) -> Image.Image:
    """
    Return an independent copy of an image.

    Args:
        image: Input image.

    Returns:
        A copy of ``image``.

    Examples:
        ```python
        from blanket import Image, ImageChops

        image = Image.new("RGB", (8, 8), (40, 100, 180))
        result = ImageChops.duplicate(image)
        ```

    """
    return image.copy()


def blend(image1: Image.Image, image2: Image.Image, alpha: float) -> Image.Image:
    """
    Interpolate two images with a constant blending factor.

    Args:
        image1: First input image; its mode and dimensions must match the second image.
        image2: Second input image.
        alpha: Blending weight: 0 selects the first image and 1 the second; values outside this range extrapolate.

    Returns:
        A new image interpolated between the inputs.

    Raises:
        ValueError: The images differ in mode or size.

    Examples:
        ```python
        from blanket import Image, ImageChops

        image = Image.new("RGB", (8, 8), (40, 100, 180))
        other = Image.new("RGB", image.size, "white")
        result = ImageChops.blend(image, other, alpha=0.5)
        ```

    """
    return Image.blend(image1, image2, alpha)


def composite(image1: Image.Image, image2: Image.Image, mask: Image.Image) -> Image.Image:
    """
    Select between images using an L or RGBA mask.

    Args:
        image1: First input image; its mode and dimensions must match the second image.
        image2: Second input image.
        mask: L or RGBA mask selecting pixels from the first image.

    Returns:
        A new image combining the inputs through ``mask``.

    Raises:
        ValueError: The images or mask are incompatible.

    Examples:
        ```python
        from blanket import Image, ImageChops

        image = Image.new("RGB", (8, 8), (40, 100, 180))
        other = Image.new("RGB", image.size, "white")
        mask = Image.new("L", image.size, 128)
        result = ImageChops.composite(image, other, mask)
        ```

    """
    return Image.composite(image1, image2, mask)
