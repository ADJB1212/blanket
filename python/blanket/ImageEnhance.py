"""
Pillow-compatible image enhancement classes backed by native kernels.

Color, Contrast, Brightness, and Sharpness operate on 8-bit images, including
`1`, `LA`, `PA`, `HSV`, `CMYK`, `YCbCr`, and `LAB`, as well as 10/12/16-bit
`L`/`RGB`/`RGBA` and the `I;16` variants. High-depth outputs retain their
sample range and storage mode. Finite enhancement factors preserve LA and RGBA alpha.
Indexed-alpha enhancements process palette colors and quantize the result to PA.
"""

from __future__ import annotations

from contextlib import suppress
from typing import TYPE_CHECKING

from . import Image
from ._blanket import enhance_auto, enhance_blend, enhance_brightness, enhance_color, enhance_contrast, enhance_sharpness

if TYPE_CHECKING:
    from collections.abc import Callable

    from ._blanket import _Image

__all__ = ["Brightness", "Color", "Contrast", "Sharpness", "auto"]


def auto(image: Image.Image, strength: float = 1.0) -> Image.Image:
    """
    Adjust tone, color balance, and detail from the visible image content.

    Remove color casts that several independent illuminant estimates agree
    on. Measure noise by brightness range and remove it with non-local
    means. Expand faded tones, correct exposure for the detailed parts of
    the frame, and restore local contrast with a local Laplacian filter.
    Flat graphics such as charts and screenshots are left alone.
    Quality takes priority over speed: expect seconds for large photos,
    more for noisy ones, and several float planes of working memory.

    Args:
        image: L, LA, RGB, RGBA, or I;16 image, including unsigned high depths.
        strength: Fraction of the automatic correction to apply, from 0 to 1.

    Returns:
        A new image with the original mode, depth, alpha, and metadata.
        Transparent pixels are ignored and uniform images remain unchanged.

    Raises:
        ValueError: The mode is unsupported or strength is outside [0, 1].

    Examples:
        ```python
        from blanket import Image, ImageEnhance

        with Image.open("photo.jpg") as image:
            enhanced = ImageEnhance.auto(image, strength=0.75)
        ```

    """
    key = []
    if image.mode in ("L", "RGB") and (value := image._control("transparency")) is not None:
        with suppress(TypeError, ValueError):
            key = Image._png_key_samples(image.mode, value, (1 << image.bit_depth) - 1)
    result = Image.Image(enhance_auto(image._native, strength, key))
    result._info = image._metadata_info()
    return result


class _Enhance:
    """Share factor-based blending between an image and its degenerate form."""

    image: Image.Image
    degenerate: Image.Image

    def _make_degenerate(self, operation: Callable[[_Image], _Image]) -> Image.Image:
        """Build the factor-zero image from direct colors."""
        source = self.image
        if source.mode == "PA":
            source = source.convert("RGBA")
        return Image.Image(operation(source._native))

    def enhance(self, factor: float) -> Image.Image:
        """
        Return an enhanced copy, interpolated by an unrestricted factor.

        Args:
            factor: Enhancement factor: 1 retains the image, 0 gives the degenerate image, and values above 1 strengthen the effect.

        Examples:
            ```python
            from blanket import Image, ImageEnhance

            image = Image.new("RGB", (8, 8), (40, 100, 180))
            enhancer = ImageEnhance.Contrast(image)
            result = enhancer.enhance(1.5)
            ```

        """
        source = self.image
        indexed = source.mode == "PA"
        if indexed:
            if source.size != self.degenerate.size:
                raise ValueError("images do not match")
            if factor == 1:
                return source.copy()
            source = source.convert("RGBA")
        result = Image.Image(enhance_blend(self.degenerate._native, source._native, factor))
        if indexed:
            result = result.convert("PA")
            result.info.update(self.image._metadata_info())
        else:
            result._info = self.image._metadata_info()
        if factor != 1 and "transparency" not in self.degenerate.info:
            # The color key no longer matches the adjusted pixels.
            result.info.pop("transparency", None)
        return result


class Color(_Enhance):
    """Adjust image color balance."""

    def __init__(self, image: Image.Image) -> None:
        """
        Configure Color.

        Args:
            image: Input image.

        Examples:
            ```python
            from blanket import Image, ImageEnhance

            image = Image.new("RGB", (8, 8), (40, 100, 180))
            enhancer = ImageEnhance.Color(image)
            result = enhancer.enhance(1.5)
            ```

        """
        self.image = image
        self.intermediate_mode = "LA" if image.mode == "RGBA" else "L"
        self.degenerate = image if image.mode == "L" else self._make_degenerate(enhance_color)
        if self.degenerate is not image:
            self.degenerate.info.update(image.info)
            self.degenerate.info.pop("transparency", None)


class Contrast(_Enhance):
    """Adjust image contrast around the rounded mean luminance."""

    def __init__(self, image: Image.Image) -> None:
        """
        Configure Contrast.

        Args:
            image: Input image.

        Examples:
            ```python
            from blanket import Image, ImageEnhance

            image = Image.new("RGB", (8, 8), (40, 100, 180))
            enhancer = ImageEnhance.Contrast(image)
            result = enhancer.enhance(1.5)
            ```

        """
        self.image = image
        self.degenerate = self._make_degenerate(enhance_contrast)


class Brightness(_Enhance):
    """Adjust image brightness relative to black."""

    def __init__(self, image: Image.Image) -> None:
        """
        Configure Brightness.

        Args:
            image: Input image.

        Examples:
            ```python
            from blanket import Image, ImageEnhance

            image = Image.new("RGB", (8, 8), (40, 100, 180))
            enhancer = ImageEnhance.Brightness(image)
            result = enhancer.enhance(1.5)
            ```

        """
        self.image = image
        self.degenerate = self._make_degenerate(enhance_brightness)


class Sharpness(_Enhance):
    """Adjust sharpness relative to Pillow's 3x3 smooth filter."""

    def __init__(self, image: Image.Image) -> None:
        """
        Configure Sharpness.

        Args:
            image: Input image.

        Examples:
            ```python
            from blanket import Image, ImageEnhance

            image = Image.new("RGB", (8, 8), (40, 100, 180))
            enhancer = ImageEnhance.Sharpness(image)
            result = enhancer.enhance(1.5)
            ```

        """
        self.image = image
        self.degenerate = self._make_degenerate(enhance_sharpness)
        self.degenerate.info.update(image.info)
