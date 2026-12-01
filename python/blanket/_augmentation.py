"""Random geometric and photometric steps for ImageBatch pipelines."""

from __future__ import annotations

__lazy_modules__ = {"math", "random"}

from dataclasses import dataclass
from math import cos, exp, isfinite, log, radians, sin, sqrt, tan
from operator import index
from random import Random

from . import Image, ImageEnhance
from ._blanket import _deterministic_seed, _shift_hue

type _Range = tuple[float, float]
type _Color = str | int | tuple[int, ...]
type _Box = tuple[int, int, int, int]

_RECTANGLE_ATTEMPTS = 10
_MAX_F32 = float.fromhex("0x1.fffffep127")


def _range(name: str, bounds: _Range, minimum: float, maximum: float) -> _Range:
    low, high = (float(value) for value in bounds)
    if not (isfinite(low) and isfinite(high) and minimum <= low <= high <= maximum):
        raise ValueError(f"{name} must be an ordered finite range within [{minimum}, {maximum}], got {(low, high)}")
    return low, high


def _positive_range(name: str, bounds: _Range, maximum: float) -> _Range:
    result = _range(name, bounds, 0, maximum)
    if result[0] == 0:
        raise ValueError(f"{name} must be positive")
    return result


def _symmetric_range(name: str, value: float | _Range, limit: float) -> _Range:
    return _range(name, (-value, value) if isinstance(value, (int, float)) else value, -limit, limit)


def _factor_range(name: str, value: float | _Range) -> _Range:
    bounds = (max(0.0, 1.0 - value), 1.0 + value) if isinstance(value, (int, float)) else value
    return _range(name, bounds, 0, _MAX_F32)


def _fill_color(color: _Color) -> _Color:
    if isinstance(color, str):
        return color
    return tuple(index(value) for value in color) if isinstance(color, tuple) else index(color)


def _rectangle(size: tuple[int, int], scale: _Range, log_ratio: _Range, rng: Random) -> _Box | None:
    width, height = size
    for _ in range(_RECTANGLE_ATTEMPTS):
        side = sqrt(width * height * rng.uniform(*scale))
        aspect = exp(rng.uniform(*log_ratio) / 2)
        w, h = round(side * aspect), round(side / aspect)
        if 0 < w <= width and 0 < h <= height:
            x, y = rng.randrange(width - w + 1), rng.randrange(height - h + 1)
            return x, y, x + w, y + h
    return None


def _random(seed: int | None) -> Random:
    return Random(_deterministic_seed() if seed is None else index(seed))


class _Augmentation:
    __slots__ = ()

    def __call__(self, image: Image.Image, *, seed: int | None = None) -> Image.Image:
        """Apply one random sample to an image and return an independent raster.

        Args:
            image: Source image.
            seed: Optional integer for repeatable parameter sampling.
        """
        result = self._apply(image, _random(seed))
        return image.copy() if result is image else result

    def _apply(self, image: Image.Image, rng: Random) -> Image.Image:
        raise NotImplementedError


@dataclass(frozen=True, slots=True)
class RandomResizedCrop(_Augmentation):
    """Resize a random source rectangle to ``size`` in width, height order.

    ``scale`` gives the sampled fraction of source area, and ``ratio`` gives
    rectangle width divided by height, sampled in log space. After ten failed
    attempts, resize a centered crop with the closest allowed aspect ratio.
    """

    size: tuple[int, int]
    scale: _Range = (0.08, 1.0)
    ratio: _Range = (0.75, 4 / 3)
    resample: int = Image.Resampling.BILINEAR

    def __post_init__(self) -> None:
        width, height = (index(value) for value in self.size)
        if not (0 < width < 2**32 and 0 < height < 2**32):
            raise ValueError(f"size must contain two positive 32-bit dimensions, got {(width, height)}")
        object.__setattr__(self, "size", (width, height))
        object.__setattr__(self, "scale", _positive_range("scale", self.scale, 1))
        object.__setattr__(self, "ratio", _positive_range("ratio", self.ratio, float("inf")))
        object.__setattr__(self, "resample", Image.Resampling(index(self.resample)))

    def _apply(self, image: Image.Image, rng: Random) -> Image.Image:
        width, height = image.size
        if not width or not height:
            raise ValueError("random resized crop requires a nonempty image")
        low, high = self.ratio
        box = _rectangle(image.size, self.scale, (log(low), log(high)), rng)
        if box is None:
            w = max(1, round(height * high)) if width / height > high else width
            h = max(1, round(width / low)) if width / height < low else height
            x, y = (width - w) // 2, (height - h) // 2
            box = x, y, x + w, y + h
        return image.resize(self.size, self.resample, box=box)


@dataclass(frozen=True, slots=True, init=False)
class RandomAffine(_Augmentation):
    """Sample a centered affine transform on a canvas of the source size."""

    degrees: _Range
    translate: _Range
    scale: _Range
    shear: _Range
    resample: int
    fill: _Color | None

    def __init__(self, degrees: float | _Range = 0, *, translate: _Range = (0, 0), scale: _Range = (1, 1), shear: float | _Range = 0, resample: int = Image.Resampling.BILINEAR, fill: _Color | None = None) -> None:
        """Configure rotation, translation, scaling, and horizontal shear.

        Args:
            degrees: Counterclockwise rotation range or symmetric magnitude.
            translate: Maximum absolute x and y shifts as fractions of width and height.
            scale: Positive uniform scaling factor range.
            shear: Horizontal shear in degrees, given as a range or symmetric magnitude below 90 degrees.
            resample: NEAREST, BILINEAR, or BICUBIC.
            fill: Color outside the source, interpreted by ``Image.transform``.
        """
        dx, dy = (float(value) for value in translate)
        if not (0 <= dx <= 1 and 0 <= dy <= 1):
            raise ValueError(f"translate fractions must be in [0, 1], got {(dx, dy)}")
        shear_range = _symmetric_range("shear", shear, 90)
        if shear_range[0] == -90 or shear_range[1] == 90:
            raise ValueError("shear angles must be strictly between -90 and 90 degrees")
        method = Image.Resampling(index(resample))
        if method not in (Image.Resampling.NEAREST, Image.Resampling.BILINEAR, Image.Resampling.BICUBIC):
            raise ValueError("random affine supports NEAREST, BILINEAR and BICUBIC")
        object.__setattr__(self, "degrees", _symmetric_range("degrees", degrees, float("inf")))
        object.__setattr__(self, "translate", (dx, dy))
        object.__setattr__(self, "scale", _positive_range("scale", scale, float("inf")))
        object.__setattr__(self, "shear", shear_range)
        object.__setattr__(self, "resample", method)
        object.__setattr__(self, "fill", None if fill is None else _fill_color(fill))

    def _apply(self, image: Image.Image, rng: Random) -> Image.Image:
        width, height = image.size
        low, high = self.degrees
        weight = rng.random()
        rotation = radians(low * (1 - weight) + high * weight)
        limit_x, limit_y = self.translate
        dx = width * rng.uniform(-limit_x, limit_x)
        dy = height * rng.uniform(-limit_y, limit_y)
        scale = rng.uniform(*self.scale)
        shear = tan(radians(rng.uniform(*self.shear)))
        if rotation == dx == dy == shear == 0 and scale == 1:
            return image
        cosine, sine = cos(rotation), sin(rotation)
        # Invert shear, rotation, scale, and translation for destination sampling.
        a, b = (cosine - shear * sine) / scale, (-sine - shear * cosine) / scale
        d, e = sine / scale, cosine / scale
        cx, cy = width / 2, height / 2
        tx, ty = cx + dx, cy + dy
        matrix = (a, b, cx - a * tx - b * ty, d, e, cy - d * tx - e * ty)
        return image.transform(image.size, Image.Transform.AFFINE, matrix, resample=self.resample, fillcolor=self.fill)


def _hue(image: Image.Image, turns: float) -> Image.Image:
    shift = round(turns * 256) % 256
    if not shift or image.mode in ("1", "L", "LA", "I", "I;16", "I;16L", "I;16B", "I;16N", "F"):
        return image
    native, key = _shift_hue(image._native, shift, image._lut_transparency())
    result = Image.Image(native)
    result.info.update(image._metadata_info())
    if key is not None:
        result.info["transparency"] = tuple(key)
    return result


@dataclass(frozen=True, slots=True, init=False)
class ColorJitter(_Augmentation):
    """Sample brightness, contrast, saturation, and hue in random order."""

    brightness: _Range
    contrast: _Range
    saturation: _Range
    hue: _Range

    def __init__(self, *, brightness: float | _Range = 0, contrast: float | _Range = 0, saturation: float | _Range = 0, hue: float | _Range = 0) -> None:
        """Configure independent adjustment ranges.

        Brightness, contrast, and saturation use the corresponding native
        ``ImageEnhance`` operations. Hue uses 8-bit RGB/RGBA and leaves
        grayscale images unchanged.

        Args:
            brightness: Factor range or symmetric deviation from 1, clipped at 0.
            contrast: Factor range or symmetric deviation from 1, clipped at 0.
            saturation: Factor range or symmetric deviation from 1, clipped at 0.
            hue: Range or symmetric magnitude in turns within [-0.5, 0.5].
        """
        object.__setattr__(self, "brightness", _factor_range("brightness", brightness))
        object.__setattr__(self, "contrast", _factor_range("contrast", contrast))
        object.__setattr__(self, "saturation", _factor_range("saturation", saturation))
        object.__setattr__(self, "hue", _symmetric_range("hue", hue, 0.5))

    def _apply(self, image: Image.Image, rng: Random) -> Image.Image:
        adjustments = [(ImageEnhance.Brightness, rng.uniform(*self.brightness)), (ImageEnhance.Contrast, rng.uniform(*self.contrast)), (ImageEnhance.Color, rng.uniform(*self.saturation)), (None, rng.uniform(*self.hue))]
        rng.shuffle(adjustments)
        for enhancer, factor in adjustments:
            if enhancer is None:
                image = _hue(image, factor)
            elif factor != 1:
                image = enhancer(image).enhance(factor)
        return image


@dataclass(frozen=True, slots=True, kw_only=True)
class RandomErase(_Augmentation):
    """Fill a random rectangle using the source mode's ``Image.paste`` color rules.

    ``probability`` controls how often to erase. ``scale`` is a fraction of the
    source area and ``ratio`` is width divided by height, sampled in log space.
    If no rectangle fits after ten attempts, keep the pixels unchanged.
    """

    probability: float = 0.5
    scale: _Range = (0.02, 0.33)
    ratio: _Range = (0.3, 3.3)
    fill: _Color = 0

    def __post_init__(self) -> None:
        probability = float(self.probability)
        if not 0 <= probability <= 1:
            raise ValueError(f"probability must be in [0, 1], got {probability}")
        object.__setattr__(self, "probability", probability)
        object.__setattr__(self, "scale", _positive_range("scale", self.scale, 1))
        object.__setattr__(self, "ratio", _positive_range("ratio", self.ratio, float("inf")))
        object.__setattr__(self, "fill", _fill_color(self.fill))

    def _apply(self, image: Image.Image, rng: Random) -> Image.Image:
        if rng.random() >= self.probability or not all(image.size):
            return image
        low, high = self.ratio
        box = _rectangle(image.size, self.scale, (log(low), log(high)), rng)
        if box is None:
            return image
        result = image.copy()
        result.paste(self.fill, box)
        return result
