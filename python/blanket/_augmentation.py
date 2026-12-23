"""Random geometric and photometric steps for ImageBatch pipelines."""

from __future__ import annotations

__lazy_modules__ = {"math", "random"}

from dataclasses import dataclass
from itertools import batched
from math import cos, exp, isfinite, log, radians, sin, sqrt, tan
from operator import index
from random import Random
from typing import TYPE_CHECKING

from . import Image, ImageEnhance
from ._blanket import _deterministic_seed, _replay_keypoints, _shift_hue

if TYPE_CHECKING:
    from collections.abc import Iterable
    from typing import Literal

type _Range = tuple[float, float]
type _Color = str | int | tuple[int, ...]
type _Box = tuple[int, int, int, int]
type _Point = tuple[float, float]
type _Matrix = tuple[float, float, float, float, float, float]
type _Adjustment = Literal["brightness", "contrast", "saturation", "hue"]
type _Sample = CropReplay | AffineReplay | JitterReplay | EraseReplay

_RECTANGLE_ATTEMPTS = 10
_MAX_F32 = float.fromhex("0x1.fffffep127")
_IDENTITY = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0)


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


@dataclass(frozen=True, slots=True)
class CropReplay:
    """
    Hold one sampled crop and resize.

    Attributes:
        box: ``(left, top, right, bottom)`` in the input coordinates of this
            step. Right and bottom are exclusive.
        size: Resized output dimensions in ``(width, height)`` order.
        resample: Filter selected for the image resize.

    """

    box: _Box
    size: tuple[int, int]
    resample: int

    def _apply(self, image: Image.Image) -> Image.Image:
        return image.resize(self.size, self.resample, box=self.box)

    def _point(self, x: float, y: float) -> _Point:
        left, top, right, bottom = self.box
        width, height = self.size
        return (x - left) * width / (right - left), (y - top) * height / (bottom - top)


@dataclass(frozen=True, slots=True)
class AffineReplay:
    """
    Hold one sampled affine transform on a canvas of the same size.

    Attributes:
        matrix: Destination-to-source coefficients ``(a, b, c, d, e, f)``.
            The source coordinates for a destination point ``(x, y)`` are
            ``(a*x + b*y + c, d*x + e*y + f)``.
        resample: Filter selected for image sampling.
        fill: Color outside the input bounds, interpreted by ``Image.Image.transform``.

    """

    matrix: _Matrix
    resample: int
    fill: _Color | None

    def _apply(self, image: Image.Image) -> Image.Image:
        if self.matrix == _IDENTITY:
            return image
        return image.transform(image.size, Image.Transform.AFFINE, self.matrix, resample=self.resample, fillcolor=self.fill)

    def _forward(self) -> _Matrix:
        a, b, c, d, e, f = self.matrix
        scale = max(abs(a), abs(b), abs(d), abs(e))
        if scale == 0 or not isfinite(scale):
            raise ValueError("affine replay matrix cannot be inverted")
        a, b, d, e = a / scale, b / scale, d / scale, e / scale
        determinant = a * e - b * d
        if determinant == 0:
            raise ValueError("affine replay matrix cannot be inverted")
        a, b, d, e = e / determinant / scale, -b / determinant / scale, -d / determinant / scale, a / determinant / scale
        forward = (a, b, -a * c - b * f, d, e, -d * c - e * f)
        if not all(map(isfinite, forward)):
            raise ValueError("affine replay matrix cannot be inverted")
        return forward


@dataclass(frozen=True, slots=True)
class JitterReplay:
    """
    Hold the sampled color adjustments and their application order.

    Attributes:
        adjustments: Ordered ``(name, value)`` pairs. Brightness, contrast,
            and saturation use multiplicative factors. Hue uses turns.

    """

    adjustments: tuple[tuple[_Adjustment, float], ...]

    def _apply(self, image: Image.Image) -> Image.Image:
        enhancers = {"brightness": ImageEnhance.Brightness, "contrast": ImageEnhance.Contrast, "saturation": ImageEnhance.Color}
        for name, factor in self.adjustments:
            if name == "hue":
                image = _hue(image, factor)
            elif factor != 1:
                image = enhancers[name](image).enhance(factor)
        return image


@dataclass(frozen=True, slots=True)
class EraseReplay:
    """
    Hold a sampled erase rectangle or a skipped erase.

    Attributes:
        box: ``(left, top, right, bottom)`` in this step's input coordinates,
            with exclusive right and bottom edges. ``None`` means the step was skipped.
        fill: Color interpreted by ``Image.Image.paste``.

    """

    box: _Box | None
    fill: _Color

    def _apply(self, image: Image.Image) -> Image.Image:
        if self.box is None:
            return image
        result = image.copy()
        result.paste(self.fill, self.box)
        return result


@dataclass(frozen=True, slots=True)
class AugmentationReplay:
    """
    Replay an ordered set of sampled steps on an image or its annotations.

    Coordinates use pixel edges, with the top-left pixel centered at (0.5, 0.5).
    Point and box mappings can extend outside the output canvas. The caller
    can use ``output_size`` to clip boxes or update point visibility.

    Attributes:
        source_size: Original image dimensions in ``(width, height)`` order.
        output_size: Augmented image dimensions in the same order.
        steps: Sampled crop, affine, jitter, and erase records in pipeline
            order. Each record uses the coordinate system at its own step.

    """

    source_size: tuple[int, int]
    output_size: tuple[int, int]
    steps: tuple[_Sample, ...]

    def _check_size(self, image: Image.Image) -> None:
        if image.size != self.source_size:
            raise ValueError(f"replay requires source size {self.source_size}, got {image.size}")

    def apply(self, image: Image.Image) -> Image.Image:
        """
        Apply the recorded geometry, color adjustments, and erasing.

        Args:
            image: Source image matching ``source_size`` and compatible with
                the recorded filters, color adjustments, and fill colors.

        Returns:
            An independent image of ``output_size``. Replaying the original
            source with the same mode and pixels reproduces the augmentation.

        Raises:
            ValueError: The image size differs from ``source_size`` or a
                recorded operation is unsupported for the supplied image.

        """
        self._check_size(image)
        result = image
        for step in self.steps:
            result = step._apply(result)
        return image.copy() if result is image else result

    def transform_mask(self, mask: Image.Image, *, fill: _Color = 0, erase_fill: _Color | None = None) -> Image.Image:
        """
        Replay geometry with nearest-neighbor sampling to preserve mask labels.

        Color jitter is skipped. Erase steps are skipped by default, so
        the returned mask continues to describe occluded pixels.

        Args:
            mask: Label image matching ``source_size``.
            fill: Label assigned to pixels outside an affine step's input bounds.
            erase_fill: Optional label to paint into recorded erase rectangles.
                Use an ignore label here when training should ignore erased pixels.

        Returns:
            An independent label image of ``output_size``.

        Raises:
            ValueError: The mask size differs from ``source_size`` or the
                mask mode is incompatible with a recorded operation or fill.

        """
        self._check_size(mask)
        result = mask
        for step in self.steps:
            if isinstance(step, CropReplay):
                result = result.resize(step.size, Image.Resampling.NEAREST, box=step.box)
            elif isinstance(step, AffineReplay) and step.matrix != _IDENTITY:
                result = result.transform(result.size, Image.Transform.AFFINE, step.matrix, resample=Image.Resampling.NEAREST, fillcolor=fill)
            elif isinstance(step, EraseReplay) and erase_fill is not None:
                result = EraseReplay(step.box, erase_fill)._apply(result)
        return mask.copy() if result is mask else result

    def transform_keypoints(self, points: Iterable[_Point]) -> list[_Point]:
        """
        Map keypoints from the source to the output canvas.

        Args:
            points: ``(x, y)`` pairs in source pixel-edge coordinates.

        Returns:
            Transformed points in input order, including points that map
            outside the output canvas. Color jitter and erasing do not move points.

        Raises:
            ValueError: A recorded affine matrix cannot be inverted.

        """
        result = list(points)
        if len(result) >= 64 and all(isinstance(point, tuple) for point in result):
            geometry = []
            for step in self.steps:
                if isinstance(step, CropReplay):
                    left, top, right, bottom = step.box
                    width, height = step.size
                    if left == right or top == bottom:
                        raise ZeroDivisionError("division by zero")
                    geometry.append((0, (left, top, width, height, right - left, bottom - top)))
                elif isinstance(step, AffineReplay) and step.matrix != _IDENTITY:
                    geometry.append((1, step._forward()))
            return _replay_keypoints(result, geometry) if geometry else result
        for step in self.steps:
            if isinstance(step, CropReplay):
                result = [step._point(x, y) for x, y in result]
            elif isinstance(step, AffineReplay) and step.matrix != _IDENTITY:
                a, b, c, d, e, f = step._forward()
                result = [(a * x + b * y + c, d * x + e * y + f) for x, y in result]
        return result

    def transform_boxes(self, boxes: Iterable[tuple[float, float, float, float]]) -> list[tuple[float, float, float, float]]:
        """
        Map each box's four corners through the recorded geometry.

        Args:
            boxes: Axis-aligned ``(left, top, right, bottom)`` boxes in source
                pixel-edge coordinates.

        Returns:
            One axis-aligned bounding box per input in the same order. Each
            box encloses its corners after the full transform, without clipping
            to the output canvas.

        Raises:
            ValueError: A recorded affine matrix cannot be inverted.

        """
        corners = self.transform_keypoints(point for left, top, right, bottom in boxes for point in ((left, top), (right, top), (right, bottom), (left, bottom)))
        result = []
        for group in batched(corners, 4):
            x, y = zip(*group, strict=True)
            result.append((min(x), min(y), max(x), max(y)))
        return result


class _Augmentation:
    __slots__ = ()

    def __call__(self, image: Image.Image, *, seed: int | None = None) -> Image.Image:
        """
        Apply one random sample to an image and return an independent raster.

        Args:
            image: Source image.
            seed: Optional integer for repeatable parameter sampling.

        Returns:
            The augmented current frame as a new image.

        """
        result = self._apply(image, _random(seed))
        return image.copy() if result is image else result

    def _apply(self, image: Image.Image, rng: Random) -> Image.Image:
        return self._sample(image.size, rng)._apply(image)

    def _sample(self, size: tuple[int, int], rng: Random, /) -> _Sample:
        raise NotImplementedError


@dataclass(frozen=True, slots=True)
class RandomResizedCrop(_Augmentation):
    """
    Resize a random source rectangle to ``size`` in width, height order.

    After ten failed attempts, resize a centered crop with the closest
    allowed aspect ratio.

    Args:
        size: Positive output dimensions in ``(width, height)`` order.
        scale: Positive range of crop areas as fractions of the source area,
            with a maximum of 1.
        ratio: Positive range of crop width-to-height ratios, sampled in log space.
        resample: Filter from ``Image.Resampling`` used for resizing the crop.

    Raises:
        ValueError: The size, scale range, aspect ratio range, or filter is invalid.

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

    def _sample(self, size: tuple[int, int], rng: Random, /) -> CropReplay:
        width, height = size
        if not width or not height:
            raise ValueError("random resized crop requires a nonempty image")
        low, high = self.ratio
        box = _rectangle(size, self.scale, (log(low), log(high)), rng)
        if box is None:
            w = max(1, round(height * high)) if width / height > high else width
            h = max(1, round(width / low)) if width / height < low else height
            x, y = (width - w) // 2, (height - h) // 2
            box = x, y, x + w, y + h
        return CropReplay(box, self.size, self.resample)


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
        """
        Configure rotation, translation, scaling, and horizontal shear.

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

    def _sample(self, size: tuple[int, int], rng: Random, /) -> AffineReplay:
        width, height = size
        low, high = self.degrees
        weight = rng.random()
        rotation = radians(low * (1 - weight) + high * weight)
        limit_x, limit_y = self.translate
        dx = width * rng.uniform(-limit_x, limit_x)
        dy = height * rng.uniform(-limit_y, limit_y)
        scale = rng.uniform(*self.scale)
        shear = tan(radians(rng.uniform(*self.shear)))
        if rotation == dx == dy == shear == 0 and scale == 1:
            return AffineReplay(_IDENTITY, self.resample, self.fill)
        cosine, sine = cos(rotation), sin(rotation)
        # Invert shear, rotation, scale, and translation for destination sampling.
        a, b = (cosine - shear * sine) / scale, (-sine - shear * cosine) / scale
        d, e = sine / scale, cosine / scale
        cx, cy = width / 2, height / 2
        tx, ty = cx + dx, cy + dy
        matrix = (a, b, cx - a * tx - b * ty, d, e, cy - d * tx - e * ty)
        return AffineReplay(matrix, self.resample, self.fill)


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
        """
        Configure independent adjustment ranges.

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

    def _sample(self, _size: tuple[int, int], rng: Random, /) -> JitterReplay:
        adjustments: list[tuple[_Adjustment, float]] = [("brightness", rng.uniform(*self.brightness)), ("contrast", rng.uniform(*self.contrast)), ("saturation", rng.uniform(*self.saturation)), ("hue", rng.uniform(*self.hue))]
        rng.shuffle(adjustments)
        return JitterReplay(tuple(adjustments))


@dataclass(frozen=True, slots=True, kw_only=True)
class RandomErase(_Augmentation):
    """
    Fill a sampled rectangle in the source image.

    If no rectangle fits after ten attempts, keep the pixels unchanged.

    Args:
        probability: Chance of attempting an erase, from 0 to 1 inclusive.
        scale: Positive range of rectangle areas as fractions of the source
            area, with a maximum of 1.
        ratio: Positive range of rectangle width-to-height ratios, sampled in log space.
        fill: Color interpreted by ``Image.Image.paste`` in the source mode.

    Raises:
        ValueError: The probability, scale range, or aspect ratio range is invalid.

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

    def _sample(self, size: tuple[int, int], rng: Random, /) -> EraseReplay:
        if rng.random() >= self.probability or not all(size):
            return EraseReplay(None, self.fill)
        low, high = self.ratio
        return EraseReplay(_rectangle(size, self.scale, (log(low), log(high)), rng), self.fill)
