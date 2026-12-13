"""
Staged GPU automatic enhancement matching ImageEnhance.auto.

Pixels stay resident. Each analysis stage reduces to histograms or small
tables that are downloaded and turned into kernel controls by the native
code of the CPU path, so decisions follow the same rules.
"""

from __future__ import annotations

from contextlib import suppress
from typing import TYPE_CHECKING, TypedDict, cast

from . import Image, _blanket

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .ImageGpu import GpuImage

_AUTO = 31
# Stage IDs match blanket_gpu::protocol::auto.
(PREPARE, CONTINUITY, HISTOGRAM, MERGE, THUMBNAIL, APPLY, FILL_DOWN, FILL_UP, NOISE, DENOISE, STATS, TONES, LAPLACIAN, DOWNSAMPLE, ACCUMULATE, COLLAPSE, EXCESS, TARGET, COMPOSE) = range(19)
_BINS = 4096
_MAX_ROWS = 512
_KNOTS = 256
# Spatial stages need this much context; noise blocks are 8x8 inside a border.
_MIN_SIDE = 8
_BLOCK = 8
# Non-local means compares 21x21 offsets; bound each dispatch's tap work.
_SEARCH_OFFSETS = 21 * 21 - 1
_DENOISE_BUDGET = 1 << 35
_IDENTITY = [knot / _KNOTS for knot in range(_KNOTS + 1)]


def threads(parameters: Sequence[int]) -> int:
    """Return the grid size of an AUTO stage."""
    if parameters[6] == HISTOGRAM:
        return parameters[4]
    if parameters[6] == NOISE:
        return parameters[3] // 2 * parameters[4]
    return parameters[3] * parameters[4]


def key(mode: str, info: dict[object, object], maximum: int) -> list[int]:
    """Return valid grayscale or RGB transparency key samples, or none."""
    if mode in ("L", "RGB") and (value := info.get("transparency")) is not None:
        with suppress(TypeError, ValueError):
            return Image._png_key_samples(mode, value, maximum)
    return []


def _stage(image: GpuImage, stage: int, *, size: tuple[int, int] | None = None, mode: str = "RGBA;F", option: int = 0, values: Sequence[float] | None = None, other: GpuImage | None = None) -> GpuImage:
    return image._run(_AUTO, size=size, mode=mode, k=stage, axis=option, values=None if values is None else [float(v) for v in values], other=other)


def _download(image: GpuImage) -> bytes:
    return image.to_image().tobytes()


class _Band(TypedDict):
    sum: float
    extrema: tuple[float, float]


def _statistics(image: GpuImage) -> list[_Band]:
    reduction = image.statistics()
    try:
        return cast("list[_Band]", reduction.to_cpu())
    finally:
        reduction.close()


def _histogram(image: GpuImage, channels: int) -> bytes:
    """Download weighted histograms of the first channels, weighted by alpha."""
    width, height = image.size
    rows = min(-(-width * height // _BINS), _MAX_ROWS)
    partials = _stage(image, HISTOGRAM, size=(_BINS * channels, rows), mode="F", option=channels)
    return _download(_stage(partials, MERGE, size=(_BINS * channels, 1), mode="F") if rows > 1 else partials)


def _half(size: tuple[int, int]) -> tuple[int, int]:
    return (size[0] + 1) // 2, (size[1] + 1) // 2


def _fill(work: GpuImage) -> GpuImage:
    """Replace hidden colors with the mean of the nearest visible region."""
    levels = [work]
    while levels[-1].size != (1, 1):
        levels.append(_stage(levels[-1], FILL_DOWN, size=_half(levels[-1].size)))
    filled = levels.pop()
    while levels:
        filled = _stage(levels.pop(), FILL_UP, other=filled)
    return filled


def _denoise(work: GpuImage, bands: Sequence[float], patch: int, colors: int) -> GpuImage:
    """Apply non-local means in row stripes that bound each dispatch's duration."""
    width, height = work.size
    rows = max(1, _DENOISE_BUDGET // (_SEARCH_OFFSETS * (2 * patch + 1) ** 2 * colors * width))
    result = work
    for first in range(0, height, rows):
        result = _stage(work, DENOISE, option=first, values=[*bands, patch, colors, min(first + rows, height)], other=result)
        # Bound the full-size images held by queued stripes.
        result.synchronize()
    return result


def _laplacian(tones: GpuImage, knots: Sequence[float], residue: float) -> GpuImage:
    """Return the local Laplacian filter of log tones in channel 1 of level zero."""
    base = _stage(tones, LAPLACIAN, values=knots)
    extrema = _statistics(base)[0]["extrema"]
    references = _blanket._gpu_auto_references(*extrema, list(knots), residue)
    sizes = [base.size]
    while min(sizes[-1]) >= 4:
        sizes.append(_half(sizes[-1]))
    levels = [base]
    for size in sizes[1:]:
        levels.append(_stage(levels[-1], DOWNSAMPLE, size=size, values=[0, 0, 0]))
    top = len(levels) - 1
    for reference in references:
        for level in range(top):
            levels[level + 1] = _stage(levels[level], DOWNSAMPLE, size=sizes[level + 1], option=2 if level == 0 else 1, values=reference, other=levels[level + 1])
            levels[level] = _stage(levels[level], ACCUMULATE, option=2 if level == 0 else 0, values=reference, other=levels[level + 1])
        levels[top] = _stage(levels[top], ACCUMULATE, option=1 | (2 if top == 0 else 0), values=reference)
        # Bound the pyramids held by queued references.
        levels[0].synchronize()
    for level in range(top - 1, -1, -1):
        levels[level] = _stage(levels[level], COLLAPSE, other=levels[level + 1])
    return levels[0]


def enhance(source: GpuImage, strength: float, maximum: int, keys: Sequence[int]) -> GpuImage:
    """
    Run automatic enhancement on a byte image or normalized unsigned working image.

    Args:
        source: L, LA, RGB, or RGBA bytes, or F, RGB;F, or RGBA;F samples
            holding unsigned values divided by maximum.
        strength: Fraction of the correction to apply, from 0 to 1.
        maximum: Largest unsigned sample value.
        keys: Grayscale or RGB transparency key samples, or none.

    Returns:
        A new image in the source mode. Hidden pixels keep their samples.

    Raises:
        ValueError: strength is outside [0, 1].

    """
    if not 0 <= strength <= 1:
        raise ValueError("strength must be between 0 and 1")
    colors = 3 if source.mode.startswith("RGB") else 1
    padded = [*keys, 0, 0, 0][:3]
    rgba = source if source.mode.endswith(";F") or source.mode == "F" else source.convert("RGBA;F")
    work = _stage(rgba, PREPARE, values=[maximum, len(keys), *padded])
    flat, total, unknown, weight = (band["sum"] for band in _statistics(_stage(work, CONTINUITY, values=[maximum])))
    strength = _blanket._gpu_auto_strength(strength, flat, total) if strength else 0.0
    if strength == 0 or weight <= 0:
        return source._run(6)

    # Remove colored veils before estimating the light.
    if colors == 3:
        veils = _blanket._gpu_auto_veils(_histogram(work, 3))
        if any(veils):
            work = _stage(work, APPLY, values=[*veils, 1, 1, 1])

    width, height = source.size
    spatial = min(width, height) >= _MIN_SIDE
    bands, patch = [0.0] * 5, 1
    if spatial:
        if unknown > 0:
            work = _fill(work)
        if colors == 3:
            factor, cells_wide, cells_high = _blanket._gpu_auto_thumbnail(width, height)
            if cells_wide and cells_high:
                cells = _download(_stage(work, THUMBNAIL, size=(cells_wide, cells_high), option=factor))
                gains = _blanket._gpu_auto_gains(cells, factor, cells_wide, cells_high)
                if any(gain != 1 for gain in gains):
                    work = _stage(work, APPLY, values=[0, 0, 0, *gains])
        blocks = ((width - 2) // _BLOCK, (height - 2) // _BLOCK)
        if blocks[0] and blocks[1]:
            data = _download(_stage(work, NOISE, size=(2 * blocks[0], blocks[1]), mode="F", values=[colors]))
            bands, patch = _blanket._gpu_auto_noise(data, maximum)
            if max(bands) > 0:
                work = _denoise(work, bands, patch, colors)

    # Tone statistics weight each pixel by its opacity.
    stats = _stage(work, STATS, values=[colors])
    chroma = _statistics(stats)[2]["sum"]
    luma = _statistics(_stage(work, STATS, option=1, values=[colors]))
    uniform = luma[1]["extrema"][1] - luma[0]["extrema"][0] < 0.5 / maximum
    levels, residue = _blanket._gpu_auto_levels(b"" if uniform else _histogram(stats, 2), max(bands))
    tones = _stage(work, TONES, option=int(spatial), values=[*levels, colors])
    if uniform:
        target = _stage(work, TARGET, values=_IDENTITY, other=tones)
    else:
        knots = _blanket._gpu_auto_curve(_histogram(tones, 1), residue)
        if spatial:
            filtered = _laplacian(tones, knots, residue)
            contain = _blanket._gpu_auto_contain(_histogram(_stage(filtered, EXCESS), 2), width * height)
            target = _stage(work, TARGET, option=1, values=contain, other=filtered)
        else:
            target = _stage(work, TARGET, values=knots, other=tones)
    vibrance = _blanket._gpu_auto_vibrance(levels[3], chroma, weight)
    controls = [strength, maximum, colors, *levels, vibrance, len(keys), *padded]
    return _stage(source, COMPOSE, mode=source.mode, values=controls, other=target)
