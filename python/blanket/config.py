"""Configure process-wide Blanket settings before starting work."""

__lazy_modules__ = {"re", "sys"}

import re
import sys

from . import Image, Video, _blanket

__all__ = ["disable_determinism", "enable_determinism", "is_deterministic", "reset", "set_max_decoded_bytes", "set_max_gpu_pixels", "set_max_image_pixels"]

_DEFAULT_IMAGE_PIXELS = _blanket._max_image_pixels()
_DEFAULT_WARNING = Image.MAX_IMAGE_PIXELS
_DEFAULT_GPU_PIXELS = _blanket._max_gpu_pixels()
_DEFAULT_BYTES = Video.MAX_DECODED_BYTES
_DEFAULT_DETERMINISM = _blanket._deterministic_seed() is not None

_COUNTS = {"": 1, "K": 10**3, "M": 10**6, "B": 10**9, "G": 10**9, "T": 10**12}
_BYTES = {**_COUNTS, "KB": 10**3, "MB": 10**6, "GB": 10**9, "TB": 10**12, "KIB": 1024, "MIB": 1024**2, "GIB": 1024**3, "TIB": 1024**4}


def enable_determinism() -> None:
    """Use serial CPU execution and repeatable default seeds."""
    _blanket._set_deterministic(True)


def disable_determinism() -> None:
    """Allow parallel CPU execution and random default seeds."""
    _blanket._set_deterministic(False)


def is_deterministic() -> bool:
    """Return whether deterministic CPU execution is enabled."""
    return _blanket._deterministic_seed() is not None


def _limit(value: int | str, maximum: int, *, byte_units: bool = False) -> int:
    if isinstance(value, str):
        match = re.fullmatch(r"([0-9]+)\s*([A-Z]*)", value.strip().upper())
        if match is None:
            raise ValueError(f"invalid limit {value!r}")
        digits, unit = match.groups()
        scales = _BYTES if byte_units else _COUNTS
        if unit not in scales:
            raise ValueError(f"invalid limit unit {unit!r}")
        value = int(digits) * scales[unit]
    elif isinstance(value, bool) or not isinstance(value, int):
        raise TypeError("limit must be an integer or string")
    if not 1 <= value <= maximum:
        raise ValueError(f"limit must be between 1 and {maximum}")
    return value


def set_max_image_pixels(value: int | str) -> None:
    """Set the decode ceiling for an image or sequence, e.g. '10M' or '1B'."""
    limit = _limit(value, 2**32 - 1)
    _blanket._set_max_image_pixels(limit)
    Image.MAX_IMAGE_PIXELS = limit


def set_max_gpu_pixels(value: int | str) -> None:
    """Set the GPU pixel ceiling for images and batches."""
    _blanket._set_max_gpu_pixels(_limit(value, 2**30 - 1))


def set_max_decoded_bytes(value: int | str) -> None:
    """Limit fully decoded video data in bytes, e.g. '500MB' or '2GiB'."""
    Video.MAX_DECODED_BYTES = _limit(value, sys.maxsize, byte_units=True)


def reset() -> None:
    """Restore the limits and determinism mode in effect at import."""
    _blanket._set_deterministic(_DEFAULT_DETERMINISM)
    _blanket._set_max_image_pixels(_DEFAULT_IMAGE_PIXELS)
    Image.MAX_IMAGE_PIXELS = _DEFAULT_WARNING
    _blanket._set_max_gpu_pixels(_DEFAULT_GPU_PIXELS)
    Video.MAX_DECODED_BYTES = _DEFAULT_BYTES
