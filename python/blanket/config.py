"""
Configure process-wide Blanket settings before starting work.

Decode defaults, resource limits, and CPU determinism apply across threads.
Call `reset()` to restore all import-time settings. To change only the decode
profile, save its name with `get_decode_profile()` and pass it back to
`set_decode_profile()` when finished.
"""

__lazy_modules__ = {"re", "sys"}

import re
import sys
from operator import index

from . import Image, ImageFile, Video, _blanket

__all__ = [
    "disable_determinism",
    "enable_determinism",
    "get_decode_profile",
    "get_frame_cache_size",
    "get_lazy_loading",
    "get_load_truncated_images",
    "get_min_parallel_bytes",
    "is_deterministic",
    "reset",
    "set_decode_profile",
    "set_frame_cache_size",
    "set_lazy_loading",
    "set_load_truncated_images",
    "set_max_decoded_bytes",
    "set_max_gpu_pixels",
    "set_max_image_pixels",
    "set_min_parallel_bytes",
]

_DEFAULT_IMAGE_PIXELS = _blanket._max_image_pixels()
_DEFAULT_WARNING = Image.MAX_IMAGE_PIXELS
_DEFAULT_GPU_PIXELS = _blanket._max_gpu_pixels()
_DEFAULT_BYTES = Video.MAX_DECODED_BYTES
_DEFAULT_DETERMINISM = _blanket._deterministic_seed() is not None
_DEFAULT_MIN_PARALLEL_BYTES = _blanket._min_parallel_bytes()
_DEFAULT_PROFILE = "permissive"
_DEFAULT_LAZY_LOADING = False
_DEFAULT_FRAME_CACHE_SIZE = 1
_DEFAULT_LOAD_TRUNCATED_IMAGES = ImageFile.LOAD_TRUNCATED_IMAGES
_decode_profile = _DEFAULT_PROFILE
_lazy_loading = _DEFAULT_LAZY_LOADING
_frame_cache_size = _DEFAULT_FRAME_CACHE_SIZE

_COUNTS = {"": 1, "K": 10**3, "M": 10**6, "B": 10**9, "G": 10**9, "T": 10**12}
_BYTES = {**_COUNTS, "KB": 10**3, "MB": 10**6, "GB": 10**9, "TB": 10**12, "KIB": 1024, "MIB": 1024**2, "GIB": 1024**3, "TIB": 1024**4}


def set_decode_profile(profile: str) -> None:
    """
    Choose how subsequent `Image.open()` and `Image.decode()` calls handle damaged input.

    Strict mode checks JPEG markers, PNG checksums and APNG controls, GIF
    blocks, and WebP chunk boundaries before decoding. It rejects unexpected
    optional chunks, including some valid private metadata, and raises
    `CorruptImageError` on validation failure. It loads still images immediately
    and rejects missing JPEG end markers even if `ImageFile.LOAD_TRUNCATED_IMAGES`
    is true. With `lazy=True`, later frames still decode on demand.

    Other formats use their usual codec checks. The setting does not change
    header inspection, incremental `ImageFile.Parser` decoding, or images
    that are already open.

    Args:
        profile: `"strict"` for the extra checks above or `"permissive"` (the
            default) to allow JPEG and APNG recovery and deferred still-image
            loading. Permissive mode respects `ImageFile.LOAD_TRUNCATED_IMAGES`
            when accessing pixels in a recovered JPEG.

    Raises:
        TypeError: The profile is not a string.
        ValueError: The name is neither `"strict"` nor `"permissive"`.

    Examples:
        ```python
        from blanket import Image, config

        data = Image.new("RGB", (8, 6), "red").encode("PNG")
        previous = config.get_decode_profile()
        try:
            config.set_decode_profile("strict")
            with Image.decode(data) as image:
                assert image.size == (8, 6)
        finally:
            config.set_decode_profile(previous)
        ```

    """
    global _decode_profile
    if not isinstance(profile, str):
        raise TypeError("decode profile must be a string")
    if profile not in ("strict", "permissive"):
        raise ValueError(f"decode profile must be 'strict' or 'permissive', got {profile!r}")
    _decode_profile = profile


def get_decode_profile() -> str:
    """
    Read the process-wide profile used for subsequent image decodes.

    Returns:
        `"strict"` or `"permissive"`. The initial value is `"permissive"`.

    Examples:
        ```python
        from blanket import config

        profile = config.get_decode_profile()
        assert profile in ("strict", "permissive")
        ```

    """
    return _decode_profile


def set_lazy_loading(enabled: bool) -> None:
    """
    Choose whether to load sequence frames on demand by default.

    Applies to GIF, PNG/APNG, WebP, and TIFF in `Image.open()` and
    `Image.decode()`. Explicit `lazy` arguments override this setting.
    Other formats keep their usual loading behavior.

    Args:
        enabled: Set to True to decode later frames on first access.

    Raises:
        TypeError: The value is not a boolean.
    """
    global _lazy_loading
    if not isinstance(enabled, bool):
        raise TypeError("lazy loading must be a bool")
    _lazy_loading = enabled


def get_lazy_loading() -> bool:
    """Check whether new sequences load frames on demand by default (initially False)."""
    return _lazy_loading


def _validate_frame_cache_size(value: int) -> int:
    if isinstance(value, bool):
        raise TypeError("frame_cache_size must be an integer")
    size = index(value)
    if size < 1:
        raise ValueError("frame_cache_size must be positive")
    return size


def set_frame_cache_size(value: int) -> None:
    """
    Set the default number of decoded frames retained per lazy image.

    Eviction discards edits to a frame. An explicit `frame_cache_size` in
    `Image.open()` or `Image.decode()` overrides this setting. Changing the
    default leaves existing caches untouched.

    Args:
        value: Positive frame count including the current frame.

    Raises:
        TypeError: The value is a boolean or does not support integer indexing.
        ValueError: The count is less than one.
    """
    global _frame_cache_size
    _frame_cache_size = _validate_frame_cache_size(value)


def get_frame_cache_size() -> int:
    """Read the default capacity of each new lazy frame cache (initially one)."""
    return _frame_cache_size


def set_load_truncated_images(enabled: bool) -> None:
    """
    Control pixel access for recovered JPEGs via `ImageFile.LOAD_TRUNCATED_IMAGES`.

    The permissive profile checks this flag at pixel access, even for an
    already opened JPEG. Strict decoding always rejects missing end markers.

    Args:
        enabled: Set to True to allow loading a recovered JPEG.

    Raises:
        TypeError: The value is not a boolean.
    """
    if not isinstance(enabled, bool):
        raise TypeError("load_truncated_images must be a bool")
    ImageFile.LOAD_TRUNCATED_IMAGES = enabled


def get_load_truncated_images() -> bool:
    """Read the current `ImageFile.LOAD_TRUNCATED_IMAGES` flag (initially False)."""
    return ImageFile.LOAD_TRUNCATED_IMAGES


def enable_determinism() -> None:
    """
    Use serial CPU execution and repeatable default seeds.

    Examples:
        ```python
        from blanket import config

        config.enable_determinism()
        assert config.is_deterministic()
        ```

    """
    _blanket._set_deterministic(True)


def disable_determinism() -> None:
    """
    Allow parallel CPU execution and random default seeds.

    Examples:
        ```python
        from blanket import config

        config.disable_determinism()
        assert not config.is_deterministic()
        ```

    """
    _blanket._set_deterministic(False)


def is_deterministic() -> bool:
    """
    Check the current CPU determinism setting.

    Returns:
        True when serial CPU execution and repeatable default seeds are enabled.

    Examples:
        ```python
        from blanket import config

        deterministic = config.is_deterministic()
        ```

    """
    return _blanket._deterministic_seed() is not None


def set_min_parallel_bytes(value: int | str) -> None:
    """
    Set the work size below which CPU operations run on one thread.

    Operations compare their buffer size against this threshold before
    splitting pixels across worker threads. Some scale it by their per-item
    cost or apply their own larger cutoffs. Determinism still forces serial
    execution. The default is 256 KiB.

    Args:
        value: Byte count from 1 through `sys.maxsize`. Whole-number strings
            accept the same units as `set_max_decoded_bytes()`.

    Raises:
        TypeError: The value is a boolean or is neither an integer nor a string.
        ValueError: The count is out of range or the string is invalid.

    Examples:
        ```python
        from blanket import config

        config.set_min_parallel_bytes("1MiB")
        assert config.get_min_parallel_bytes() == 1024**2
        ```

    """
    _blanket._set_min_parallel_bytes(_limit(value, sys.maxsize, byte_units=True))


def get_min_parallel_bytes() -> int:
    """Read the CPU parallelism threshold in bytes (initially 256 KiB)."""
    return _blanket._min_parallel_bytes()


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
    """
    Limit decoded pixels in one image or cumulatively across a sequence.

    This also sets `Image.MAX_IMAGE_PIXELS` to the same value.

    Args:
        value: Pixel count from 1 through 4,294,967,295. Whole-number strings
            accept case-insensitive decimal suffixes K, M, B, G, or T.
            Both B and G mean one billion.

    Raises:
        TypeError: The value is a boolean or is neither an integer nor a string.
        ValueError: The count is out of range or the string is invalid.

    Examples:
        ```python
        from blanket import Image, config

        config.set_max_image_pixels("10M")
        assert Image.MAX_IMAGE_PIXELS == 10_000_000
        ```

    """
    limit = _limit(value, 2**32 - 1)
    _blanket._set_max_image_pixels(limit)
    Image.MAX_IMAGE_PIXELS = limit


def set_max_gpu_pixels(value: int | str) -> None:
    """
    Limit the pixel count for GPU images and batches.

    Args:
        value: Pixel count from 1 through 1,073,741,823. Whole-number strings
            accept the same decimal suffixes as `set_max_image_pixels()`.

    Raises:
        TypeError: The value is a boolean or is neither an integer nor a string.
        ValueError: The count is out of range or the string is invalid.

    Examples:
        ```python
        from blanket import config

        config.set_max_gpu_pixels("50M")
        ```

    """
    _blanket._set_max_gpu_pixels(_limit(value, 2**30 - 1))


def set_max_decoded_bytes(value: int | str) -> None:
    """
    Set the byte limit for a fully decoded video.

    Use `Video.iter_frames()` to stream frames outside this budget.

    Args:
        value: Byte count from 1 through `sys.maxsize`. Whole-number strings
            accept decimal units such as MB and GB and binary units such as
            MiB and GiB. Units are case-insensitive.

    Raises:
        TypeError: The value is a boolean or is neither an integer nor a string.
        ValueError: The count is out of range or the string is invalid.

    Examples:
        ```python
        from blanket import Video, config

        config.set_max_decoded_bytes("2GiB")
        assert Video.MAX_DECODED_BYTES == 2 * 1024**3
        ```

    """
    Video.MAX_DECODED_BYTES = _limit(value, sys.maxsize, byte_units=True)


def reset() -> None:
    """
    Restore all process-wide configuration settings to their import-time values.

    This restores the decode profile, lazy loading, frame cache size, truncated
    JPEG policy, CPU determinism and parallelism threshold, pixel warning
    threshold, and resource limits.
    Use `set_decode_profile("permissive")` to change only the profile.

    Examples:
        ```python
        from blanket import config

        config.set_decode_profile("strict")
        config.reset()
        assert config.get_decode_profile() == "permissive"
        ```

    """
    set_decode_profile(_DEFAULT_PROFILE)
    set_lazy_loading(_DEFAULT_LAZY_LOADING)
    set_frame_cache_size(_DEFAULT_FRAME_CACHE_SIZE)
    set_load_truncated_images(_DEFAULT_LOAD_TRUNCATED_IMAGES)
    _blanket._set_deterministic(_DEFAULT_DETERMINISM)
    _blanket._set_min_parallel_bytes(_DEFAULT_MIN_PARALLEL_BYTES)
    _blanket._set_max_image_pixels(_DEFAULT_IMAGE_PIXELS)
    Image.MAX_IMAGE_PIXELS = _DEFAULT_WARNING
    _blanket._set_max_gpu_pixels(_DEFAULT_GPU_PIXELS)
    Video.MAX_DECODED_BYTES = _DEFAULT_BYTES
