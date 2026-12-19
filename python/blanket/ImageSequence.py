"""Iteration, editing, and palette optimization for image sequences."""

from __future__ import annotations

__lazy_modules__ = {"collections.abc", "math"}

import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

from ._blanket import _edit_frame_plan, _validate_animation
from .Image import Image, _bounded_int


class Iterator:
    """Iterate from frame zero, yielding the source image at each position."""

    def __init__(self, image: Image) -> None:
        """
        Retain the source image and start iteration at frame zero.

        Args:
            image: Image whose frames this iterator seeks.

        """
        self.image = image
        self.position = 0

    def __iter__(self) -> Iterator:
        """Return this iterator without resetting its position."""
        return self

    def __next__(self) -> Image:
        """Select and return the next frame on the shared source image."""
        try:
            frame = self[self.position]
        except EOFError:
            raise StopIteration from None
        self.position += 1
        return frame

    def __getitem__(self, index: int) -> Image:
        """Seek the source image to a frame and return it, raising EOFError if absent."""
        self.image.seek(index)
        return self.image


def all_frames(image: Image | Sequence[Image], func: Callable[[Image], Image] | None = None) -> list[Image]:
    """
    Copy all frames, optionally transform them, and restore source positions.

    Lazy frame caches retain their current contents and eviction order.

    Args:
        image: One image or a sequence of images. Each source is restored to its starting frame.
        func: Optional transform applied to each copied frame.

    Returns:
        Independent copies of every frame, in source order.

    Examples:
        ```python
        from blanket import Image, ImageSequence

        with Image.open("animation.gif") as animation:
            frames = ImageSequence.all_frames(animation, lambda frame: frame.convert("RGB"))
        ```

    """
    if isinstance(image, Image):
        return _copy_frames(image, range(image.n_frames), func)
    return [frame for source in image for frame in _copy_frames(source, range(source.n_frames), func)]


def _copy_frames(source: Image, positions: range, func: Callable[[Image], Image] | None = None) -> list[Image]:
    """Copy selected frames without changing the source position or lazy cache."""
    position = source.tell()
    frames = []
    try:
        for frame_index in positions:
            if (storage := source._lazy_frames) is not None and frame_index != source.tell():
                if source._seek_error is not None and frame_index > 0:
                    raise source._seek_error
                frame = storage.get(frame_index, retain=False)
            else:
                source.seek(frame_index)
                frame = source
            copied = frame.copy()
            frames.append(copied if func is None else func(copied))
    finally:
        source.seek(position)
    return frames


def _playback_range(source: Image) -> range:
    """Return the frame indices that participate in playback."""
    if not isinstance(source, Image):
        raise TypeError("animation sources must be Blanket images")
    source._check_open()
    return range(int(bool(source.info.get("default_image")) and source.is_animated), source.n_frames)


def _playback_frames(source: Image, positions: range) -> list[Image]:
    """Copy playback frames and unify modes that vary with codec composition."""
    frames = _copy_frames(source, positions)
    if source.is_animated and (source.format == "GIF" or (source.format == "PNG" and len({frame.mode for frame in frames}) > 1)):
        for i, frame in enumerate(frames):
            if frame.mode != "RGBA":
                frames[i] = frame.convert("RGBA")
    return frames


def _validate_frames(frames: list[Image], *, matching_mode: bool = True) -> list[Image]:
    """Require a nonempty sequence with compatible raster layouts."""
    _validate_animation([frame._native for frame in frames], matching_mode)
    return frames


def _playback_group(group: Image | Sequence[Image]) -> list[Image]:
    if isinstance(group, Image):
        return _playback_frames(group, _playback_range(group))
    return [frame for source in group for frame in _playback_frames(source, _playback_range(source))]


def _edited_frames(frames: list[Image]) -> list[Image]:
    """Clear playback controls already applied to the copied rasters."""
    for frame in frames:
        for key in ("default_image", "disposal", "blend"):
            frame.info.pop(key, None)
    return frames


def trim(image: Image | Sequence[Image], start: int | None = None, stop: int | None = None) -> list[Image]:
    """
    Copy a slice of the playback frames.

    A separate APNG fallback image is excluded from playback indices.
    Negative indices count from the end. The source position is preserved.

    Args:
        image: Source image, animation, or sequence of images.
        start: First playback frame to include. Defaults to the beginning.
        stop: First playback frame to exclude. Defaults to the end.

    Returns:
        Independent copies of the selected frames in playback order.

    Raises:
        ValueError: The slice is empty or its frames have incompatible modes, sizes, or sample depths.

    Examples:
        ```python
        from blanket import Image, ImageSequence

        with Image.open("animation.png") as image:
            last_two = ImageSequence.trim(image, -2)
        ```

    """
    frames = _playback_frames(image, _playback_range(image)[start:stop]) if isinstance(image, Image) else _playback_group(image)[start:stop]
    return _edited_frames(_validate_frames(frames))


def concatenate(*sources: Image | Sequence[Image]) -> list[Image]:
    """
    Join playback sequences as independent, save-ready frames.

    Decoded GIF animations and mixed-mode APNG animations use RGBA playback
    frames. Separate APNG fallbacks are skipped. Frame durations and source
    positions are preserved. The first frame's loop metadata applies when
    saving the result.

    Args:
        *sources: Images, animations, or sequences of images in output order.

    Returns:
        Independent frames with per-frame durations and metadata for saving.

    Raises:
        ValueError: There are no playback frames, or their modes, sizes, or sample depths differ.

    Examples:
        ```python
        from blanket import Image, ImageSequence

        with Image.open("intro.png") as intro, Image.open("outro.png") as outro:
            frames = ImageSequence.concatenate(intro, outro)
        ```

    """
    frames = [frame for group in sources for frame in _playback_group(group)]
    return _edited_frames(_validate_frames(frames))


def _edit(image: Image | Sequence[Image], *, hold: tuple[int, float] | None = None, duplicate: tuple[int, int] | None = None, reverse: bool = False) -> list[Image]:
    frames = _playback_group(image)
    plan = _edit_frame_plan([frame._native for frame in frames], hold=hold, duplicate=duplicate, reverse=reverse)
    result = []
    previous = None
    for index, duration in plan:
        frame = frames[index]
        if index == previous:
            frame = frame.copy()
        if duration is not None:
            frame.info["duration"] = duration
        result.append(frame)
        previous = index
    return _edited_frames(result)


def hold(image: Image | Sequence[Image], frame: int, duration: float) -> list[Image]:
    """
    Set the playback duration of one frame without inserting copies.

    Args:
        image: Animation or images with matching nonempty sizes, modes and depths.
        frame: Zero-based playback index. Negative indices count from the end.
        duration: Finite, nonnegative display time in milliseconds.

    Returns:
        Independent playback frames with the selected duration replaced.

    Raises:
        IndexError: The frame is outside the playback sequence.
        ValueError: The duration is invalid or the frames are incompatible.

    Examples:
        ```python
        from blanket import Image, ImageSequence

        frames = ImageSequence.hold(Image.new("L", (2, 2)), 0, 500)
        assert frames[0].info["duration"] == 500
        ```

    """
    frame = _bounded_int("frame", frame, -(1 << 63), (1 << 63) - 1)
    if isinstance(duration, bool) or not isinstance(duration, (int, float)):
        raise TypeError("duration must be a number")
    return _edit(image, hold=(frame, duration))


def duplicate(image: Image | Sequence[Image], frame: int, count: int = 1) -> list[Image]:
    """
    Insert independent copies immediately after a playback frame.

    Args:
        image: Animation or images with matching nonempty sizes, modes and depths.
        frame: Zero-based playback index. Negative indices count from the end.
        count: Positive number of extra copies, each retaining the frame duration.

    Returns:
        Independent playback frames, including the original occurrence.

    Raises:
        IndexError: The frame is outside the playback sequence.
        ValueError: The frames or count are invalid, or the result exceeds the pixel limit.

    Examples:
        ```python
        from blanket import Image, ImageSequence

        frames = ImageSequence.duplicate(Image.new("RGB", (2, 2)), 0, count=2)
        assert len(frames) == 3
        ```

    """
    frame = _bounded_int("frame", frame, -(1 << 63), (1 << 63) - 1)
    count = _bounded_int("count", count, 1, 0xFFFFFFFF)
    return _edit(image, duplicate=(frame, count))


def reverse(image: Image | Sequence[Image]) -> list[Image]:
    """
    Reverse playback order, keeping durations with their frames.

    Args:
        image: Animation or images with matching nonempty sizes, modes and depths.

    Returns:
        Independent playback frames in reverse order. A separate APNG
        fallback is excluded and the source position is preserved.

    Examples:
        ```python
        from blanket import Image, ImageSequence

        frames = [Image.new("L", (1, 1), value) for value in (1, 2)]
        assert ImageSequence.reverse(frames)[0].getpixel((0, 0)) == 2
        ```

    """
    frames = _validate_frames(_playback_group(image))
    frames.reverse()
    return _edited_frames(frames)


def contact_sheet(image: Image | Sequence[Image], columns: int | None = None, *, padding: int = 0, background: str | float | tuple[float, ...] | None = None) -> tuple[Image, list[tuple[int, int, int, int]]]:
    """
    Arrange fully composited playback frames in a row-major grid.

    Use the decoder's display canvas after applying prior disposal and
    current blend. Skip separate APNG fallback images. Preserve source
    positions and lazy cache contents.

    Args:
        image: Animation or sequence of images in playback order.
        columns: Maximum frames per row. Defaults to the square root of the count rounded up.
        padding: Nonnegative gap between cells in pixels.
        background: Fill for unused space. Defaults to zero in all channels.

    Returns:
        A sheet and exclusive ``(left, top, right, bottom)`` crop boxes in playback order.

    Examples:
        ```python
        from blanket import Image, ImageSequence

        with Image.open("animation.png", lazy=True) as animation:
            sheet, boxes = ImageSequence.contact_sheet(animation, columns=4)
        ```

    """
    from . import ImageOps

    return ImageOps.contact_sheet(_playback_group(image), columns, padding=padding, background=background)


def retime(image: Image | Sequence[Image], speed: float) -> list[Image]:
    """
    Copy playback frames at a different playback speed.

    Source positions are preserved.

    Args:
        image: Source image, animation, or sequence of images.
        speed: Finite, positive playback speed multiplier. For example, 2 halves
            each duration in milliseconds. Missing durations are treated as zero.

    Returns:
        Independent playback frames with updated durations.

    Raises:
        TypeError: The speed or a frame duration has an invalid type.
        ValueError: The speed or a frame duration is invalid, or the frames are incompatible.

    Examples:
        ```python
        from blanket import Image, ImageSequence

        with Image.open("animation.png") as image:
            frames = ImageSequence.retime(image, speed=2)
        ```

    """
    if isinstance(speed, bool) or not isinstance(speed, (int, float)):
        raise TypeError("speed must be a number")
    if not math.isfinite(speed) or speed <= 0:
        raise ValueError("speed must be finite and positive")
    frames = _edited_frames(_validate_frames(_playback_group(image)))
    for frame in frames:
        duration = frame.info.get("duration", 0)
        if isinstance(duration, bool) or not isinstance(duration, (int, float)):
            raise TypeError("frame duration must be a number")
        if not math.isfinite(duration) or duration < 0:
            raise ValueError("frame duration must be finite and nonnegative")
        scaled = duration / speed
        if not math.isfinite(scaled):
            raise ValueError("retimed duration must be finite")
        frame.info["duration"] = scaled
    return frames


def _quantize_frames(frames: list[Image], colors: int, alpha_threshold: int | None) -> list[Image]:
    """Adapt source colors and metadata for native shared-palette quantization."""
    from ._blanket import _shared_palette

    if any(frame.bit_depth != 8 for frame in frames):
        raise ValueError("shared palettes require 8-bit frames")
    rgba = [frame if frame.mode == "RGBA" else frame.convert("RGBA") for frame in frames]
    indexed = _shared_palette([frame._native for frame in rgba], colors, alpha_threshold)
    results = []
    for source, native in zip(frames, indexed, strict=True):
        frame = Image(native)
        frame.info.update(source._metadata_info())
        frame.info.pop("transparency", None)
        results.append(frame)
    return results


def shared_palette(image: Image | Sequence[Image], colors: int = 256, *, alpha_threshold: int | None = None) -> list[Image]:
    """
    Quantize frames together to one palette with stable color indices.

    Opaque pixels from every frame contribute to the palette and map without
    dithering. Transparent pixels share one reserved entry. Hidden RGB is
    discarded. Source positions are preserved.

    Args:
        image: Source image, animation, or sequence of images with matching sizes and 8-bit samples.
        colors: Maximum palette size from 1 through 256, including any transparent entry.
        alpha_threshold: Optional threshold from 1 through 255. Alpha values below it
            become transparent and all other values become opaque. The default
            accepts fully transparent and fully opaque pixels.

    Returns:
        Independent mode ``P`` frames that share the same palette.

    Raises:
        TypeError: The palette size or alpha threshold has an invalid type.
        ValueError: The input is empty or incompatible, an option is out of range, or the palette cannot represent the input transparency.

    Examples:
        ```python
        from blanket import Image, ImageSequence

        with Image.open("animation.png") as image:
            indexed = ImageSequence.shared_palette(image, colors=64, alpha_threshold=128)
        ```

    """
    colors = _bounded_int("colors", colors, 1, 256)
    if alpha_threshold is not None:
        alpha_threshold = _bounded_int("alpha_threshold", alpha_threshold, 1, 255)
    return _quantize_frames(_validate_frames(all_frames(image), matching_mode=False), colors, alpha_threshold)


__all__ = ["Iterator", "all_frames", "concatenate", "contact_sheet", "duplicate", "hold", "retime", "reverse", "shared_palette", "trim"]
