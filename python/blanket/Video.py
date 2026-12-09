"""Encode image sequences as H.265 video."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ._blanket import Video, _encode_hevc
from .Image import Image

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

    from ._blanket import _Image

__all__ = ["Video", "encode"]


def encode(frames: Iterable[Image], *, fps: int = 30, crf: int = 28) -> Video:
    """Encode images as an H.265 video in an MP4 container.

    All frames must have the same even dimensions, at least 64 pixels per side.
    Frames are consumed in order and converted to 8-bit 4:2:0. Alpha and image
    metadata are omitted.

    Args:
        frames: A nonempty iterable of Blanket images in display order.
        fps: Constant frame rate in frames per second.
        crf: Quality from 0 to 51, with lower values giving higher quality.

    Returns:
        A video with read-only ``size``, ``fps``, ``frame_count``, and
        ``duration`` attributes. Call ``write(path)`` to save the MP4.

    Raises:
        ValueError: The sequence is empty or the frame dimensions or options are invalid.
        TypeError: An item is not a Blanket image.
        OSError: The native encoder failed.
    """
    return _encode_hevc(_native_frames(frames), fps, crf)


def _native_frames(frames: Iterable[Image]) -> Iterator[_Image]:
    for index, frame in enumerate(frames):
        if not isinstance(frame, Image):
            raise TypeError(f"frame {index} must be a Blanket Image")
        yield frame._native
