"""Encode image sequences as H.265, H.266, or AV1 video."""

from __future__ import annotations

from enum import StrEnum
from operator import index
from typing import TYPE_CHECKING

from ._blanket import Video, _encode_av1, _encode_hevc, _encode_vvc
from .Image import Image

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator
    from fractions import Fraction
    from typing import SupportsIndex

    from ._blanket import _Image
    from ._typing import FilePath, Writable

__all__ = ["Codec", "Video", "encode", "write"]


class Codec(StrEnum):
    """The codecs available for encoding video."""

    HEVC = "hevc"
    AV1 = "av1"
    VVC = "vvc"


def encode(frames: Iterable[Image], *, fps: SupportsIndex | Fraction = 30, crf: int = 28, codec: str = Codec.HEVC) -> Video:
    """Encode images as an MP4 video.

    All frames must have the same positive even dimensions. HEVC requires at
    least 64 pixels per side. Frames are consumed in order and converted to
    8-bit 4:2:0 before encoding. Alpha and image metadata are omitted.

    Args:
        frames: A nonempty iterable of Blanket images in display order.
        fps: Positive integer or exact fraction, such as ``Fraction(30000, 1001)``.
        crf: Quality from 0 to 51 for HEVC or 0 to 63 for AV1 and VVC. Lower
            values give higher quality. VVC uses this value as its base QP.
        codec: A ``Codec`` member or a case-insensitive string. HEVC also
            accepts ``"x265"``, ``"h265"``, and ``"h.265"``. VVC also accepts
            ``"vvenc"``, ``"libvvenc"``, ``"h266"``, and ``"h.266"``.

    Returns:
        A video with read-only dimensions, codec, frame rate, frame count,
        duration, and byte size. Use ``write()`` or ``tobytes()`` for MP4 output.

    Raises:
        ValueError: The sequence is empty or the frame dimensions or options are invalid.
        TypeError: An item is not a Blanket image or an option has the wrong type.
        OSError: The native encoder failed.
    """
    from fractions import Fraction

    if not isinstance(codec, str):
        raise TypeError("codec must be a string")
    name = codec.lower().strip()
    if name in ("x265", "h265", "h.265"):
        name = Codec.HEVC
    elif name in ("vvenc", "libvvenc", "h266", "h.266"):
        name = Codec.VVC
    encoders = {Codec.HEVC: _encode_hevc, Codec.AV1: _encode_av1, Codec.VVC: _encode_vvc}
    if name not in encoders:
        raise ValueError(f"unsupported video codec {codec!r}")

    rate = (fps.numerator, fps.denominator) if isinstance(fps, Fraction) else (index(fps), 1)
    if not all(1 <= term <= 0xFFFF_FFFF for term in rate):
        raise ValueError("fps must have a positive 32-bit numerator and denominator")
    return encoders[Codec(name)](_native_frames(frames), rate, crf)


def write(frames: Iterable[Image], destination: FilePath | Writable, *, fps: SupportsIndex | Fraction = 30, crf: int = 28, codec: str = Codec.HEVC) -> Video:
    """Encode frames, write their MP4, and return the encoded video.

    Args:
        frames: A nonempty iterable of Blanket images in display order.
        destination: A filesystem path or a caller-owned binary stream.
        fps: Constant frame rate, as in ``encode()``.
        crf: Quality setting, as in ``encode()``.
        codec: Video codec, as in ``encode()``.
    """
    video = encode(frames, fps=fps, crf=crf, codec=codec)
    video.write(destination)
    return video


def _native_frames(frames: Iterable[Image]) -> Iterator[_Image]:
    for position, frame in enumerate(frames):
        if not isinstance(frame, Image):
            raise TypeError(f"frame {position} must be a Blanket Image")
        yield frame._native
