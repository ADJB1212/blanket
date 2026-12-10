"""Encode and decode MP4 video frames."""

from __future__ import annotations

__lazy_modules__ = {"itertools", "fractions"}

from collections.abc import Sized
from contextlib import closing, suppress
from enum import StrEnum
from itertools import count
from operator import index
from os import fspath
from typing import TYPE_CHECKING, cast

from ._blanket import Video, _encode_av1, _encode_hevc, _encode_vvc, _VideoDecoder
from ._progress import progress_display, validate_progress

if TYPE_CHECKING:
    from collections.abc import Generator, Iterable, Mapping
    from fractions import Fraction
    from typing import Protocol, SupportsIndex

    import numpy as np

    from ._typing import FilePath, ProgressCallback, Writable
    from .Image import Image

    class _ArrayFrame(Protocol):
        @property
        def __array_interface__(self) -> Mapping[str, object]: ...

    type _Frames = Iterable[Image | _ArrayFrame]

__all__ = ["Codec", "Video", "decode", "encode", "iter_frames", "write"]


class Codec(StrEnum):
    """The codecs available for encoding video."""

    HEVC = "hevc"
    AV1 = "av1"
    VVC = "vvc"


def iter_frames(path: FilePath) -> Generator[Image]:
    """Yield RGB images from the first visual track of an MP4 in display order.

    Opens the file on first iteration and keeps only the frames needed by
    the decoder. Close the iterator when stopping early. Requires ``ffmpeg``
    on PATH with a decoder for the video codec. Higher-depth video is
    converted to 16-bit RGB.
    """
    from .Image import Image

    with closing(_VideoDecoder(fspath(path))) as frames:
        for frame in frames:
            yield Image(frame)


def decode(path: FilePath) -> np.ndarray:
    """Load an MP4's frames into a NumPy array of shape (frames, height, width, 3).

    The array stores RGB as uint8 or uint16, matching the images yielded
    by ``iter_frames()``. All frames must have the same size and bit depth.
    """
    import numpy as np

    with closing(iter_frames(path)) as frames:
        first = next(frames, None)
        if first is None:
            raise OSError("video contains no frames")
        arrays = [first.array_view()]
        for frame in frames:
            if frame.size != first.size or frame.bit_depth != first.bit_depth:
                raise ValueError("video frames must have the same size and bit depth to decode to an array")
            arrays.append(frame.array_view())
        return np.stack(arrays)


def encode(frames: _Frames, *, fps: SupportsIndex | Fraction = 30, crf: int = 28, codec: str = Codec.HEVC, bit_depth: SupportsIndex = 8, progress: ProgressCallback | None = None, show_progress: bool = False) -> Video:
    """Encode images as an MP4 video.

    All frames must have the same positive even dimensions. HEVC requires at
    least 64 pixels per side. Frames are consumed in order and converted to
    4:2:0 at the selected bit depth before encoding. Alpha and image metadata are omitted.

    Args:
        frames: A nonempty iterable of Blanket images or pixel arrays in display
            order. A stacked pixel array has shape ``(frames, height, width)``
            or ``(frames, height, width, channels)``. Array frames use the
            layouts and sample types supported by ``Image.fromarray()``.
        fps: Positive integer or exact fraction, such as ``Fraction(30000, 1001)``.
        crf: Quality from 0 to 51 for HEVC or 0 to 63 for AV1 and VVC. Lower
            values give higher quality. VVC uses this value as its base QP.
        codec: A ``Codec`` member or a case-insensitive string. HEVC also
            accepts ``"x265"``, ``"h265"``, and ``"h.265"``. VVC also accepts
            ``"vvenc"``, ``"libvvenc"``, ``"h266"``, and ``"h.266"``.
        bit_depth: Output sample depth. Defaults to 8. HEVC also accepts 10
            or 12 when the linked x265 library supports that depth.
        progress: Callback receiving sequential checkpoint numbers starting at
            zero, before consuming frames, after submitting each frame, and
            during encoder finalization. Return ``False`` to cancel.
        show_progress: Show a frame count for sized inputs or encoding
            checkpoints for other inputs when tqdm is installed.

    Returns:
        A video with read-only dimensions, codec, frame rate, frame count,
        duration, and byte size. Use ``write()`` or ``tobytes()`` for MP4 output.

    Raises:
        ValueError: The sequence is empty or the frame dimensions or options are invalid.
        TypeError: A frame or an option has an unsupported type.
        OSError: The native encoder failed.
        OperationCancelledError: The progress callback returned ``False``.
    """
    return _encode(frames, fps=fps, crf=crf, codec=codec, bit_depth=bit_depth, progress=progress, show_progress=show_progress, path=None)


def _encode(frames: _Frames, *, fps: SupportsIndex | Fraction, crf: int, codec: str, bit_depth: SupportsIndex, progress: ProgressCallback | None, show_progress: bool, path: FilePath | None) -> Video:
    from fractions import Fraction

    validate_progress(progress, show_progress=show_progress)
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
    depth = index(bit_depth)
    if name == Codec.HEVC:
        if depth not in (8, 10, 12):
            raise ValueError("HEVC bit_depth must be 8, 10, or 12")
    elif depth != 8:
        raise ValueError(f"{name.upper()} bit_depth must be 8")

    rate = (fps.numerator, fps.denominator) if isinstance(fps, Fraction) else (index(fps), 1)
    if not all(1 <= term <= 0xFFFF_FFFF for term in rate):
        raise ValueError("fps must have a positive 32-bit numerator and denominator")
    total = _frame_total(frames, show_progress=show_progress)
    with progress_display(progress, show_progress=show_progress, description="Encoding video", total=total, unit="frame" if total is not None else "checkpoint") as callback:
        if name == Codec.HEVC:
            return _encode_hevc(frames, rate, crf, callback, bit_depth=depth, path=path)
        return encoders[Codec(name)](frames, rate, crf, callback, path=path)


def write(frames: _Frames, destination: FilePath | Writable, *, fps: SupportsIndex | Fraction = 30, crf: int = 28, codec: str = Codec.HEVC, bit_depth: SupportsIndex = 8, progress: ProgressCallback | None = None, show_progress: bool = False) -> Video:
    """Encode frames, write their MP4, and return the encoded video.

    For a filesystem path, encoded packets are written to a temporary file
    alongside the destination. The finished MP4 replaces the destination
    on success. The returned video reads from that file, so changes to its
    contents can affect later reads.

    Args:
        frames: A nonempty iterable of images or a stacked pixel array, as in ``encode()``.
        destination: A filesystem path or a caller-owned binary stream.
        fps: Constant frame rate, as in ``encode()``.
        crf: Quality setting, as in ``encode()``.
        codec: Video codec, as in ``encode()``.
        bit_depth: Output sample depth, as in ``encode()``.
        progress: Callback receiving consecutive checkpoints across encoding
            and writing, starting at zero. Return ``False`` to cancel.
            Cancellation between writes to a binary stream can leave a partial MP4.
        show_progress: Show one tqdm display for the operation, using the
            frame count when available.
    """
    validate_progress(progress, show_progress=show_progress)
    total = _frame_total(frames, show_progress=show_progress)
    with progress_display(progress, show_progress=show_progress, description="Encoding and writing video", total=total, unit="frame" if total is not None else "checkpoint") as report:
        callback: ProgressCallback | None = None
        if report is not None:
            checkpoints = count()

            def report_next(_completed: int) -> bool | None:
                return report(next(checkpoints))

            callback = report_next
        if not hasattr(destination, "write"):
            path = fspath(cast("FilePath", destination))
            return _encode(frames, fps=fps, crf=crf, codec=codec, bit_depth=bit_depth, progress=callback, show_progress=False, path=path)
        video = encode(frames, fps=fps, crf=crf, codec=codec, bit_depth=bit_depth, progress=callback)
        video.write(destination, progress=callback)
        return video


def _write_with_progress(video: Video, destination: FilePath | Writable, progress: ProgressCallback | None) -> None:
    validate_progress(progress)
    with progress_display(progress, show_progress=True, description="Writing video") as callback:
        video.write(destination, progress=callback)


def _frame_total(frames: _Frames, *, show_progress: bool) -> int | None:
    if show_progress and isinstance(frames, Sized):
        with suppress(TypeError, OverflowError):
            return len(frames)
    return None
