"""
Encode and decode H.264, HEVC, AV1, and VVC video in MP4 containers.

Load a video with ``decode()`` to access its frames by index, or use
``iter_frames()`` to read frames one at a time. Decoding works without NumPy
or FFmpeg. Use ``encode()`` to keep an MP4 in memory or ``write()`` to save it.
"""

from __future__ import annotations

__lazy_modules__ = {"itertools", "fractions", "threading"}

from collections.abc import Sized
from contextlib import closing, suppress
from enum import StrEnum
from itertools import count
from operator import index
from os import fspath
from threading import Lock
from typing import TYPE_CHECKING, cast

from ._blanket import _encode_av1, _encode_h264, _encode_hevc, _encode_vvc, _VideoDecoder, _VideoSource
from ._progress import progress_display, validate_progress

if TYPE_CHECKING:
    from collections.abc import Generator, Iterable, Mapping
    from fractions import Fraction
    from typing import Protocol, SupportsIndex

    from ._typing import FilePath, ProgressCallback, Writable
    from .Image import Image

    class _ArrayFrame(Protocol):
        @property
        def __array_interface__(self) -> Mapping[str, object]: ...

    type _Frames = Iterable[Image | _ArrayFrame]

__all__ = ["MAX_DECODED_BYTES", "Codec", "Video", "decode", "encode", "iter_frames", "write"]


MAX_DECODED_BYTES: int | None = 5 * 1024**3
"""Maximum total RGB pixel bytes for eager decoding and frame caching. Set to None to disable."""


class Codec(StrEnum):
    """
    The codecs available for encoding video.

    Attributes:
        H264: H.264/AVC (``"h264"``).
        HEVC: H.265 (``"hevc"``).
        AV1: AOMedia Video 1 (``"av1"``).
        VVC: H.266 (``"vvc"``).

    """

    H264 = "h264"
    AVC = H264
    HEVC = "hevc"
    AV1 = "av1"
    VVC = "vvc"


class Video:
    """An MP4 video returned by ``decode()``, ``encode()``, or ``write()``."""

    __slots__ = ("_codec", "_frame_count", "_frames", "_frames_lock", "_size", "_source", "_timing")

    def __init__(self, source: _VideoSource, codec: str, timing: tuple[int, int] | None, size: tuple[int, int], frame_count: int, frames: tuple[Image, ...] | None = None, /) -> None:
        """Wrap a native MP4 source and its track metadata."""
        self._source = source
        self._codec = codec
        self._timing = timing
        self._size = size
        self._frame_count = frame_count
        self._frames = frames
        self._frames_lock = Lock()

    @staticmethod
    def decode(path: FilePath) -> Video:
        """Load an MP4 and decode all its frames, as in ``blanket.Video.decode()``."""
        from .Image import Image

        source, codec, timing, decoded = _VideoSource.open(fspath(path), MAX_DECODED_BYTES)
        frames = tuple(Image(frame) for frame in decoded)
        return Video(source, codec, timing, frames[0].size, len(frames), frames)

    @property
    def frames(self) -> tuple[Image, ...]:
        """Return the cached RGB images in display order.

        Encoded videos decode all frames on first access. Pixel edits affect
        the cached images. MP4 output uses the original data. Initial decoding
        is subject to the module's MAX_DECODED_BYTES limit.
        """
        if self._frames is None:
            from .Image import Image

            with self._frames_lock:
                if self._frames is None:
                    self._frames = tuple(Image(frame) for frame in self._source.decode_frames(MAX_DECODED_BYTES))
        return self._frames

    def _encoding_source(self) -> _VideoSource | tuple[Image, ...]:
        if type(self) is not Video:
            return self.frames
        frames = self._frames
        return self._source if frames is None else frames

    @property
    def codec(self) -> str:
        """Return the encoded codec, ``"h264"``, ``"hevc"``, ``"av1"``, or ``"vvc"``."""
        return self._codec

    @property
    def format(self) -> str:
        """Return the container name, ``"MP4"``."""
        return "MP4"

    @property
    def size(self) -> tuple[int, int]:
        """Return the first frame's dimensions as ``(width, height)`` in pixels."""
        return self._size

    @property
    def width(self) -> int:
        """Return the frame width in pixels."""
        return self._size[0]

    @property
    def height(self) -> int:
        """Return the frame height in pixels."""
        return self._size[1]

    @property
    def frame_count(self) -> int:
        """Return the number of video frames."""
        return self._frame_count

    @property
    def fps(self) -> int | Fraction | None:
        """Return the average frame rate, or None when timing is unavailable."""
        if self._timing is None:
            return None
        timescale, ticks = self._timing
        numerator = self._frame_count * timescale
        rate, remainder = divmod(numerator, ticks)
        if remainder == 0:
            return rate

        from fractions import Fraction

        return Fraction(numerator, ticks)

    @property
    def duration(self) -> float | None:
        """Return the track duration in seconds, or None when timing is unavailable."""
        if self._timing is None:
            return None
        timescale, ticks = self._timing
        return ticks / timescale

    @property
    def nbytes(self) -> int:
        """Return the size of the complete MP4 in bytes."""
        return self._source.nbytes

    def tobytes(self) -> bytes:
        """Return the complete MP4. Reading a file-backed video can raise OSError."""
        return self._source.tobytes()

    def __bytes__(self) -> bytes:
        """Return the MP4 bytes."""
        return self.tobytes()

    def write(self, path: FilePath | Writable, *, progress: ProgressCallback | None = None, show_progress: bool = False) -> None:
        """Write the MP4 to a path or a caller-owned binary stream.

        Args:
            path: Output path or binary stream. The stream stays open.
            progress: Callback receiving consecutive checkpoints, starting at
                zero before output and continuing between chunks. Return
                ``False`` to cancel.
            show_progress: Show write checkpoints when tqdm is installed.

        Raises:
            OSError: Reading or writing the MP4 failed.
            OperationCancelledError: The progress callback returned ``False``.
                Cancellation after writing begins can leave partial output.
        """
        validate_progress(progress, show_progress=show_progress)
        with progress_display(progress, show_progress=show_progress, description="Writing video") as callback:
            self._source.write(path, callback)


def iter_frames(path: FilePath) -> Generator[Image]:
    """
    Yield RGB images from the first visual track of an MP4 in display order.

    The file opens on first iteration and closes when the generator is
    exhausted or closed. Close the generator when stopping early. Previously
    yielded images are still usable after closing it.

    Args:
        path: Filesystem path to an MP4 with an H.264, HEVC, AV1, or VVC video track.

    Yields:
        A Blanket ``Image.Image`` in ``RGB`` mode. Higher-depth video yields
        16-bit RGB images.

    Raises:
        TypeError: ``path`` is not a filesystem path.
        OSError: The file cannot be opened or read, or decoding fails.
        UnsupportedCodecError: The video codec or MP4 layout is unsupported.
        CorruptImageError: The MP4 or its video data is malformed.
        CodecResourceLimitError: The input exceeds a native decoder limit.
        MissingBackendError: The native decoder for the video codec is unavailable.

    Examples:
        ```python
        from contextlib import closing
        from blanket import Video

        with closing(Video.iter_frames("clip.mp4")) as frames:
            first_frame = next(frames)
        ```

    """
    from .Image import Image

    with closing(_VideoDecoder(fspath(path))) as frames:
        for frame in frames:
            yield Image(frame)


def decode(path: FilePath) -> Video:
    """
    Decode the first visual track of an MP4 into a ``Video``.

    This loads all frames into memory. The module's MAX_DECODED_BYTES limit
    defaults to 5 GiB of decoded RGB pixels. Set it to None to disable the
    limit for trusted inputs. Use ``iter_frames()`` to stream them
    one at a time. The returned video keeps the MP4 file open for ``tobytes()``
    and ``write()``.

    Args:
        path: Filesystem path to an MP4 with an H.264, HEVC, AV1, or VVC video track.

    Returns:
        A video whose ``frames`` tuple contains Blanket ``Image.Image``
        objects in display order. Frames use ``RGB`` mode with 8-bit samples
        or 16-bit samples for higher-depth video. Use ``video.frames[0]`` for
        the first frame and ``video.frames[-1]`` for the last.

    Raises:
        TypeError: ``path`` is not a filesystem path.
        OSError: The file cannot be opened or read, decoding fails, or the
            video contains no frames.
        UnsupportedCodecError: The video codec or MP4 layout is unsupported.
        CorruptImageError: The MP4 or its video data is malformed.
        CodecResourceLimitError: The input exceeds a native decoder limit.
        MissingBackendError: The native decoder for the video codec is unavailable.

    Examples:
        ```python
        from blanket import Video

        video = Video.decode("clip.mp4")
        video.frames[0].save("first-frame.png")
        ```

    """
    return Video.decode(path)


def encode(frames: Video | _Frames, *, fps: SupportsIndex | Fraction = 30, crf: int = 28, codec: str = Codec.HEVC, bit_depth: SupportsIndex = 8, progress: ProgressCallback | None = None, show_progress: bool = False) -> Video:
    """
    Encode images as an MP4 video.

    All frames must have the same positive even dimensions. HEVC requires at
    least 64 pixels per side. Frames are consumed in order and converted to
    4:2:0 at the selected bit depth before encoding. Alpha and image metadata are omitted.

    Args:
        frames: A ``Video`` or a nonempty iterable of Blanket images or pixel
            arrays in display order. A ``Video`` supplies its cached frames
            when available or decodes them as needed during encoding. A stacked
            pixel array has shape ``(frames, height, width)``
            or ``(frames, height, width, channels)``. Array frames use the
            layouts and sample types supported by ``Image.fromarray()``.
        fps: Positive integer or exact fraction, such as ``Fraction(30000, 1001)``.
            The numerator and denominator must each fit in 32 unsigned bits.
        crf: Quality from 1 to 51 for H.264, 0 to 51 for HEVC, or 0 to 63 for
            AV1 and VVC. Lower values give higher quality. VVC uses this value
            as its base QP.
        codec: A ``Codec`` member or a case-insensitive string. H.264 also accepts
            ``"avc"``, ``"x264"``, and ``"h.264"``. HEVC also
            accepts ``"x265"``, ``"h265"``, and ``"h.265"``. VVC also accepts
            ``"vvenc"``, ``"libvvenc"``, ``"h266"``, and ``"h.266"``.
        bit_depth: Output sample depth. Defaults to 8. HEVC also accepts 10
            or 12 when the linked x265 library supports that depth.
        progress: Callback receiving sequential checkpoint numbers starting at
            zero, before consuming frames, after submitting each frame, and
            during encoder finalization. Return ``False`` to cancel.
        show_progress: Show a frame count for videos and sized inputs or encoding
            checkpoints for other inputs when tqdm is installed.

    Returns:
        A video with the encoded MP4 in memory. Use ``video.write()`` or
        ``video.tobytes()`` for MP4 output. Accessing ``video.frames`` decodes
        the encoded video on first use.

    Raises:
        ValueError: The sequence is empty or the frame dimensions or options are invalid.
        TypeError: A frame or an option has an unsupported type.
        OSError: The native encoder failed.
        OperationCancelledError: The progress callback returned ``False``.

    Examples:
        ```python
        from blanket import Image, Video

        frames = [Image.new("RGB", (64, 64), color) for color in ("red", "blue")]
        video = Video.encode(frames, codec=Video.Codec.AV1)
        data = video.tobytes()
        ```

    """
    return _encode(frames, fps=fps, crf=crf, codec=codec, bit_depth=bit_depth, progress=progress, show_progress=show_progress, path=None)


def _encode(frames: Video | _Frames, *, fps: SupportsIndex | Fraction, crf: int, codec: str, bit_depth: SupportsIndex, progress: ProgressCallback | None, show_progress: bool, path: FilePath | None) -> Video:
    from fractions import Fraction

    validate_progress(progress, show_progress=show_progress)
    if not isinstance(codec, str):
        raise TypeError("codec must be a string")
    name = codec.lower().strip()
    if name in ("avc", "h264", "x264", "h.264"):
        name = Codec.H264
    elif name in ("x265", "h265", "h.265"):
        name = Codec.HEVC
    elif name in ("vvenc", "libvvenc", "h266", "h.266"):
        name = Codec.VVC
    encoders = {Codec.H264: _encode_h264, Codec.HEVC: _encode_hevc, Codec.AV1: _encode_av1, Codec.VVC: _encode_vvc}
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
            parts = _encode_hevc(frames, rate, crf, callback, bit_depth=depth, path=path)
        else:
            parts = encoders[Codec(name)](frames, rate, crf, callback, path=path)
    return Video(*parts)


def write(
    frames: Video | _Frames, destination: FilePath | Writable, *, fps: SupportsIndex | Fraction = 30, crf: int = 28, codec: str = Codec.HEVC, bit_depth: SupportsIndex = 8, progress: ProgressCallback | None = None, show_progress: bool = False
) -> Video:
    """
    Encode frames, write their MP4, and return the encoded video.

    For a filesystem path, encoded packets are written to a temporary file
    alongside the destination. The finished MP4 replaces the destination
    on success. The returned video reads from that file, so changes to its
    contents can affect later reads. A caller-owned stream stays open.

    Args:
        frames: A ``Video``, a nonempty iterable of images, or a stacked pixel
            array, as in ``encode()``.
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

    Returns:
        The encoded video, backed by the output file for a filesystem path
        or by MP4 bytes in memory for a stream. Accessing ``video.frames``
        decodes the video on first use.

    Raises:
        ValueError: The sequence is empty or the frame dimensions or options are invalid.
        TypeError: A frame, destination, or option has an unsupported type.
        OSError: Encoding or writing the MP4 failed.
        OperationCancelledError: The progress callback returned ``False``.

    Examples:
        ```python
        from blanket import Image, Video

        frames = (Image.new("RGB", (64, 64), color) for color in ("red", "blue"))
        video = Video.write(frames, "clip.mp4", fps=24)
        ```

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


def _frame_total(frames: Video | _Frames, *, show_progress: bool) -> int | None:
    if not show_progress:
        return None
    if isinstance(frames, Video):
        return frames.frame_count
    if isinstance(frames, Sized):
        with suppress(TypeError, OverflowError):
            return len(frames)
    return None
