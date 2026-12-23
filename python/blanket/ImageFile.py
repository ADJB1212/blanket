"""
Progressive JPEG and JPEG XL input and incremental PNG row output.

Streaming consumes encoded chunks without retaining the encoded file. Decoders
still allocate a full raster and codec working memory. PNG output requires only
row buffers and compression state, plus the data supplied to each write.
"""

from __future__ import annotations

__lazy_modules__ = {"asyncio", "concurrent.futures", "contextlib", "types", "os", "threading"}

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from threading import Lock
from typing import TYPE_CHECKING, cast

from ._blanket import PngStreamWriter, StreamingDecoder, UnidentifiedImageError
from .Image import Image, _encoded_snapshot

MAXBLOCK = 65536
LOAD_TRUNCATED_IMAGES: bool = False

if TYPE_CHECKING:
    import os
    from collections.abc import AsyncIterable
    from types import TracebackType
    from typing import BinaryIO, Protocol, Self

    from ._typing import FilePath

    class _Reader(Protocol):
        async def read(self, n: int, /) -> bytes: ...

    class _Writer(Protocol):
        def write(self, data: bytes, /) -> None: ...
        async def drain(self) -> None: ...


class Parser:
    """
    Feed JPEG or JPEG XL chunks and close to obtain the decoded image.

    The image property returns an independent snapshot once a progressive pass
    is available. Container metadata is not retained. Instances
    must be used on the thread where they were created.
    """

    def __init__(self) -> None:
        """Create an empty parser ready to receive JPEG or JPEG XL chunks."""
        self._prefix = bytearray()
        self._decoder: StreamingDecoder | None = None
        self._closed = False
        self._image: Image | None = None

    @property
    def image(self) -> Image | None:
        """
        Return the latest available raster snapshot, or None before a pass.

        Returns:
            An independent image once a progressive pass is available, otherwise None.

        Examples:
            ```python
            from blanket import Image, ImageFile

            data = Image.new("RGB", (32, 32), "navy").encode("JPEG")
            parser = ImageFile.Parser()
            parser.feed(data)
            preview = parser.image
            ```

        """
        if self._closed or self._decoder is None:
            return self._image
        native = self._decoder.image
        return Image(native) if native is not None else None

    def feed(self, data: bytes | bytearray | memoryview) -> None:
        """
        Consume the next input chunk, raising OSError for malformed data.

        Args:
            data: The next bytes of a JPEG or JPEG XL image, in file order.

        Raises:
            ValueError: The parser is already closed.
            UnidentifiedImageError: The prefix is neither JPEG nor JPEG XL.
            OSError: The chunk is malformed.

        Examples:
            ```python
            from blanket import Image, ImageFile

            data = Image.new("RGB", (32, 32), "navy").encode("JPEG")
            parser = ImageFile.Parser()
            for offset in range(0, len(data), 256):
                parser.feed(data[offset : offset + 256])
            image = parser.close()
            ```

        """
        if self._closed:
            raise ValueError("closed image parser")
        view = data if isinstance(data, (bytes, memoryview)) else memoryview(data)
        if isinstance(view, memoryview):
            if not view.c_contiguous:
                view = view.tobytes()
            elif view.ndim != 1 or view.format != "B":
                view = view.cast("B")
        try:
            decoder = self._decoder
            offset = 0
            if decoder is None:
                whole_chunk = not self._prefix
                count = min(12 - len(self._prefix), len(view))
                self._prefix.extend(view[:count])
                prefix = self._prefix
                if prefix.startswith(b"\xff\x0a") or prefix == b"\x00\x00\x00\x0cJXL \x0d\x0a\x87\x0a":
                    decoder = StreamingDecoder("JXL")
                elif prefix.startswith(b"\xff\xd8"):
                    decoder = StreamingDecoder("JPEG")
                elif len(prefix) < 12:
                    return
                else:
                    raise UnidentifiedImageError("streaming decode supports JXL and JPEG")
                self._decoder = decoder
                if not whole_chunk:
                    decoder.feed(bytes(prefix))
                    offset = count
                self._prefix.clear()
            if offset < len(view):
                decoder.feed(view, offset)
        except Exception:
            del decoder
            self._discard()
            raise

    def _discard(self) -> None:
        self._closed = True
        self._decoder = None
        self._prefix.clear()

    def close(self) -> Image:
        """
        Finish decoding; raise OSError if the image is incomplete.

        Returns:
            The decoded image.

        Raises:
            ValueError: The parser was already closed without an image.
            OSError: The header or image data is incomplete.

        Examples:
            ```python
            from blanket import Image, ImageFile

            data = Image.new("RGB", (32, 32), "navy").encode("JPEG")
            parser = ImageFile.Parser()
            parser.feed(data)
            image = parser.close()
            ```

        """
        if self._closed:
            if self._image is None:
                raise ValueError("closed image parser")
            return self._image
        self._closed = True
        decoder, self._decoder = self._decoder, None
        self._prefix.clear()
        if decoder is None:
            raise OSError("incomplete image header")
        try:
            self._image = Image(decoder.close())
        finally:
            # Keep the thread-bound decoder out of exception tracebacks.
            del decoder
        return self._image


def _snapshot(data: bytes | bytearray | memoryview) -> bytes:
    # A cancelled caller may reuse its buffer while the worker is still reading.
    return _encoded_snapshot(data)


async def decode_async(source: _Reader | AsyncIterable[bytes | bytearray | memoryview], *, chunk_size: int = MAXBLOCK) -> Image:
    """
    Decode one JPEG or JPEG XL stream through EOF without closing the source.

    A dedicated worker finishes each `Parser.feed()` call before the next
    chunk is requested. The parser allocates a full raster and discards
    container metadata. It uses the same validation rules as `Parser`
    regardless of the process-wide decode profile.

    Source errors propagate. Cancellation stops further reads, though a
    codec call already running on the worker may finish.

    Args:
        source: A reader with asynchronous `read(n)` or an async iterable of
            bytes, bytearrays, or memoryviews. An empty read signals EOF.
            Iterables may yield empty chunks and must stop at the image
            boundary, including on persistent connections.
        chunk_size: Positive read size in bytes, defaulting to 65,536.
            Iterables choose their own chunk sizes.

    Returns:
        The final decoded image after the source reaches EOF.

    Raises:
        ValueError: `chunk_size` is not positive.
        UnidentifiedImageError: The stream has an unsupported signature.
        OSError: The image is malformed or incomplete.
        asyncio.CancelledError: The calling task was cancelled.

    Examples:
        ```python
        import asyncio
        from blanket import Image, ImageFile


        async def receive():
            reader = asyncio.StreamReader()
            reader.feed_data(Image.new("RGB", (8, 6), "red").encode("JPEG"))
            reader.feed_eof()
            return await ImageFile.decode_async(reader, chunk_size=128)


        image = asyncio.run(receive())
        assert image.size == (8, 6)
        ```

    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    loop = asyncio.get_running_loop()
    worker = ThreadPoolExecutor(max_workers=1)
    parser = Parser()
    try:
        if hasattr(source, "read"):
            reader = cast("_Reader", source)
            while chunk := await reader.read(chunk_size):
                await loop.run_in_executor(worker, parser.feed, _snapshot(chunk))
        else:
            async for data in source:
                await loop.run_in_executor(worker, parser.feed, _snapshot(data))
        return await loop.run_in_executor(worker, parser.close)
    finally:
        # Cancellation can leave a feed running. Dispose on its owning thread.
        worker.submit(parser._discard)
        worker.shutdown(wait=False)


class PngWriter:
    """
    Encode complete PNG rows directly to a path or binary output stream.

    Supported modes are 1, L, LA, RGB, and RGBA at 8 bits, with 10/12/16-bit
    samples supported for L, RGB, and RGBA. Mode 1 uses packed rows; wide samples
    use little-endian unsigned integers, matching Image.frombytes. Metadata and
    animation are not supported. Call close or use a context manager to finish.
    Overlapping writes and closes raise RuntimeError, including calls from the sink.
    """

    def __init__(self, fp: str | bytes | os.PathLike[str] | os.PathLike[bytes] | BinaryIO, mode: str, size: tuple[int, int], *, bit_depth: int = 8, compress_level: int = 6) -> None:
        """
        Start a PNG stream with the declared mode, size, and sample depth.

        Args:
            fp: Filename, path, or binary stream with write().
            mode: Image mode of the supplied rows.
            size: Width and height in pixels.
            bit_depth: Significant sample bits; mode 1 uses the default of 8.
            compress_level: PNG deflate level from 0 through 9.

        Raises:
            ValueError: The dimensions, bit depth, compression level, or mode is invalid.

        """
        width, height = size
        if width <= 0 or height <= 0:
            raise ValueError("PNG dimensions must be positive")
        if bit_depth not in (8, 10, 12, 16) or not 0 <= compress_level <= 9:
            raise ValueError("invalid bit depth or compression level")
        PngStreamWriter.validate(mode, size, bit_depth, compress_level)
        self._busy = Lock()
        with ExitStack() as stack:
            self._fp = stack.enter_context(open(cast("FilePath", fp), "wb")) if not hasattr(fp, "write") else fp
            self._writer: PngStreamWriter | None = PngStreamWriter(self._fp, mode, size, bit_depth, compress_level)
            self._stack = stack.pop_all()

    def write(self, data: bytes | bytearray | memoryview) -> None:
        """
        Encode one or more complete rows, without exceeding the image height.

        Args:
            data: Raw rows in the declared mode and sample depth.

        Raises:
            ValueError: The writer is closed or the rows exceed the image.

        Examples:
            ```python
            from io import BytesIO
            from blanket import ImageFile

            output = BytesIO()
            with ImageFile.PngWriter(output, "L", (3, 2)) as writer:
                writer.write(bytes([0, 128, 255]))
                writer.write(bytes([255, 128, 0]))
            ```

        """
        if not self._busy.acquire(blocking=False):
            raise RuntimeError("PNG writer is busy")
        try:
            if self._writer is None:
                raise ValueError("closed PNG writer")
            self._writer.write(data)
        finally:
            self._busy.release()

    def close(self) -> None:
        """
        Finish PNG output and close owned files; reject missing rows.

        Examples:
            ```python
            from io import BytesIO
            from blanket import ImageFile

            output = BytesIO()
            writer = ImageFile.PngWriter(output, "L", (1, 1))
            writer.write(bytes([128]))
            writer.close()
            png = output.getvalue()
            ```

        """
        self._finish(abort=False)

    def _finish(self, *, abort: bool) -> None:
        if not self._busy.acquire(blocking=False):
            raise RuntimeError("PNG writer is busy")
        try:
            writer, self._writer = self._writer, None
            with self._stack:
                if writer is not None:
                    if abort:
                        writer.abort()
                    else:
                        writer.close()
        finally:
            self._busy.release()

    def __enter__(self) -> Self:
        """Return this writer for a with block."""
        return self

    def __exit__(self, exc_type: type[BaseException] | None, exc: BaseException | None, traceback: TracebackType | None) -> None:
        """Finish successful output and release owned files on any exit."""
        if exc_type is None:
            self.close()
        else:
            self._finish(abort=True)


class _PngOutput:
    def __init__(self) -> None:
        self.chunks: list[bytes] = []

    def write(self, data: bytes) -> int:
        self.chunks.append(data)
        return len(data)

    async def flush(self, sink: _Writer) -> None:
        for chunk in self.chunks:
            sink.write(chunk)
            await sink.drain()
        self.chunks.clear()


async def encode_png_async(sink: _Writer, mode: str, size: tuple[int, int], rows: AsyncIterable[bytes | bytearray | memoryview], *, bit_depth: int = 8, compress_level: int = 6) -> None:
    """
    Encode PNG rows to an asyncio stream, leaving the destination open.

    Compression runs on a worker. The event loop writes the encoded bytes
    and awaits `sink.drain()` after each write before requesting more rows.
    Keep batches small to bound the encoded output buffered per batch.
    Source and sink errors propagate. Discard partial output after an error
    or cancellation. The function finishes the PNG trailer on success.

    Args:
        sink: An asyncio writer with synchronous `write(bytes)` and
            asynchronous `drain()`.
        mode: `1`, `L`, `LA`, `RGB`, or `RGBA`. Wide samples support only
            `L`, `RGB`, and `RGBA`.
        size: Positive width and height in pixels.
        rows: Async iterable of bytes, bytearrays, or memoryviews containing
            complete rows in top-to-bottom order. Use packed rows for mode
            `1` and little-endian unsigned 16-bit integers for wide samples.
        bit_depth: Significant sample bits, either 8 (default), 10, 12, or 16.
            Keep the default for mode `1`.
        compress_level: PNG deflate level from 0 through 9, defaulting to 6.

    Raises:
        ValueError: A PNG option is invalid, a sample exceeds its bit depth,
            or a batch contains partial or excess rows.
        OSError: Rows are missing at the end of the stream or output fails.
        asyncio.CancelledError: The calling task was cancelled.

    Examples:
        ```python
        import asyncio
        from blanket import ImageFile


        async def send_gradient(writer: asyncio.StreamWriter):
            async def rows():
                for level in range(256):
                    yield bytes([level]) * 512

            await ImageFile.encode_png_async(writer, "L", (512, 256), rows())
        ```

    """
    output = _PngOutput()
    writer = await asyncio.to_thread(PngWriter, cast("BinaryIO", output), mode, size, bit_depth=bit_depth, compress_level=compress_level)
    await output.flush(sink)
    async for batch in rows:
        await asyncio.to_thread(writer.write, _snapshot(batch))
        await output.flush(sink)
    await asyncio.to_thread(writer.close)
    await output.flush(sink)


__all__ = ["Parser", "PngWriter", "decode_async", "encode_png_async"]
