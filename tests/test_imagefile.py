from __future__ import annotations

import asyncio
import random
import threading
from io import BytesIO
from typing import TYPE_CHECKING

import pytest
from helpers import assert_image_properties, assert_raises, encode_image, image_buffer
from PIL import Image as PillowImage

from blanket import Image, ImageFile, UnidentifiedImageError

if TYPE_CHECKING:
    from pathlib import Path


def test_encoded_snapshot_keeps_only_complete_immutable_buffers() -> None:
    data = Image.new("RGB", (5, 3), "red").encode("PNG")
    assert Image._encoded_snapshot(memoryview(data)) is data
    assert Image._encoded_snapshot(memoryview(data)[::-1]) == data[::-1]
    mutable = bytearray(data)
    snapshot = Image._encoded_snapshot(memoryview(mutable).toreadonly())
    mutable[0] = 0
    assert snapshot == data
    for view in (memoryview(b"prefix" + data)[6:], memoryview(data[::-1])[::-1]):
        assert Image.decode(view).getpixel((0, 0)) == (255, 0, 0)


def encoded(mode: str) -> bytes:
    channels = {"L": 1, "RGB": 3, "RGBA": 4}[mode]
    raw = random.Random(74).randbytes(33 * 19 * channels)
    return encode_image(Image.frombytes(mode, (33, 19), raw), "JXL", lossless=True)


@pytest.mark.parametrize("container", [False, True])
def test_jxl_rejects_oversized_header_before_pixel_decoding(container: bool) -> None:
    # Header declares 16000 x 12000 pixels, with no frame data.
    data = bytes.fromhex("ff0afc7601fef90022")
    if container:
        data = b"\0\0\0\x0cJXL \r\n\x87\n\0\0\0\x14ftypjxl \0\0\0\0jxl " + (len(data) + 8).to_bytes(4, "big") + b"jxlc" + data
    assert_raises(UnidentifiedImageError, lambda: Image.open(BytesIO(data)), match=r"192000000 pixels.*exceeds (Blanket )?limit")
    assert_raises(OSError, lambda: ImageFile.Parser().feed(data), match=r"192000000 pixels.*exceeds Blanket limit")


@pytest.mark.parametrize("mode", ["L", "RGB", "RGBA"])
@pytest.mark.parametrize("chunk_size", [1, 64, 65536])
def test_parser_chunk_boundaries_match_eager(mode: str, chunk_size: int) -> None:
    data = encoded(mode)
    parser = ImageFile.Parser()
    assert parser.image is None
    parser.feed(b"")
    for start in range(0, len(data), chunk_size):
        parser.feed(data[start : start + chunk_size])
        parser.feed(b"")
    result = parser.close()
    expected = Image.open(BytesIO(data))
    assert (result.mode, result.size, result.bit_depth, result.format) == (expected.mode, expected.size, expected.bit_depth, "JXL")
    assert result.tobytes() == expected.tobytes()
    assert parser.close() is result
    assert parser.image is result
    assert_raises(ValueError, lambda: parser.feed(b""), match="closed")


@pytest.mark.parametrize("mode", ["L", "RGB", "RGBA"])
def test_jxl_stream_retains_wide_samples(mode: str) -> None:
    channels = len(Image.new(mode, (1, 1)).getbands())
    raw = b"".join(((i * 1973) % 65536).to_bytes(2, "little") for i in range(17 * 9 * channels))
    output = image_buffer(Image.frombytes(mode, (17, 9), raw, bit_depth=16), "JXL", lossless=True)
    parser = ImageFile.Parser()
    data = output.getvalue()
    for i in range(0, len(data), 13):
        parser.feed(memoryview(data)[i : i + 13])
    result = parser.close()
    assert_image_properties(result, bit_depth=16, pixels=raw)


@pytest.mark.parametrize("cut", [0, 1, 12, -2])
def test_parser_rejects_truncated_input(cut: int) -> None:
    parser = ImageFile.Parser()
    parser.feed(encoded("RGB")[:cut])
    assert_raises(OSError, parser.close, match=r"incomplete|truncated")


def test_parser_rejects_unsupported_and_corrupt_input() -> None:
    parser = ImageFile.Parser()
    assert_raises(UnidentifiedImageError, lambda: parser.feed(b"not an image" * 100), match="supports JXL")
    assert_raises(ValueError, lambda: parser.feed(b""), match="closed")
    parser = ImageFile.Parser()
    assert_raises(OSError, lambda: parser.feed(b"\xff\x0a" + b"\xff" * 128))


def jpeg_encoded(mode: str = "RGB", *, progressive: bool = True, **options: object) -> bytes:
    channels = {"L": 1, "RGB": 3, "CMYK": 4}[mode]
    source = PillowImage.frombytes(mode, (33, 19), random.Random(81).randbytes(33 * 19 * channels))
    return encode_image(source, "JPEG", progressive=progressive, **options)


@pytest.mark.parametrize("fmt", ["JPEG", "JXL"])
def test_async_decode_reader(fmt, monkeypatch):
    data = jpeg_encoded() if fmt == "JPEG" else encoded("RGBA")
    owner = threading.get_ident()
    workers = set()
    feed = ImageFile.Parser.feed
    close = ImageFile.Parser.close

    def checked_feed(parser, chunk):
        workers.add(threading.get_ident())
        assert len(chunk) <= 11
        feed(parser, chunk)

    def checked_close(parser):
        workers.add(threading.get_ident())
        return close(parser)

    monkeypatch.setattr(ImageFile.Parser, "feed", checked_feed)
    monkeypatch.setattr(ImageFile.Parser, "close", checked_close)

    async def decode():
        reader = asyncio.StreamReader()
        reader.feed_data(data)
        reader.feed_eof()
        return await ImageFile.decode_async(reader, chunk_size=11)

    result = asyncio.run(decode())
    assert len(workers) == 1 and owner not in workers
    assert result.format == fmt
    assert result.tobytes() == Image.open(BytesIO(data)).tobytes()


def test_async_decode_chunks_and_errors():
    data = jpeg_encoded()

    async def chunks(payload):
        yield bytearray(payload[:1])
        yield b""
        yield memoryview(payload)[1:]

    result = asyncio.run(ImageFile.decode_async(chunks(data)))
    assert result.tobytes() == Image.open(BytesIO(data)).tobytes()
    with pytest.raises(OSError, match="truncated"):
        asyncio.run(ImageFile.decode_async(chunks(data[:-10])))
    with pytest.raises(UnidentifiedImageError):
        asyncio.run(ImageFile.decode_async(chunks(b"unsupported input")))
    with pytest.raises(ValueError, match="chunk_size"):
        asyncio.run(ImageFile.decode_async(chunks(data), chunk_size=0))


def test_async_decode_cancellation(monkeypatch):
    data = jpeg_encoded()
    release = threading.Event()
    feed = ImageFile.Parser.feed
    discard = ImageFile.Parser._discard

    async def chunks():
        yield data
        pytest.fail("read ahead during feed")

    async def cancel():
        loop = asyncio.get_running_loop()
        started = loop.create_future()
        disposed = loop.create_future()

        def paused(parser, chunk):
            feed(parser, chunk)
            loop.call_soon_threadsafe(started.set_result, threading.get_ident())
            assert release.wait(5)

        def cleanup(parser):
            discard(parser)
            loop.call_soon_threadsafe(disposed.set_result, threading.get_ident())

        monkeypatch.setattr(ImageFile.Parser, "feed", paused)
        monkeypatch.setattr(ImageFile.Parser, "_discard", cleanup)
        task = asyncio.create_task(ImageFile.decode_async(chunks()))
        try:
            worker = await asyncio.wait_for(started, 5)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        finally:
            release.set()
        assert await asyncio.wait_for(disposed, 5) == worker

    asyncio.run(cancel())


class AsyncSink:
    def __init__(self):
        self.data = bytearray()
        self.pending = False

    def write(self, data):
        asyncio.get_running_loop()
        assert not self.pending
        self.data.extend(data)
        self.pending = True

    async def drain(self):
        await asyncio.sleep(0)
        self.pending = False


@pytest.mark.parametrize("depth", [8, 16])
def test_async_png_rows(depth, monkeypatch):
    sink = AsyncSink()
    row = bytes(range(3 * 7 * (depth // 8)))
    owner = threading.get_ident()
    write = ImageFile.PngWriter.write

    def checked_write(writer, batch):
        assert threading.get_ident() != owner
        write(writer, batch)

    monkeypatch.setattr(ImageFile.PngWriter, "write", checked_write)

    async def rows():
        assert sink.data and not sink.pending
        yield bytearray(row)
        assert not sink.pending
        yield memoryview(row * 2)

    asyncio.run(ImageFile.encode_png_async(sink, "RGB", (7, 3), rows(), bit_depth=depth))
    assert not sink.pending
    assert_image_properties(Image.open(BytesIO(sink.data)), bit_depth=depth, pixels=row * 3)
    assert PillowImage.open(BytesIO(sink.data)).size == (7, 3)


def test_async_png_errors():
    async def rows():
        yield b"ab"

    class BrokenSink(AsyncSink):
        async def drain(self):
            raise ConnectionError("disconnected")

    with pytest.raises(ConnectionError, match="disconnected"):
        asyncio.run(ImageFile.encode_png_async(BrokenSink(), "L", (2, 1), rows()))
    with pytest.raises(OSError, match="incomplete"):
        asyncio.run(ImageFile.encode_png_async(AsyncSink(), "L", (2, 2), rows()))
    with pytest.raises(ValueError, match="complete rows"):
        asyncio.run(ImageFile.encode_png_async(AsyncSink(), "L", (3, 1), rows()))


@pytest.mark.parametrize("mode", ["L", "RGB", "CMYK"])
@pytest.mark.parametrize("progressive", [False, True])
@pytest.mark.parametrize("chunk_size", [1, 64, 65536])
def test_jpeg_chunks_match_eager_and_pillow(mode: str, progressive: bool, chunk_size: int) -> None:
    data = jpeg_encoded(mode, progressive=progressive)
    parser = ImageFile.Parser()
    assert parser.image is None
    parser.feed(b"")
    for i in range(0, len(data), chunk_size):
        parser.feed(data[i : i + chunk_size])
    result = parser.close()
    assert (result.mode, result.size, result.bit_depth, result.format) == (mode, (33, 19), 8, "JPEG")
    assert result.tobytes() == Image.open(BytesIO(data)).tobytes() == PillowImage.open(BytesIO(data)).tobytes()
    assert parser.image is result
    assert parser.close() is result
    assert_raises(ValueError, lambda: parser.feed(b""), match="closed")


@pytest.mark.parametrize("options", [{"subsampling": 0}, {"subsampling": 1}, {"subsampling": 2}, {"keep_rgb": True}, {"restart_marker_blocks": 1}, {"restart_marker_rows": 1}])
@pytest.mark.parametrize("progressive", [False, True])
@pytest.mark.parametrize("buffer_type", [bytearray, memoryview])
def test_jpeg_sampling_restarts_and_color_interpretation(options: dict[str, object], progressive: bool, buffer_type: type) -> None:
    data = jpeg_encoded(progressive=progressive, **options)
    parser = ImageFile.Parser()
    for i in range(0, len(data), 13):
        parser.feed(buffer_type(data[i : i + 13]))
    assert parser.close().tobytes() == PillowImage.open(BytesIO(data)).tobytes()


def test_jpeg_progressive_previews_are_independent_and_refine() -> None:
    data = jpeg_encoded()
    parser = ImageFile.Parser()
    preview = None
    raw = None
    for value in data:
        parser.feed(bytes([value]))
        if preview is None:
            preview = parser.image
            if preview is not None:
                raw = preview.tobytes()
                snapshot = parser.image
                assert snapshot is not preview
                snapshot.putpixel((0, 0), (1, 2, 3))
                assert parser.image.tobytes() == raw
    assert preview is not None
    final = parser.close()
    assert preview.tobytes() == raw
    assert final.tobytes() != raw
    assert final.tobytes() == Image.open(BytesIO(data)).tobytes()


@pytest.mark.parametrize("cut", [0, 1, 12, -2, -1])
def test_jpeg_truncation_releases_parser(cut: int) -> None:
    parser = ImageFile.Parser()
    parser.feed(jpeg_encoded()[:cut])
    assert_raises(OSError, parser.close, match=r"incomplete|truncated")
    assert parser.image is None
    assert_raises(ValueError, parser.close, match="closed")


def test_jpeg_discards_metadata_and_ignores_trailing_bytes() -> None:
    data = jpeg_encoded(exif=b"Exif\0\0abcdef", icc_profile=b"profile" * 20000)
    parser = ImageFile.Parser()
    for i in range(0, len(data), 127):
        parser.feed(data[i : i + 127])
    parser.feed(b"trailing data" * 10000)
    result = parser.close()
    assert_image_properties(result, info={}, pixels=Image.open(BytesIO(data)).tobytes())


@pytest.mark.parametrize("progressive", [False, True])
def test_jpeg_grayscale_sampling_factors(progressive: bool) -> None:
    data = bytearray(jpeg_encoded("L", progressive=progressive))
    start = data.index(b"\xff\xc2" if progressive else b"\xff\xc0")
    data[start + 11] = 0x22
    parser = ImageFile.Parser()
    for value in data:
        parser.feed(bytes([value]))
    assert parser.close().tobytes() == Image.open(BytesIO(data)).tobytes() == PillowImage.open(BytesIO(data)).tobytes()


@pytest.mark.parametrize("progressive", [False, True])
def test_jpeg_wide_quantization_tables(progressive: bool) -> None:
    data = jpeg_encoded(progressive=progressive, qtables=[list(range(256, 320))])
    parser = ImageFile.Parser()
    for i in range(0, len(data), 7):
        parser.feed(data[i : i + 7])
    assert parser.close().tobytes() == Image.open(BytesIO(data)).tobytes() == PillowImage.open(BytesIO(data)).tobytes()


def test_jpeg_rejects_oversized_header_before_pixel_allocation() -> None:
    data = bytearray(jpeg_encoded())
    start = data.index(b"\xff\xc2")
    data[start + 5 : start + 9] = (16000).to_bytes(2, "big") + (12000).to_bytes(2, "big")
    parser = ImageFile.Parser()
    assert_raises(OSError, lambda: parser.feed(data), match=r"192000000 pixels.*exceeds Blanket limit")
    assert_raises(ValueError, lambda: parser.feed(b""), match="closed")


def test_jpeg_rejects_corrupt_later_scan_and_entropy() -> None:
    data = jpeg_encoded()
    start = data.index(b"\xff\xda", data.index(b"\xff\xda") + 2)
    parser = ImageFile.Parser()
    parser.feed(data[:start])
    assert parser.image is not None
    broken = bytearray(data[start:])
    length = int.from_bytes(broken[2:4], "big")
    broken[2 + length - 1] = 0xFF
    assert_raises(OSError, lambda: parser.feed(broken), match="approximation")
    assert parser.image is None
    assert_raises(ValueError, parser.close, match="closed")

    start = data.index(b"\xff\xda")
    end = start + 2 + int.from_bytes(data[start + 2 : start + 4], "big")
    assert_raises(OSError, lambda: ImageFile.Parser().feed(data[:end] + b"\xff\xd9"), match="entropy")


@pytest.mark.parametrize("chunk_size", [1, 17, 4096])
def test_jxl_container_signature_and_payload_boundaries(chunk_size: int) -> None:
    data = encoded("RGBA")
    signature = b"\x00\x00\x00\x0cJXL \x0d\x0a\x87\x0a"
    ftyp = b"\x00\x00\x00\x14ftypjxl \x00\x00\x00\x00jxl "
    container = signature + ftyp + (len(data) + 8).to_bytes(4, "big") + b"jxlc" + data
    parser = ImageFile.Parser()
    for i in range(0, len(container), chunk_size):
        parser.feed(container[i : i + chunk_size])
    assert parser.close().tobytes() == Image.open(BytesIO(data)).tobytes()


@pytest.mark.parametrize("format", ["JPEG", "JXL"])
def test_completed_parser_snapshots_can_be_mutated_independently(format: str) -> None:
    data = jpeg_encoded() if format == "JPEG" else encoded("RGB")
    parser = ImageFile.Parser()
    parser.feed(data)
    preview = parser.image
    assert preview is not None
    expected = preview.tobytes()
    preview.putpixel((0, 0), tuple(value ^ 255 for value in preview.getpixel((0, 0))))
    assert preview.tobytes() != expected
    assert parser.close().tobytes() == expected


@pytest.mark.parametrize("format", ["JPEG", "JXL"])
def test_parser_sniffs_split_header_in_offset_view(format: str) -> None:
    data = jpeg_encoded() if format == "JPEG" else encoded("RGB")
    view = memoryview(b"pad" + data + b"ignored")[3:-7]
    parser = ImageFile.Parser()
    parser.feed(view[:1])
    parser.feed(view[1:31])
    parser.feed(view[31:])
    assert parser.close().tobytes() == Image.decode(data).tobytes()


@pytest.mark.parametrize("format", ["JPEG", "JXL"])
def test_parser_accepts_noncontiguous_memoryview_chunks(format: str) -> None:
    data = jpeg_encoded() if format == "JPEG" else encoded("RGB")
    storage = bytearray(2 * len(data))
    view = memoryview(storage)[::2]
    view[:] = data

    parser = ImageFile.Parser()
    for start in range(0, len(view), 7):
        parser.feed(view[start : start + 7])
    assert parser.close().tobytes() == Image.decode(data).tobytes()


@pytest.mark.parametrize("mode", ["1", "L", "LA", "RGB", "RGBA"])
@pytest.mark.parametrize("compress_level", [0, 6, 9])
@pytest.mark.parametrize("buffer_type", [bytes, bytearray, memoryview])
def test_png_rows_match_pillow_and_eager(mode: str, compress_level: int, buffer_type: type) -> None:
    size = (33, 19)
    channels = len(Image.new(mode, (1, 1)).getbands())
    stride = (size[0] + 7) // 8 if mode == "1" else size[0] * channels
    raw = random.Random(19).randbytes(stride * size[1])
    expected = Image.frombytes(mode, size, raw)
    output = BytesIO()
    with ImageFile.PngWriter(output, mode, size, compress_level=compress_level) as writer:
        assert output.getvalue().startswith(b"\x89PNG\r\n\x1a\n")
        for i in range(0, len(raw), stride):
            writer.write(buffer_type(raw[i : i + stride]))
    assert not output.closed
    result = Image.open(BytesIO(output.getvalue()))
    assert_image_properties(result, mode=expected.mode, size=size, bit_depth=8, pixels=expected.tobytes())
    assert PillowImage.open(BytesIO(output.getvalue())).tobytes() == expected.tobytes()


@pytest.mark.parametrize("mode", ["L", "RGB", "RGBA"])
@pytest.mark.parametrize("depth", [10, 12, 16])
def test_png_wide_rows(mode: str, depth: int) -> None:
    channels = len(Image.new(mode, (1, 1)).getbands())
    maximum = (1 << depth) - 1
    raw = b"".join(value.to_bytes(2, "little") for i in range(17 * 9 * channels) for value in [(i * 1973) & maximum])
    output = BytesIO()
    with ImageFile.PngWriter(output, mode, (17, 9), bit_depth=depth) as writer:
        writer.write(memoryview(b"pad" + raw + b"ignored")[3:-7])
    result = Image.open(BytesIO(output.getvalue()))
    assert_image_properties(result, mode=mode, bit_depth=depth, pixels=raw)
    reference = image_buffer(Image.frombytes(mode, (17, 9), raw, bit_depth=depth), "PNG")
    assert PillowImage.open(BytesIO(output.getvalue())).tobytes() == PillowImage.open(reference).tobytes()


def test_png_writer_validates_rows_and_close(tmp_path: Path) -> None:
    path = tmp_path / "rows.png"
    writer = ImageFile.PngWriter(path, "L", (3, 2))
    assert_raises(ValueError, lambda: writer.write(b"ab"), match="complete rows")
    assert_raises(ValueError, lambda: writer.write(b"abcdefghi"), match="complete rows")
    writer.write(b"abc")
    assert_raises(OSError, writer.close, match="incomplete")
    assert_raises(ValueError, lambda: writer.write(b"def"), match="closed")
    with ImageFile.PngWriter(path, "L", (3, 2)) as writer:
        writer.write(b"abcdef")
    assert Image.open(path).tobytes() == b"abcdef"


@pytest.mark.parametrize(("mode", "size", "options"), [("P", (1, 1), {}), ("L", (0, 1), {}), ("L", (178956971, 1), {}), ("L", (1, 1), {"bit_depth": 9}), ("L", (1, 1), {"compress_level": 10})])
def test_png_writer_rejects_invalid_headers(mode: str, size: tuple[int, int], options: dict[str, int]) -> None:
    output = BytesIO()
    assert_raises(ValueError, lambda: ImageFile.PngWriter(output, mode, size, **options))
    assert output.getvalue() == b""


def test_png_writer_rejects_out_of_range_wide_samples() -> None:
    output = BytesIO()
    writer = ImageFile.PngWriter(output, "L", (1, 1), bit_depth=10)
    assert_raises(ValueError, lambda: writer.write(b"\x00\x04"), match="sample exceeds")
    writer.write(b"\xff\x03")
    writer.close()
    assert Image.open(BytesIO(output.getvalue())).tobytes() == b"\xff\x03"


def test_png_writer_short_writes_and_sink_failures() -> None:
    class ShortSink(BytesIO):
        def write(self, data: bytes) -> int:
            return super().write(data[:3])

    output = ShortSink()
    with ImageFile.PngWriter(output, "L", (3, 2)) as writer:
        writer.write(b"abcdef")
    assert Image.open(BytesIO(output.getvalue())).tobytes() == b"abcdef"

    class BrokenSink(BytesIO):
        def write(self, data: bytes) -> int:
            raise RuntimeError("sink failure")

    assert_raises(RuntimeError, lambda: ImageFile.PngWriter(BrokenSink(), "L", (3, 2)), match="sink failure")


@pytest.mark.parametrize("count,error", [(True, OSError), (-1, OSError), ("1", OSError), (100, OSError), (None, BlockingIOError), (0, BlockingIOError)])
def test_png_writer_rejects_invalid_or_stalled_stream_writes(count, error) -> None:
    class InvalidSink(BytesIO):
        def write(self, data: bytes):
            return count

    with pytest.raises(error, match=r"invalid byte count|made no progress"):
        ImageFile.PngWriter(InvalidSink(), "L", (1, 1))


@pytest.mark.parametrize("error_type", [RuntimeError, KeyboardInterrupt])
@pytest.mark.parametrize("owned", [False, True])
def test_png_writer_initialization_failure_respects_stream_ownership(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error_type: type[BaseException], owned: bool) -> None:
    opened = []

    class BrokenWriter:
        validate = staticmethod(ImageFile.PngStreamWriter.validate)

        def __init__(self, stream, *_args):
            opened.append(stream)
            raise error_type("initialization failed")

    monkeypatch.setattr(ImageFile, "PngStreamWriter", BrokenWriter)
    output = tmp_path / "rows.png" if owned else BytesIO()
    with pytest.raises(error_type, match="initialization failed"):
        ImageFile.PngWriter(output, "L", (3, 2))
    assert len(opened) == 1
    assert opened[0].closed is owned


def test_png_writer_context_preserves_exception_and_borrowed_stream() -> None:
    output = BytesIO()
    with pytest.raises(RuntimeError, match="producer failed"), ImageFile.PngWriter(output, "L", (3, 2)):
        raise RuntimeError("producer failed")
    assert not output.closed


def test_png_writer_emits_data_incrementally() -> None:
    output = BytesIO()
    raw = random.Random(19).randbytes(257 * 67)
    with ImageFile.PngWriter(output, "L", (257, 67)) as writer:
        for i in range(0, len(raw) - 257, 257):
            writer.write(raw[i : i + 257])
        assert b"IDAT" in output.getvalue()
        assert b"IEND" not in output.getvalue()
        writer.write(raw[-257:])
    assert Image.open(BytesIO(output.getvalue())).tobytes() == raw


@pytest.mark.parametrize("during_write", [False, True])
def test_png_writer_preserves_late_sink_error(during_write: bool) -> None:
    class FailingSink(BytesIO):
        failed = False

        def write(self, data: bytes) -> int:
            if self.failed:
                raise RuntimeError("late sink failure")
            return super().write(data)

    output = FailingSink()
    writer = ImageFile.PngWriter(output, "L", (8192, 32), compress_level=0)
    if during_write:
        output.failed = True
        assert_raises(RuntimeError, lambda: writer.write(bytes(8192 * 32)), match="late sink failure")
        assert_raises(ValueError, lambda: writer.write(bytes(8192)), match="closed")
    else:
        writer.write(bytes(8192 * 32))
        output.failed = True
        assert_raises(RuntimeError, writer.close, match="late sink failure")


def test_png_writer_invalid_headers_preserve_existing_file(tmp_path: Path) -> None:
    path = tmp_path / "existing.png"
    path.write_bytes(b"existing output")
    assert_raises(ValueError, lambda: ImageFile.PngWriter(path, "P", (1, 1)))
    assert path.read_bytes() == b"existing output"


def test_png_callback_cannot_discard_active_writer() -> None:
    class ReentrantSink(BytesIO):
        writer = None
        attempted = False

        def write(self, data: bytes) -> int:
            if self.writer is not None and not self.attempted:
                self.attempted = True
                with pytest.raises(RuntimeError):
                    self.writer.close()
            return super().write(data)

    output = ReentrantSink()
    raw = bytes(8192 * 32)
    with ImageFile.PngWriter(output, "L", (8192, 32), compress_level=0) as writer:
        output.writer = writer
        writer.write(raw[:-8192])
        assert output.attempted
        writer.write(raw[-8192:])
    assert Image.decode(output.getvalue()).tobytes() == raw


def test_png_callback_cannot_reenter_native_writer() -> None:
    from blanket import _blanket

    class ReentrantSink(BytesIO):
        writer = None
        attempts = 0

        def write(self, data: bytes) -> int:
            if self.writer is not None:
                self.attempts += 1
                assert_raises(RuntimeError, self.writer.abort, match="borrowed")
            return super().write(data)

    output = ReentrantSink()
    writer = _blanket.PngStreamWriter(output, "L", (8192, 32), 8, 0)
    output.writer = writer
    raw = bytes(8192 * 32)
    writer.write(raw)
    writer.close()
    output.writer = None
    assert output.attempts > 0
    assert Image.open(BytesIO(output.getvalue())).tobytes() == raw
