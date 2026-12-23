"""PNG text metadata compatible with Pillow's PngInfo API."""

from __future__ import annotations

__lazy_modules__ = {"zlib", "struct"}

import struct
import zlib
from enum import IntEnum
from operator import truth
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Buffer, Iterator
    from typing import Self

    from ._typing import Writable

from ._blanket import _max_image_pixels
from ._exif import _PngText
from ._io import write_all
from ._plugin import PluginImage

_MAGIC = b"\x89PNG\r\n\x1a\n"

_SYNTAX_ERROR = SyntaxError


def sanitize_apng(data: bytes) -> tuple[bytes, BaseException | None, int | None]:
    """
    Strip invalid APNG control chunks and classify deferred frame errors.

    Args:
        data: PNG or APNG file bytes.

    Returns:
        Sanitized bytes, an exception to raise when a later frame is unreadable, and the frame count when known.

    Examples:
        ```python
        from pathlib import Path
        from blanket.PngImagePlugin import sanitize_apng

        result = sanitize_apng(Path("animation.png").read_bytes())
        ```

    """
    if not data.startswith(_MAGIC):
        return data, None, None
    for pos in _chunk_offsets(data):
        if data.startswith(b"acTL", pos + 4):
            break
        if data.startswith((b"IDAT", b"IEND"), pos + 4):
            return data, None, None
    else:
        return data, None, None
    pos = 8
    view = memoryview(data)
    chunks: list[tuple[int, int, bytes]] = []
    actl_index = None
    duplicate_control = False
    idat_seen = False
    while pos + 12 <= len(data):
        length, cid = struct.unpack_from(">I4s", data, pos)
        if pos + 12 + length > len(data):
            return data, None, None
        if cid == b"acTL" and not idat_seen:
            if actl_index is None:
                actl_index = len(chunks)
            else:
                duplicate_control = True
        elif cid == b"IDAT":
            idat_seen = True
        chunks.append((pos, pos + 12 + length, cid))
        pos += 12 + length
        if cid == b"IEND":
            break
    if actl_index is None:
        return data, None, None
    start, end, _ = chunks[actl_index]
    if end - start < 20:
        return data, None, None
    num_frames = struct.unpack_from(">I", data, start + 8)[0]
    ihdr = view[16 : chunks[0][1] - 4]
    if duplicate_control or num_frames == 0 or num_frames > 0x80000000:
        import warnings

        if chunks[0][2] != b"IHDR" or len(ihdr) != 13:
            return data, None, None
        width, height = int.from_bytes(ihdr[:4], "big"), int.from_bytes(ihdr[4:8], "big")
        if not width or not height or width * height > _max_image_pixels():
            return data, None, None
        warnings.warn("Invalid APNG, will use default PNG image if possible", UserWarning, stacklevel=3)
        output = bytearray(_MAGIC)
        for start, end, cid in chunks:
            if cid == b"IEND" and not idat_seen:
                putchunk(_Buffer(output), b"IDAT", _empty_idat((width * 8 + 1) * height))
            if cid not in (b"acTL", b"fcTL", b"fdAT"):
                output.extend(view[start:end])
        return bytes(output), None if idat_seen else OSError("IDAT or fdAT chunk is missing"), None
    expected_seq = 0
    fctl_count = 0
    need_data = False
    has_idat = False
    has_fctl_before_idat = False
    for index, (start, end, cid) in enumerate(chunks):
        if cid == b"fcTL":
            if index < actl_index and not has_idat:
                return data, None, None
            if not has_idat:
                has_fctl_before_idat = True
            if need_data:
                return _strip_apng(view, chunks), _SYNTAX_ERROR("APNG missing frame data"), num_frames + int(has_idat and not has_fctl_before_idat)
            if end - start < 38 or struct.unpack_from(">I", data, start + 8)[0] != expected_seq:
                return _strip_apng(view, chunks), _SYNTAX_ERROR("APNG contains frame sequence errors"), num_frames + int(has_idat and not has_fctl_before_idat)
            expected_seq += 1
            fctl_count += 1
            need_data = True
        elif cid == b"IDAT":
            has_idat = True
            need_data = False
        elif cid == b"fdAT":
            if not fctl_count or end - start < 16 or struct.unpack_from(">I", data, start + 8)[0] != expected_seq:
                return _strip_apng(view, chunks), _SYNTAX_ERROR("APNG contains frame sequence errors"), num_frames + int(has_idat and not has_fctl_before_idat)
            expected_seq += 1
            need_data = False
    total_frames = num_frames + int(has_idat and not has_fctl_before_idat)
    if len(ihdr) >= 8 and int.from_bytes(ihdr[:4], "big") * int.from_bytes(ihdr[4:8], "big") * total_frames > _max_image_pixels():
        return data, None, None
    if need_data or fctl_count == 0:
        return _strip_apng(view, chunks), _SYNTAX_ERROR("APNG missing frame data"), total_frames
    if fctl_count < num_frames:
        return _strip_apng(view, chunks), OSError("no more images in APNG file"), total_frames
    if fctl_count > num_frames and has_idat:
        output = bytearray(_MAGIC)
        for start, end, cid in chunks:
            if cid == b"acTL":
                putchunk(_Buffer(output), b"acTL", o32(fctl_count), data[start + 12 : min(start + 16, end - 4)])
            else:
                output.extend(view[start:end])
        return bytes(output), None, None
    return data, None, None


def _empty_idat(length: int) -> bytes:
    """Compress placeholder scanlines without allocating their decoded size."""
    encoder = zlib.compressobj()
    block = bytes(64 * 1024)
    output = bytearray()
    for offset in range(0, length, len(block)):
        output.extend(encoder.compress(block[: min(len(block), length - offset)]))
    output.extend(encoder.flush())
    return bytes(output)


def _chunk_offsets(data: bytes) -> Iterator[int]:
    """Yield complete PNG chunks by offset."""
    pos = 8
    while pos + 12 <= len(data):
        end = pos + 12 + struct.unpack_from(">I", data, pos)[0]
        if end > len(data):
            return
        yield pos
        pos = end


class _Buffer:
    def __init__(self, target: bytearray) -> None:
        """Initialize the buffer wrapper around a bytearray."""
        self.target = target

    def write(self, data: bytes) -> int:
        """Append data to the bytearray target and return bytes written."""
        self.target.extend(data)
        return len(data)


def _strip_apng(view: memoryview, chunks: list[tuple[int, int, bytes]]) -> bytes:
    """Strip APNG animation chunks to produce a static PNG."""
    parts = [view[: len(_MAGIC)]]
    parts.extend(view[start:end] for start, end, cid in chunks if cid not in (b"acTL", b"fcTL", b"fdAT"))
    return b"".join(parts)


class PngImageFile(PluginImage):
    """Open a PNG or APNG using the native decoder."""

    _format = "PNG"


class Disposal(IntEnum):
    """Specify how to clear an APNG frame before rendering the next frame."""

    OP_NONE = 0
    OP_BACKGROUND = 1
    OP_PREVIOUS = 2


class Blend(IntEnum):
    """Specify how to combine an APNG frame with the existing canvas."""

    OP_SOURCE = 0
    OP_OVER = 1


def o16(value: int) -> bytes:
    """
    Pack an integer as a 16-bit unsigned big-endian bytes object.

    Args:
        value: Integer value in range 0 to 65535.

    Returns:
        Two big-endian bytes.

    Raises:
        struct.error: ``value`` does not fit in an unsigned 16-bit integer.

    Examples:
        ```python
        from blanket.PngImagePlugin import o16

        packed = o16(42)
        ```

    """
    return struct.pack(">H", value)


def o32(value: int) -> bytes:
    """
    Pack an integer as a 32-bit unsigned big-endian bytes object.

    Args:
        value: Integer value in range 0 to 4294967295.

    Returns:
        Four big-endian bytes.

    Raises:
        struct.error: ``value`` does not fit in an unsigned 32-bit integer.

    Examples:
        ```python
        from blanket.PngImagePlugin import o32

        packed = o32(1000)
        ```

    """
    return struct.pack(">I", value)


def putchunk(fp: Writable, cid: bytes, *data: bytes) -> None:
    r"""
    Write a PNG chunk with its length and checksum.

    Args:
        fp: Binary stream that accepts ``write``.
        cid: Four-byte chunk type.
        data: Chunk payload pieces, concatenated in order.

    Examples:
        ```python
        from io import BytesIO
        from blanket.PngImagePlugin import putchunk

        buffer = BytesIO()
        putchunk(buffer, b"tEXt", b"Title\\x00Example")
        ```

    """
    if not all(type(part) is bytes for part in data):
        data = (b"".join(data),)
    checksum = zlib.crc32(cid)
    for part in data:
        checksum = zlib.crc32(part, checksum)
    write_all(fp, b"".join((o32(sum(map(len, data))), cid, *data, o32(checksum))))


def verify_png(data: bytes) -> None:
    """
    Validate PNG chunk boundaries and checksums without inflating pixels.

    Args:
        data: PNG file bytes, including the signature.

    Raises:
        OSError: A chunk is truncated, has a bad checksum, or the file has no valid IEND.

    Examples:
        ```python
        from blanket import Image
        from blanket.PngImagePlugin import verify_png

        data = Image.new("L", (4, 4)).encode("PNG")
        verify_png(data)
        ```

    """
    if not data.startswith(_MAGIC):
        raise OSError("invalid PNG signature")
    view = memoryview(data)
    position = 8
    has_data = False
    while position + 12 <= len(data):
        length, kind = struct.unpack_from(">I4s", data, position)
        end = position + 12 + length
        if end > len(data):
            raise OSError("truncated PNG chunk")
        checksum = struct.unpack_from(">I", data, end - 4)[0]
        if zlib.crc32(view[position + 4 : end - 4]) != checksum:
            raise OSError("broken PNG chunk checksum")
        if position == 8:
            if kind != b"IHDR" or length != 13:
                raise OSError("invalid PNG header")
        elif kind == b"IHDR":
            raise OSError("duplicate PNG header")
        if kind == b"IDAT":
            has_data = True
        if kind == b"IEND":
            if not has_data:
                raise OSError("missing PNG image data")
            if length != 0:
                raise OSError("invalid PNG IEND chunk")
            return
        position = end
    raise OSError("truncated PNG file")


class iTXt(_PngText):
    """International text with its language and translated keyword."""

    lang: str
    tkey: str

    def __new__(cls, text: str, lang: str = "", tkey: str = "") -> Self:
        """Create a text value carrying a language tag and translated keyword."""
        result = super().__new__(cls, text)
        result.lang, result.tkey = lang, tkey
        return result


class PngInfo:
    """Container for ancillary PNG chunks passed to ``save(pnginfo=...)``."""

    def __init__(self) -> None:
        """Create an empty collection of ancillary PNG chunks."""
        self.chunks: list[tuple[bytes, bytes, bool]] = []

    def add(self, cid: bytes, data: Buffer, after_idat: bool = False) -> None:
        """
        Append an ancillary chunk, optionally after the pixel data.

        Args:
            cid: Four-byte chunk type. Text chunks and ancillary types are accepted.
            data: Raw chunk payload.
            after_idat: Place the chunk after the image data when true.

        Raises:
            ValueError: ``cid`` is not a valid ancillary chunk type.

        Examples:
            ```python
            from blanket import Image
            from blanket.PngImagePlugin import PngInfo

            metadata = PngInfo()
            metadata.add(b"vpAg", b"private data")
            Image.new("RGB", (32, 32)).save("tagged.png", pnginfo=metadata)
            ```

        """
        if cid not in (b"tEXt", b"zTXt", b"iTXt") and (len(cid) != 4 or not cid.isalpha() or not cid[:1].islower() or not cid[2:3].isupper()):
            raise ValueError("PNG chunk must have a valid ancillary identifier")
        self.chunks.append((cid, bytes(data), truth(after_idat)))

    def add_text(self, key: str | Buffer, value: str | Buffer, zip: bool = False) -> None:
        """
        Add Latin-1 text, using international text for Unicode values.

        Args:
            key: Keyword of 1 to 79 non-null Latin-1 bytes.
            value: Text value. Non-Latin-1 strings are stored as iTXt.
            zip: Compress the value when true.

        Raises:
            ValueError: ``key`` is empty, longer than 79 bytes, or contains a null.

        Examples:
            ```python
            from blanket import Image
            from blanket.PngImagePlugin import PngInfo

            metadata = PngInfo()
            metadata.add_text("Title", "Sunset")
            Image.new("RGB", (32, 32)).save("titled.png", pnginfo=metadata)
            ```

        """
        if isinstance(value, iTXt):
            self.add_itxt(key, value, value.lang, value.tkey, zip)
            return
        try:
            raw = value.encode("latin-1") if isinstance(value, str) else bytes(value)
        except UnicodeEncodeError:
            self.add_itxt(key, value, zip=zip)
            return
        keyword = self._keyword(key)
        self.add(b"zTXt" if zip else b"tEXt", keyword + b"\0" + (b"\0" + zlib.compress(raw) if zip else raw))

    def add_itxt(self, key: str | Buffer, value: str | Buffer, lang: str = "", tkey: str = "", zip: bool = False) -> None:
        r"""
        Add UTF-8 text with optional language and translated keyword.

        Args:
            key: Keyword of 1 to 79 non-null Latin-1 bytes.
            value: UTF-8 text value.
            lang: ASCII language tag.
            tkey: Translated keyword.
            zip: Compress the value when true.

        Raises:
            ValueError: ``key`` is empty or longer than 79 bytes, or a keyword or language tag contains a null.

        Examples:
            ```python
            from blanket import Image
            from blanket.PngImagePlugin import PngInfo

            metadata = PngInfo()
            metadata.add_itxt("Description", "Crep\\u00fasculo", lang="es")
            Image.new("RGB", (32, 32)).save("captioned.png", pnginfo=metadata)
            ```

        """
        if "\0" in lang or "\0" in tkey:
            raise ValueError("PNG language tag and translated keyword cannot contain null characters")
        raw = value.encode("utf-8") if isinstance(value, str) else bytes(value)
        fields = self._keyword(key) + b"\0" + bytes((int(zip), 0)) + lang.encode("ascii") + b"\0" + tkey.encode("utf-8") + b"\0"
        self.add(b"iTXt", fields + (zlib.compress(raw) if zip else raw))

    @staticmethod
    def _keyword(key: str | Buffer) -> bytes:
        """Validate and encode a PNG text chunk keyword into Latin-1 bytes."""
        raw = key.encode("latin-1") if isinstance(key, str) else bytes(key)
        if not 1 <= len(raw) <= 79 or b"\0" in raw:
            raise ValueError("PNG text keyword must contain 1 to 79 non-null Latin-1 bytes")
        return raw
