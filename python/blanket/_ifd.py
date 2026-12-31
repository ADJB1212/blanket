"""Classic TIFF IFD parsing and editable EXIF metadata."""

from __future__ import annotations

__lazy_modules__ = {"struct", "itertools", "math", "operator"}

import math
import struct
from collections.abc import Mapping, MutableMapping
from itertools import starmap
from operator import index
from typing import TYPE_CHECKING, cast

from ._blanket import _tiff_doubles_finite
from .ExifTags import IFD

if TYPE_CHECKING:
    from collections.abc import Buffer, Iterator
    from decimal import Decimal
    from typing import BinaryIO, Protocol, Self, SupportsIndex

    from ._typing import BytesInput, FloatInput

    class _RationalParts(Protocol):
        numerator: int | float | str
        denominator: int | float | str


_FORMATS = {1: "B", 3: "H", 4: "I", 6: "b", 8: "h", 9: "i", 11: "f", 12: "d", 13: "I"}
_SIZES = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 6: 1, 7: 1, 8: 2, 9: 4, 10: 8, 11: 4, 12: 8, 13: 4}
_SHARED_BYTES = 1 << 16
_POINTERS = {IFD.Exif, IFD.GPSInfo, IFD.Interop}
_WIDE_POINTERS = {*_POINTERS, 330, 513}
_TYPES = {274: 3, 282: 5, 283: 5, 296: 3, 513: 4, 514: 4, 531: 3, 33434: 5, 33437: 5, 34850: 3, 34855: 3, 36864: 7, 37121: 7, 37377: 10, 37378: 5, 37380: 10, 37386: 5, 37500: 7, 37510: 7, 40960: 7, 40961: 3}


def _infer_type(value: object) -> int:
    """Choose a TIFF field type for a value without a declared tag type."""
    if isinstance(value, bytes):
        return 7
    items = value if isinstance(value, (tuple, list)) else (value,)
    if any(isinstance(item, float) or (hasattr(item, "denominator") and not isinstance(item, int)) for item in items):
        return 5 if all(float(cast("FloatInput", item)) >= 0 for item in items) else 10
    integers = tuple(index(cast("SupportsIndex", item)) for item in items)
    if all(0 <= item <= 65535 for item in integers):
        return 3
    return 9 if any(item < 0 for item in integers) else 4


def _pack_value(value: object, kind: int, endian: str) -> tuple[bytes, int]:
    """Encode one TIFF field and report its element count."""
    if kind == 2:
        text = bytes(value).rstrip(b"\0") if isinstance(value, (bytes, bytearray)) else str(value).encode("ascii", "replace")
        raw = text + b"\0"
        return raw, len(raw)
    if kind == 7 or (kind == 1 and isinstance(value, bytes)):
        raw = bytes(cast("BytesInput", value))
        return raw, len(raw)
    items = value if isinstance(value, (tuple, list)) else (value,)
    if kind not in (5, 10):
        return struct.pack(f"{endian}{len(items)}{_FORMATS[kind]}", *items), len(items)

    from fractions import Fraction

    numbers = []
    for item in items:
        is_rational = hasattr(item, "numerator") and hasattr(item, "denominator") and not isinstance(item, int)
        rational = cast("_RationalParts", item) if is_rational else Fraction(cast("int | float | str | Decimal", item)).limit_denominator(1000000)
        numbers.extend((int(rational.numerator), int(rational.denominator)))
    return struct.pack(f"{endian}{len(numbers)}{'I' if kind == 5 else 'i'}", *numbers), len(items)


class IFDRational(float):
    """A TIFF rational, retaining its numerator and denominator."""

    numerator: float
    denominator: int

    def __new__(cls, numerator: float, denominator: int = 1) -> Self:
        """Create a rational float, using NaN when the denominator is zero."""
        value = super().__new__(cls, numerator / denominator if denominator else float("nan"))
        value.numerator = numerator
        value.denominator = denominator
        return value


class Exif(MutableMapping[int, object]):
    """
    Editable EXIF tags with lazy access to EXIF, GPS, and interoperability IFDs.

    JPEG thumbnails are available as ``thumbnail`` bytes and through
    ``get_ifd(1)``. Assign JPEG bytes to embed a thumbnail on serialization.
    """

    def __init__(self) -> None:
        """Create an empty EXIF mapping with no thumbnail or byte-order preference."""
        self.endian: str | None = None
        self.bigtiff = False
        self._data: dict[int, object] = {}
        self._raw: bytes | memoryview = b""
        self._source = b""
        self._offsets: dict[int, int] = {}
        self._types: dict[int, dict[int, int]] = {}
        self._entries: dict[int, dict[int, tuple[int, object]]] = {}
        self._ifds: dict[int, dict[int, object]] = {}
        self._hidden: dict[int, object] = {}
        self._next = 0
        self.thumbnail: bytes | None = None

    def __getitem__(self, tag: int) -> object:
        """Return a visible top-level tag value."""
        return self._data[tag]

    def __setitem__(self, tag: int, value: object) -> None:
        """Set a visible tag and invalidate any cached IFD for its pointer."""
        self._data[tag] = value
        self._hidden.pop(tag, None)
        if tag in _POINTERS:
            self._drop_ifd(tag)

    def __delitem__(self, tag: int) -> None:
        """Delete a visible tag and its cached IFD."""
        del self._data[tag]
        self._drop_ifd(tag)

    def _drop_ifd(self, tag: int) -> None:
        """Forget a cached IFD and any directory nested in it."""
        self._ifds.pop(tag, None)
        if tag == IFD.Exif:
            self._ifds.pop(IFD.Interop, None)

    def __iter__(self) -> Iterator[int]:
        """Iterate over visible top-level tag identifiers."""
        return iter(self._data)

    def __len__(self) -> int:
        """Return the number of visible top-level tags."""
        return len(self._data)

    def __getstate__(self) -> dict[str, object]:
        """Retain immutable source bytes when copying or pickling metadata."""
        state = self.__dict__.copy()
        if isinstance(self._raw, memoryview):
            state["_raw"] = None
        return state

    def __setstate__(self, state: dict[str, object]) -> None:
        """Restore a TIFF view without copying its source buffer."""
        self.__dict__.update(state)
        if state["_raw"] is None:
            self._raw = memoryview(self._source)[6:] if self._source.startswith(b"Exif\0\0") else memoryview(self._source)

    def load(self, data: Buffer) -> None:
        """
        Load an EXIF APP1 payload or a classic TIFF byte stream.

        Examples:
            ```python
            from blanket import Image

            with Image.open("photo.jpg") as image:
                exif = Image.Exif()
                exif.load(image.getexif().tobytes())
            ```

        """
        self.__init__()
        self._source = bytes(data)
        view = memoryview(self._source)[6:] if self._source.startswith(b"Exif\0\0") else memoryview(self._source)
        if not view:
            return
        if len(view) < 8 or view[:2] not in (b"II", b"MM"):
            raise ValueError("invalid EXIF header")
        self.endian = "<" if view[:2] == b"II" else ">"
        magic, offset = struct.unpack_from(self.endian + "HI", view, 2)
        if magic != 42:
            raise ValueError("only classic TIFF EXIF is supported")
        self._raw = view
        self._data, self._next = self._read_ifd(offset, 0)
        if self._next:
            try:
                self._load_thumbnail(self._next)
            except ValueError:
                self._next = 0

    def _load_thumbnail(self, offset: int) -> None:
        """Read IFD1 and retain thumbnail bytes when their bounds are valid."""
        ifd, _ = self._read_ifd(offset, 1)
        self._ifds[1] = ifd
        start, length = ifd.get(513), ifd.get(514)
        if isinstance(start, int) and isinstance(length, int) and 0 <= start <= len(self._raw) and 0 <= length <= len(self._raw) - start:
            self.thumbnail = bytes(self._raw[start : start + length])

    def load_from_fp(self, fp: BinaryIO, offset: int | None = None) -> None:
        """
        Read EXIF from a seekable TIFF stream.

        Examples:
            ```python
            from blanket import Image

            exif = Image.Exif()
            with open("scan.tiff", "rb") as stream:
                exif.load_from_fp(stream)
            ```

        """
        fp.seek(0)
        self.load(fp.read())
        if offset is not None:
            self._data, self._next = self._read_ifd(offset, 0)

    def _read_ifd(self, offset: int, key: int, *, tags: frozenset[int] | None = None, finite_doubles: frozenset[int] = frozenset()) -> tuple[dict[int, object], int]:
        """Decode an IFD, cache its entry types, and return tags and the next offset."""
        data, endian = self._raw, self.endian or ">"
        count_size, offset_size = (8, 8) if self.bigtiff else (2, 4)
        header_size = 2 * offset_size
        if offset < header_size or offset + count_size > len(data):
            raise ValueError("invalid EXIF IFD offset")
        entry_size = 4 + 2 * offset_size
        first_entry = offset + count_size
        count = struct.unpack_from(endian + ("Q" if self.bigtiff else "H"), data, offset)[0]
        end = first_entry + count * entry_size
        if end + offset_size > len(data):
            raise ValueError("truncated EXIF IFD")
        result: dict[int, object] = {}
        types: dict[int, int] = {}
        entries: dict[int, tuple[int, object]] = {}
        entry_format = endian + ("HHQQ" if self.bigtiff else "HHII")
        # Entries may share storage, so bound the total decoded size.
        budget = len(data) + _SHARED_BYTES
        for entry_index, (tag, kind, length, field) in enumerate(struct.iter_unpack(entry_format, memoryview(data)[first_entry:end])):
            if tags is not None and tag not in tags:
                continue
            pos = first_entry + entry_index * entry_size
            wide_pointer = self.bigtiff and kind in (16, 18) and length == 1 and tag in _WIDE_POINTERS
            size = 8 if wide_pointer else _SIZES.get(kind, 0) * length
            if not size:
                if tags is not None:
                    raise ValueError(f"invalid TIFF tag {tag} type or count")
                continue
            start = pos + 4 + offset_size if size <= offset_size else field
            if start > len(data) or size > min(len(data) - start, budget):
                if tags is not None:
                    raise ValueError(f"truncated TIFF tag {tag}")
                continue
            budget -= size
            if tags is not None and tag in result:
                raise ValueError(f"duplicate TIFF tag {tag}")
            if wide_pointer:
                value, kind = field, 4
            elif kind == 2:
                value = bytes(data[start : start + size]).rstrip(b"\0").decode("ascii", "replace")
            elif kind == 7 or (kind == 1 and (tag in (700, 34675) or key == 34853)):
                value = bytes(data[start : start + size])
            elif kind in (5, 10):
                fmt = endian + ("II" if kind == 5 else "ii")
                if length == 1:
                    value = IFDRational(*struct.unpack_from(fmt, data, start))
                else:
                    value = tuple(starmap(IFDRational, struct.iter_unpack(fmt, memoryview(data)[start : start + size])))
            else:
                values = struct.unpack_from(f"{endian}{length}{_FORMATS[kind]}", data, start)
                if kind == 12 and tag in finite_doubles:
                    if length >= 32 and isinstance(data, bytes):
                        valid = _tiff_doubles_finite(data, start, size, endian == ">")
                    else:
                        valid = all(math.isfinite(value) for value in values)
                    if not valid:
                        raise ValueError(f"invalid TIFF DOUBLE values for tag {tag}")
                value = values[0] if length == 1 else values
            result[tag], types[tag], entries[tag] = value, kind, (pos, value)
        self._types[key], self._entries[key] = types, entries
        self._offsets[key] = offset
        return result, struct.unpack_from(endian + ("Q" if self.bigtiff else "I"), data, end)[0]

    def get_ifd(self, tag: int) -> dict[int, object]:
        """
        Return the mutable IFD selected by its pointer tag, or IFD1 (1).

        Examples:
            ```python
            from blanket import ExifTags, Image

            with Image.open("photo.jpg") as image:
                gps = image.getexif().get_ifd(ExifTags.IFD.GPSInfo)
            ```

        """
        if tag == IFD.IFD1:
            tag = 1
        if tag in self._ifds:
            return self._ifds[tag]
        parent = self.get_ifd(34665) if tag == 40965 else self._data
        value = parent.get(tag, self._hidden.get(tag))
        result: dict[int, object]
        if isinstance(value, Mapping):
            result = dict(value)
        elif isinstance(value, int) and value:
            result, _ = self._read_ifd(value, tag)
        else:
            result = {}
        self._ifds[tag] = result
        return result

    def hide_offsets(self) -> None:
        """
        Hide EXIF and GPS pointers while retaining their editable IFDs.

        Examples:
            ```python
            from blanket import Image

            with Image.open("photo.jpg") as image:
                exif = image.getexif()
                exif.hide_offsets()
            ```

        """
        for tag in (34665, 34853):
            if tag in self:
                self._hidden[tag] = self._data.pop(tag)

    def tobytes(self, offset: int = 8) -> bytes:
        """
        Serialize tags, nested IFDs, and an optional JPEG thumbnail.

        Examples:
            ```python
            from blanket import Image

            exif = Image.Exif()
            exif[274] = 1
            payload = exif.tobytes()
            ```

        """
        endian = self.endian or ">"
        output: bytearray | None = None

        def buffer() -> bytearray:
            """Allocate output only when metadata changes."""
            nonlocal output
            if output is None:
                output = bytearray(b"Exif\0\0")
                output.extend(self._raw or ((b"II" if endian == "<" else b"MM") + struct.pack(endian + "HI", 42, offset)))
                if not self._raw:
                    output.extend(bytes(max(0, offset + 6 - len(output))))
            return output

        def append(raw: bytes) -> int:
            """Append bytes on a word boundary and return their TIFF-relative offset."""
            target = buffer()
            if len(target) & 1:
                target.append(0)
            start = len(target) - 6
            target.extend(raw)
            return start

        active: set[int] = set()

        def write(values: Mapping[int, object], key: int, following: int = 0) -> int:
            """Serialize an IFD and its nested directories, returning its offset."""
            if id(values) in active:
                raise ValueError("cyclic EXIF IFD")
            active.add(id(values))
            records = []
            previous_entries = self._entries.get(key, {})
            types = self._types.get(key, {})
            if key == 0:
                added = [tag for tag in (IFD.Exif, IFD.GPSInfo) if tag not in values and (self._ifds.get(tag) or (tag == IFD.Exif and self._ifds.get(IFD.Interop)))]
            else:
                # A pointer missing from a parsed EXIF IFD was deleted by the caller.
                added = [IFD.Interop] if key == IFD.Exif and IFD.Interop not in values and IFD.Interop not in previous_entries and self._ifds.get(IFD.Interop) else []
            directory = id(values)
            if added:
                values = {**values, **{int(tag): self._ifds.get(tag, {}) for tag in added}}
            previous_offset = self._offsets.get(key)
            unchanged = bool(self._raw) and previous_offset is not None and len(values) == len(previous_entries)
            if unchanged and previous_offset is not None:
                count = struct.unpack_from(endian + "H", self._raw, previous_offset)[0]
                unchanged = count == len(values) and struct.unpack_from(endian + "I", self._raw, previous_offset + 2 + count * 12)[0] == following
            pointers: dict[int, int] = {}
            for tag, stored_value in values.items():
                value = stored_value
                if tag in _POINTERS:
                    nested = self._ifds.get(tag)
                    previous = previous_entries.get(tag)
                    if nested is None and self._raw and previous is not None and isinstance(value, int) and value == previous[1]:
                        # Keep an unread directory in place, even when it is malformed.
                        pointers[tag] = value
                        continue
                    if nested is None:
                        nested = value if isinstance(value, Mapping) else self.get_ifd(tag)
                    value = pointers[tag] = write(nested, tag)
                if unchanged:
                    previous = previous_entries.get(tag)
                    unchanged = previous is not None and (value is previous[1] or value == previous[1])
            if unchanged and previous_offset is not None:
                active.remove(directory)
                return previous_offset
            for tag, stored_value in sorted(values.items()):
                value = stored_value
                if tag in _POINTERS:
                    value = pointers[tag]
                    kind = 4
                else:
                    previous = previous_entries.get(tag)
                    if previous is not None and (value is previous[1] or value == previous[1]):
                        records.append(bytes(self._raw[previous[0] : previous[0] + 12]))
                        continue
                    kind = 2 if isinstance(value, str) else types.get(tag) or _TYPES.get(tag)
                if kind is None:
                    kind = _infer_type(value)
                raw, count = _pack_value(value, kind, endian)
                field = raw.ljust(4, b"\0") if len(raw) <= 4 else struct.pack(endian + "I", append(raw))
                records.append(struct.pack(endian + "HHI", tag, kind, count) + field)
            active.remove(directory)
            if len(records) > 65535:
                raise ValueError("too many EXIF tags")
            raw = struct.pack(endian + "H", len(records)) + b"".join(records) + struct.pack(endian + "I", following)
            return append(raw)

        following = 0
        if self.thumbnail is not None or self._ifds.get(1):
            thumbnail_ifd = self.get_ifd(1).copy()
            if self.thumbnail is not None:
                start, length = thumbnail_ifd.get(513), thumbnail_ifd.get(514)
                if not isinstance(start, int) or not isinstance(length, int) or length != len(self.thumbnail) or self._raw[start : start + length] != self.thumbnail:
                    start = append(self.thumbnail)
                thumbnail_ifd.update({259: 6, 513: start, 514: len(self.thumbnail)})
            following = write(thumbnail_ifd, 1)
        root = write({**self._hidden, **self._data} if self._hidden else self._data, 0, following)
        if output is None and self._raw and struct.unpack_from(endian + "I", self._raw, 4)[0] == root:
            return self._source if self._source.startswith(b"Exif\0\0") else b"Exif\0\0" + self._raw
        struct.pack_into(endian + "I", buffer(), 10, root)
        return bytes(buffer())
