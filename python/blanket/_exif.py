"""Metadata parsing and save option adaptation without Pillow."""

from __future__ import annotations

__lazy_modules__ = {"collections.abc", "zlib", "contextlib", "math", "struct"}

import contextlib
import math
import re
import struct
import zlib
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping

    from ._typing import BytesInput, FloatInput
    from .Image import Image

from ._blanket import _exif_orientation as _orientation
from ._hdr import HDR_KEYS, decode_chunk, encode_chunk
from ._ifd import Exif
from ._jpeg import read_metadata as read_jpeg_metadata
from .ExifTags import Base

# Limit expansion of compressed PNG text while reading metadata.
_MAX_TEXT_BYTES = 1024 << 10
_MAX_PNG_METADATA_BYTES = _MAX_TEXT_BYTES << 6
_PNG_METADATA = frozenset((b"eXIf", b"tEXt", b"zTXt", b"iTXt", b"iCCP", b"tRNS", *HDR_KEYS))
_HDR_LENGTHS = {b"cICP": 4, b"mDCV": 24, b"cLLI": 8}
_WEBP_KEYS = {b"EXIF": "exif", b"XMP ": "xmp", b"ICCP": "icc_profile"}
_TIFF_MAGIC = 42
_JPEG_XMP = b"http://ns.adobe.com/xap/1.0/\0"
_PROFILE_KEYS = ("exif", "xmp", "icc_profile")
_TYPED_KEYS = frozenset((*_PROFILE_KEYS, *HDR_KEYS.values(), "transparency", "loop", "duration", "default_image", "disposal", "blend"))


class _PngText(str):
    """Distinguish a PNG text value from a profile with the same name."""

    __slots__ = ()


ORIENTATION_RE = re.compile(r'tiff:Orientation="([0-9])"|<tiff:Orientation>([0-9])</tiff:Orientation>')

_ORIENTATION_BYTES_RE = re.compile(ORIENTATION_RE.pattern.encode())

ORIENTATION_REMOVE_RE = re.compile(r'tiff:Orientation="[0-9]"|<tiff:Orientation>[0-9]</tiff:Orientation>')

ORIENTATION_REMOVE_BYTES_RE = re.compile(ORIENTATION_REMOVE_RE.pattern.encode())


def _clean_xmp_parts(parts: tuple[bytes, ...]) -> tuple[bytes, ...]:
    """Remove orientation tags while retaining the original fragment boundaries."""
    spans = ORIENTATION_REMOVE_BYTES_RE.finditer(b"".join(parts))
    match = next(spans, None)
    cleaned = []
    start = 0
    for part in parts:
        end = start + len(part)
        keep = start
        pieces = []
        while match is not None and match.start() < end:
            if match.start() > keep:
                pieces.append(part[keep - start : match.start() - start])
            keep = match.end()
            if keep > end:
                break
            match = next(spans, None)
        pieces.append(part[keep - start :])
        cleaned.append(b"".join(pieces))
        start = end
    return tuple(cleaned)


def transpose_metadata(info: dict[object, object]) -> tuple[int, dict[object, object]]:
    """Return the orientation and a metadata copy with applied orientation removed."""
    if not info:
        return 1, {}
    result = info.copy()
    raw = info.get("exif")
    profile = False
    if raw is None and isinstance(info.get("Raw profile type exif"), str):
        raw = exif_source(info)
        profile = isinstance(raw, bytes)
    orientation, cleaned = _orientation(raw) if isinstance(raw, bytes) else (None, b"")
    if orientation is None:
        for key in ("XML:com.adobe.xmp", "xmp"):
            xmp = info.get(key)
            if key == "xmp" and isinstance(xmp, _PngText):
                continue
            if isinstance(xmp, tuple):
                xmp = b"".join(xmp)
            if isinstance(xmp, bytes):
                match = _ORIENTATION_BYTES_RE.search(xmp)
            elif isinstance(xmp, str):
                match = ORIENTATION_RE.search(xmp)
            else:
                continue
            if match:
                orientation = int(match[1] or match[2])
                break
    if orientation is None:
        orientation = 1
    if orientation in range(2, 9):
        if raw is not None:
            result["Raw profile type exif" if profile else "exif"] = cleaned.hex() if profile else cleaned
        for key in ("XML:com.adobe.xmp", "xmp"):
            value = result.get(key)
            if key == "xmp" and isinstance(value, _PngText):
                continue
            if isinstance(value, str):
                result[key] = ORIENTATION_REMOVE_RE.sub("", value)
            elif isinstance(value, bytes):
                result[key] = ORIENTATION_REMOVE_BYTES_RE.sub(b"", value)
            elif isinstance(value, tuple):
                result[key] = _clean_xmp_parts(value)
    return orientation, result


def exif_source(info: Mapping[object, object]) -> object:
    """Resolve EXIF bytes, including the legacy PNG text representation."""
    raw = info.get("exif")
    if raw is not None:
        return raw
    profile = info.get("Raw profile type exif")
    if isinstance(profile, str):
        with contextlib.suppress(ValueError):
            return bytes.fromhex("".join(profile.split("\n")[3:]) if "\n" in profile else profile)
    return raw


def read_metadata(data: bytes, format: str | None, frame: int = 0, jpeg_segments: list[tuple[int, memoryview]] | None = None) -> dict[object, object]:
    """Read metadata independently of pixel decoding."""
    info: dict[object, object] = {}
    if format == "JPEG":
        info.update(read_jpeg_metadata(data, jpeg_segments))
        profiles: dict[int, memoryview] = {}
        exif_parts: list[memoryview] = []
        view = memoryview(data)
        profile_count = 0
        valid_profile = True
        size = len(data)
        pos = 2
        while pos + 4 <= size and data[pos] == 255:
            pos += 1
            while pos < size and data[pos] == 255:
                pos += 1
            if pos >= size:
                break
            marker = data[pos]
            pos += 1
            if marker == 0xDA or marker == 0xD9:
                break
            if marker == 1 or 0xD0 <= marker <= 0xD8:
                continue
            if pos + 2 > size:
                break
            length = data[pos] << 8 | data[pos + 1]
            if length < 2 or pos + length > size:
                break
            if marker == 0xE1:
                if data.startswith(b"Exif\0\0", pos + 2, pos + length):
                    exif_parts.append(view[pos + (8 if exif_parts else 2) : pos + length])
                elif data.startswith(_JPEG_XMP, pos + 2, pos + length):
                    info["xmp"] = data[pos + 2 + len(_JPEG_XMP) : pos + length]
            elif marker == 0xE2 and data[pos + 2 : pos + 14] == b"ICC_PROFILE\0" and length >= 16:
                part, count = data[pos + 14 : pos + 16]
                if part in profiles or not 1 <= part <= count or profile_count not in (0, count):
                    valid_profile = False
                profile_count = count
                profiles[part] = view[pos + 16 : pos + length]
            elif 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
                if valid_profile and profile_count and len(profiles) == profile_count:
                    info["icc_profile"] = b"".join(profiles[i] for i in range(1, profile_count + 1))
                profiles.clear()
                profile_count = 0
                valid_profile = True
            pos += length
        if exif_parts:
            info["exif"] = b"".join(exif_parts)
        if "icc_profile" not in info and valid_profile and profile_count and len(profiles) == profile_count:
            info["icc_profile"] = b"".join(profiles[i] for i in range(1, profile_count + 1))
        if "dpi" not in info and "exif" in info:
            try:
                exif = Exif()
                exif.load(cast("bytes", info["exif"]))
                unit = exif[0x0128]
                x_res = exif[0x011A]
                y_res = exif.get(0x011B, x_res)

                def density(value: object) -> float:
                    if isinstance(value, (tuple, list)):
                        if len(value) != 2:
                            raise ValueError("DPI rational must contain two values")
                        dpi = float(value[0]) / value[1]
                    else:
                        dpi = float(cast("FloatInput", value))
                    if not math.isfinite(dpi):
                        raise ValueError("DPI must be finite")
                    return dpi * 2.54 if unit == 3 else dpi

                info["dpi"] = (density(x_res), density(y_res))
            except (KeyError, SyntaxError, TypeError, ValueError, ZeroDivisionError, struct.error):
                info["dpi"] = (72, 72)
    elif format == "GIF" and len(data) >= 13:
        info["version"] = data[:6]
        info["background"] = data[11]
        pos = 13 + (3 * (1 << ((data[10] & 7) + 1)) if data[10] & 128 else 0)
        while pos + 2 <= len(data) and data[pos] == 33:
            label = data[pos + 1]
            pos += 2
            if label == 249 and data[pos : pos + 1] == b"\x04" and pos + 5 <= len(data) and data[pos + 1] & 1:
                info["transparency"] = data[pos + 4]
            while pos < len(data) and data[pos]:
                pos += data[pos] + 1
            pos += 1
    elif format == "PNG":
        pos = 8
        remaining = _MAX_PNG_METADATA_BYTES
        while pos + 12 <= len(data):
            length, kind = struct.unpack_from(">I4s", data, pos)
            if pos + 12 + length > len(data):
                break
            if kind == b"IEND":
                break
            if kind not in _PNG_METADATA:
                pos += length + 12
                continue
            if kind == b"tRNS" and length > 256:
                pos += length + 12
                continue
            if kind in HDR_KEYS and length != _HDR_LENGTHS[kind]:
                pos += length + 12
                continue
            if kind in (b"eXIf", b"tEXt") and length + (6 if kind == b"eXIf" else 0) > remaining:
                pos += length + 12
                continue
            start = pos + 8
            if kind == b"eXIf":
                info["exif"] = b"".join((b"Exif\0\0", memoryview(data)[start : start + length]))
                remaining -= length + 6
            elif kind == b"tRNS" and data[25:26] == b"\x03":
                payload = data[start : start + length]
                if payload.count(0) == 1 and all(value in (0, 255) for value in payload):
                    info["transparency"] = payload.index(0)
                else:
                    info["transparency"] = payload
            elif kind == b"tRNS" and data[25:26] == b"\x00" and length == 2:
                info["transparency"] = struct.unpack_from(">H", data, start)[0]
            elif kind == b"tRNS" and data[25:26] == b"\x02" and length == 6:
                info["transparency"] = struct.unpack_from(">3H", data, start)
            elif kind in HDR_KEYS:
                value = decode_chunk(kind, data[start : start + length])
                if value is not None:
                    info[HDR_KEYS[kind]] = value
            elif remaining:
                remaining -= _png_metadata(info, kind, data, remaining, start, start + length)
            pos += length + 12
    elif format == "JXL" and data.startswith(b"\0\0\0\x0cJXL "):
        pos = 0
        while pos + 8 <= len(data):
            length, kind = struct.unpack_from(">I4s", data, pos)
            header = 8
            if length == 1:
                if pos + 16 > len(data):
                    break
                length = struct.unpack_from(">Q", data, pos + 8)[0]
                header = 16
            elif length == 0:
                length = len(data) - pos
            if length < header or pos + length > len(data):
                break
            if kind not in (b"Exif", b"xml "):
                pos += length
                continue
            if kind == b"Exif" and length >= header + 4:
                start = pos + header + 4 + struct.unpack_from(">I", data, pos + header)[0]
                if start < pos + length:
                    info["exif"] = b"".join((b"Exif\0\0", memoryview(data)[start : pos + length]))
            elif kind == b"xml ":
                info["xmp"] = data[pos + header : pos + length]
            pos += length
    elif format == "WEBP":
        pos = 12
        end = min(len(data), 8 + int.from_bytes(data[4:8], "little"))
        while pos + 8 <= end:
            kind, length = struct.unpack_from("<4sI", data, pos)
            if pos + 8 + length > end:
                break
            key = _WEBP_KEYS.get(kind)
            if key:
                raw = data[pos + 8 : pos + 8 + length]
                info[key] = b"Exif\0\0" + raw if key == "exif" and not raw.startswith(b"Exif\0\0") else raw
            pos += 8 + length + (length & 1)
    elif format == "TIFF":
        for page in read_tiff_metadata(data, frame + 1):
            info = page
        return info
    if format in ("HEIF", "JXL"):
        from ._blanket import _read_native_metadata

        with contextlib.suppress(OSError):
            info.update(_read_native_metadata(data, format))
    return info


def tiff_header(data: bytes) -> tuple[str, bool, int] | None:
    """Read the byte order, container type, and first directory offset."""
    endian = "<" if data[:2] == b"II" else ">"
    if len(data) >= 8 and data[:2] in (b"II", b"MM"):
        magic, first = struct.unpack_from(endian + "HI", data, 2)
        if magic == _TIFF_MAGIC:
            return endian, False, first
        if magic == 43 and len(data) >= 16 and struct.unpack_from(endian + "HH", data, 4) == (8, 0):
            return endian, True, struct.unpack_from(endian + "Q", data, 8)[0]
    return None


def read_tiff_metadata(data: bytes, count: int, *, decoded: bool = False) -> Iterator[dict[object, object]]:
    """Read page metadata in one traversal of the TIFF directory chain."""
    endian, big, offset = tiff_header(data) or (">", False, 0)
    for _ in range(count):
        info: dict[object, object] = {}
        try:
            exif = Exif()
            exif.endian, exif._raw = endian, data
            exif.bigtiff = big
            exif._data, offset = exif._read_ifd(offset, 0)
            thumbnail_offset = exif.pop(330, None)
            if isinstance(thumbnail_offset, int):
                with contextlib.suppress(ValueError):
                    exif._load_thumbnail(thumbnail_offset)
            for tag in (34665, 34853):
                if tag in exif:
                    try:
                        exif.get_ifd(tag)
                    except ValueError:
                        del exif[tag]
            if 40965 in exif._ifds.get(34665, {}):
                try:
                    exif.get_ifd(40965)
                except ValueError:
                    del exif._ifds[34665][40965]
            for tag, key in ((700, "xmp"), (34675, "icc_profile")):
                value = exif.get(tag)
                samples = value if isinstance(value, tuple) else (value,)
                if isinstance(value, bytes):
                    info[key] = value
                elif all(isinstance(sample, int) and 0 <= sample <= 255 for sample in samples):
                    info[key] = bytes(cast("BytesInput", samples))
            xres, yres = exif.get(282), exif.get(283)
            if isinstance(xres, (int, float)) and isinstance(yres, (int, float)) and xres and yres:
                unit = exif.get(296)
                if unit == 2:
                    info["dpi"] = (xres, yres)
                elif unit == 3:
                    info["dpi"] = (xres * 2.54, yres * 2.54)
                elif unit is None:
                    info["dpi"] = info["resolution"] = (xres, yres)
                else:
                    info["resolution"] = (xres, yres)
            if decoded and Base.Orientation in exif:
                exif.pop(Base.Orientation, None)
                xmp = info.get("xmp")
                if isinstance(xmp, bytes):
                    info["xmp"] = ORIENTATION_REMOVE_BYTES_RE.sub(b"", xmp)
            exif._raw = b""
            exif._entries.clear()
            exif._next = 0
            if exif or exif.thumbnail is not None:
                info["exif"] = exif.tobytes()
        except (ValueError, struct.error):
            pass
        yield info


def _decompress(raw: bytes | memoryview, maximum: int = _MAX_TEXT_BYTES) -> bytes:
    """Decompress a complete PNG metadata stream within the text size limit."""
    decoder = zlib.decompressobj()
    maximum = min(maximum, _MAX_TEXT_BYTES)
    value = decoder.decompress(raw, maximum + 1)
    if len(value) > maximum or not decoder.eof:
        raise ValueError("compressed PNG metadata exceeds limit or is truncated")
    return value


def _png_metadata(info: dict[object, object], kind: bytes, payload: bytes, maximum: int = _MAX_PNG_METADATA_BYTES, start: int = 0, stop: int | None = None) -> int:
    """Extract a PNG text or ICC chunk into info, ignoring malformed metadata."""
    from .PngImagePlugin import iTXt

    try:
        if stop is None:
            stop = len(payload)
        separator = payload.find(b"\0", start, min(stop, start + 80))
        if separator <= start or separator + 1 - start > maximum:
            return 0
        body = separator + 1
        maximum -= body - start
        keyword = payload[start:separator].decode("latin-1")
        if kind != b"iCCP" and keyword in info and not isinstance(info[keyword], str):
            # A text keyword must not override a typed chunk such as tRNS.
            return 0
        if kind in (b"tEXt", b"zTXt", b"iCCP"):
            if kind == b"tEXt":
                if stop - body > maximum:
                    return 0
                field = memoryview(payload)[body:stop]
            else:
                if not payload.startswith(b"\0", body, stop):
                    return 0
                field = _decompress(memoryview(payload)[body + 1 : stop], maximum)
                if kind == b"iCCP":
                    info["icc_profile"] = field
                    return body - start + len(field)
            text_type = _PngText if keyword in _TYPED_KEYS else str
            value = text_type(field, "latin-1")
            info[keyword] = value
            if keyword == "XML:com.adobe.xmp":
                info["xmp"] = value.encode("utf-8")
            return body - start + len(field)
        if kind == b"iTXt" and body + 2 <= stop:
            compressed, method = payload[body : body + 2]
            if compressed not in (0, 1) or method != 0:
                return 0
            limit = body + maximum
            if not compressed and stop > limit:
                return 0
            lang_end = payload.index(b"\0", body + 2, min(stop, limit))
            key_end = payload.index(b"\0", lang_end + 1, min(stop, limit))
            lang = payload[body + 2 : lang_end].decode("ascii")
            tkey = payload[lang_end + 1 : key_end].decode("utf-8")
            text = key_end + 1
            raw = _decompress(memoryview(payload)[text:stop], limit - text) if compressed else payload[text:stop]
            info[keyword] = iTXt(raw.decode("utf-8"), lang, tkey)
            if keyword == "XML:com.adobe.xmp":
                info["xmp"] = raw
            return text - start + len(raw)
        return 0
    except (ValueError, zlib.error):
        return 0


def save_metadata(image: Image, format: str, options: dict[str, object], *, strip: bool = False) -> tuple[bytes, bytes, bytes, list[tuple[bytes, bytes, bool]]]:
    """Remove metadata options and resolve source defaults before encoding."""
    if strip:
        for key in ("metadata_policy", "exif", "xmp", "icc_profile", "pnginfo", "comment", "dpi", *HDR_KEYS.values()):
            options.pop(key, None)
        return b"", b"", b"", []

    from .PngImagePlugin import PngInfo

    policy = options.pop("metadata_policy", None)
    if policy is not None:
        from ._metadata_policy import MetadataPolicy

        if not isinstance(policy, MetadataPolicy):
            raise TypeError("metadata_policy must be a MetadataPolicy or None")
    supported = format in ("JPEG", "PNG", "WEBP", "JXL", "HEIF", "TIFF")
    keys = {"exif", "xmp", "icc_profile", "pnginfo", *HDR_KEYS.values()} & options.keys()
    if format != "PNG" and not keys.isdisjoint(HDR_KEYS.values()):
        raise TypeError("HDR metadata saving is supported only for PNG")
    if keys and not supported:
        raise TypeError(f"metadata saving is not supported for {format}")
    if "pnginfo" in keys and format != "PNG":
        raise TypeError("pnginfo is supported only for PNG")
    if not supported:
        return b"", b"", b"", []
    exif_supplied = "exif" in options
    if format == "JPEG" and "dpi" in options:
        dpi_val = options["dpi"]
        if isinstance(dpi_val, (tuple, list)) and len(dpi_val) == 2 and not all(round(v) for v in dpi_val) and not exif_supplied:
            options["exif"] = b""
    values = []
    for key in _PROFILE_KEYS:
        value = options.pop(key) if key in options else b"" if format == "JPEG" and key == "xmp" else image._metadata_value(key)
        if isinstance(value, _PngText) and key not in keys and key in image.info:
            # A literal PNG text keyword is saved through PngInfo below.
            value = None
        tobytes = getattr(value, "tobytes", None) if key == "exif" else None
        if callable(tobytes):
            value = tobytes()
        if key == "xmp" and isinstance(value, str):
            value = value.encode("utf-8")
        if value is None:
            value = b""
        if not isinstance(value, (bytes, bytearray, memoryview)):
            alternative = " or an Exif object" if key == "exif" else ""
            raise TypeError(f"{key} must be bytes{alternative}")
        values.append(bytes(value))
    pnginfo = options.pop("pnginfo", None)
    if pnginfo is not None and not isinstance(pnginfo, PngInfo):
        raise TypeError("pnginfo must be a PngInfo object or None")
    chunks = [] if pnginfo is None else list(pnginfo.chunks)
    if format == "JPEG":
        if len(values[1]) > 65504:
            raise ValueError("XMP data is too long")
        if len(values[0]) > 65533:
            raise ValueError("EXIF data is too long")
        comment = options.pop("comment", image.info.get("comment"))
        if isinstance(comment, str):
            comment = comment.encode("utf-8")
        if comment is not None and not isinstance(comment, (bytes, bytearray, memoryview)):
            raise TypeError("comment must be bytes or text")
        if comment:
            if len(comment) > 65533:
                raise ValueError("Comment is too long")
            if policy is None or policy._keep_jpeg_comments:
                chunks.append((b"COM", bytes(comment), False))
        dpi = options.pop("dpi", None)
        if dpi is not None:
            if not isinstance(dpi, (tuple, list)) or len(dpi) != 2:
                raise TypeError("dpi must contain two numbers")
            density = tuple(round(value) for value in dpi)
            if any(value < 0 or value > 65535 for value in density):
                raise ValueError("DPI is outside the container's density range")
            if all(density):
                chunks.append((b"JFIF", struct.pack(">HH", *density), False))
    if format == "PNG" and pnginfo is None:
        text = PngInfo()
        for key, value in image.info.items():
            if isinstance(key, str) and isinstance(value, str) and key not in ("XML:com.adobe.xmp", "Raw profile type exif"):
                with contextlib.suppress(ValueError):
                    text.add_text(key, value)
        chunks = text.chunks
    if format == "PNG":
        overridden = {keyword for keyword, key in ((b"Raw profile type exif", "exif"), (b"XML:com.adobe.xmp", "xmp")) if key in keys}
        if overridden:
            prefixes = tuple(key + b"\0" for key in overridden)
            chunks = [chunk for chunk in chunks if not (chunk[0] in (b"tEXt", b"zTXt", b"iTXt") and (chunk[1].startswith(prefixes) or (len(chunk[1]) <= 79 and chunk[1] in overridden)))]
        seen = set()
        for kind, payload, after_idat in chunks:
            if kind in HDR_KEYS:
                if kind in seen or after_idat or decode_chunk(kind, payload) is None:
                    raise ValueError("invalid, duplicate, or misplaced HDR PNG chunk")
                seen.add(kind)
        for kind, key in HDR_KEYS.items():
            value = options.pop(key) if key in options else image._control(key)
            if value is not None:
                if kind in seen:
                    raise ValueError(f"duplicate {key} metadata in pnginfo")
                chunks.append((kind, encode_chunk(key, value), False))
                seen.add(kind)
        if b"mDCV" in seen and b"cICP" not in seen:
            raise ValueError("mastering_display requires cicp metadata")
    if policy is not None:
        info = policy.apply(dict(zip(_PROFILE_KEYS, values, strict=True)))
        values = [cast("bytes", info.get(key, b"")) for key in _PROFILE_KEYS]
        filtered = []
        for kind, payload, after_idat in chunks:
            if kind not in (b"tEXt", b"zTXt", b"iTXt"):
                filtered.append((kind, payload, after_idat))
                continue
            text_info: dict[object, object] = {}
            _png_metadata(text_info, kind, payload)
            raw_exif = exif_source(text_info)
            if isinstance(raw_exif, bytes):
                text_info["exif"] = raw_exif
            retained = policy.apply(text_info)
            if isinstance(raw_exif, bytes) and not exif_supplied and not values[0]:
                values[0] = cast("bytes", retained.get("exif", b""))
            if "Raw profile type exif" in retained:
                retained.pop("Raw profile type exif")
            text = PngInfo()
            raw_xmp = retained.get("XML:com.adobe.xmp")
            if isinstance(raw_xmp, (str, bytes)) and raw_xmp:
                text.add_itxt("XML:com.adobe.xmp", raw_xmp)
            for key, value in retained.items():
                if isinstance(key, str) and isinstance(value, str) and key != "XML:com.adobe.xmp":
                    text.add_text(key, value)
            filtered.extend((kind, raw, after_idat) for kind, raw, _ in text.chunks)
        chunks = filtered
    return values[0], values[1], values[2], chunks
