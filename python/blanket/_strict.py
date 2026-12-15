"""Validate original image containers before decoding without recovery."""

from __future__ import annotations

from .errors import CorruptImageError

_PNG_CHUNKS = frozenset(b"IHDR PLTE IDAT IEND tRNS cHRM gAMA iCCP sBIT sRGB cICP mDCV cLLI tEXt zTXt iTXt bKGD hIST pHYs sPLT eXIf tIME acTL fcTL fdAT".split())
_PNG_REPEATABLE = frozenset(b"IDAT tEXt zTXt iTXt sPLT fcTL fdAT".split())
_PNG_LENGTHS = {b"IHDR": 13, b"cHRM": 32, b"gAMA": 4, b"sRGB": 1, b"pHYs": 9, b"tIME": 7, b"acTL": 8, b"fcTL": 26, b"cICP": 4, b"mDCV": 24, b"cLLI": 8}
_JPEG_APPS = {0xE0: (b"JFIF\0", b"JFXX\0"), 0xE1: (b"Exif\0\0", b"http://ns.adobe.com/xap/1.0/\0", b"http://ns.adobe.com/xmp/extension/\0"), 0xE2: (b"ICC_PROFILE\0", b"MPF\0"), 0xED: (b"Photoshop 3.0\0",), 0xEE: (b"Adobe",)}


def _png(data: bytes) -> None:
    from .PngImagePlugin import _chunk_offsets, verify_png

    verify_png(data)
    seen: set[bytes] = set()
    frames = declared = sequence = 0
    pending = False
    previous = None
    for pos in _chunk_offsets(data):
        length = int.from_bytes(data[pos : pos + 4], "big")
        kind = data[pos + 4 : pos + 8]
        if kind not in _PNG_CHUNKS:
            raise ValueError(f"unexpected PNG chunk {kind!r}")
        if kind in seen and kind not in _PNG_REPEATABLE:
            raise ValueError(f"duplicate PNG chunk {kind!r}")
        if length != _PNG_LENGTHS.get(kind, length):
            raise ValueError(f"invalid PNG chunk length for {kind!r}")
        if kind in (b"iCCP", b"tEXt", b"zTXt", b"iTXt"):
            separator = data.find(b"\0", pos + 8, pos + 8 + min(length, 80))
            if separator <= pos + 8:
                raise ValueError(f"invalid PNG keyword in {kind!r}")
            if kind in (b"iCCP", b"zTXt") and (separator + 2 >= pos + 8 + length or data[separator + 1] != 0):
                raise ValueError(f"invalid PNG compression in {kind!r}")
        elif kind == b"acTL":
            declared = int.from_bytes(data[pos + 8 : pos + 12], "big")
            if b"IDAT" in seen or not 1 <= declared <= 0x7FFFFFFF:
                raise ValueError("invalid APNG animation control")
        elif kind in (b"fcTL", b"fdAT"):
            if not declared or length < 4 or int.from_bytes(data[pos + 8 : pos + 12], "big") != sequence:
                raise ValueError("invalid APNG frame sequence")
            sequence += 1
            if kind == b"fcTL":
                if pending or data[pos + 32] > 2 or data[pos + 33] > 1:
                    raise ValueError("invalid APNG frame control")
                frames += 1
                pending = True
            elif not frames or b"IDAT" not in seen:
                raise ValueError("unexpected APNG frame data")
            else:
                pending = False
        elif kind == b"IDAT":
            if b"IDAT" in seen and previous != b"IDAT":
                raise ValueError("nonconsecutive PNG image data")
            pending = False
        elif kind == b"IEND":
            if frames != declared or pending:
                raise ValueError("incomplete or inconsistent APNG frame count")
            if pos + 12 != len(data):
                raise ValueError("trailing data after PNG IEND")
            return
        seen.add(kind)
        previous = kind


def _jpeg(data: bytes) -> None:
    pos = 2
    scan = False
    seen_frame = False
    while pos < len(data):
        if scan:
            pos = data.find(b"\xff", pos)
            if pos < 0:
                break
        if data[pos] != 255:
            raise ValueError("junk between JPEG markers")
        while pos < len(data) and data[pos] == 255:
            pos += 1
        if pos == len(data):
            break
        marker = data[pos]
        pos += 1
        if scan and (marker == 0 or 0xD0 <= marker <= 0xD7):
            continue
        if marker == 0xD9:
            if pos != len(data):
                raise ValueError("trailing data after JPEG EOI")
            return
        if marker < 2 or 0xD0 <= marker <= 0xD8:
            raise ValueError("unexpected JPEG marker")
        length = int.from_bytes(data[pos : pos + 2], "big")
        if length < 2 or pos + length > len(data):
            raise ValueError("truncated JPEG segment")
        if 0xE0 <= marker <= 0xEF and not data.startswith(_JPEG_APPS.get(marker, ()), pos + 2, pos + length):
            raise ValueError(f"unexpected JPEG APP{marker - 0xE0} marker")
        if seen_frame and marker == 0xE2 and data.startswith(b"ICC_PROFILE\0", pos + 2):
            raise ValueError("unexpected JPEG ICC marker after frame header")
        if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
            seen_frame = True
        scan = marker == 0xDA
        pos += length
    raise ValueError("truncated JPEG, missing EOI")


def _gif(data: bytes) -> None:
    def palette_size(flags: int) -> int:
        return 6 << (flags & 7) if flags & 0x80 else 0

    if len(data) < 13:
        raise ValueError("truncated GIF header")
    pos = 13 + palette_size(data[10])
    while pos < len(data):
        if data[pos] == 0x3B:
            if pos + 1 != len(data):
                raise ValueError("trailing data after GIF trailer")
            return
        if data[pos] == 0x21:
            if pos + 1 >= len(data) or data[pos + 1] not in (0x01, 0xF9, 0xFE, 0xFF):
                raise ValueError("unexpected GIF extension")
            pos += 2
        elif data[pos] == 0x2C and pos + 10 <= len(data):
            pos += 11 + palette_size(data[pos + 9])
        else:
            raise ValueError("invalid GIF block")
        while pos < len(data) and data[pos]:
            pos += 1 + data[pos]
        pos += 1
    raise ValueError("truncated GIF, missing trailer")


def _webp(data: bytes, start: int = 12, end: int | None = None) -> None:
    allowed = (b"ALPH", b"VP8 ", b"VP8L")
    if end is None:
        end = len(data)
        if int.from_bytes(data[4:8], "little") + 8 != end:
            raise ValueError("incorrect WebP RIFF length")
        allowed += (b"VP8X", b"ANIM", b"ANMF", b"ICCP", b"EXIF", b"XMP ")
    seen: set[bytes] = set()
    while start < end:
        kind = data[start : start + 4]
        length = int.from_bytes(data[start + 4 : start + 8], "little")
        stop = start + 8 + length
        if stop + (length & 1) > end:
            raise ValueError("truncated WebP chunk")
        if kind not in allowed:
            raise ValueError(f"unexpected WebP chunk {kind!r}")
        if kind in seen and kind != b"ANMF":
            raise ValueError(f"duplicate WebP chunk {kind!r}")
        seen.add(kind)
        if length & 1 and data[stop] != 0:
            raise ValueError("invalid WebP chunk padding")
        if kind == b"ANMF":
            if length < 16:
                raise ValueError("truncated WebP animation frame")
            _webp(data, start + 24, stop)
        start = stop + (length & 1)


def validate_container(data: bytes, formats: list[str] | tuple[str, ...] | None) -> None:
    """Reject malformed framing and unrecognized optional chunks in strict mode."""
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        fmt = "PNG"
    elif data.startswith(b"\xff\xd8"):
        fmt = "JPEG"
    elif data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        fmt = "WEBP"
    elif data.startswith((b"GIF87a", b"GIF89a")):
        fmt = "GIF"
    else:
        return
    if formats is not None and not any(name.upper() == fmt or (fmt == "JPEG" and name.upper() == "JPG") for name in formats):
        return
    try:
        if fmt == "PNG":
            _png(data)
        elif fmt == "JPEG":
            _jpeg(data)
        elif fmt == "WEBP":
            _webp(data)
        else:
            _gif(data)
    except (OSError, ValueError) as error:
        raise CorruptImageError(str(error), format=fmt, operation="decode") from error
