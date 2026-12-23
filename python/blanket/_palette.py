"""Readers for the legacy palette formats accepted by ImagePalette.load."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from ._blanket import palette_gradient

if TYPE_CHECKING:
    from typing import BinaryIO

_GIMP_COMMENT = re.compile(rb"\w+:|#")
_GRAY_ENTRIES = tuple(bytes([value]) * 3 for value in range(256))


def _text_palette(stream: BinaryIO) -> tuple[bytes, str]:
    """Read indexed text entries, including the mode header emitted by save()."""
    mode = "RGB"
    entries = list(_GRAY_ENTRIES)
    for line in stream:
        if line.startswith(b"#"):
            if line.strip() in (b"# Mode: RGBA", b"# Mode: CMYK"):
                mode = line.strip()[-4:].decode("ascii")
                entries = [bytes(4)] * 256
            continue
        if len(line) > 100:
            raise SyntaxError("bad palette file")
        values = [int(value) for value in line.split()]
        if len(values) == 2 and mode == "RGB":
            values = [values[0], values[1], values[1], values[1]]
        if len(values) != len(mode) + 1:
            raise ValueError("bad palette entry")
        if 0 <= values[0] <= 255:
            entries[values[0]] = bytes(value & 255 for value in values[1:])
    return b"".join(entries), mode


def _gimp_palette(stream: BinaryIO) -> tuple[bytes, str]:
    """Read up to 256 RGB entries from a GIMP palette."""
    if not stream.readline().startswith(b"GIMP Palette"):
        raise SyntaxError("not a GIMP palette file")
    entries = bytearray()
    for _ in range(259):
        line = stream.readline()
        if not line:
            break
        if _GIMP_COMMENT.match(line):
            continue
        if len(line) > 100:
            raise SyntaxError("bad palette file")
        values = line.split(maxsplit=3)
        if len(values) < 3:
            raise ValueError("bad palette entry")
        entries.append(int(values[0]))
        entries.append(int(values[1]))
        entries.append(int(values[2]))
        if len(entries) == 768:
            break
    return bytes(entries), "RGB"


def _gimp_gradient(stream: BinaryIO) -> tuple[bytes, str]:
    """Sample a GIMP gradient with RGB segments into an RGBA palette."""
    if not stream.readline().startswith(b"GIMP Gradient"):
        raise SyntaxError("not a GIMP gradient file")
    count = stream.readline()
    if count.startswith(b"Name: "):
        count = stream.readline()
    segments: list[tuple[list[float], int]] = []
    for _ in range(int(count)):
        fields = stream.readline().split()
        if len(fields) < 13:
            raise ValueError(f"gradient segment requires at least 13 fields, got {len(fields)}")
        values = [float(value) for value in fields[:11]]
        kind = int(fields[11])
        if not 0 <= kind <= 4:
            raise ValueError(f"gradient interpolation must be between 0 and 4, got {kind!r}")
        if int(fields[12]) != 0:
            raise OSError("cannot handle HSV colour space")
        segments.append((values, kind))
    return palette_gradient(segments), "RGBA"


def load_palette(stream: BinaryIO) -> tuple[bytes, str]:
    """Try supported palette readers and return palette bytes and mode."""
    for reader in (_gimp_palette, _gimp_gradient, _text_palette):
        stream.seek(0)
        try:
            return reader(stream)
        except (SyntaxError, ValueError):
            continue
    raise OSError("cannot load palette")
