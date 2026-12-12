"""ISO 21496-1 fractions and Ultra HDR JPEG marker layout."""

from __future__ import annotations

import math
import struct

_ISO = b"urn:iso:std:iso:ts:21496:-1\0"
_XMP = b"http://ns.adobe.com/xap/1.0/\0"
_DENOMINATOR = 65536


def parameters(data: bytes, display_boost: float | None) -> tuple[list[list[float]], float]:
    """
    Decode ISO 21496-1 fractions and calculate the display gain weight.

    Args:
        data: Binary gain metadata starting with the minimum and writer
            versions. The caller removes the JPEG namespace or HEIF
            tone-map item version before passing the payload.
        display_boost: Finite ratio of display peak to SDR white, at least
            1, or `None` to apply the full alternate rendition.

    Returns:
        Three parameter lists in RGB order and a weight in [0, 1].
        Each list contains minimum and maximum gain in stops, encoding
        gamma, base offset, and alternate offset. Single-channel metadata
        supplies the same parameters for all three channels.

    Raises:
        ValueError: The version, flags, payload length, fraction denominator,
            headroom order, or display boost is invalid.

    """
    if len(data) < 5 or data[:2] != b"\0\0":
        raise ValueError("invalid or unsupported ISO gain map version")
    flags = data[4]
    channels = 3 if flags & 128 else 1
    # Early Ultra HDR encoders used bit 3 for a shared denominator.
    shared = bool(flags & 8)
    size = 5 + (4 if shared else 0) + (2 + 5 * channels) * (4 if shared else 8)
    if flags & 0x37 or len(data) < size or (data[2:4] == bytes(2) and len(data) != size):
        raise ValueError("invalid ISO gain map flags or length")
    common = int.from_bytes(data[5:9], "big") if shared else None
    pos = 9 if shared else 5

    def fraction(*, signed: bool = False) -> float:
        """Advance past one rational value, treating only its numerator as optionally signed."""
        nonlocal pos
        numerator = int.from_bytes(data[pos : pos + 4], "big", signed=signed)
        pos += 4
        denominator = common
        if denominator is None:
            denominator = int.from_bytes(data[pos : pos + 4], "big")
            pos += 4
        if denominator == 0:
            raise ValueError("zero ISO gain map denominator")
        return numerator / denominator

    base, alternate = fraction(), fraction()
    if alternate <= base:
        raise ValueError("expected an SDR base with higher alternate HDR headroom")
    if display_boost is None:
        weight = 1.0
    else:
        if not math.isfinite(display_boost) or display_boost < 1:
            raise ValueError("display_boost must be finite and at least 1")
        weight = min(1.0, max(0.0, (math.log2(display_boost) - base) / (alternate - base)))
    values = [[fraction(signed=True), fraction(signed=True), fraction(), fraction(signed=True), fraction(signed=True)] for _ in range(channels)]
    return values * (3 // channels), weight


def _marker(code: int, payload: bytes) -> bytes:
    """Wrap a JPEG payload with its marker and big-endian length including the length field."""
    return struct.pack(">BBH", 255, code, len(payload) + 2) + payload


def _xmp(attributes: str, body: str = "") -> bytes:
    """Build an APP1 marker from internal XML attributes and optional RDF content."""
    xml = (
        '<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
        '<rdf:Description rdf:about="" xmlns:hdrgm="http://ns.adobe.com/hdr-gain-map/1.0/" hdrgm:Version="1.0" '
        f"{attributes}>{body}</rdf:Description></rdf:RDF></x:xmpmeta>"
    )
    return _marker(0xE1, _XMP + xml.encode("ascii"))


def assemble(base: bytes, gain: bytes, low: float, high: float, headroom: float) -> bytes:
    """
    Package an SDR JPEG and its RGB gain JPEG in an Ultra HDR container.

    Args:
        base: Complete SDR JPEG codestream starting with the SOI marker.
        gain: Complete gain JPEG codestream encoded with unit gamma and
            linear offsets of 1/64 for both renditions.
        low: Minimum log2 gain shared by all channels.
        high: Maximum log2 gain shared by all channels.
        headroom: Alternate rendition headroom in stops above SDR white.

    Returns:
        JPEG bytes containing the primary image, MPF index, secondary
        image, and matching ISO 21496-1 and XMP metadata.

    Raises:
        struct.error: A fraction, marker length, image size, or MPF offset
            exceeds its binary field.

    """
    iso = bytearray(b"\0\0\0\0\x40")
    for value in (0, headroom, low, high, 1, 1 / 64, 1 / 64):
        iso.extend(struct.pack(">iI", round(value * _DENOMINATOR), _DENOMINATOR))
    xmp = _xmp(f'hdrgm:GainMapMin="{low}" hdrgm:GainMapMax="{high}" hdrgm:Gamma="1" hdrgm:OffsetSDR="0.015625" hdrgm:OffsetHDR="0.015625" hdrgm:HDRCapacityMin="0" hdrgm:HDRCapacityMax="{headroom}" hdrgm:BaseRenditionIsHDR="False"')
    secondary = gain[:2] + xmp + _marker(0xE2, _ISO + iso) + gain[2:]
    directory = _xmp(
        'xmlns:Container="http://ns.google.com/photos/1.0/container/" xmlns:Item="http://ns.google.com/photos/1.0/container/item/"',
        '<Container:Directory><rdf:Seq><rdf:li rdf:parseType="Resource"><Container:Item Item:Semantic="Primary" Item:Mime="image/jpeg"/></rdf:li>'
        f'<rdf:li rdf:parseType="Resource"><Container:Item Item:Semantic="GainMap" Item:Mime="image/jpeg" Item:Length="{len(secondary)}"/></rdf:li></rdf:Seq></Container:Directory>',
    )
    prefix = base[:2] + directory + _marker(0xE2, _ISO + bytes(4))
    # MP offsets are relative to the TIFF byte order marker inside APP2.
    tiff = b"MM" + struct.pack(">HIH", 42, 8, 3)
    tiff += struct.pack(">HHI4s", 0xB000, 7, 4, b"0100")
    tiff += struct.pack(">HHII", 0xB001, 4, 1, 2)
    tiff += struct.pack(">HHII", 0xB002, 7, 32, 50) + bytes(4)
    start = len(prefix) + 8
    size = start + len(tiff) + 32 + len(base) - 2
    entries = struct.pack(">IIIHH", 0x20030000, size, 0, 0, 0)
    entries += struct.pack(">IIIHH", 0, len(secondary), size - start, 0, 0)
    return prefix + _marker(0xE2, b"MPF\0" + tiff + entries) + base[2:] + secondary
