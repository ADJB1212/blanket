"""Measure CPU filter and metadata workloads on a release build of Blanket."""

from __future__ import annotations

import struct
import tracemalloc
import zlib
from random import Random
from statistics import median
from timeit import repeat
from typing import TYPE_CHECKING

from blanket import Image, ImageFilter, PngImagePlugin, _blanket, _exif

if TYPE_CHECKING:
    from collections.abc import Callable


def _measure(name: str, operation: Callable[[], object], count: int) -> None:
    operation()
    elapsed = median(repeat(operation, number=count, repeat=5)) / count
    tracemalloc.start()
    try:
        operation()
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    print(f"{name:<30} {elapsed * 1e6:12.2f} {peak:16,d}")


def _filters(data: bytes) -> None:
    rgb = Image.frombytes("RGB", (256, 256), data[: 256 * 256 * 3])
    empty = Image.new("L", rgb.size)
    mask = empty.copy()
    mask.paste(255, (120, 120, 136, 136))
    _measure("Inpaint 16x16 hole", lambda: ImageFilter.inpaint(rgb, mask), 1)
    _measure("Inpaint empty mask", lambda: ImageFilter.inpaint(rgb, empty), 100)
    _measure("Isolines", lambda: ImageFilter.isolines(rgb, 0.5), 2)
    _measure("Canny 256x256", lambda: ImageFilter.canny(rgb), 5)
    _measure("Richardson-Lucy black", lambda: ImageFilter.richardson_lucy(Image.new("F", (512, 512)), [[1]], iterations=2), 8)
    wide = Image.frombytes("I;16B", (1024, 512), data)
    floating = Image.new("F", wide.size, 0.4)
    gray = Image.frombytes("L", (1024, 1024), data)
    _measure("Sobel I;16B", lambda: _blanket.filter_gradients(wide._native, "sobel"), 10)
    _measure("Sobel float", lambda: _blanket.filter_gradients(floating._native, "sobel"), 10)
    _measure("Harris 1024x1024", lambda: ImageFilter.corners(gray), 2)
    _measure("Canny 1024x1024", lambda: ImageFilter.canny(gray, 0.03, 0.06), 2)
    _measure("Edge paths 1024x1024", lambda: ImageFilter.edge_paths(gray, 0.03, 0.06), 1)
    _measure("Richardson-Lucy 5x5 PSF", lambda: ImageFilter.richardson_lucy(floating, [[1] * 5] * 5, iterations=3), 1)


def _chunk(kind: bytes, payload: bytes) -> bytes:
    return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", zlib.crc32(kind + payload))


def _metadata(data: bytes) -> None:
    # Synthetic containers exercise framing and metadata only, without pixel decoding.
    header = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", struct.pack(">2I5B", 1, 1, 8, 2, 0, 0, 0))
    end = _chunk(b"IEND", b"")
    png = header + _chunk(b"IDAT", b"abcd") * 2048 + end
    control = _chunk(b"acTL", struct.pack(">II", 1025, 0)) + _chunk(b"fcTL", bytes(26)) + _chunk(b"IDAT", b"x")
    frames = b"".join(_chunk(b"fcTL", struct.pack(">I", 2 * i + 1) + bytes(22)) + _chunk(b"fdAT", struct.pack(">I", 2 * i + 2) + b"x") for i in range(1024))
    animation = header + control + frames + end
    _measure("APNG controls", lambda: PngImagePlugin.sanitize_apng(animation), 10)
    _measure("PNG checksums", lambda: PngImagePlugin.verify_png(png), 20)
    _measure("PNG metadata scan", lambda: _exif.read_metadata(png, "PNG"), 60)
    profile = header + _chunk(b"eXIf", data) + end
    _measure("PNG EXIF", lambda: _exif.read_metadata(profile, "PNG"), 20)
    raw = b"Exif\0\0II*\0\x08\0\0\0" + bytes(6) + data
    _measure("Unchanged EXIF orientation", lambda: _exif.transpose_metadata({"exif": raw}), 100)
    records = b"\x1c\x02\x78\0\x08abcdefgh" * 3500
    resource = b"Photoshop 3.0\0" + b"8BIM\x04\x04\0\0" + struct.pack(">I", len(records)) + records
    jpeg = b"\xff\xd8\xff\xed" + struct.pack(">H", len(resource) + 2) + resource + b"\xff\xda\0\2" + b"X" * 1_000_000 + b"\xff\xd9"
    fields = _blanket._get_iptc(jpeg)
    _measure("IPTC read", lambda: _blanket._get_iptc(jpeg), 30)
    _measure("IPTC rewrite", lambda: _blanket._rewrite_iptc(jpeg, fields), 15)


def main() -> None:
    """Report median time per call and Python heap peaks in separate runs."""
    data = Random(7).randbytes(1024**2)
    print(f"{'Workload':<30} {'Median us':>12} {'Python peak B':>16}")
    _filters(data)
    _metadata(data)


if __name__ == "__main__":
    main()
