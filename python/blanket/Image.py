"""
Pillow-shaped image constructors and the Image type, backed by Blanket's Rust extension.

Supported modes are `1`, `L`, `LA`, `La`, `P`, `PA`, `RGB`, `RGBA`, `RGBa`, `RGBX`, `HSV`, `CMYK`,
`YCbCr`, `LAB`, integer `I`/`I;16` variants, and float `F`/`RGB;F`/`RGBA;F`.
"""

from __future__ import annotations

__lazy_modules__ = {"subprocess", "tempfile", "shlex", "sys", "io", "collections.abc", "contextlib", "pathlib", "warnings", "blanket._lazy_frames", "blanket.ImagePalette", "math"}

import math
import os
import re
import shlex
import struct
import subprocess
import sys
import tempfile
import warnings
from contextlib import ExitStack, suppress
from copy import deepcopy
from dataclasses import dataclass
from enum import IntEnum
from io import BytesIO
from operator import index
from pathlib import Path
from threading import RLock
from typing import TYPE_CHECKING, Protocol, cast, overload

from .errors import CodecResourceLimitError, OperationCancelledError, UnsupportedCodecError

if TYPE_CHECKING:
    from collections.abc import Buffer, Callable, Iterable, Sequence
    from typing import BinaryIO, Self, SupportsIndex

    import numpy as np
    from torch import Tensor

    from ._blanket import _Image
    from ._lazy_frames import LazyFrames
    from ._typing import BytesInput, FilePath, FloatInput, ProgressCallback, Writable
    from .Compressor import CompressionReport
    from .ImageFilter import Filter
    from .ImagePalette import ImagePalette

from ._bands import BandStatistics, NBandImage
from ._blanket import (
    UnidentifiedImageError,
    _decode_region,
    _decode_svg,
    _draft_jpeg,
    _draft_webp,
    _encode,
    _getxmp,
    _index_sequence,
    _inspect,
    _max_image_pixels,
    _open_sequence,
    _PixelAccess,
    enhance_blend,
    filter_merge,
    fromarray as _native_fromarray,
    frombuffer_copy as _native_frombuffer_copy,
    frombytes as _native_frombytes,
    image_alpha_composite,
    image_alpha_composite_inplace,
    image_buffer_view,
    image_capsule,
    image_convert,
    image_convert_dithered_bilevel,
    image_convert_matrix,
    image_convert_palette_alpha,
    image_convert_transparent_alpha,
    image_fill,
    image_new,
    image_paste,
    image_putalpha,
    image_putalpha_constant,
    image_tobytes,
    ops_affine,
    ops_apply_tone_table,
    ops_canvas,
    ops_color_composite,
    ops_color_resize,
    ops_entropy,
    ops_histogram,
    ops_lens_map,
    ops_linear_gradient,
    ops_point,
    ops_polar_map,
    ops_reduce,
    ops_remap,
    ops_remap_indices,
    ops_resize,
    ops_rotation_geometry,
    ops_seam_carve,
    ops_split,
    ops_spread,
    ops_thumbnail_size,
    ops_transpose,
    ops_warp,
    ops_xbm,
    palette_channels,
    palette_decode,
    palette_remap,
    palette_to_pa,
    palette_web,
    pillow_buffer_view,
    quantize as _native_quantize,
    tensor_export,
    wide_histogram,
)
from ._color import color_pixel
from ._exif import ORIENTATION_RE, _PngText, exif_source, read_metadata, read_tiff_metadata, save_metadata
from ._ifd import Exif
from ._io import read_bytes as _read_bytes, write_all
from ._progress import progress_display, validate_progress
from .Compressor import LosslessImageCompressor, LossyImageCompressor
from .ImageFilter import ModeFilter, MultibandFilter, RankFilter

_EXTENSIONS = {
    ".pcx": "PCX",
    ".sgi": "SGI",
    ".rgb": "SGI",
    ".rgba": "SGI",
    ".bw": "SGI",
    ".xbm": "XBM",
    ".xpm": "XPM",
    ".msp": "MSP",
    ".palm": "PALM",
    ".bmp": "BMP",
    ".gif": "GIF",
    ".ico": "ICO",
    ".png": "PNG",
    ".apng": "PNG",
    ".jpg": "JPEG",
    ".jpeg": "JPEG",
    ".jxl": "JXL",
    ".tif": "TIFF",
    ".tiff": "TIFF",
    ".dcm": "DICOM",
    ".dicom": "DICOM",
    ".exr": "EXR",
    ".webp": "WEBP",
    ".heic": "HEIF",
    ".heif": "HEIF",
    ".avif": "AVIF",
    ".pdf": "PDF",
    ".svg": "SVG",
    ".ppm": "PPM",
    ".pgm": "PPM",
    ".pbm": "PPM",
    ".pnm": "PPM",
    ".pam": "PAM",
    ".tga": "TGA",
    ".qoi": "QOI",
    ".jp2": "JPEG2000",
    ".j2k": "JPEG2000",
    ".j2c": "JPEG2000",
    ".jpc": "JPEG2000",
    ".jpf": "JPEG2000",
    ".jpx": "JPEG2000",
}
_BANDS = {
    "RGB;F": ("R", "G", "B"),
    "RGBA;F": ("R", "G", "B", "A"),
    "1": ("1",),
    "L": ("L",),
    "I": ("I",),
    "F": ("F",),
    "I;16": ("I",),
    "I;16L": ("I",),
    "I;16B": ("I",),
    "I;16N": ("I",),
    "LA": ("L", "A"),
    "La": ("L", "a"),
    "P": ("P",),
    "PA": ("P", "A"),
    "RGB": ("R", "G", "B"),
    "RGBA": ("R", "G", "B", "A"),
    "RGBa": ("R", "G", "B", "a"),
    "RGBX": ("R", "G", "B", "X"),
    "HSV": ("H", "S", "V"),
    "CMYK": ("C", "M", "Y", "K"),
    "YCbCr": ("Y", "Cb", "Cr"),
    "LAB": ("L", "A", "B"),
}
MODES = ["1", "CMYK", "F", "HSV", "I", "I;16", "I;16B", "I;16L", "I;16N", "L", "LA", "La", "LAB", "P", "PA", "RGB", "RGBA", "RGBa", "RGBX", "YCbCr"]
_MODE_BANDS = _BANDS | {**dict.fromkeys(("I;16S", "I;16LS", "I;16BS", "I;16NS", "I;32", "I;32L", "I;32B", "I;32S", "I;32LS", "I;32BS"), ("I",))}


def getmodebandnames(mode: str) -> tuple[str, ...]:
    """
    Return mode metadata, including modes without native raster support.

    Args:
        mode: Pillow-style mode name.

    Returns:
        Band names such as ``("R", "G", "B")``.

    Raises:
        KeyError: ``mode`` is unknown.

    Examples:
        ```python
        from blanket import Image

        bands = Image.getmodebandnames("RGBA")
        ```

    """
    return _MODE_BANDS[mode]


def getmodebands(mode: str) -> int:
    """
    Return the number of bands described by a mode.

    Args:
        mode: Pillow-style mode name.

    Returns:
        The number of bands in ``mode``.

    Raises:
        KeyError: ``mode`` is unknown.

    Examples:
        ```python
        from blanket import Image

        channels = Image.getmodebands("RGBA")
        ```

    """
    return len(getmodebandnames(mode))


def getmodebase(mode: str) -> str:
    """
    Return the grayscale, palette, or color base mode.

    Args:
        mode: Pillow-style mode name.

    Returns:
        ``"L"``, ``"P"``, or ``"RGB"``.

    Raises:
        KeyError: ``mode`` is unknown.

    Examples:
        ```python
        from blanket import Image

        base = Image.getmodebase("RGBA")
        ```

    """
    bands = getmodebandnames(mode)
    if mode == "P":
        return "P"
    return "RGB" if len(bands) > 2 or mode == "PA" else "L"


def getmodetype(mode: str) -> str:
    """
    Return the L, I, or F storage type described by a mode.

    Args:
        mode: Pillow-style mode name.

    Returns:
        ``"L"`` for unsigned storage, ``"I"`` for mode ``I``, or ``"F"`` for float modes.

    Raises:
        KeyError: ``mode`` is unknown.

    Examples:
        ```python
        from blanket import Image

        storage = Image.getmodetype("F")
        ```

    """
    getmodebandnames(mode)
    if mode in ("F", "RGB;F", "RGBA;F"):
        return "F"
    return "I" if mode == "I" else "L"


_GRAY_PALETTE = bytes(value for value in range(256) for _ in range(3))
_FORMAT_ALIASES = {"JPG": "JPEG", "JPEGXL": "JXL", "TIF": "TIFF", "OPENEXR": "EXR", "HEIC": "HEIF", "PNM": "PPM", "PBM": "PPM", "PGM": "PPM", "TARGA": "TGA", "JP2": "JPEG2000", "J2K": "JPEG2000", "J2C": "JPEG2000", "JPC": "JPEG2000"}
_EXPAND_TRANSPARENCY_FORMATS = frozenset({"AVIF", "BMP", "HEIF", "ICO", "JPEG2000", "JXL", "PAM", "PDF", "QOI", "SGI", "SVG", "TGA", "TIFF", "WEBP", "XPM"})
_SAVE_OPTIONS = {
    "SVG": frozenset({"svg_mode", "svg_color_precision", "svg_filter_speckle", "svg_layer_difference", "svg_corner_threshold", "svg_length_threshold", "svg_splice_threshold", "svg_path_precision", "svg_alpha_threshold"}),
    "PCX": frozenset(),
    "SGI": frozenset(),
    "XBM": frozenset(),
    "XPM": frozenset(),
    "MSP": frozenset(),
    "PALM": frozenset(),
    "PPM": frozenset(),
    "PAM": frozenset(),
    "TGA": frozenset(),
    "QOI": frozenset(),
    "JPEG2000": frozenset(),
    "BMP": frozenset(),
    "GIF": frozenset(),
    "ICO": frozenset(),
    "PNG": frozenset({"compress_level"}),
    "JPEG": frozenset({"quality", "subsampling", "progressive", "progression", "optimize", "keep_rgb", "smooth", "qtables", "restart_marker_blocks", "restart_marker_rows", "streamtype"}),
    "JXL": frozenset({"quality", "lossless", "effort"}),
    "TIFF": frozenset({"compression", "quality", "big_tiff", "tile_size", "predictor"}),
    "EXR": frozenset({"exr_sample_type"}),
    "PDF": frozenset({"dpi"}),
    "WEBP": frozenset({"quality", "lossless"}),
    "HEIF": frozenset({"quality", "lossless"}),
    "AVIF": frozenset({"quality", "effort"}),
}
_MIME_TYPES = {
    "SVG": "image/svg+xml",
    "PNG": "image/png",
    "JPEG": "image/jpeg",
    "GIF": "image/gif",
    "TIFF": "image/tiff",
    "DICOM": "application/dicom",
    "EXR": "image/x-exr",
    "BMP": "image/bmp",
    "ICO": "image/x-icon",
    "WEBP": "image/webp",
    "JXL": "image/jxl",
    "AVIF": "image/avif",
    "HEIF": "image/heic",
    "JPEG2000": "image/jp2",
    "EPS": "application/postscript",
    "PDF": "application/pdf",
    "PPM": "image/x-portable-anymap",
    "PCX": "image/x-pcx",
    "SGI": "image/sgi",
}


def registered_extensions() -> dict[str, str]:
    """
    Return known filename extensions, including read-only formats.

    Returns:
        A copy of the extension-to-format map. Keys include the leading dot.

    Examples:
        ```python
        from blanket import Image

        format_name = Image.registered_extensions()[".png"]
        ```

    """
    return _EXTENSIONS.copy()


MAX_IMAGE_PIXELS: int | None = 1024 * 1024 * 1024 // 4 // 3


class DecompressionBombWarning(RuntimeWarning):
    """An image exceeds the configured decoded-pixel warning threshold."""


class DecompressionBombError(CodecResourceLimitError):
    """An image exceeds twice the configured decoded-pixel threshold."""


def _checkpoint(progress: ProgressCallback | None, completed: int) -> None:
    if progress is not None and progress(completed) is False:
        raise OperationCancelledError("operation cancelled")


def _decompression_bomb_check(size: tuple[int, int], *, error_only: bool = False, format: str | None = None) -> None:
    """Apply Pillow's configurable pixel threshold before raster allocation."""
    if MAX_IMAGE_PIXELS is None:
        return
    pixels = max(1, size[0]) * max(1, size[1])
    limit = min(2 * MAX_IMAGE_PIXELS, _max_image_pixels())
    if pixels > limit:
        raise DecompressionBombError(f"Image size ({pixels} pixels) exceeds limit of {limit} pixels, could be decompression bomb DOS attack.", format=format, operation="decode")
    if not error_only and pixels > MAX_IMAGE_PIXELS:
        warnings.warn(f"Image size ({pixels} pixels) exceeds limit of {MAX_IMAGE_PIXELS} pixels, could be decompression bomb DOS attack.", DecompressionBombWarning, stacklevel=2)


def _check_tiff_size(size: tuple[int, int]) -> None:
    _decompression_bomb_check(size, format="TIFF")


def _check_svg_size(size: tuple[int, int]) -> None:
    _decompression_bomb_check(size, format="SVG")


class Resampling(IntEnum):
    """Pillow-compatible resampling filter identifiers."""

    NEAREST = 0
    LANCZOS = 1
    BILINEAR = 2
    BICUBIC = 3
    BOX = 4
    HAMMING = 5
    MKS2013 = 6
    MKS2021 = 7


NEAREST, LANCZOS, BILINEAR, BICUBIC, BOX, HAMMING, MKS2013, MKS2021 = Resampling


class Quantize(IntEnum):
    """Pillow-compatible palette quantization methods."""

    MEDIANCUT = 0
    MAXCOVERAGE = 1
    FASTOCTREE = 2
    LIBIMAGEQUANT = 3


class Dither(IntEnum):
    """Pillow-compatible dithering identifiers."""

    NONE = 0
    ORDERED = 1
    RASTERIZE = 2
    FLOYDSTEINBERG = 3


class Palette(IntEnum):
    """Palette selection for mode conversion."""

    WEB = 0
    ADAPTIVE = 1


MEDIANCUT, MAXCOVERAGE, FASTOCTREE, LIBIMAGEQUANT = Quantize
NONE, ORDERED, RASTERIZE, FLOYDSTEINBERG = Dither
WEB, ADAPTIVE = Palette


class Transpose(IntEnum):
    """Pillow-compatible flip and right-angle rotation identifiers."""

    FLIP_LEFT_RIGHT = 0
    FLIP_TOP_BOTTOM = 1
    ROTATE_90 = 2
    ROTATE_180 = 3
    ROTATE_270 = 4
    TRANSPOSE = 5
    TRANSVERSE = 6


class Transform(IntEnum):
    """Pillow-compatible geometric transformation identifiers."""

    AFFINE = 0
    EXTENT = 1
    PERSPECTIVE = 2
    QUAD = 3
    MESH = 4


FLIP_LEFT_RIGHT, FLIP_TOP_BOTTOM, ROTATE_90, ROTATE_180, ROTATE_270, TRANSPOSE, TRANSVERSE = Transpose
AFFINE, EXTENT, PERSPECTIVE, QUAD, MESH = Transform


class SupportsGetData(Protocol):
    """Protocol for objects supplying a transformation method and coefficients."""

    def getdata(self) -> tuple[int, Sequence[object]]:
        """
        Return the transformation identifier and its associated data.

        Returns:
            The transformation method and the data it requires.

        Examples:
            ```python
            from blanket import Image


            class IdentityTransform:
                def getdata(self):
                    return Image.Transform.AFFINE, (1, 0, 0, 0, 1, 0)


            image = Image.new("RGB", (8, 8), "navy")
            result = image.transform(image.size, IdentityTransform())
            ```

        """
        ...


class ImageTransformHandler:
    """Base class for custom transformation handlers."""

    def transform(self, size: tuple[int, int], image: Image, resample: int = Resampling.NEAREST, fill: int = 1) -> Image:
        """
        Implement this method in a custom handler to return a transformed image.

        Args:
            size: Output `(width, height)` in pixels.
            image: Input image.
            resample: Resampling filter from `Image.Resampling`; supported filters depend on the operation.
            fill: Pillow-compatible fill flag.

        Returns:
            The transformed image.

        Raises:
            NotImplementedError: The handler does not implement this method.

        Examples:
            ```python
            from blanket import Image


            class CopyHandler(Image.ImageTransformHandler):
                def transform(self, size, image, resample=Image.Resampling.NEAREST, fill=1):
                    return image.resize(size, resample)


            image = Image.new("RGB", (8, 8), "navy")
            result = image.transform((16, 16), CopyHandler())
            ```

        """
        raise NotImplementedError


def _pixel_coordinates(xy: Sequence[float | SupportsIndex]) -> tuple[int, int]:
    """Validate getpixel coordinates and truncate floating-point components."""
    if type(xy) is tuple and len(xy) == 2 and type(xy[0]) is int and type(xy[1]) is int:
        return cast("tuple[int, int]", xy)
    if not isinstance(xy, (tuple, list)):
        raise TypeError("argument must be a sequence")
    if len(xy) != 2:
        raise TypeError("argument must be sequence of length 2")
    x, y = xy
    return (int(x) if isinstance(x, float) else index(x), int(y) if isinstance(y, float) else index(y))


class PixelAccess(_PixelAccess):
    """
    Read and write pixels in the raster selected by Image.load().

    ``pixels[x, y]`` returns a pixel and ``pixels[x, y] = value`` sets one.
    Coordinates are an ``(x, y)`` tuple; floats truncate toward zero and
    negative values count from the right or bottom. Indexing runs natively.

    Examples:
        ```python
        from blanket import Image

        image = Image.new("RGB", (4, 4), "black")
        pixels = image.load()
        pixels[1, 1] = (255, 255, 255)
        color = pixels[1, 1]
        ```

    """

    def __init__(self, native: _Image) -> None:
        """
        Initialize pixel access for a native image.

        Args:
            native: Image storage supplied by the Rust extension.

        Examples:
            ```python
            from blanket import Image

            image = Image.new("RGB", (4, 4), "black")
            pixels = image.load()
            ```

        """
        self._pixel_raster = native

    @property
    def _native(self) -> _Image:
        """Return the native raster backing this accessor."""
        return self._pixel_raster


class Image:
    """
    An image whose pixels and supported operations live in Rust.

    Modes include `1`, `L`, `LA`, `La`, `P`, `PA`, `RGB`, `RGBA`, `RGBa`, `RGBX`, `HSV`, `CMYK`,
    `YCbCr`, `LAB`, `I`, `I;16` variants, `F`, `RGB;F`, and `RGBA;F`. Indexed, premultiplied, integer, and float
    modes support a smaller operation set than 8-bit color modes.
    """

    def __init__(self, native: _Image | ImageHeader) -> None:
        """
        Wrap a native image and initialize its Python metadata.

        Args:
            native: Image storage supplied by the Rust extension.

        Examples:
            ```python
            from blanket import Image

            source = Image.new("RGB", (8, 8), (40, 100, 180))
            image = Image.Image(source._native)
            ```

        """
        deferred = isinstance(native, ImageHeader)
        self._header = native if deferred else None
        self._format = native.format
        self._decoded: _Image | None = None
        self._encoded: bytes | None = None
        self._draft_scale = 1
        self._draft_mode: str | None = None
        if not deferred:
            self._native = native
        mode = native.mode
        self._bands = _BANDS[mode]
        self.filename: str | bytes = ""
        self.readonly = 0
        self.palette: ImagePalette | None = None
        self._info: dict[object, object] = {}
        self._frames: list[Image] | None = None
        self._lazy_frames: LazyFrames | None = None
        self._frame = 0
        self._exif: Exif | None = None
        self._exif_source: object = None
        self._draft_source: bytes | None = None
        self._decode_lock = RLock() if deferred or native.format == "JPEG" else None
        self._seek_error: BaseException | None = None
        self._truncated_jpeg = False
        self._declared_frames: int | None = None
        palette_data = native.palette_data() if not deferred and mode in ("P", "PA") else None
        if palette_data is not None:
            from .ImagePalette import ImagePalette

            self.palette = ImagePalette(*palette_data)

    @property
    def _native(self) -> _Image:
        return self._load_native()

    def _load_native(self, progress: ProgressCallback | None = None) -> _Image:
        if self._truncated_jpeg:
            from . import ImageFile

            if not ImageFile.LOAD_TRUNCATED_IMAGES:
                raise OSError("broken data stream when reading image file")
            self._truncated_jpeg = False
        elif self._seek_error is not None and self._frame == 0 and self._declared_frames is None:
            raise self._seek_error
        lock = self._decode_lock
        if lock is not None and (self._decoded is None or self._draft_source is not None):
            with lock:
                if self._decoded is not None:
                    self._draft_source = None
                    return self._decoded
                data, header = self._encoded, self._header
                if data is None or header is None:
                    raise ValueError("operation on closed image")
                scale, mode = self._draft_scale, self._draft_mode
            if progress is not None:
                callback = progress

                def report(completed: int) -> bool | None:
                    result = callback(completed)
                    if result is not False:
                        self._check_open()
                        if self._decoded is None and self._header is not header:
                            raise ValueError("image draft changed during decode")
                    return result

                progress = report
            if mode is not None:
                _checkpoint(progress, 0)
                native = _draft_webp(data, header.size) if header.format == "WEBP" else _draft_jpeg(data, scale, mode)
                _checkpoint(progress, 1)
            else:
                native = _open_sequence(data, [header.format], None, progress)[0][0]
            with lock:
                self._check_open()
                if self._decoded is None:
                    if self._header is not header:
                        raise ValueError("image draft changed during decode")
                    self._native = native
                self._draft_source = None
        return cast("_Image", self._decoded)

    @_native.setter
    def _native(self, native: _Image) -> None:
        self._decoded = native
        self._header = None
        self._encoded = None

    def _check_open(self) -> None:
        """Check raster lifetime without decoding pixels or retiring JPEG draft data."""
        if self._encoded is None:
            if self._decoded is None:
                raise ValueError("operation on closed image")
            self._decoded.load()

    @property
    def mode(self) -> str:
        """
        Pixel mode of this image.

        Returns:
            The mode string, such as ``"RGB"``.

        Examples:
            ```python
            from blanket import Image

            image = Image.new("RGB", (8, 8), (40, 100, 180))
            print(image.mode)
            ```

        """
        header = self._header
        return header.mode if header is not None else cast("_Image", self._decoded).mode

    @property
    def bit_depth(self) -> int:
        """
        Sample depth: 8, 10, 12, 16, or 32 for signed integer and float modes.

        Returns:
            Significant bits per sample.

        Examples:
            ```python
            from blanket import Image

            image = Image.new("RGB", (8, 8), (40, 100, 180))
            print(image.bit_depth)
            ```

        """
        header = self._header
        return header.bit_depth if header is not None else cast("_Image", self._decoded).bit_depth

    @property
    def size(self) -> tuple[int, int]:
        """
        Image dimensions as (width, height).

        Returns:
            ``(width, height)`` in pixels.

        Examples:
            ```python
            from blanket import Image

            image = Image.new("RGB", (8, 8), (40, 100, 180))
            print(image.size)
            ```

        """
        header = self._header
        return header.size if header is not None else cast("_Image", self._decoded).size

    @property
    def width(self) -> int:
        """
        Image width in pixels.

        Returns:
            The width in pixels.

        Examples:
            ```python
            from blanket import Image

            image = Image.new("RGB", (8, 8), (40, 100, 180))
            print(image.width)
            ```

        """
        return self.size[0]

    @property
    def height(self) -> int:
        """
        Image height in pixels.

        Returns:
            The height in pixels.

        Examples:
            ```python
            from blanket import Image

            image = Image.new("RGB", (8, 8), (40, 100, 180))
            print(image.height)
            ```

        """
        return self.size[1]

    @property
    def format(self) -> str | None:
        """
        Detected input format, or None for a newly created image.

        Returns:
            The format name, such as ``"PNG"``, or None.

        Examples:
            ```python
            from blanket import Image

            image = Image.new("RGB", (8, 8), (40, 100, 180))
            print(image.format)
            ```

        """
        return self._format

    @property
    def info(self) -> dict[object, object]:
        """
        Mutable metadata dictionary.

        Returns:
            Metadata copied from the source and updated by later operations.

        Examples:
            ```python
            from blanket import Image

            image = Image.new("RGB", (8, 8), (40, 100, 180))
            print(image.info)
            ```

        """
        return self._info

    @property
    def is_animated(self) -> bool:
        """
        Whether the image contains more than one frame or page.

        Returns:
            True when ``n_frames`` is greater than one.

        Examples:
            ```python
            from blanket import Image

            image = Image.new("RGB", (8, 8), (40, 100, 180))
            print(image.is_animated)
            ```

        """
        return self.n_frames > 1

    @property
    def n_frames(self) -> int:
        """
        Number of frames or pages.

        Returns:
            The frame or page count. A still image returns 1.

        Examples:
            ```python
            from blanket import Image

            assert Image.new("RGB", (2, 2)).n_frames == 1
            ```

        """
        if self._declared_frames is not None:
            return self._declared_frames
        if self._lazy_frames is not None:
            return self._lazy_frames.count
        return len(self._frames) if self._frames is not None else 1

    def tell(self) -> int:
        """
        Return the current zero-based frame index.

        Examples:
            ```python
            from blanket import Image

            assert Image.new("RGB", (2, 2)).tell() == 0
            ```

        Returns:
            The zero-based index of the current frame.

        Raises:
            ValueError: The image is closed.

        """
        self._check_open()
        return self._frame

    def seek(self, frame: int, *, progress: ProgressCallback | None = None, show_progress: bool = False) -> None:
        """
        Select a frame; raise EOFError when the index is outside the image.

        Args:
            frame: Zero-based frame or page index.
            progress: Callback for decoding a lazy frame on a cache miss, as in decode().
            show_progress: Show lazy-frame decode checkpoints when tqdm is installed.

        Examples:
            ```python
            from blanket import Image

            image = Image.new("RGB", (2, 2))
            image.seek(0)
            ```

        Raises:
            EOFError: ``frame`` is outside the sequence.
            TypeError: A progress option has the wrong type.
            ValueError: The image is closed or its frame changes during decoding.

        """
        validate_progress(progress, show_progress=show_progress)
        frame = index(frame)
        self._check_open()
        if not 0 <= frame < self.n_frames:
            raise EOFError("attempt to seek outside sequence")
        if self._seek_error is not None and frame > 0:
            raise self._seek_error
        if frame == self._frame or (self._frames is None and self._lazy_frames is None):
            return
        storage = self._lazy_frames
        if storage is None:
            self._sync_palette()
            frames = cast("list[Image]", self._frames)
            self._select_frame(frame, frames[self._frame], frames[frame])
            return
        with storage.lock:
            self._check_open()
            if frame == self._frame:
                return
            self._sync_palette()
            revision = storage.revision
            current = storage.cache[self._frame]

        def check_current() -> None:
            self._check_open()
            if storage.revision != revision:
                raise ValueError("current frame changed during decode")

        with progress_display(progress, show_progress=show_progress, description="Decoding frame") as callback:
            if callback is None:
                selected = storage.get(frame)
            else:

                def report(completed: int) -> bool | None:
                    result = callback(completed)
                    if result is not False:
                        with storage.lock:
                            check_current()
                    return result

                selected = storage.get(frame, report)
        with storage.lock:
            check_current()
            self._select_frame(frame, current, selected)
            storage.retain(frame, selected)

    def _select_frame(self, frame: int, current: Image, selected: Image) -> None:
        current._native, current.palette, current._info = self._native, self.palette, self._info
        current._exif, current._exif_source = self._exif, self._exif_source
        self._native, self.palette, self._info = selected._native, selected.palette, selected._info
        self._exif, self._exif_source = selected._exif, selected._exif_source
        self._bands = _BANDS[self._native.mode]
        self._frame = frame

    def _seek(self, frame: int) -> None:
        """Seek to frame zero or the next sequential frame."""
        self._native.load()
        if frame != 0 and frame != self._frame + 1:
            raise ValueError(f"cannot seek to frame {frame}")
        self.seek(frame)

    @property
    def has_transparency_data(self) -> bool:
        """
        Whether alpha or transparency metadata exists, even if opaque.

        Returns:
            True when the image has an alpha band or transparency metadata.

        Examples:
            ```python
            from blanket import Image

            image = Image.new("RGB", (8, 8), (40, 100, 180))
            print(image.has_transparency_data)
            ```

        """
        if self.mode in ("LA", "La", "PA", "RGBA", "RGBa", "RGBA;F") or (self.palette is not None and self.palette.mode == "RGBA"):
            return True
        return "transparency" in self.info and not isinstance(self.info.get("transparency"), _PngText)

    def load(self, *, progress: ProgressCallback | None = None, show_progress: bool = False) -> PixelAccess:
        """
        Return a pixel accessor for the current raster.

        Access pixels with ``pixels[x, y]``; negative coordinates count from
        the right or bottom. The accessor stays bound to this raster across
        frame navigation. Accessors for owned rasters raise ValueError once
        their raster is closed. Accessors for mapped buffers keep the buffer
        alive after the image is closed.

        Args:
            progress: Callback for decoding deferred pixels, as in decode().
            show_progress: Show deferred decode checkpoints when tqdm is installed.

        Returns:
            A pixel accessor bound to the current raster.

        Raises:
            TypeError: A progress option has the wrong type.
            ValueError: The image is closed or its draft changes during decoding.

        Examples:
            ```python
            from blanket import Image

            image = Image.new("RGB", (8, 8), (40, 100, 180))
            pixels = image.load()
            pixels[0, 0] = (255, 0, 0)
            ```

        """
        validate_progress(progress, show_progress=show_progress)
        if self._encoded is not None and (progress is not None or show_progress):
            with progress_display(progress, show_progress=show_progress, description="Decoding") as report:
                native = self._load_native(report) if report is not None else self._native
        else:
            native = self._native
        native.load()
        self._sync_palette()
        return PixelAccess(native)

    def _ensure_loaded(self) -> None:
        """Prepare pixels for an operation without allocating a PixelAccess."""
        if type(self) is not Image:
            # Mapped images and custom loaders control when pixels are read.
            self.load()
            return
        self._native.load()
        self._sync_palette()

    @property
    def __array_interface__(self) -> dict[str, object]:
        """
        Expose a read-only pixel snapshot without requiring NumPy.

        Arrays have shape ``(height, width)`` for single-band images and
        ``(height, width, channels)`` otherwise. Palette modes expose indices,
        mode 1 exposes booleans, and LAB retains its raw signed-chroma bytes.
        Unsigned high-depth samples retain their unscaled values in uint16.
        """
        shape, typestr = self._array_layout()
        if self.mode == "1":
            data = self._native._bilevel_array_bytes()
        elif self.mode == "LAB" or type(self) is not Image:
            data = self.tobytes()
        else:
            data = self.buffer_view()
        return {"version": 3, "data": data, "shape": shape, "typestr": typestr}

    def _array_layout(self) -> tuple[tuple[int, ...], str]:
        """Describe array shape and sample dtype without reading pixels."""
        return self._layout_for(self.mode, self.size, self.bit_depth)

    @staticmethod
    def _layout_for(mode: str, size: tuple[int, int], bit_depth: int) -> tuple[tuple[int, ...], str]:
        if mode == "1":
            typestr = "|b1"
        elif mode in ("F", "RGB;F", "RGBA;F"):
            typestr = "<f4"
        elif mode == "I":
            typestr = "<i4"
        elif mode == "I;16B" or (mode == "I;16N" and sys.byteorder == "big"):
            typestr = ">u2"
        elif bit_depth > 8 or mode.startswith("I;16"):
            typestr = "<u2"
        else:
            typestr = "|u1"
        width, height = size
        channels = len(_BANDS[mode])
        shape = (height, width, channels) if channels > 1 else (height, width)
        return shape, typestr

    def buffer_view(self) -> memoryview:
        """
        Return a read-only byte view without copying pixel storage.

                The view keeps its allocation alive after image mutation, frame changes,
                or close. Native image writes detach through copy-on-write. Mode 1 and
                LAB require explicit conversion because their public byte representation
                differs from storage. Palette modes expose indices. Mapped images expose
        their physical buffer, including row padding and storage orientation;
        external writes remain visible. Release the view to relinquish its owner.

        Returns:
                    A read-only ``memoryview`` of the pixel bytes.

        Raises:
                    ValueError: The image is closed or its mode cannot be viewed directly.

        Examples:
                    ```python
                    from blanket import Image

                    image = Image.new("RGB", (8, 8), (40, 100, 180))
                    pixels = image.buffer_view()
                    assert pixels.readonly
                    pixels.release()
                    ```

        """
        self._ensure_loaded()
        return image_buffer_view(self._native)

    def array_view(self) -> np.ndarray:
        """
        Return a read-only NumPy view of unscaled samples without copying.

        Use (height, width) for single-band images and HWC otherwise, retaining
        dtype and byte order. Ownership follows buffer_view; mapped arrays retain
        padding and negative row strides. Mode 1 and LAB require conversion.
        NumPy is imported only when this method is called. Use np.array(image)
        for an independent writable copy; ordinary np.asarray remains a snapshot.

        Returns:
            A read-only NumPy array sharing the image buffer.

        Raises:
            ImportError: NumPy is not installed.
            ValueError: The image is closed or its mode cannot be viewed directly.

        Examples:
            ```python
            from blanket import Image

            image = Image.new("RGB", (8, 8), (40, 100, 180))
            pixels = image.array_view()
            assert pixels.shape == (8, 8, 3)
            ```

        """
        import numpy as np

        shape, typestr = self._array_layout()
        return np.frombuffer(self.buffer_view(), dtype=typestr).reshape(shape)

    def to_capsule(self, *, copy: bool = False) -> object:
        """
        Export a read-only native snapshot as a ``blanket.image.v1`` capsule.

        The capsule owns its pixels until its last reference is released, even
        after this image is changed or closed. copy=True creates independent
        storage; the default shares native copy-on-write storage. Mapped inputs
        are snapshotted. Consumers use the versioned BlanketImageV1 C descriptor
        in crates/core-python/blanket_image.h and may copy its data.
        Pixel bytes use native storage rather than the packed tobytes layout.

        Args:
            copy: Copy pixels into storage owned only by the capsule when true.

        Returns:
            A ``blanket.image.v1`` capsule.

        Raises:
            TypeError: ``copy`` is not a bool.
            ValueError: The image is closed.

        Examples:
            ```python
            from blanket import Image

            image = Image.new("RGB", (8, 8), (40, 100, 180))
            capsule = image.to_capsule()
            image.close()
            # The capsule still owns the pixel snapshot.
            ```

        """
        if not isinstance(copy, bool):
            raise TypeError("copy must be a boolean")
        self._ensure_loaded()
        return image_capsule(self._native, copy)

    @property
    def im(self) -> _Image:
        """
        Blanket's native image core, available after loading the image.

        This is a Blanket ``_Image`` object, not a Pillow ``ImagingCore``.

        Returns:
            The loaded native image.

        Examples:
            ```python
            from blanket import Image

            image = Image.new("RGB", (2, 2))
            core = image.im
            ```

        """
        self._ensure_loaded()
        return self._native

    def getim(self) -> _Image:
        """
        Return Blanket's native image core.

        The result is the same object as ``im``; it is not a Pillow capsule.

        Returns:
            The loaded native image.

        Examples:
            ```python
            from blanket import Image

            image = Image.new("RGB", (2, 2))
            assert image.getim() is image.im
            ```

        """
        return self.im

    def verify(self) -> None:
        """
        Check the image container without decoding deferred pixels.

        PNG verification checks chunk lengths and checksums. JPEG and WebP
        headers are checked when opening; pixel data is checked on load.
        Other frames are not decoded or checked by this method.
        This method raises ``ValueError`` if the image has been closed.

        Examples:
            ```python
            from blanket import Image

            image = Image.new("RGB", (2, 2))
            image.verify()
            ```

        """
        if self._encoded is not None:
            if self.format == "PNG":
                from .PngImagePlugin import verify_png

                verify_png(self._encoded)
            return
        self._ensure_loaded()

    def load_djpeg(self) -> None:
        """
        Load the raster and emit a deprecation warning for this compatibility method.

        Examples:
            ```python
            from blanket import Image

            image = Image.new("RGB", (2, 2))
            image.load_djpeg()
            ```

        """
        warnings.warn("load_djpeg is deprecated and will be removed in Pillow 14 (2027-10-15). Use the built-in JPEG decoder instead, or call djpeg yourself.", DeprecationWarning, stacklevel=2)
        self.load()

    def draft(self, mode: str | None, size: tuple[int, int] | None) -> tuple[str, tuple[int, int, float, float]] | None:
        """
        Configure reduced JPEG or still WebP decoding before loading pixels.

        JPEG uses native 1/2, 1/4, or 1/8 decoding. Still WebP uses native
        scaling by an integer divisor. Output is rounded up to cover the
        requested minimum size, never enlarged. Unsupported formats and
        images whose pixels have been accessed return None. Source dimension
        safety limits still apply. Only one draft request is applied.

        Args:
            mode: Requested decoder mode, including L or YCbCr for RGB JPEGs.
            size: Requested minimum decoder dimensions, or None for full size.

        Returns:
            ``(mode, box)`` after a draft is applied, or None when drafting is unavailable.

        Raises:
            TypeError: ``mode`` or ``size`` has the wrong type.
            ValueError: The requested draft is invalid.

        Examples:
            ```python
            from blanket import Image

            image = Image.new("RGB", (8, 8))
            image.draft("L", (4, 4))
            ```

        """
        self._check_open()
        data = self._draft_source
        lock = self._decode_lock
        if data is None or lock is None:
            return None
        if size is not None:
            if len(size) != 2:
                raise ValueError("draft size must contain two positive integers")
            if any(isinstance(value, bool) for value in size):
                raise TypeError("draft size must contain integers")
            size = (index(size[0]), index(size[1]))
            if min(size) <= 0:
                raise ValueError("draft size must contain two positive integers")
        self._check_open()
        if self._draft_source is not data:
            return None
        width, height = self.size
        ratio = 1 if not size else min(width // size[0], height // size[1])
        webp = self.format == "WEBP"
        scale = max(1, ratio) if webp else next(value for value in (8, 4, 2, 1) if ratio >= value or value == 1)
        target = mode if not webp and self.mode == "RGB" and mode in ("L", "YCbCr") else self.mode
        dimensions = ((width + scale - 1) // scale, (height + scale - 1) // scale)
        with lock:
            self._check_open()
            if self._draft_source is not data:
                return None
            if self._encoded is not None:
                self._draft_scale = scale
                self._draft_mode = target
                self._header = ImageHeader("WEBP" if webp else "JPEG", dimensions, target, 8, self.info)
                self._bands = _BANDS[target]
                self._draft_source = None
                if webp:
                    return target, (0, 0, float(dimensions[0]), float(dimensions[1]))
                return target, (0, 0, width / scale, height / scale)

        # Decode without the lock so close and pixel access can retire the draft.
        native = _draft_jpeg(data, scale, target)
        with lock:
            self._check_open()
            if self._draft_source is not data:
                return None
            self._native = native
            self._bands = _BANDS[native.mode]
            self._draft_source = None
            return native.mode, (0, 0, width / scale, height / scale)

    def show(self, title: str | None = None) -> None:
        """
        Save a temporary PNG and launch the system image viewer.

        Set ``BLANKET_IMAGE_VIEWER`` to a command and optional arguments to
        select another viewer. The temporary file remains available while the
        viewer opens it.

        Args:
            title: Optional window title; accepted for Pillow compatibility.

        Examples:
            ```python
            from blanket import Image

            image = Image.new("RGB", (8, 8), "navy")
            image.show()
            ```

        """
        self._ensure_loaded()
        display = self if self.mode in ("1", "L", "LA", "P", "PA", "RGB", "RGBA") else self.convert("RGB")
        with ExitStack() as cleanup:
            with tempfile.NamedTemporaryFile(prefix="blanket-", suffix=".png", delete=False) as stream:
                path = stream.name
                cleanup.callback(Path(path).unlink, missing_ok=True)
                display.save(stream, format="PNG")
            viewer = os.environ.get("BLANKET_IMAGE_VIEWER")
            if sys.platform == "win32" and not viewer:
                os.startfile(path)  # type: ignore[attr-defined]
            else:
                if viewer:
                    command = [*shlex.split(viewer), path]
                else:
                    command = ["open" if sys.platform == "darwin" else "xdg-open", path]
                subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            cleanup.pop_all()

    def close(self) -> None:
        """
        Release the image's pixel buffer.

        Examples:
            ```python
            from blanket import Image

            image = Image.new("RGB", (8, 8), (40, 100, 180))
            image.close()
            ```

        """
        if self._lazy_frames is not None:
            with self._lazy_frames.lock:
                self._close()
                self._lazy_frames.close()
        elif self._decode_lock is not None:
            with self._decode_lock:
                self._close()
        else:
            self._close()

    def _close(self) -> None:
        if self._decoded is not None:
            self._decoded.close()
        self._encoded = None
        self._draft_source = None
        self._truncated_jpeg = False
        self._seek_error = None
        if self._frames is not None:
            for frame in self._frames:
                frame._native.close()

    def _ensure_mutable(self) -> None:
        """Make a writable copy of the native image raster if readonly."""
        if self.readonly:
            self._native = self._native.copy()
            self.readonly = 0

    def convert(self, mode: str | None = None, matrix: Sequence[float] | None = None, dither: int | None = None, palette: int = Palette.WEB, colors: int = 256, *, bit_depth: int | None = None) -> Image:
        """
        Return a new image converted to a supported mode.

        Args:
            mode: Destination mode: `1`, `L`, `LA`, `P`, `PA`, `RGB`, `RGBA`, `HSV`, `CMYK`, `YCbCr`, `LAB`, `I`, `F`, or an `I;16` variant.
            matrix: Optional 4- or 12-value color conversion matrix for `L` or `RGB` output.
            dither: Dithering method for bilevel or fixed-palette conversion; None defaults to Floyd-Steinberg.
            palette: Palette selection for `P` output: `Palette.WEB` or `Palette.ADAPTIVE`.
            colors: Maximum number of colors for adaptive palette conversion, from 1 through 256.
            bit_depth: Output sample depth for high-bit-depth storage, or None to retain the input depth. `I` and `F` use 32-bit samples.

        Returns:
            A new image in the requested mode. This image is unchanged.

        Raises:
            TypeError: An argument has the wrong type.
            ValueError: The mode, matrix, palette, color count, or depth is unsupported.

        Examples:
            ```python
            from blanket import Image

            image = Image.new("RGB", (8, 8), (40, 100, 180))
            result = image.convert("L")
            ```

        """
        if mode is None or mode == "":
            mode = ("RGBA" if self.has_transparency_data else "RGB") if self.mode == "P" else self.mode
        if not isinstance(mode, str):
            raise TypeError("mode must be a string")
        if mode not in _BANDS:
            raise ValueError("image has wrong mode")
        if matrix is not None:
            transparency = self._control("transparency")
            key = tuple(transparency) if isinstance(transparency, (tuple, list)) and len(transparency) == 3 else None
            native, converted_key = image_convert_matrix(self._native, mode, list(matrix), key)
            result = Image(native)
            result._info = self._metadata_info()
            if converted_key is not None:
                result.info["transparency"] = converted_key
            return result
        dither = Dither.FLOYDSTEINBERG if dither is None else index(dither)
        if mode == "1" and self.mode == "LAB":
            return self.convert("RGB").convert(mode, dither=dither)
        if mode == "1" and self.mode not in ("1", "P", "PA") and dither:
            base = getmodebase(self.mode)
            source = self if self.mode == base and self.bit_depth == 8 else self.convert(base, bit_depth=8)
            result = Image(image_convert_dithered_bilevel(source._native))
            result._info = self._metadata_info()
            return result
        transparency = self._control("transparency")
        if ((self.mode in ("1", "L") and mode in ("LA", "RGBA")) or (self.mode == "RGB" and mode in ("LA", "La", "RGBA", "RGBa", "RGBA;F"))) and transparency is not None:
            key = [transparency] if isinstance(transparency, int) else list(cast("Iterable[int]", transparency))
            result = Image(image_convert_transparent_alpha(self._native, mode, key, bit_depth))
            result._info = self._metadata_info()
            result.info.pop("transparency", None)
            return result
        if self.mode == "P" and mode in ("La", "RGBa") and isinstance(transparency, (int, bytes)):
            return self.convert("LA" if mode == "La" else "RGBA").convert(mode, bit_depth=bit_depth)
        if self.mode == "P" and mode in ("LA", "RGBA") and isinstance(transparency, (int, bytes)):
            self._sync_palette()
            if isinstance(transparency, int):
                result = Image(image_convert_palette_alpha(self._native, mode, index=transparency, bit_depth=bit_depth))
            else:
                result = Image(image_convert_palette_alpha(self._native, mode, alpha=transparency, bit_depth=bit_depth))
            result._info = self._metadata_info()
            result.info.pop("transparency", None)
            return result
        if mode == "PA" and self.mode != "PA":
            alpha = self if self.mode in ("LA", "RGBA") else None
            if self.mode == "La":
                alpha = self.convert("LA")
            if self.mode in ("RGBa", "RGBA;F") or (self.mode == "RGBA" and self.bit_depth != 8):
                alpha = self.convert("RGBA", bit_depth=8)
            color_source = alpha if alpha is not None else self
            source = self if self.mode == "P" else color_source.convert("RGB", bit_depth=8).quantize()
            source._sync_palette()
            table = None
            if self.mode == "P" and isinstance(transparency, (int, bytes)):
                if type(transparency) is int:
                    table = b"\xff" * transparency + b"\x00" + b"\xff" * (255 - transparency) if 0 <= transparency < 256 else b"\xff" * 256
                elif isinstance(transparency, int):
                    table = bytes(0 if slot == transparency else 255 for slot in range(256))
                else:
                    table = transparency.ljust(256, b"\xff")
            elif self.mode in ("1", "L", "RGB") and transparency is not None:
                alpha = self.convert("RGBA", bit_depth=8)
            result = Image(palette_to_pa(source._native, alpha._native if alpha is not None else None, table))
            if source.palette is not None:
                result.palette = source.palette.copy()
            result._info = self._metadata_info()
            result.info.pop("transparency", None)
            return result
        if mode == "PA" and self.mode == "PA":
            return self.copy()
        if mode == "P" and self.mode == "PA":
            result = self.getchannel("P")
            if self.palette is not None:
                result.putpalette(self.palette)
            return result
        if mode == "P" and self.mode != "P":
            source = self if self.mode in ("L", "RGB", "RGBA") else self.convert(getmodebase(self.mode))
            if palette == Palette.ADAPTIVE or source.mode == "RGBA":
                return source.quantize(colors=colors)
            reference = new("P", (1, 1))
            entries = _GRAY_PALETTE if source.mode == "L" else palette_web()
            reference.putpalette(entries)
            return source.quantize(palette=reference, dither=dither)
        self._sync_palette()
        result = Image(image_convert(self._native, mode, bit_depth))
        result._info = self._metadata_info()
        self._conversion_transparency(result)
        return result

    def _conversion_transparency(self, result: Image, *, allocate_palette_entry: bool = True) -> None:
        """Update transparency metadata across compatible mode conversions."""
        transparency = self._control("transparency")
        if transparency is None or (self.mode == result.mode and self.bit_depth == result.bit_depth):
            return
        alpha_modes = ("LA", "La", "PA", "RGBA", "RGBa", "RGBA;F")
        if self.mode in alpha_modes and result.mode not in alpha_modes:
            result.info.pop("transparency", None)
            return
        if self.mode not in ("1", "L", "RGB", "P") or result.mode not in ("L", "RGB", "P"):
            return
        if not isinstance(transparency, (int, tuple, list)):
            result.info.pop("transparency", None)
            return
        if self.mode == "1":
            key = new("1", (1, 1), _png_key_samples("1", transparency, 1)[0])
        elif self.bit_depth > 8:
            samples = _png_key_samples(self.mode, transparency, (1 << self.bit_depth) - 1)
            key = frombytes(self.mode, (1, 1), b"".join(sample.to_bytes(2, "little") for sample in samples), bit_depth=self.bit_depth)
        else:
            key = new(self.mode, (1, 1), tuple(transparency) if isinstance(transparency, list) else transparency)
        if self.palette is not None:
            key.putpalette(self.palette)
        if result.mode != "P":
            result.info["transparency"] = key.convert(result.mode, bit_depth=result.bit_depth).getpixel((0, 0))
        elif result.palette is not None:
            color = cast("tuple[int, ...]", key.convert("RGB").getpixel((0, 0)))
            try:
                if allocate_palette_entry:
                    result.info["transparency"] = result.palette.getcolor(color, result)
                    result._sync_palette()
                else:
                    result.info["transparency"] = result.palette.colors[color]
            except (KeyError, ValueError):
                warnings.warn("Couldn't allocate palette entry for transparency", UserWarning, stacklevel=3)
                result.info.pop("transparency", None)

    def _sync_palette(self) -> None:
        """Copy the Python palette to the native indexed raster when present."""
        palette = self.palette
        if palette is not None and self.mode in ("P", "PA"):
            entries = palette.tobytes()
            # Avoid a mutable borrow that would conflict with concurrent readers.
            if self._native.palette_data() != (palette.mode, entries):
                self._native.set_palette(palette.mode, entries)

    def copy(self) -> Image:
        """
        Return an independent copy of the pixels, palette, and metadata.

        Returns:
            A new image with the same pixels and metadata.

        Examples:
            ```python
            from blanket import Image

            image = Image.new("RGB", (8, 8), (40, 100, 180))
            result = image.copy()
            ```

        """
        self._sync_palette()
        result = Image(self._native.copy())
        result._info = self._metadata_info()
        return result

    def __copy__(self) -> Image:
        """
        Return a shallow copy of the image.

        Examples:
            ```python
            import copy
            from blanket import Image

            image = Image.new("RGB", (4, 4), "red")
            copied = copy.copy(image)
            ```

        """
        return self.copy()

    def __deepcopy__(self, memo: dict[int, object]) -> Image:
        """
        Return a deep copy of the image and its metadata.

        Args:
            memo: Dictionary tracking copied objects.

        Examples:
            ```python
            import copy
            from blanket import Image

            image = Image.new("RGB", (4, 4), "red")
            copied = copy.deepcopy(image)
            ```

        """
        self._sync_palette()
        result = Image(self._native.copy())
        memo[id(self)] = result
        result._info = self._metadata_info(memo)
        return result

    def getexif(self) -> Exif:
        """
        Return the image's editable EXIF tags, including nested IFDs.

        Returns:
            The image EXIF object. Later edits are stored on this image.

        Examples:
            ```python
            from blanket import Image

            image = Image.new("RGB", (8, 8))
            image.getexif()[305] = "Blanket"
            ```

        """
        if self._encoded is None:
            self._native.load()
        info = self._info
        raw = info.get("exif")
        if raw is None and "Raw profile type exif" in info:
            raw = exif_source(info)
        if self._exif is None or raw != self._exif_source:
            exif = Exif()
            if isinstance(raw, bytes):
                exif.load(raw)
            if 274 not in exif:
                xmp = self._control("xmp", info.get("XML:com.adobe.xmp", ""))
                if isinstance(xmp, tuple) and all(isinstance(part, bytes) for part in xmp):
                    xmp = b"".join(xmp)
                if isinstance(xmp, bytes):
                    xmp = xmp.decode("utf-8", "replace")
                if isinstance(xmp, str) and (match := ORIENTATION_RE.search(xmp)):
                    exif[274] = int(match[1] or match[2])
            self._exif = exif
            self._exif_source = raw
        return self._exif

    def _reload_exif(self) -> None:
        """Reload cached EXIF tags from the current metadata."""
        self._exif = None
        self.getexif()

    def _getexif(self) -> dict[int, object] | None:
        """Return legacy merged EXIF and GPS tags, or None when absent."""
        exif = self.getexif()
        if not exif:
            return None
        result = dict(exif)
        if 34665 in exif:
            result.update(exif.get_ifd(34665))
        if 34853 in exif:
            result[34853] = exif.get_ifd(34853)
        return result

    def _getmp(self) -> dict[int, object] | None:
        """Parse Multi-Picture Format (MPO) metadata if present."""
        raw = self.info.get("mp")
        if not isinstance(raw, bytes):
            return None
        if len(raw) < 8 or raw[:4] not in (b"II*\0", b"MM\0*"):
            raise SyntaxError("malformed MP Index (unreadable directory)")
        endian = "<" if raw[:2] == b"II" else ">"
        try:
            exif = Exif()
            exif.load(raw)
            mp = dict(exif)
        except (ValueError, struct.error) as error:
            raise SyntaxError("malformed MP Index (unreadable directory)") from error
        if 0xB001 not in mp:
            raise SyntaxError("malformed MP Index (no number of images)")
        entries = []
        try:
            raw_entries = mp[0xB002]
            count = mp[0xB001]
            if not isinstance(raw_entries, bytes) or not isinstance(count, int) or count <= 0 or len(raw_entries) < count * 16:
                raise TypeError("bad MP Entry")
            for attr, size, offset, dep1, dep2 in struct.iter_unpack(f"{endian}LLLHH", memoryview(raw_entries)[: count * 16]):
                fmt = (attr & (7 << 24)) >> 24
                if fmt != 0:
                    raise SyntaxError("unsupported picture format in MPO")
                mp_type = attr & 0x00FFFFFF
                type_name = {
                    0x000000: "Undefined",
                    0x010001: "Large Thumbnail (VGA Equivalent)",
                    0x010002: "Large Thumbnail (Full HD Equivalent)",
                    0x020001: "Multi-Frame Image (Panorama)",
                    0x020002: "Multi-Frame Image: (Disparity)",
                    0x020003: "Multi-Frame Image: (Multi-Angle)",
                    0x030000: "Baseline MP Primary Image",
                }.get(mp_type, "Unknown")
                entries.append(
                    {
                        "Attribute": {
                            "DependentParentImageFlag": bool(attr & (1 << 31)),
                            "DependentChildImageFlag": bool(attr & (1 << 30)),
                            "RepresentativeImageFlag": bool(attr & (1 << 29)),
                            "Reserved": (attr & (3 << 27)) >> 27,
                            "ImageDataFormat": "JPEG",
                            "MPType": type_name,
                        },
                        "Size": size,
                        "DataOffset": offset,
                        "EntryNo1": dep1,
                        "EntryNo2": dep2,
                    }
                )
            mp[0xB002] = entries
        except (KeyError, struct.error, TypeError) as error:
            raise SyntaxError("malformed MP Index (bad MP Entry)") from error
        return mp

    def get_child_images(self) -> list[Image]:
        """
        Return embedded thumbnail or child images referenced in EXIF.

        Returns:
            Decoded child images, in the order referenced by the EXIF.

        Examples:
            ```python
            from blanket import Image

            image = Image.new("RGB", (8, 8))
            children = image.get_child_images()
            ```

        """
        exif = self.getexif()
        if exif.thumbnail is not None:
            child = open(BytesIO(exif.thumbnail))
            child.load()
            return [child]
        return []

    def getxmp(self, *, strip_namespaces: bool = True) -> dict[str, object]:
        """
        Parse XMP XML into nested dictionaries.

        Args:
            strip_namespaces: Strip namespace URIs from tag and attribute names.

        Returns:
            Nested XMP dictionaries. An image without XMP returns an empty dictionary.

        Raises:
            xml.etree.ElementTree.ParseError: The XMP packet cannot be parsed.

        Examples:
            ```python
            from blanket import Image

            image = Image.new("RGB", (8, 8))
            xmp = image.getxmp()
            ```

        """
        raw = self.info.get("xmp")
        if not isinstance(raw, bytes):
            return {}

        try:
            return _getxmp(raw, strip_namespaces)
        except ValueError as error:
            from xml.etree.ElementTree import ParseError

            raise ParseError(str(error)) from error

    def _repr_png_(self) -> bytes | None:
        """
        Return PNG encoded bytes for Jupyter rich display, or None if unavailable.

        Examples:
            ```python
            from blanket import Image

            image = Image.new("RGB", (8, 8), "white")
            png_bytes = image._repr_png_()
            ```

        """
        try:
            return self.encode("PNG", compress_level=1)
        except (OSError, ValueError):
            return None

    def _repr_jpeg_(self) -> bytes | None:
        """
        Return JPEG encoded bytes for Jupyter rich display, or None if unavailable.

        Examples:
            ```python
            from blanket import Image

            image = Image.new("RGB", (8, 8), "white")
            jpeg_bytes = image._repr_jpeg_()
            ```

        """
        try:
            return self.encode("JPEG")
        except (OSError, ValueError):
            return None

    def get_format_mimetype(self) -> str | None:
        """
        Return the detected format's MIME type, or None when unknown.

        Returns:
            A MIME type such as ``"image/png"``, or None.

        Examples:
            ```python
            from blanket import Image

            image = Image.new("RGB", (8, 8))
            mimetype = image.get_format_mimetype()
            ```

        """
        if self.format == "PNG" and self._control("loop") is not None:
            return "image/apng"
        return _MIME_TYPES.get(self.format or "")

    def _control(self, key: str, default: object = None) -> object:
        """Keep literal PNG text separate from typed image controls."""
        value = self.info.get(key, default)
        return default if isinstance(value, _PngText) else value

    def _metadata_value(self, key: str) -> object:
        """Resolve a metadata value, including cached EXIF edits and the XMP alias."""
        if key == "exif":
            raw = exif_source(self.info)
            if self._exif is not None and raw == self._exif_source:
                if self._exif or self._exif._hidden or self._exif.thumbnail is not None or any(self._exif._ifds.values()):
                    return self._exif.tobytes()
                return raw if isinstance(raw, _PngText) else b""
            return raw
        return self.info.get(key, self.info.get("XML:com.adobe.xmp") if key == "xmp" else None)

    def _metadata_info(self, memo: dict[int, object] | None = None) -> dict[object, object]:
        """Copy image metadata with any cached EXIF edits serialized."""
        source = self.info
        if memo is not None:
            info = deepcopy(source, memo)
        elif type(source) is dict:
            if not source and self._exif is None:
                return {}
            info = source.copy()
            for key, value in info.items():
                if isinstance(value, list):
                    info[key] = value.copy()
                elif isinstance(value, _PngText):
                    info[key] = deepcopy(value)
        else:
            info = {key: value.copy() if isinstance(value, list) else value for key, value in source.items()}
        if self._exif is not None and ((value := self._metadata_value("exif")) or exif_source(info) is not None):
            info["exif"] = value
        return info

    def _lut_transparency(self) -> list[int] | None:
        """Read a valid 8-bit grayscale or RGB color key for a lookup table."""
        if self.mode in ("L", "RGB") and (key := self._control("transparency")) is not None:
            with suppress(TypeError, ValueError):
                return _png_key_samples(self.mode, key, 255)
        return None

    def _set_lut_transparency(self, key: bytes | None) -> None:
        """Store a color key mapped by the same lookup as the pixels."""
        if key is not None:
            self.info["transparency"] = key[0] if self.mode == "L" else tuple(key)

    def getpixel(self, xy: tuple[int, int] | list[int]) -> int | tuple[int, ...]:
        """
        Return a pixel value, accepting negative coordinates as Pillow does.

        Args:
            xy: Pixel `(x, y)` coordinates. Negative coordinates count from the right or bottom.

        Returns:
            An integer for single-band modes, or a channel tuple.

        Examples:
            ```python
            from blanket import Image

            image = Image.new("RGB", (8, 8), (40, 100, 180))
            pixel = image.getpixel((0, 0))
            ```

        """
        if isinstance(xy, (tuple, list)) and len(xy) == 2 and isinstance(xy[0], int) and isinstance(xy[1], int):
            # Native access already validates the image and coordinates.
            return self._native.getpixel(xy if type(xy) is tuple else (xy[0], xy[1]))
        self._ensure_loaded()
        return self._native.getpixel(_pixel_coordinates(xy))

    def getpalette(self, rawmode: str | None = "RGB") -> list[int] | None:
        """
        Return interleaved palette entries, or None for non-palette images.

        Args:
            rawmode: Channel layout of the palette data, normally `RGB` or `RGBA`.

        Returns:
            Interleaved palette samples, or None when the image has no palette.

        Raises:
            ValueError: ``rawmode`` is unsupported.

        Examples:
            ```python
            from blanket import Image

            image = Image.new("RGB", (8, 8), (40, 100, 180))
            palette = image.quantize(colors=8).getpalette()
            ```

        """
        self._ensure_loaded()
        if self.palette is None:
            return None
        mode = self.palette.mode if rawmode is None else rawmode
        if mode not in ("RGB", "RGBA"):
            raise ValueError("unrecognized raw mode")
        data = self.palette.tobytes()
        return palette_channels(data, self.palette.mode, mode)

    def remap_palette(self, dest_map: Sequence[int], source_palette: bytes | bytearray | None = None) -> Image:
        """
        Return a P image whose palette follows ``dest_map``.

        The map lists old palette indices in their new order. Unlisted source
        indices become index zero, matching Pillow's remapping behavior.

        Args:
            dest_map: Old indices in the desired palette order.
            source_palette: Optional interleaved RGB or RGBA palette bytes.

        Returns:
            A new mode ``P`` image using the reordered palette.

        Raises:
            ValueError: The map or palette bytes are invalid.

        Examples:
            ```python
            from blanket import Image

            image = Image.new("P", (2, 1))
            image.putpalette([0, 0, 0, 255, 0, 0])
            swapped = image.remap_palette([1, 0])
            ```

        """
        self._ensure_loaded()
        if self.mode not in ("L", "P"):
            raise ValueError("illegal image mode")
        invalid = "dest_map must contain unique palette indices from 0 through 255"
        positions = dest_map if type(dest_map) in (bytes, bytearray, range) else [index(value) for value in dest_map]
        try:
            if len(positions) > 256:
                raise ValueError(invalid)
            indices = bytes(positions)
        except (ValueError, OverflowError):
            raise ValueError(invalid) from None
        if type(positions) is not range and len(set(indices)) != len(indices):
            raise ValueError(invalid)
        palette_mode = self.palette.mode if self.mode == "P" and self.palette is not None else "RGB"
        if source_palette is None:
            entries = self.palette.tobytes() if self.mode == "P" and self.palette is not None else _GRAY_PALETTE
        else:
            entries = bytes(source_palette)
            palette_mode = "RGBA" if len(entries) > 768 else "RGB"
        mapping, entries = palette_remap(entries, len(palette_mode), indices)
        result = Image(ops_remap_indices(self._native, mapping))
        result.putpalette(entries, palette_mode)
        result._info = self._metadata_info()
        background = self.info.get("background")
        if self.mode == "P" and isinstance(background, int):
            if 0 <= background < 256 and background in indices:
                result.info["background"] = mapping[background]
            else:
                result.info.pop("background", None)
        old_transparency = self._control("transparency")
        if isinstance(old_transparency, int):
            if 0 <= old_transparency < 256 and old_transparency in indices:
                result.info["transparency"] = mapping[old_transparency]
            else:
                result.info.pop("transparency", None)
        elif type(old_transparency) is bytes:
            result.info["transparency"] = indices.translate(old_transparency[:256].ljust(256, b"\xff"))
        elif isinstance(old_transparency, bytes):
            result.info["transparency"] = bytes(old_transparency[slot] if slot < len(old_transparency) else 255 for slot in indices)
        return result

    def putpixel(self, xy: tuple[int, int], value: float | tuple[int, ...]) -> None:
        """
        Write a pixel, accepting negative coordinates.

        Palette images accept numeric indices, not RGB color allocation.

        Args:
            xy: Pixel `(x, y)` coordinates. Negative coordinates count from the right or bottom.
            value: Pixel value or channel tuple.

        Raises:
            ValueError: The coordinate or pixel value is invalid.

        Examples:
            ```python
            from blanket import Image

            image = Image.new("RGB", (8, 8), (40, 100, 180))
            image.putpixel((0, 0), (255, 0, 0))
            ```

        """
        if self.mode == "P" and isinstance(value, tuple) and len(value) != 1:
            raise ValueError("palette putpixel requires an index")
        coordinates: tuple[int, ...] = xy
        if type(xy) is not tuple or len(xy) != 2 or type(xy[0]) is not int or type(xy[1]) is not int:
            coordinates = tuple(index(v) for v in xy)
        self._ensure_mutable()
        self._native.putpixel(coordinates, value)

    def getdata(self, band: int | None = None) -> list[int | float | tuple[int, ...]]:
        """
        Return a flat pixel snapshot, optionally selecting one band.

        Args:
            band: Zero-based channel index, or None for all channels.

        Returns:
            Pixel values in row-major order.

        Raises:
            ValueError: ``band`` is outside the image.

        Examples:
            ```python
            from blanket import Image

            image = Image.new("RGB", (8, 8), (40, 100, 180))
            pixels = image.getdata()
            ```

        """
        if band is None:
            return self._native.getdata()
        self._ensure_loaded()
        band = index(band)
        if not 0 <= band < len(self.getbands()):
            raise ValueError("band index out of range")
        return self._native.getbanddata(band, False)

    def get_flattened_data(self, band: int | None = None) -> tuple[int | float | tuple[int, ...], ...]:
        """
        Return an immutable flat pixel snapshot, as in recent Pillow versions.

        Args:
            band: Zero-based channel index, or None for all channels.

        Returns:
            Pixel values in row-major order.

        Raises:
            ValueError: ``band`` is outside the image.

        Examples:
            ```python
            from blanket import Image

            image = Image.new("RGB", (8, 8), (40, 100, 180))
            pixels = image.get_flattened_data()
            ```

        """
        if band is None:
            return self._native.get_flattened_data()
        self._ensure_loaded()
        band = index(band)
        if not 0 <= band < len(self.getbands()):
            raise ValueError("band index out of range")
        return self._native.getbanddata(band, True)

    def putdata(self, data: Sequence[int | float | tuple[int | float, ...]], scale: float = 1.0, offset: float = 0.0) -> None:
        """
        Write pixels in row order.

        Args:
            data: Pixel values in row order. Short input leaves remaining pixels unchanged.
            scale: Multiplier for single-band data and float color channels.
            offset: Offset added after multiplying the affected samples.

        Examples:
            ```python
            from blanket import Image

            image = Image.new("RGB", (8, 8), (40, 100, 180))
            image.putdata([(255, 0, 0)] * 64)
            ```

        """
        self._ensure_mutable()
        self._native.putdata(data, scale, offset)

    def getcolors(self, maxcolors: int = 256) -> list[tuple[int, int | float | tuple[int, ...]]] | None:
        """
        Return unordered (count, pixel) pairs, or None above maxcolors.

        Args:
            maxcolors: Maximum number of distinct colors to return; exceeding it returns None.

        Returns:
            ``(count, pixel)`` pairs, or None when more than ``maxcolors`` colors are present.

        Examples:
            ```python
            from blanket import Image

            image = Image.new("RGB", (8, 8), (40, 100, 180))
            counts = image.getcolors(maxcolors=256)
            ```

        """
        return self._native.getcolors(max(0, index(maxcolors)))

    def putpalette(self, data: Sequence[int] | bytes | ImagePalette, rawmode: str = "RGB") -> None:
        """
        Attach an RGB or RGBA palette to an L, P, or PA image.

        Args:
        data: Interleaved palette entries or an ImagePalette object.
        rawmode: Channel layout of the palette data, normally `RGB` or `RGBA`.

        Raises:
                ValueError: The image mode or palette data is unsupported.

        Examples:
                ```python
                from blanket import Image

                image = Image.new("RGB", (8, 8), (40, 100, 180))
                image = Image.new("P", (8, 8))
                image.putpalette([0, 0, 0, 255, 0, 0])
                ```

        """
        from .ImagePalette import ImagePalette

        self._ensure_loaded()
        if self.mode not in ("L", "P", "PA"):
            raise ValueError("illegal image mode")
        if isinstance(data, ImagePalette) and data.rawmode is None:
            palette = data.copy()
        else:
            if isinstance(data, ImagePalette):
                rawmode, data = data.getdata()
            entries = bytes(data)
            if rawmode in ("BGR", "RGB;L"):
                if len(entries) % 3 or len(entries) > 768:
                    raise ValueError("invalid RGB palette length")
                entries = palette_decode("RGB", rawmode, entries)
                rawmode = "RGB"
            palette = ImagePalette(rawmode, entries)
        self._native.set_palette(palette.mode, palette.tobytes())
        self.palette = palette
        self._bands = _BANDS["PA" if self.mode == "PA" else "P"]

    def quantize(self, colors: int = 256, method: int | None = None, kmeans: int = 0, palette: Image | None = None, dither: int = Dither.FLOYDSTEINBERG) -> Image:
        """
        Return an indexed P image using a generated or supplied palette.

        MEDIANCUT, MAXCOVERAGE, and FASTOCTREE run in the native backend.
        LIBIMAGEQUANT is unavailable in this build. Generated palette ordering
        and color choices may differ from Pillow's implementations.
        Indexed sources convert through RGB or RGBA, depending on whether they
        carry transparency. RGBA quantizes directly.

        Args:
            colors: Maximum palette size, from 1 through 256.
            method: Quantizer from `Image.Quantize`; defaults to FASTOCTREE for RGBA or transparent indexed input and MEDIANCUT otherwise.
            kmeans: Number of k-means refinement iterations for supported quantizers.
            palette: Optional indexed image supplying the destination palette.
            dither: Dithering mode from `Image.Dither`.

        Returns:
            A new mode ``P`` image.

        Raises:
            ValueError: The color count, method, or source mode is unsupported.

        Examples:
            ```python
            from blanket import Image

            image = Image.new("RGB", (8, 8), (40, 100, 180))
            result = image.quantize(colors=8)
            ```

        """
        self._ensure_loaded()
        indexed_alpha = self.mode == "P" and self.has_transparency_data
        rgba = self.mode == "RGBA" or indexed_alpha
        method = (Quantize.FASTOCTREE if rgba else Quantize.MEDIANCUT) if method is None else index(method)
        if rgba and method not in (2, 3):
            raise ValueError("Fast Octree (method == 2) and libimagequant (method == 3) are the only valid methods for quantizing RGBA images")
        if palette is not None:
            if type(palette) is Image:
                palette._ensure_loaded()
            else:
                palette.load()
            if palette.mode != "P":
                raise ValueError("bad mode for palette image")
            if self.mode not in ("RGB", "L"):
                raise ValueError("only RGB or L mode images can be quantized to a palette")
            if type(palette) is not Image:
                palette._sync_palette()
            # Pillow ignores the generated-palette options on this path.
            colors, method, kmeans = 256, 0, 0
        else:
            colors, kmeans = index(colors), index(kmeans)
            if not 1 <= colors <= 256:
                raise ValueError("bad number of colors")
            if kmeans < 0:
                raise ValueError("kmeans must not be negative")
            if method not in range(4):
                raise ValueError("quantization error")
        source = self.convert("RGBA" if indexed_alpha else "RGB") if self.mode == "P" else self
        result = Image(_native_quantize(source._native, colors, method, kmeans, None if palette is None else palette._native, index(dither)))
        result._info = source._metadata_info()
        if rgba:
            result.info.pop("transparency", None)
        elif self.mode == "RGB" or (self.mode == "L" and palette is None):
            self._conversion_transparency(result, allocate_palette_entry=palette is not None)
        return result

    def tobytes(self, encoder_name: str = "raw", *args: object) -> bytes:
        """
        Return packed pixels.

        Mode `1` uses row-packed bits. `I` is little-endian int32, `F` is
        little-endian float32, and `I;16B` is big-endian uint16. Other
        high-depth samples use little-endian uint16.

        Args:
            encoder_name: Only `raw` is supported.
            args: Raw mode, byte stride (0 means packed), and orientation (1 or -1).
                Supports the image mode, 8-bit RGB as BGR/BGRX, and RGBA as BGRA; padding is zero-filled.

        Returns:
            Packed pixel bytes.

        Raises:
            ValueError: The encoder or raw arguments are unsupported.

        Examples:
            ```python
            from blanket import Image

            image = Image.new("RGB", (8, 8), (40, 100, 180))
            pixels = image.tobytes()
            ```

        """
        native = self._native
        if not args and encoder_name == "raw":
            return image_tobytes(native)
        return image_tobytes(native, *_raw_args(self.mode, encoder_name, args))

    def to_numpy(self, *, layout: str = "HWC", normalize: bool = True, mean: Sequence[float] | None = None, std: Sequence[float] | None = None, dtype: str = "float32") -> np.ndarray:
        """
        Export an independent, writable, contiguous floating-point NumPy array.

        Fuse layout conversion, normalization, and ``(x - mean) / std`` in
        Rust. Layout is HWC, CHW, or HW (single-band only); HWC and CHW keep
        a channel axis even for single-band images. Unsigned samples are
        divided by their depth's maximum when normalize is true. Mode 1
        becomes 0/1 when normalized, otherwise 0/255; signed I and float
        samples keep their original units.
        Float nonfinite values propagate. Mean and std, when supplied, must
        each have one finite float32 value per band; std must be positive.
        Palette images export indices, and other modes retain their bands
        without color conversion or alpha unpremultiplication.

        NumPy is imported on demand. The array retains its output buffer
        after image mutation, frame navigation, or close.

        Args:
            layout: Output axis order, HWC by default.
            normalize: Scale unsigned samples to 0..1 before standardization.
            mean: Per-band means, defaulting to zero.
            std: Per-band positive standard deviations, defaulting to one.
            dtype: float32 (default) or float16. Half precision converts at the
                boundary after float32 processing; image storage stays float32.

        Returns:
            A contiguous floating-point array. The caller owns it.

        Raises:
            ValueError: The layout, dtype, mean, or standard deviation is invalid.
            ImportError: NumPy is not installed.

        Examples:
            ```python
            image = Image.new("RGB", (8, 8), (40, 100, 180))
            array = image.to_numpy(layout="CHW", mean=(0.5, 0.5, 0.5))
            ```

        """
        import numpy as np

        self._ensure_loaded()
        native = self._native
        data = tensor_export(native, layout, normalize, mean, std, dtype)
        return np.frombuffer(data, dtype=dtype).reshape(self._tensor_shape(native, layout))

    def to_torch(self, *, layout: str = "CHW", normalize: bool = True, mean: Sequence[float] | None = None, std: Sequence[float] | None = None) -> Tensor:
        """
        Export an independent, writable, contiguous CPU float32 tensor.

        Use the normalization, band, and standardization rules of to_numpy.
        The default layout is CHW. PyTorch is imported on demand; NumPy is
        not required. The tensor retains its output buffer after the image
        changes or closes. Move the returned tensor explicitly for GPU use.

        Args:
            layout: Output axis order, CHW by default.
            normalize: Scale unsigned samples to 0..1 before standardization.
            mean: Per-band means, defaulting to zero.
            std: Per-band positive standard deviations, defaulting to one.

        Returns:
            A contiguous float32 CPU tensor. The caller owns it.

        Raises:
            ValueError: The layout, mean, or standard deviation is invalid.
            ImportError: PyTorch is not installed.

        Examples:
            ```python
            image = Image.new("RGB", (8, 8), (40, 100, 180))
            tensor = image.to_torch(mean=(0.5, 0.5, 0.5), std=(0.25, 0.25, 0.25))
            ```

        """
        import torch

        self._ensure_loaded()
        native = self._native
        data = tensor_export(native, layout, normalize, mean, std)
        shape = self._tensor_shape(native, layout)
        if not data:
            return torch.empty(shape, dtype=torch.float32, device="cpu")
        return torch.frombuffer(data, dtype=torch.float32).reshape(shape)

    @staticmethod
    def _tensor_shape(native: _Image, layout: str) -> tuple[int, ...]:
        width, height = native.size
        channels = getmodebands(native.mode)
        if layout == "HW":
            return height, width
        if layout == "CHW":
            return channels, height, width
        return height, width, channels

    def frombytes(self, data: object, decoder_name: str = "raw", *args: object) -> None:
        """
        Replace pixels from a raw buffer while retaining image metadata.

        Args:
            data: Buffer or byte sequence containing packed pixel values.
            decoder_name: Decoder name, default is "raw".
            args: Additional decoder arguments such as rawmode and stride.

        Raises:
            TypeError: ``data`` is not a buffer.
            ValueError: The decoder or buffer does not match this image.

        Examples:
            ```python
            from blanket import Image

            image = Image.new("RGB", (2, 2))
            image.frombytes(bytes([255, 0, 0]) * 4)
            ```

        """
        self._ensure_loaded()
        replacement = frombytes(self.mode, self.size, data, decoder_name, *args, bit_depth=self.bit_depth)
        self._sync_palette()
        if self.readonly:
            replacement._native._copy_palette(self._native)
            self._native = replacement._native
        else:
            self._native._replace_pixels(replacement._native)
        self.readonly = 0

    def tobitmap(self, name: str = "image") -> bytes:
        """
        Return a mode ``1`` image as X11 bitmap source bytes.

        Args:
            name: ASCII prefix for the bitmap width, height, and data names.

        Returns:
            X11 bitmap source text encoded as bytes.

        Raises:
            ValueError: The image is not mode 1, or ``name`` is not a valid identifier.

        Examples:
            ```python
            from blanket import Image

            image = Image.new("1", (8, 8))
            bitmap = image.tobitmap("icon")
            ```

        """
        self._ensure_loaded()
        if self.mode != "1":
            raise ValueError("not a bitmap")
        name.encode("ascii")
        return ops_xbm(self._native, name)

    def effect_spread(self, distance: int) -> Image:
        """
        Return an image with pixels randomly sampled from nearby positions.

        With `BLANKET_DETERMINISTIC=1`, each call uses the same seed.

        Args:
            distance: Maximum horizontal and vertical sample displacement.

        Returns:
            A new image of the same mode and size.

        Examples:
            ```python
            from blanket import Image

            image = Image.new("RGB", (8, 8), "navy")
            spread = image.effect_spread(2)
            ```

        """
        self._ensure_loaded()
        result = Image(ops_spread(self._native, index(distance)))
        result._info = self._metadata_info()
        return result

    def filter(self, filter: Filter | type[Filter]) -> Image:
        """
        Return a filtered image, accepting a filter instance or class.

        Args:
            filter: Filter instance or filter class from `ImageFilter`.

        Returns:
            A new filtered image.

        Raises:
            TypeError: ``filter`` is not a filter instance or class.
            ValueError: The filter rejects this image.

        Examples:
            ```python
            from blanket import Image

            image = Image.new("RGB", (8, 8), (40, 100, 180))
            from blanket import ImageFilter

            result = image.filter(ImageFilter.GaussianBlur(radius=2))
            ```

        """
        self._ensure_loaded()
        operation = filter() if callable(filter) else filter
        apply_filter = getattr(operation, "filter", None)
        if not callable(apply_filter):
            raise TypeError("filter argument should be ImageFilter.Filter instance or class")
        neighborhood_filter = isinstance(operation, (RankFilter, ModeFilter)) and getattr(operation.filter, "__func__", None) in (RankFilter.filter, ModeFilter.filter)
        if self.mode in ("L", "I;16", "I;16L", "I;16B", "I;16N") or isinstance(operation, MultibandFilter) or neighborhood_filter:
            result = Image(apply_filter(self._native))
            result._info = self._metadata_info()
            return result
        bands = [apply_filter(band._native) for band in self.split()]
        result = Image(filter_merge(self.mode, bands))
        result._info = self._metadata_info()
        return result

    def paste(self, im: Image | str | int | tuple[int, ...], box: Image | tuple[int, ...] | None = None, mask: Image | None = None) -> None:
        """
        Paste pixels or a color, optionally interpolating through an L/RGBA mask.

        High-depth images retain sample precision. Masks can be 8-bit or match
        the image depth. Numeric fills use sample units; CSS colors scale to
        the sample range. Source images must have the same sample depth.

        Args:
            im: Source image or fill color.
            box: Destination origin or rectangle, or a mask image as the second positional argument.
            mask: Optional L or RGBA mask selecting source pixels.

        Raises:
            TypeError: The source or box has the wrong type.
            ValueError: The source, box, or mask is incompatible with this image.

        Examples:
            ```python
            from blanket import Image

            image = Image.new("RGB", (8, 8), (40, 100, 180))
            image.paste("red", (0, 0, 4, 4))
            ```

        """
        if isinstance(box, Image):
            if mask is not None:
                raise ValueError("If using second argument as mask, third argument must be None")
            mask, box = box, None
        box = (0, 0) if box is None else tuple(index(v) for v in box)
        if len(box) == 2:
            size = im.size if isinstance(im, Image) else mask.size if isinstance(mask, Image) else None
            if size is None:
                raise ValueError("cannot determine region size; use 4-item box")
            box += (box[0] + size[0], box[1] + size[1])
        if len(box) != 4:
            raise TypeError("box must be a 2- or 4-item sequence")
        size = (box[2] - box[0], box[3] - box[1])
        if min(size) < 0:
            raise ValueError("invalid paste region")
        self._sync_palette()
        fill_size = None
        if isinstance(im, Image):
            im._ensure_loaded()
            if im.size != size:
                raise ValueError("images do not match")
            depth = self.bit_depth if self.bit_depth > 8 and self.mode in ("L", "RGB", "RGBA") else None
            source = im if im.mode == self.mode else im.convert(self.mode, bit_depth=depth)
        else:
            if self.mode == "P" and isinstance(im, (str, tuple)) and not (isinstance(im, tuple) and len(im) == 1):
                raise TypeError("color must be int or single-element tuple")
            if mask is not None and self.bit_depth == 8:
                fill_size = size
            source_size = (1, 1) if mask is None or fill_size is not None else size
            if self.bit_depth > 8 and self.mode in ("L", "RGB", "RGBA"):
                color = color_pixel(im, self.mode, self.bit_depth)
                raw = b"".join(value.to_bytes(2, "little") for value in color)
                source = Image(image_new(self.mode, source_size, raw, self.bit_depth))
            else:
                source = new(self.mode, source_size, im)
            if mask is None:
                self._ensure_mutable()
                image_fill(self._native, source._native, box[:2], size)
                return
        # Each mapped operand creates a full snapshot on native access.
        pixels = None if source is self else source._native
        coverage = None if mask is None or mask is self or mask is source else mask._native
        self._ensure_mutable()
        destination = self._native
        if pixels is None or pixels is destination:
            pixels = destination.copy()
        if mask is source:
            coverage = pixels
        elif mask is self or coverage is destination:
            coverage = destination.copy()
        image_paste(destination, pixels, box[:2], coverage, not isinstance(im, Image), fill_size)

    def alpha_composite(self, im: Image, dest: tuple[int, int] = (0, 0), source: tuple[int, ...] = (0, 0), *, linear_light: bool = False, transfer: str = "srgb", blend_mode: str = "normal") -> None:
        """
        Composite an RGBA source region onto this image in place.

        Args:
            im: RGBA source image.
            dest: Destination `(x, y)` position.
            source: Source `(x, y)` origin or `(left, top, right, bottom)` region.
            linear_light: Decode the selected transfer before source-over blending.
            transfer: "srgb" or "linear"; applies when linear_light is true.
            blend_mode: Source-over blend function. See :func:`alpha_composite`.

        Raises:
            ValueError: The source region, destination, or transfer is invalid.

        Examples:
            ```python
            from blanket import Image

            image = Image.new("RGB", (8, 8), (40, 100, 180))
            image = image.convert("RGBA")
            overlay = Image.new("RGBA", (4, 4), (255, 0, 0, 128))
            image.alpha_composite(overlay, dest=(2, 2))
            ```

        """
        if not isinstance(source, (list, tuple)) or len(source) not in (2, 4):
            raise ValueError("Source must be a sequence of length 2 or 4")
        if not isinstance(dest, (list, tuple)) or len(dest) != 2:
            raise ValueError("Destination must be a sequence of length 2")
        if transfer not in ("srgb", "linear"):
            raise ValueError("transfer must be 'srgb' or 'linear'")
        source = tuple(index(v) for v in source)
        dest = (index(dest[0]), index(dest[1]))
        if min(source) < 0:
            raise ValueError("Source must be non-negative")
        region = source + im.size if len(source) == 2 else source
        overlay = im if region == (0, 0, *im.size) else im.crop((region[0], region[1], region[2], region[3]))
        box = (*dest, dest[0] + overlay.width, dest[1] + overlay.height)
        full_image = box == (0, 0, *self.size)
        if linear_light or self.mode == "RGBA;F" or blend_mode != "normal":
            if full_image and not self.readonly:
                self._ensure_loaded()
                native = self._native
                result = ops_color_composite(native, overlay._native, linear_light and transfer == "srgb", blend_mode)
                native._replace_pixels(result)
            else:
                background = self.crop(box)
                self.paste(alpha_composite(background, overlay, linear_light=linear_light, transfer=transfer, blend_mode=blend_mode), box)
            return
        if full_image or (self.mode == overlay.mode == "RGBA" and self.bit_depth == overlay.bit_depth == 8 and -(1 << 63) < dest[0] < (1 << 63) and -(1 << 63) < dest[1] < (1 << 63)):
            pixels = None if overlay is self else overlay._native
            self._ensure_mutable()
            destination = self._native
            if pixels is None or pixels is destination:
                pixels = destination.copy()
            image_alpha_composite_inplace(destination, pixels, None if full_image else dest)
            return
        self.paste(alpha_composite(self.crop(box), overlay), box)

    def putalpha(self, alpha: Image | int) -> None:
        """
        Replace alpha in place, promoting 1/L, P, and RGB to LA, PA, and RGBA.

        LA, PA, and RGBA retain their color channels. La/RGBa and RGBX convert
        to straight alpha before replacement. High-depth alpha
        replacement requires RGB or RGBA.

        Args:
            alpha: L image matching the image size, or a constant in the image's sample range. High-depth images accept matching-depth or scaled 8-bit alpha images.

        Raises:
            ValueError: The image has no alpha channel, or ``alpha`` does not match.

        Examples:
            ```python
            from blanket import Image

            image = Image.new("RGB", (8, 8), (40, 100, 180))
            image.putalpha(128)
            ```

        """
        if self.mode not in ("1", "L", "LA", "La", "P", "PA", "RGB", "RGBA", "RGBa", "RGBX"):
            raise ValueError("image has wrong mode")
        if isinstance(alpha, Image):
            band = alpha.convert("L") if alpha.mode == "1" else alpha
        else:
            value = max(0, min((1 << self.bit_depth) - 1, index(alpha)))
            self._ensure_mutable()
            image_putalpha_constant(self._native, value)
            self.readonly = 0
            self._bands = _BANDS[self.mode]
            self.info.pop("transparency", None)
            return
        if band.mode != "L" or band.size != self.size:
            raise ValueError("illegal image mode or size for alpha")
        if band is self:
            band = band.copy()
        self._ensure_mutable()
        image_putalpha(self._native, band._native)
        self.readonly = 0
        self._bands = _BANDS[self.mode]
        self.info.pop("transparency", None)

    def split(self) -> tuple[Image, ...]:
        """
        Return independent single-band images in channel order.

        Returns:
            One image per band, in channel order.

        Examples:
            ```python
            from blanket import Image

            image = Image.new("RGB", (8, 8), (40, 100, 180))
            red, green, blue = image.split()
            ```

        """
        if self.mode in ("1", "P", "I", "F", "I;16", "I;16L", "I;16B", "I;16N"):
            return (self.copy(),)
        bands = tuple(Image(native) for native in ops_split(self._native))
        if bands:
            first = bands[0]
            first._info = self._metadata_info()
            if len(bands) > 1:
                first._info.pop("transparency", None)
            for band in bands[1:]:
                band._info = first._metadata_info()
        return bands

    def getbands(self) -> tuple[str, ...]:
        """
        Return channel names in pixel order.

        Returns:
            Band names such as ``("R", "G", "B")``.

        Examples:
            ```python
            from blanket import Image

            image = Image.new("RGB", (8, 8), (40, 100, 180))
            bands = image.getbands()
            ```

        """
        return self._bands

    def getchannel(self, channel: int | str) -> Image:
        """
        Return an independent image for a channel name or index.

        Args:
            channel: Channel name, such as `R`, or zero-based channel index.

        Returns:
            A single-band image.

        Raises:
            ValueError: ``channel`` is not a band of this image.

        Examples:
            ```python
            from blanket import Image

            image = Image.new("RGB", (8, 8), (40, 100, 180))
            red = image.getchannel("R")
            ```

        """
        self._ensure_loaded()
        channel = self._channel_index(channel)
        if self.mode in ("1", "P", "I", "F", "I;16", "I;16L", "I;16B", "I;16N"):
            if type(self) is not Image:
                return self.copy()
            result = Image(self._native.copy())
        else:
            result = Image(self._native.getchannel(channel))
        result._info = self._metadata_info()
        if len(self.getbands()) > 1:
            result.info.pop("transparency", None)
        return result

    def _channel_index(self, channel: SupportsIndex | str) -> int:
        """Resolve a band name or validate a zero-based band index."""
        if isinstance(channel, str):
            try:
                return self.getbands().index(channel)
            except ValueError as error:
                raise ValueError(f'The image has no channel "{channel}"') from error
        channel = index(channel)
        if not 0 <= channel < len(self.getbands()):
            raise ValueError("band index out of range")
        return channel

    def histogram(self, mask: Image | None = None, extrema: tuple[float, float] | None = None) -> list[int]:
        """
        Return 256 bins per band; extrema controls I and F binning.

        Args:
            mask: Optional 1 or L mask; pixels with a zero mask value are excluded.
            extrema: Optional I/F lower and upper bounds; ignored for 8-bit modes.

        Returns:
            Concatenated bin counts, one range per band.

        Raises:
            ValueError: The mask or bounds are invalid.

        Examples:
            ```python
            from blanket import Image

            image = Image.new("RGB", (8, 8), (40, 100, 180))
            counts = image.histogram()
            ```

        """
        self._ensure_loaded()
        wide = self.mode in ("I", "F")
        if mask is not None:
            if mask is not self:
                mask._ensure_loaded()
            if wide:
                raise ValueError("image has wrong mode")
            if mask.mode not in ("1", "L"):
                raise ValueError("bad transparency mask")
        if wide:
            return wide_histogram(self._native, None, extrema)
        return ops_histogram(*_native_with_mask(self, mask))

    def getextrema(self) -> tuple[int | float, int | float] | tuple[tuple[int | float, int | float], ...] | None:
        """
        Return the minimum and maximum sample value of each band.

        Returns:
            One ``(minimum, maximum)`` pair, or a tuple of pairs for multiband images. None when the image is empty.

        Examples:
            ```python
            from blanket import Image

            image = Image.new("RGB", (8, 8), (40, 100, 180))
            extrema = image.getextrema()
            ```

        """
        if self.mode in ("RGB;F", "RGBA;F"):
            ranges = self._native.getextrema_float()
            return tuple(ranges) if ranges else None
        if self.mode in ("I", "F", "I;16", "I;16L", "I;16B", "I;16N"):
            return self._native.getextrema_scalar()
        ranges = self._native.getextrema()
        if not ranges:
            return None
        if len(ranges) == 1:
            return ranges[0]
        return tuple(ranges)

    def getbbox(self, *, alpha_only: bool = True) -> tuple[int, int, int, int] | None:
        """
        Return the nonzero bounding box, using alpha for LA, PA, and RGBA by default.

        Args:
            alpha_only: For LA, La, PA, RGBA, and RGBa images, inspect only alpha when true; otherwise inspect all channels.

        Returns:
            ``(left, top, right, bottom)`` of nonzero content, or None when every inspected sample is zero.

        Examples:
            ```python
            from blanket import Image

            image = Image.new("RGB", (8, 8), (40, 100, 180))
            box = image.getbbox()
            ```

        """
        return self._native.getbbox(alpha_only)

    def point(self, lut: Sequence[float] | Callable[[int], float], mode: str | None = None) -> Image:
        """
        Map 8-bit channels through a table or a function evaluated 256 times.

        Mode `F` accepts a callable applied to each floating-point sample.

        Args:
            lut: 256 entries per input channel, a callable evaluated for each 8-bit value, or a per-sample callable for mode `F`.
            mode: Optional output mode; must match the input mode.

        Returns:
            A new image with the lookup or function applied.

        Raises:
            ValueError: The lookup length or output mode is invalid.

        Examples:
            ```python
            from blanket import Image

            image = Image.new("RGB", (8, 8), (40, 100, 180))
            result = image.point(lambda value: 255 - value)
            ```

        """
        self._ensure_loaded()
        if mode is not None and mode != self.mode:
            raise ValueError("point mode conversion is not supported")
        if self.mode == "F":
            if not callable(lut):
                raise ValueError("point operation not supported for this mode")
            result = Image(self._native.point_float(lut))
            result._info = self._metadata_info()
            return result
        if callable(lut):
            values = [lut(i) for i in range(256)]
            expected = 256
        else:
            values = bytes(lut) if type(lut) is bytes or type(lut) is bytearray else tuple(lut)
            expected = 256 * len(self.getbands())
        if len(values) != expected:
            raise ValueError("wrong number of lut entries")
        operation = ops_apply_tone_table if isinstance(values, bytes) else ops_point
        native, key = operation(self._native, values, self._lut_transparency())
        result = Image(native)
        result._info = self._metadata_info()
        result._set_lut_transparency(key)
        return result

    def thumbnail(self, size: tuple[float, float], resample: int = Resampling.BICUBIC, reducing_gap: float | None = 2.0) -> None:
        """
        Shrink in place to fit size, preserving aspect ratio without upscaling.

        Before loading pixels, request native reduced decoding for unopened
        JPEG and still WebP rasters. Other formats and loaded images use full
        decoding followed by resizing. Set reducing_gap=None to disable
        decoder reduction. Decoded pixels can differ from full-size resizing.

        Args:
            size: Output `(width, height)` in pixels.
            resample: Resampling filter from `Image.Resampling`; supported filters depend on the operation.
            reducing_gap: Optional pre-reduction optimization threshold; must be at least 1.0.

        Raises:
            ValueError: ``size`` or ``reducing_gap`` is invalid.

        Examples:
            ```python
            from blanket import Image

            image = Image.new("RGB", (8, 8), (40, 100, 180))
            image.thumbnail((4, 4))
            ```

        """
        self._check_open()
        target = ops_thumbnail_size(self.size, size)
        if target is None:
            return
        if resample not in range(8):
            raise ValueError(f"Unknown resampling filter ({resample})")
        if reducing_gap is not None and (not math.isfinite(reducing_gap) or reducing_gap < 1.0):
            raise ValueError("reducing_gap must be finite and 1.0 or greater")
        box = None
        if reducing_gap is not None:
            requested = (max(1, int(min(self.width, size[0] * reducing_gap))), max(1, int(min(self.height, size[1] * reducing_gap))))
            drafted = self.draft(None, requested)
            if drafted is not None:
                box = drafted[1]
        resized = self.resize(target, resample, box=box, reducing_gap=reducing_gap)
        self._native = resized._native
        self.readonly = 0
        self.palette = resized.palette

    def reduce(self, factor: int | tuple[int, int], box: tuple[int, int, int, int] | None = None) -> Image:
        """
        Average integer blocks, rounding the output dimensions up.

        factor can specify horizontal and vertical factors separately.
        box selects a nonempty source rectangle within the image.
        Indexed `P` images are unsupported.

        Args:
            factor: Positive integer reduction factor, or separate `(x, y)` factors.
            box: Optional source `(left, top, right, bottom)` rectangle.

        Returns:
            A new image reduced by ``factor``.

        Raises:
            TypeError: ``factor`` has the wrong type.
            ValueError: ``factor`` or ``box`` is invalid.

        Examples:
            ```python
            from blanket import Image

            image = Image.new("RGB", (8, 8), (40, 100, 180))
            result = image.reduce(2)
            ```

        """
        self._ensure_loaded()
        factor = factor if isinstance(factor, (list, tuple)) else (factor, factor)
        factors = tuple(index(value) for value in factor)
        if len(factors) != 2:
            raise TypeError("factor must contain two integers")
        factor = (factors[0], factors[1])
        if min(factor) < 1:
            raise ValueError("scale must be > 0")
        bounds = (0, 0, self.width, self.height) if box is None else tuple(index(v) for v in box)
        if len(bounds) != 4:
            raise TypeError("box must contain four integers")
        box = (bounds[0], bounds[1], bounds[2], bounds[3])
        if factor == (1, 1) and box == (0, 0, self.width, self.height):
            return self.crop()
        if self.mode == "P":
            raise ValueError("image has wrong mode")
        if box[0] < 0 or box[1] < 0 or box[2] > self.width or box[3] > self.height:
            raise ValueError("box must be within the image")
        if box[2] <= box[0] or box[3] <= box[1]:
            raise ValueError("box can't be empty")
        result = Image(ops_reduce(self._native, factor, box))
        result._info = self._metadata_info()
        return result

    def entropy(self, mask: Image | None = None, extrema: tuple[float, float] | None = None) -> float:
        """
        Return Shannon entropy over all channel histogram bins.

        An L mask selects pixels with nonzero values. Each channel uses 256
        bins. Extrema controls binning for high-bit-depth and wide scalar
        images; it is ignored for 8-bit modes.

        Args:
            mask: Optional L mask; pixels with a zero mask value are excluded.
            extrema: Optional lower and upper sample values for wide images.

        Returns:
            The Shannon entropy of the selected samples.

        Examples:
            ```python
            from blanket import Image

            image = Image.new("RGB", (8, 8), (40, 100, 180))
            entropy = image.entropy()
            ```

        """
        self._ensure_loaded()
        if mask is not None and mask is not self:
            mask._ensure_loaded()
        return ops_entropy(*_native_with_mask(self, mask), extrema)

    def transpose(self, method: int) -> Image:
        """
        Return a flipped or right-angle rotated copy using ``Transpose``.

        Args:
            method: Flip or right-angle rotation from `Image.Transpose`.

        Returns:
            A new image. Quarter turns swap width and height.

        Raises:
            ValueError: ``method`` is not a supported transpose.

        Examples:
            ```python
            from blanket import Image

            image = Image.new("RGB", (8, 8), (40, 100, 180))
            result = image.transpose(Image.Transpose.ROTATE_90)
            ```

        """
        method = index(method)
        if method not in range(7):
            raise ValueError("No such transpose operation")
        self._ensure_loaded()
        result = Image(ops_transpose(self._native, (2, 4, 8, 3, 6, 5, 7)[method]))
        result._info = self._metadata_info()
        return result

    def transform(
        self, size: tuple[int, int], method: int | ImageTransformHandler | SupportsGetData, data: Sequence[object] | None = None, resample: int = Resampling.NEAREST, fill: int = 1, fillcolor: str | int | tuple[int, ...] | None = None
    ) -> Image:
        """
        Map source pixels to a new canvas using a ``Transform`` method.

        AFFINE and PERSPECTIVE use inverse mapping coefficients. EXTENT takes
        a source rectangle. QUAD takes NW, SW, SE, NE source corners; MESH
        takes (destination rectangle, source quad) pairs in drawing order.
        Supports NEAREST, BILINEAR and BICUBIC, plus optional fillcolor.

        Args:
            size: Output `(width, height)` in pixels.
            method: Method from `Image.Transform`, a getdata() object, or an ImageTransformHandler.
            data: Coefficients, source rectangle, quadrilateral, or mesh for the selected transform.
            resample: Resampling filter from `Image.Resampling`; supported filters depend on the operation.
            fill: Pillow-compatible fill flag.
            fillcolor: Color for pixels outside the source image.

        Returns:
            A new transformed image.

        Raises:
            TypeError: The method or data has the wrong type.
            ValueError: The size, method, or coefficients are invalid.

        Examples:
            ```python
            from blanket import Image

            image = Image.new("RGB", (8, 8), (40, 100, 180))
            result = image.transform((8, 8), Image.Transform.AFFINE, (1, 0, 1, 0, 1, 0))
            ```

        """
        if isinstance(method, ImageTransformHandler):
            return method.transform(size, self, resample=resample, fill=fill)
        if hasattr(method, "getdata"):
            method, data = cast("SupportsGetData", method).getdata()
        if data is None:
            raise ValueError("missing method data")
        if method not in Transform:
            raise ValueError("unknown transformation method")
        if resample not in (0, 2, 3):
            raise ValueError("transform supports NEAREST, BILINEAR and BICUBIC")
        if self.mode in ("1", "P", "PA"):
            resample = Resampling.NEAREST
        dimensions = tuple(index(v) for v in size)
        if len(dimensions) != 2:
            raise TypeError("size must contain two integers")
        size = (dimensions[0], dimensions[1])
        if min(size) < 0:
            raise ValueError("width and height must be >= 0")
        self._ensure_loaded()
        color = list(struct.pack("<f", 0.0 if fillcolor is None else float(cast("FloatInput", fillcolor)))) if self.mode == "F" else color_pixel(fillcolor, self.mode)

        def coordinates(values: Sequence[object], count: int) -> tuple[float, ...]:
            """Validate and convert the expected number of finite float coordinates."""
            converted = tuple(float(cast("FloatInput", v)) for v in values[:count])
            if len(converted) != count or not all(math.isfinite(v) for v in converted):
                raise ValueError(f"transform requires {count} finite coordinates")
            return converted

        if method in (Transform.AFFINE, Transform.EXTENT):
            if method == Transform.EXTENT:
                left, top, right, bottom = coordinates(data, 4)
                matrix = ((right - left) / max(1, size[0]), 0, left, 0, (bottom - top) / max(1, size[1]), top)
            else:
                matrix = coordinates(data, 6)
            native = ops_affine(self._native, size, matrix, resample, color, isinstance(fillcolor, str))
        else:
            if method == Transform.MESH:
                mesh = []
                for box, quad in cast("Sequence[tuple[Sequence[int], Sequence[object]]]", data):
                    bounds = tuple(index(v) for v in box)
                    if len(bounds) != 4:
                        raise ValueError("mesh boxes require four coordinates")
                    mesh.append((bounds, coordinates(quad, 8)))
            else:
                mesh = [((0, 0, *size), coordinates(data, 8))]
            native = ops_warp(self._native, size, mesh, (resample, method == Transform.PERSPECTIVE), color if fillcolor is not None else None, isinstance(fillcolor, str))
        result = Image(native)
        result._info = self._metadata_info()
        return result

    def crop(self, box: tuple[float, float, float, float] | None = None) -> Image:
        """
        Return the rectangular region defined by ``box``.

        Coordinates are ``(left, upper, right, lower)``. Areas outside the
        source image are padded with zero-valued pixels, as in Pillow.

        Args:
            box: `(left, top, right, bottom)` rectangle, or None to copy the image; outside pixels are zero-filled.

        Returns:
            A new image containing the selected region.

        Raises:
            ValueError: ``box`` does not contain four coordinates.

        Examples:
            ```python
            from blanket import Image

            image = Image.new("RGB", (8, 8), (40, 100, 180))
            result = image.crop((1, 1, 7, 7))
            ```

        """
        if box is None:
            self._ensure_loaded()
            native = ops_transpose(self._native, 1)
        else:
            if box[2] < box[0]:
                raise ValueError("Coordinate 'right' is less than 'left'")
            if box[3] < box[1]:
                raise ValueError("Coordinate 'lower' is less than 'upper'")
            self._ensure_loaded()
            left, upper, right, lower = box
            if type(left) is not int or type(upper) is not int or type(right) is not int or type(lower) is not int:
                left, upper, right, lower = round(left), round(upper), round(right), round(lower)
            native = ops_canvas(self._native, (right - left, lower - upper), (-left, -upper), [0] * (len(self._bands) * (4 if self.mode in ("F", "RGB;F", "RGBA;F") else 1)))
        result = Image(native)
        result._info = self._metadata_info()
        return result

    def resize(
        self,
        size: tuple[int, int],
        resample: int | None = None,
        box: tuple[float, float, float, float] | None = None,
        reducing_gap: float | None = None,
        *,
        linear_light: bool = False,
        transfer: str = "srgb",
        premultiply_alpha: bool = True,
        progress: ProgressCallback | None = None,
        show_progress: bool = False,
    ) -> Image:
        """
        Return a resized copy, using BICUBIC unless a filter is specified.

        ``box`` selects a source rectangle within the image. ``reducing_gap``
        optionally enables integer reduction before filtering (at least 1.0).
        Wide samples use direct filtering at their original precision.

        Args:
            size: Output `(width, height)` in pixels.
            resample: Filter from `Image.Resampling`; None selects BICUBIC, or NEAREST for indexed images.
            box: Optional floating-point source rectangle.
            reducing_gap: Optional pre-reduction optimization threshold; must be at least 1.0.
            linear_light: Decode the selected transfer before filtering RGB/RGBA.
            transfer: "srgb" or "linear"; applies when linear_light is true.
            premultiply_alpha: Filter premultiplied color; applies to float or linear-light resizing.
            progress: Callback at row-tile boundaries, as in decode(). The
                result uses the pixels and metadata selected before the callback.
            show_progress: Show resize checkpoints when tqdm is installed.

        Returns:
            A new image of the requested size.

        Raises:
            TypeError: ``size`` or ``resample`` has the wrong type.
            ValueError: The size, box, filter, or transfer is invalid.

        Examples:
            ```python
            from blanket import Image

            image = Image.new("RGB", (8, 8), (40, 100, 180))
            result = image.resize((16, 16), Image.Resampling.LANCZOS)
            ```

        """
        validate_progress(progress, show_progress=show_progress)
        method = Resampling.BICUBIC if resample is None else resample
        if method not in range(8):
            raise ValueError(f"Unknown resampling filter ({method})")
        if self.mode in ("1", "P", "PA"):
            method = Resampling.NEAREST
        if reducing_gap is not None and reducing_gap < 1.0:
            raise ValueError("reducing_gap must be 1.0 or greater")
        if type(size) is not tuple or len(size) != 2 or type(size[0]) is not int or type(size[1]) is not int:
            dimensions = tuple(index(value) for value in size)
            if len(dimensions) != 2:
                raise TypeError("size must contain two integers")
            size = (dimensions[0], dimensions[1])
        if size[0] <= 0 or size[1] <= 0:
            raise ValueError("height and width must be > 0")
        if box is None:
            box = (0, 0, *self.size)
        else:
            box = tuple(box)
            if len(box) != 4:
                raise TypeError(f"argument 3 must be sequence of length 4, not {len(box)}")
            if not all(math.isfinite(value) for value in box):
                raise ValueError("invalid resize box")
            if box[0] < 0 or box[1] < 0:
                raise ValueError("box offset can't be negative")
            if box[2] < box[0] or box[3] < box[1]:
                raise ValueError("box can't be empty")
            width, height = self.size
            if box[2] > width or box[3] > height:
                raise ValueError("box can't exceed original image size")
        if transfer not in ("srgb", "linear"):
            raise ValueError("transfer must be 'srgb' or 'linear'")
        self._ensure_loaded()
        with progress_display(progress, show_progress=show_progress, description="Resizing") as report:
            source = self if report is None else self.copy()
            if not linear_light and source.mode not in ("RGB;F", "RGBA;F") and box[0] == int(box[0]) and box[1] == int(box[1]) and (box[2] - box[0], box[3] - box[1]) == size:
                _checkpoint(report, 0)
                if type(source) is Image and box == (0, 0, *source.size):
                    result = source if report is not None and type(self) is Image else source.copy()
                else:
                    crop_box = (int(box[0]), int(box[1]), int(box[2]), int(box[3]))
                    if method != Resampling.NEAREST and source.mode in ("LA", "RGBA") and source.bit_depth == 8 and box != (0, 0, *source.size):
                        result = source.crop(crop_box).convert("La" if source.mode == "LA" else "RGBa").convert(source.mode)
                    else:
                        result = source.crop(crop_box)
                _checkpoint(report, 1)
                return result
            native = source._native
            if linear_light or source.mode in ("RGB;F", "RGBA;F"):
                native = ops_color_resize(native, size, method, box, linear_light and transfer == "srgb", premultiply_alpha, report)
            else:
                native = ops_resize(native, size, method, box, reducing_gap, report)
        result = Image(native)
        result._info = source._metadata_info()
        return result

    def remap(self, coordinates: Image, resample: int = Resampling.NEAREST, *, border: str = "constant", fillcolor: float | Sequence[float] = 0, premultiply_alpha: bool = True) -> Image:
        """
        Sample through a reusable RGB;F coordinate map.

        Red stores source x, green stores source y, and blue is ignored.
        Pixel centers are (x + 0.5, y + 0.5); map dimensions set output size.
        Support L/LA/RGB/RGBA, their available 10/12/16-bit depths, I;16
        variants, and F/RGB;F/RGBA;F. Convert other modes explicitly.
        Nonfinite coordinates always use fillcolor. Nearest copies samples
        exactly. Interpolation rounds integer samples and saturates to depth;
        floats retain their range. Preserve current-frame metadata and leave
        the source and map unchanged.

        Args:
            coordinates: Reusable RGB;F image of source coordinates.
            resample: NEAREST, BILINEAR, or BICUBIC (Catmull-Rom).
            border: "constant" fills missing taps, "clamp" repeats edge pixels,
                "reflect" mirrors with repeated edge pixels, or "wrap" tiles.
            fillcolor: Finite scalar or one value per channel, in native sample
                units (0..255 for 8-bit, 0..1023 for 10-bit, and so on).
            premultiply_alpha: Interpolate straight alpha colors in premultiplied
                form; False samples channels independently. Nearest ignores this.

        Returns:
            A new image sampled through ``coordinates``.

        Raises:
            TypeError: ``coordinates`` is not an image.
            ValueError: The coordinate mode, border, or fill color is invalid.

        Examples:
            ```python
            from blanket import Image

            image = Image.new("RGB", (8, 8), (40, 100, 180))
            coordinates = image.lens_map(k1=0.1)
            result = image.remap(coordinates, Image.Resampling.BILINEAR, border="clamp")
            ```

        """
        return self._remap(coordinates, resample, border, fillcolor, premultiply_alpha)

    def _remap(
        self, coordinates: Image, resample: int, border: str, fillcolor: float | Sequence[float], premultiply_alpha: bool, calibration: tuple[tuple[float, float], tuple[float, float], tuple[float, float], tuple[float, float]] | None = None
    ) -> Image:
        if not isinstance(coordinates, Image):
            raise TypeError("coordinates must be a Blanket Image")
        if resample not in (Resampling.NEAREST, Resampling.BILINEAR, Resampling.BICUBIC):
            raise ValueError("remap supports NEAREST, BILINEAR, and BICUBIC")
        if not isinstance(border, str) or border not in {"constant", "clamp", "reflect", "wrap"}:
            raise ValueError("border must be constant, clamp, reflect, or wrap")
        if not isinstance(premultiply_alpha, bool):
            raise TypeError("premultiply_alpha must be a boolean")
        if isinstance(fillcolor, (str, bytes, bytearray)):
            raise TypeError("fillcolor must be a number or sequence of numbers")
        self._ensure_loaded()
        coordinates._ensure_loaded()
        channels = len(self.getbands())
        fill = [float(fillcolor)] * channels if isinstance(fillcolor, (int, float)) else [float(value) for value in fillcolor]
        result = Image(ops_remap(self._native, coordinates._native, resample, border, fill, premultiply_alpha, calibration))
        result._info = self._metadata_info()
        return result

    def polar_map(self, size: tuple[int, int] | None = None, *, center: tuple[float, float] | None = None, radius: float | None = None, scaling: str = "linear") -> Image:
        """
        Build a reusable RGB;F map from polar output to Cartesian source.

        Columns represent radius and rows represent angle. At output (x, y),
        t=(x+0.5)/width and theta=2*pi*(y+0.5)/height. Linear scaling uses
        r=radius*t; log scaling uses r=expm1(t*log1p(radius)), retaining the
        origin and concentrating samples near it. Source coordinates are
        (cx+r*cos(theta), cy+r*sin(theta)). Angles increase clockwise from
        the right in image coordinates. Neither angular endpoint is repeated.
        Coordinates use the same pixel-center convention as remap and are
        stored as float32; overflow uses remap's nonfinite fill behavior.
        Reuse maps across frames or images with the same source geometry.

        Args:
            size: Positive (radial samples, angular samples); defaults to source size.
            center: Finite source center; defaults to (width/2, height/2).
            radius: Finite positive outer radius in pixels; defaults to min(source size)/2.
            scaling: "linear" for polar or "log" for log-polar spacing.

        Returns:
            An ``RGB;F`` coordinate image for ``remap``.

        Raises:
            ValueError: The size, center, radius, or scaling is invalid.

        Examples:
            ```python
            coordinates = image.polar_map((256, 360), scaling="log")
            result = image.remap(coordinates, Image.Resampling.BILINEAR, border="reflect")
            ```

        """
        self._check_open()
        if not self.width or not self.height:
            raise ValueError("polar maps require positive source dimensions")
        if size is None:
            size = self.size
        if center is None:
            center = (self.width / 2, self.height / 2)
        if radius is None:
            radius = min(self.size) / 2
        return Image(ops_polar_map(size, center, radius, scaling))

    def polar(
        self,
        size: tuple[int, int] | None = None,
        resample: int = Resampling.BILINEAR,
        *,
        center: tuple[float, float] | None = None,
        radius: float | None = None,
        scaling: str = "linear",
        border: str = "constant",
        fillcolor: float | Sequence[float] = 0,
        premultiply_alpha: bool = True,
    ) -> Image:
        """
        Resample into polar coordinates using polar_map followed by remap.

        Preserve mode, sample depth, and current-frame metadata. See polar_map
        for radial spacing, angular orientation, and pixel-center conventions;
        see remap for supported modes, interpolation, and border behavior.

        Args:
            size: Positive (radial samples, angular samples); defaults to source size.
            resample: NEAREST, BILINEAR (default), or BICUBIC.
            center: Finite source center; defaults to (width/2, height/2).
            radius: Finite positive outer radius; defaults to min(source size)/2.
            scaling: "linear" or "log" radial spacing.
            border: "constant", "clamp", "reflect", or "wrap".
            fillcolor: Finite scalar or per-channel samples for constant borders.
            premultiply_alpha: Interpolate straight alpha colors in premultiplied form.

        Returns:
            A new image in polar coordinates.

        Raises:
            ValueError: The size, center, or scaling is invalid.

        Examples:
            ```python
            result = image.polar((256, 360), scaling="log", border="clamp")
            ```

        """
        coordinates = self.polar_map(size, center=center, radius=radius, scaling=scaling)
        try:
            return self.remap(coordinates, resample, border=border, fillcolor=fillcolor, premultiply_alpha=premultiply_alpha)
        finally:
            coordinates.close()

    def lens_map(self, *, k1: float = 0, k2: float = 0, k3: float = 0, center: tuple[float, float] | None = None, focal: tuple[float, float] | None = None) -> Image:
        """
        Build a reusable radial lens correction map for this image size.

        For each destination pixel center, let u=(x-cx)/fx, v=(y-cy)/fy,
        r2=u*u+v*v, and s=1+k1*r2+k2*r2*r2+k3*r2*r2*r2. Sample the source
        at (cx+fx*u*s, cy+fy*v*s). This maps an undistorted output grid into
        the distorted source using its calibrated radial coefficients; it does
        not estimate calibration or numerically invert a distortion model.
        Zero coefficients give an identity map. Map coordinates are float32;
        overflow becomes nonfinite and remap uses fillcolor for those pixels.
        Reuse the map across frames or images with the same source geometry,
        including via ImageGpu after explicitly uploading it.

        Args:
            k1: First radial coefficient. Positive values sample farther from
                the center toward the edges; negative values sample inward.
            k2: Second radial coefficient.
            k3: Third radial coefficient.
            center: Optical center in pixel coordinates; defaults to (width/2, height/2).
            focal: Positive (fx, fy) normalization lengths in pixels; both default
                to max(width, height)/2. All parameters must be finite.

        Returns:
            An ``RGB;F`` coordinate image for ``remap``.

        Raises:
            ValueError: A coefficient, center, or focal length is not finite.

        Examples:
            ```python
            from blanket import Image

            image = Image.new("RGB", (8, 8), (40, 100, 180))
            coordinates = image.lens_map(k1=-0.1, k2=0.01)
            result = image.remap(coordinates)
            ```

        """
        self._check_open()
        center, focal = self._lens_geometry(center, focal)
        return Image(ops_lens_map(self.size, (k1, k2, k3), center, focal))

    def _lens_geometry(self, center: tuple[float, float] | None, focal: tuple[float, float] | None) -> tuple[tuple[float, float], tuple[float, float]]:
        if center is None:
            center = (self.width / 2, self.height / 2)
        if focal is None:
            radius = max(self.size) / 2
            focal = (radius, radius)
        return center, focal

    def lens_correct(
        self,
        *,
        k1: float = 0,
        k2: float = 0,
        k3: float = 0,
        center: tuple[float, float] | None = None,
        focal: tuple[float, float] | None = None,
        chromatic: tuple[float, float] = (1.0, 1.0),
        vignetting: tuple[float, float] = (0.0, 0.0),
        resample: int = Resampling.BILINEAR,
        border: str = "constant",
        fillcolor: float | Sequence[float] = 0,
        premultiply_alpha: bool = True,
    ) -> Image:
        """
        Correct radial distortion, lateral color shifts, and radial falloff.

        Use the destination-to-source direction described by `lens_map`.
        For RGB images, green uses that map directly while red and blue
        scale the mapped displacement about the optical center. Alpha
        follows the unscaled map.

        Args:
            k1: Finite coefficient of the squared normalized radius.
            k2: Finite coefficient of the fourth power of the radius.
            k3: Finite coefficient of the sixth power of the radius.
            center: Optical center `(cx, cy)` in pixel coordinates.
                `None` uses `(width / 2, height / 2)`.
            focal: Finite positive `(fx, fy)` normalization lengths in
                pixels. `None` uses `max(width, height) / 2` on both axes.
            chromatic: Finite positive `(red_scale, blue_scale)` relative
                to green. `(1, 1)` gives every band the same geometry.
                Use `ImageFilter.estimate_chromatic_aberration` to fit the
                scales from measured RGB edge correspondences.
            vignetting: `(v1, v2)` for the relative response
                `1 + v1*r² + v2*r⁴` at the normalized source radius.
                Divide each source tap's color by that response before
                interpolation. The response must remain finite and
                positive. Use the same center and focal lengths as the fit
                from `ImageFilter.estimate_vignetting`.
            resample: `Resampling.NEAREST`, `BILINEAR` (default), or
                Catmull-Rom `BICUBIC`.
            border: Extend with a `"constant"` fill, `"clamp"` to the
                nearest source pixel, `"reflect"` with repeated edge
                pixels, or `"wrap"` across the opposite edge.
            fillcolor: Finite scalar or per-channel values in native
                sample units for out-of-bounds taps with a constant border.
            premultiply_alpha: Interpolate straight-alpha colors in
                premultiplied form. `False` interpolates each band
                independently.

        Returns:
            A corrected image with the source size, mode, sample depth, and
            current-frame metadata. Supported modes match `remap`.

        Raises:
            TypeError: An argument has an unsupported type.
            ValueError: The source mode or dimensions, geometry, calibration,
                resampling method, border, or fill values are invalid.

        Examples:
            ```python
            from blanket import Image

            image = Image.new("RGB", (8, 8), (40, 100, 180))
            result = image.lens_correct(k1=-0.1, chromatic=(1.01, 0.99), vignetting=(-0.12, 0.02), border="clamp")
            ```

        """
        coordinates = self.lens_map(k1=k1, k2=k2, k3=k3, center=center, focal=focal)
        try:
            if chromatic != (1.0, 1.0) or vignetting != (0.0, 0.0):
                center, focal = self._lens_geometry(center, focal)
                return self._remap(coordinates, resample, border, fillcolor, premultiply_alpha, (center, focal, chromatic, vignetting))
            return self.remap(coordinates, resample, border=border, fillcolor=fillcolor, premultiply_alpha=premultiply_alpha)
        finally:
            coordinates.close()

    def seam_carve(self, size: tuple[int, int], *, progress: ProgressCallback | None = None, show_progress: bool = False) -> Image:
        """
        Return a content-aware resized copy by removing or inserting seams.

        Support 8-bit L/LA/RGB/RGBA and 10/12/16-bit L/RGB/RGBA. Retarget
        width first, then height, using minimum-energy connected seams and
        recomputing gradients after each removal. Energy includes visible
        (premultiplied) color and alpha edges. Equal-cost paths prefer straight
        steps and the leftmost endpoint. Enlargement duplicates distinct seams
        in batches without interpolating samples. Large changes can distort
        subjects; this operation does not perform semantic object detection.

        Operate on the current frame, preserving mode, depth, and metadata.
        The source is unchanged. Both source and target dimensions must be positive.

        Args:
            size: Output (width, height) in integer pixels.
            progress: Callback between row tiles and seams, as in decode(). The
                result uses the pixels and metadata selected before the callback.
            show_progress: Show seam-carving checkpoints when tqdm is installed.

        Returns:
            A new image of the requested size.

        Raises:
            TypeError: ``size`` or a progress option has the wrong type.
            ValueError: A dimension is not positive.

        Examples:
            ```python
            from blanket import Image

            image = Image.new("RGB", (12, 8), (40, 100, 180))
            result = image.seam_carve((9, 8))
            ```

        """
        validate_progress(progress, show_progress=show_progress)
        dimensions = tuple(index(value) for value in size)
        if len(dimensions) != 2:
            raise TypeError("size must contain two integers")
        if min(dimensions) <= 0:
            raise ValueError("height and width must be > 0")
        self._ensure_loaded()
        with progress_display(progress, show_progress=show_progress, description="Seam carving") as report:
            source = self if report is None else self.copy()
            result = Image(ops_seam_carve(source._native, (dimensions[0], dimensions[1]), report))
        result._info = source._metadata_info()
        return result

    def rotate(self, angle: float, resample: int = Resampling.NEAREST, expand: bool = False, center: tuple[float, float] | None = None, translate: tuple[float, float] | None = None, fillcolor: str | int | tuple[int, ...] | None = None) -> Image:
        """
        Return a copy rotated counterclockwise by an angle in degrees.

        Supports NEAREST (default), BILINEAR, and BICUBIC. The default center
        is the image midpoint; translate shifts the result after rotation.
        expand enlarges the canvas assuming the default center and no translation.
        fillcolor colors pixels outside the source image.

        Args:
            angle: Counterclockwise angle in degrees.
            resample: NEAREST, BILINEAR, or BICUBIC from `Image.Resampling`.
            expand: Expand the output canvas to contain the rotated image.
            center: Rotation center in pixel coordinates, or None for the image center.
            translate: Optional `(x, y)` translation after rotation.
            fillcolor: Color for pixels outside the source image.

        Returns:
            A new rotated image.

        Raises:
            ValueError: The angle, resampling filter, center, translation, or fill color is invalid.

        Examples:
            ```python
            from blanket import Image

            image = Image.new("RGB", (8, 8), (40, 100, 180))
            result = image.rotate(30, expand=True)
            ```

        """
        angle %= 360.0
        if not math.isfinite(angle):
            raise ValueError("angle must be finite")
        self._ensure_loaded()
        orientation = None
        if not (center or translate):
            if angle in (0, 180):
                orientation = 1 if angle == 0 else 3
            elif angle in (90, 270) and (expand or self.width == self.height):
                orientation = 8 if angle == 90 else 6
        if orientation is not None:
            result = Image(ops_transpose(self._native, orientation))
        else:
            if resample not in (Resampling.NEAREST, Resampling.BILINEAR, Resampling.BICUBIC):
                raise ValueError("rotate supports NEAREST, BILINEAR and BICUBIC")
            if self.mode in ("1", "P", "PA"):
                resample = Resampling.NEAREST
            size, matrix = ops_rotation_geometry(self.size, angle, expand, center, translate)
            fill = list(struct.pack("<f", 0.0 if fillcolor is None else float(cast("FloatInput", fillcolor)))) if self.mode == "F" else color_pixel(fillcolor, self.mode)
            result = Image(ops_affine(self._native, size, matrix, resample, fill, isinstance(fillcolor, str)))
        result._info = self._metadata_info()
        return result

    def to_pillow(self) -> object:
        """
        Return an equivalent Pillow image for interoperability.

        High-bit-depth `L`/`RGB`/`RGBA` images must be converted to 8 bits first.
        `I`, `F`, and `I;16` variants transfer at their native sample width.

        Returns:
            A Pillow image of the current frame.

        Raises:
            ImportError: Pillow is not installed.
            ValueError: The mode cannot be represented by Pillow.

        Examples:
            ```python
            from blanket import Image

            image = Image.new("RGB", (8, 8), (40, 100, 180))
            pillow_image = image.to_pillow()
            ```

        """
        if self.bit_depth != 8 and self.mode not in ("I", "F", "I;16", "I;16L", "I;16B", "I;16N"):
            raise ValueError("to_pillow requires 8-bit pixels; use convert(..., bit_depth=8) explicitly")

        try:
            from PIL import Image as PillowImage
        except ImportError as error:
            raise ImportError("Pillow is required for to_pillow(); install pyblanket[test] or Pillow") from error
        mode, size = self.mode, self.size
        if type(self) is Image and mode not in ("1", "LAB") and "tobytes" not in vars(self):
            with image_buffer_view(self._native) as pixels:
                result = PillowImage.frombytes(mode, size, pixels)
        else:
            result = PillowImage.frombytes(mode, size, self.tobytes())
        if self.palette is not None:
            result.putpalette(self.palette.tobytes(), self.palette.mode)
        cast("dict[object, object]", result.info).update(self._metadata_info())
        return result

    @overload
    def save(self, fp: FilePath | Writable, format: str | None = None, *, progress: ProgressCallback | None = None, compressor: None = None, **options: object) -> None: ...

    @overload
    def save(self, fp: FilePath | Writable, format: str | None = None, *, progress: ProgressCallback | None = None, compressor: LosslessImageCompressor | LossyImageCompressor | None, **options: object) -> CompressionReport | None: ...

    def save(self, fp: FilePath | Writable, format: str | None = None, *, progress: ProgressCallback | None = None, **options: object) -> CompressionReport | None:
        """
        Save in a supported raster format or PDF; see the formats guide.

        La and RGBa require explicit conversion before saving. RGBX writes
        JPEG (discarding X); other formats require conversion first.
        HSV cannot be saved. `F` and `LAB` write TIFF. `RGB;F` and `RGBA;F`
        write TIFF or OpenEXR. OpenEXR defaults to 32-bit FLOAT samples
        and accepts ``exr_sample_type="half"`` for 16-bit HALF samples.
        `YCbCr` writes JPEG only. CMYK writes JPEG, TIFF, or PDF.
        Integer modes convert to `L` for encoding.

        For TIFF, set ``big_tiff=True`` to use 64-bit offsets and
        ``tile_size=(width, height)`` to write tiles instead of strips. Tile
        dimensions must be positive multiples of 16, with at most 64 MiB of
        uncompressed samples per tile. The default layout is classic TIFF
        with strips.
        Set ``predictor="horizontal"`` for integer samples or
        ``predictor="floating_point"`` for float samples with
        ``compression="tiff_lzw"`` or ``"tiff_adobe_deflate"``.
        The default predictor is ``"none"``. Numeric values 1, 2, and 3
        select none, horizontal, and floating-point prediction, respectively.
        JPEG compression requires strips, no predictor, and 8-bit L or RGB.

        PDF accepts a finite positive scalar ``dpi`` (default 72), which sets
        page size in inches without resampling pixels and applies to every page.

        With ``save_all=True``, GIF and APNG accept ``optimize_frames=True``
        to reduce frame rectangles while preserving playback and timing.
        Set ``shared_palette`` to a color count from 1 through 256 to use one
        palette across 8-bit frames. Partial alpha requires ``alpha_threshold``
        from 1 through 255. Alpha values below the threshold become transparent.

        Pass a ``LosslessImageCompressor`` or ``LossyImageCompressor`` to
        ``compressor`` to optimize this save.
        Omitting it (or passing None) uses the normal encoder settings.
        Binary streams must return written byte counts from ``write()``;
        streams that make no progress raise ``BlockingIOError``.

        Args:
            fp: Filename, path-like object, or binary stream.
            format: Output format name; inferred from the filename when omitted.
            progress: Callback between compressor candidates, as in decode(). Requires a compressor.
            options: Format-specific encoder options and optional ``compressor``; see the formats guide.

        Returns:
            A compression report if the compressor was configured with ``return_report=True``, otherwise None.

        Raises:
            TypeError: ``fp`` or an option has the wrong type.
            ValueError: The format or an option is unsupported.
            OSError: The destination cannot be written.

        Examples:
            ```python
            from blanket import Image

            image = Image.new("RGB", (8, 8), (40, 100, 180))
            from io import BytesIO

            output = BytesIO()
            image.save(output, format="PNG")
            ```

            ```python
            from blanket import Image

            image = Image.new("RGB", (257, 193), (40, 100, 180))
            image.save("scan.tif", big_tiff=True, tile_size=(128, 64), compression="tiff_lzw", predictor="horizontal")
            ```

        """
        if fp is None:
            raise TypeError("fp must be a path or binary stream")
        _, report = self._save(fp, format, progress=progress, **options)
        return report

    @overload
    def encode(self, format: str, *, progress: ProgressCallback | None = None, compressor: None = None, **options: object) -> bytes: ...

    @overload
    def encode(self, format: str, *, progress: ProgressCallback | None = None, compressor: LosslessImageCompressor | LossyImageCompressor | None, **options: object) -> bytes | tuple[bytes, CompressionReport]: ...

    def encode(self, format: str, *, progress: ProgressCallback | None = None, **options: object) -> bytes | tuple[bytes, CompressionReport]:
        """
        Return encoded image bytes using the same options as save().

        TIFF accepts ``big_tiff``, ``tile_size``, and ``predictor`` as in save().

        SVG traces the raster into vector paths. ``svg_mode`` selects pixel,
        polygon, or spline fitting (default); ``svg_color_precision`` (1..8,
        default 6) and ``svg_filter_speckle`` (default 4) control detail.
        Alpha below ``svg_alpha_threshold`` (default 128) is omitted; retained
        pixels become opaque. Original SVG geometry is not retained.
        ``LosslessImageCompressor`` removes formatting whitespace from the generated SVG.

        Args:
            format: Output format name, such as PNG, JPEG, or WEBP.
            progress: Callback between compressor candidates, as in save().
            options: Save options, including metadata, compressors, and sequences.

        Returns:
            Encoded image bytes, or a pair of bytes and the compression report
            if the compressor was configured with ``return_report=True``.

        Raises:
            TypeError: ``format`` or an option has the wrong type.
            ValueError: The format or an option is unsupported.

        Examples:
            ```python
            from blanket import Image

            data = Image.new("RGB", (8, 6), "red").encode("WEBP", quality=85)
            ```

        """
        if not isinstance(format, str):
            raise TypeError("format must be a string")
        encoded, report = self._save(None, format, progress=progress, **options)
        data = cast("bytes", encoded)
        return data if report is None else (data, report)

    def _save(self, fp: FilePath | Writable | None, format: str | None, *, progress: ProgressCallback | None = None, **options: object) -> tuple[bytes | None, CompressionReport | None]:
        """Share validation and encoding between byte, stream, and file outputs."""
        compressor = options.pop("compressor", None)
        if compressor is not None and not isinstance(compressor, (LosslessImageCompressor, LossyImageCompressor)):
            raise TypeError("compressor must be a LosslessImageCompressor, LossyImageCompressor, or None")
        validate_progress(progress)
        if progress is not None and compressor is None:
            raise ValueError("progress requires a compressor")
        output_format = _output_format(fp, format)
        if output_format == "SVG" and isinstance(compressor, LossyImageCompressor):
            raise ValueError("compression optimization is not supported for SVG tracing")
        if output_format == "JPEG" and (self.width == 0 or self.height == 0):
            raise ValueError("cannot write empty image as JPEG")
        if {"save_all", "append_images", "duration", "loop", "disposal", "blend", "default_image", "optimize_frames", "shared_palette", "alpha_threshold"} & options.keys():
            from ._sequence import save_sequence

            encoded = save_sequence(self, fp, output_format, options, compressor)
            if encoded is not None:
                return (encoded if fp is None else None), None
        if output_format == "GIF":
            source = self
            if self.mode in ("1", "L", "RGB") and self._control("transparency") is not None:
                source = self.convert("RGBA")
            if source.mode in ("RGB", "RGBA"):
                return source.quantize()._save(fp, output_format, compressor=compressor, progress=progress, **options)
        if self.mode == "LAB":
            if output_format != "TIFF":
                raise UnsupportedCodecError(f"cannot write mode LAB as {output_format}", format=output_format, operation="encode")
            if compressor is not None:
                raise ValueError("compression optimization is not supported for LAB images")
        if self.mode in ("CMYK", "YCbCr"):
            allowed = ("JPEG", "TIFF", "PDF") if self.mode == "CMYK" else ("JPEG",)
            if output_format not in allowed:
                raise UnsupportedCodecError(f"cannot write mode {self.mode} as {output_format}", format=output_format, operation="encode")
            if self.mode == "CMYK" and compressor is not None:
                raise ValueError("compression optimization is not supported for CMYK images")
        if self.mode in ("La", "RGBa") or (self.mode == "RGBX" and output_format != "JPEG"):
            raise UnsupportedCodecError(f"cannot write mode {self.mode} as {output_format}; convert to LA, RGBA, or RGB first", format=output_format, operation="encode")
        if self.mode == "HSV":
            raise UnsupportedCodecError(f"cannot write mode HSV as {output_format}", format=output_format, operation="encode")
        if self.mode == "F":
            if output_format != "TIFF":
                raise UnsupportedCodecError(f"cannot write mode F as {output_format}", format=output_format, operation="encode")
            if compressor is not None:
                raise ValueError("compression optimization is not supported for F images")
        if self.mode in ("I", "I;16", "I;16L", "I;16B", "I;16N"):
            if self.mode == "I":
                depth = 16 if output_format in ("PNG", "TIFF", "JXL", "JPEG2000", "PPM", "PAM") else 8
                return self.convert("L", bit_depth=depth)._save(fp, output_format, compressor=compressor, progress=progress, **options)
            if output_format not in ("PNG", "TIFF", "JXL", "JPEG2000", "PPM", "PAM"):
                return self.convert("L")._save(fp, output_format, compressor=compressor, progress=progress, **options)
            return self.convert("L", bit_depth=16)._save(fp, output_format, compressor=compressor, progress=progress, **options)
        self._sync_palette()
        native = self._native
        if output_format in _EXPAND_TRANSPARENCY_FORMATS and self.mode in ("1", "L", "P", "RGB") and self._control("transparency") is not None and not (output_format == "TIFF" and options.get("compression") == "jpeg"):
            native = self.convert("RGBA")._native
        if self.mode == "RGBX" and output_format == "JPEG":
            native = image_convert(native, "RGB")
        if output_format in ("PNG", "GIF") and self.mode == "P":
            transparency = options.pop("transparency", self._control("transparency"))
            if isinstance(transparency, (int, bytes)):
                native = native.copy()
                if isinstance(transparency, int):
                    native.set_palette_alpha(index=transparency)
                else:
                    native.set_palette_alpha(alpha=transparency)
        png_key = None
        if output_format == "PNG" and self.mode in ("1", "L", "RGB"):
            explicit_key = "transparency" in options
            color_key = options.pop("transparency", self._control("transparency"))
            if color_key is not None:
                try:
                    png_key = _png_color_key(self.mode, color_key, self.bit_depth)
                except (TypeError, ValueError):
                    if explicit_key:
                        raise
        if type(self) is Image and not options and compressor is None and png_key is None and not self.info and self._exif is None:
            output = None if fp is None or hasattr(fp, "write") else os.fspath(cast("FilePath", fp))
            encoded, report = _encode(native, output_format, 75 if output_format == "JPEG" else 90, 6, False, 7, output=output)
        else:
            metadata = save_metadata(self, output_format, options, strip=compressor is not None)
            if png_key is not None and not any(chunk[0] == b"tRNS" for chunk in metadata[3]):
                metadata[3].append((b"tRNS", png_key, False))
            values = _save_options(output_format, options, self)
            has_metadata = any(metadata)
            output = None if fp is None or hasattr(fp, "write") else os.fspath(cast("FilePath", fp))
            with progress_display(progress, show_progress=compressor is not None and compressor._show_progress, description="Compressing") as checkpoint:
                encoded, report = _encode(
                    native,
                    output_format,
                    **values,
                    # PNG candidates can change sample values or the color type, invalidating the key.
                    compressor=None if compressor is None or png_key is not None else compressor._native,
                    target_size=None if compressor is None else compressor.target_size,
                    output=output,
                    icc_profile=metadata[2],
                    metadata_exif=metadata[0],
                    metadata_xmp=metadata[1],
                    attach_metadata=has_metadata,
                    metadata_chunks=metadata[3],
                    progress=checkpoint,
                    return_report=compressor is not None and compressor.return_report,
                )
        if fp is None:
            return encoded, report
        if hasattr(fp, "write"):
            write_all(cast("Writable", fp), encoded)
        return None, report

    def __enter__(self) -> Self:
        """
        Return the open image for use in a context manager.

        Examples:
            ```python
            from blanket import Image

            with Image.new("RGB", (8, 8), (40, 100, 180)) as image:
                print(image.size)
            ```

        """
        self._check_open()
        return self

    def __exit__(self, *exc_info: object) -> None:
        """
        Leave the context manager, retaining the decoded image pixels.

        Args:
            *exc_info: Exception type, value, and traceback supplied by the context manager.

        Examples:
            ```python
            from blanket import Image

            with Image.new("RGB", (8, 8), (40, 100, 180)) as image:
                result = image.copy()
            ```

        """

    def __repr__(self) -> str:
        """
        Return a representation containing the image mode and dimensions.

        Examples:
            ```python
            from blanket import Image

            image = Image.new("RGB", (8, 8), (40, 100, 180))
            print(repr(image))
            ```

        """
        return f"<blanket.Image.Image image mode={self.mode} size={self.width}x{self.height}>"

    def __eq__(self, other: object) -> bool:
        """
        Check equality of mode, size, bit depth, info, palette, and pixel bytes.

        Args:
            other: Object to compare against.

        Examples:
            ```python
            from blanket import Image

            a = Image.new("RGB", (4, 4), "black")
            b = Image.new("RGB", (4, 4), "black")
            print(a == b)
            ```

        """
        if not isinstance(other, Image) or type(self) is not type(other):
            return False
        if not (self.mode == other.mode and self.size == other.size and self.bit_depth == other.bit_depth and self.info == other.info and self.getpalette("RGBA") == other.getpalette("RGBA")):
            return False
        first, second = _native_pair(self, other)
        return first.pixels_equal(second)


def _native_pair(left: Image, right: Image) -> tuple[_Image, _Image]:
    """Read a repeated mapped operand only once per operation."""
    first = left._native
    return first, first if left is right else right._native


def _native_with_mask(image: Image, mask: Image | None) -> tuple[_Image, _Image | None]:
    """Share a single snapshot when an image masks itself."""
    return (image._native, None) if mask is None else _native_pair(image, mask)


def linear_gradient(mode: str) -> Image:
    """
    Return a 256 by 256 vertical L or F gradient.

    Args:
        mode: Output mode, L or F.

    Returns:
        A 256 by 256 gradient.

    Raises:
        ValueError: ``mode`` is not ``L`` or ``F``.

    Examples:
        ```python
        from blanket import Image

        gradient = Image.linear_gradient("L")
        assert gradient.getpixel((0, 255)) == 255
        ```

    """
    return Image(ops_linear_gradient(mode))


def _float_pixel(mode: str, color: str | float | tuple[float, ...] | None) -> bytes:
    """Pack a float fill into the native pixel representation."""
    if mode == "F":
        if isinstance(color, tuple) and len(color) == 1:
            color = color[0]
        value = 0.0 if color is None else float(cast("FloatInput", color))
        return struct.pack("<f", value)
    channels = 3 if mode == "RGB;F" else 4
    values = (0.0,) * channels if color is None else color if isinstance(color, tuple) else (float(color),) * channels
    if len(values) != channels:
        raise ValueError("wrong number of color components")
    return struct.pack("<" + "f" * channels, *values)


def new(mode: str, size: tuple[int, int], color: str | float | tuple[float, ...] | None = 0) -> Image:
    """
    Create a supported-mode image filled with color.

    Args:
        mode: Image mode: `1`, `L`, `LA`, `La`, `P`, `PA`, `RGB`, `RGBA`, `RGBa`, `RGBX`, `HSV`, `CMYK`, `YCbCr`, `LAB`, `I`, `F`, `RGB;F`, `RGBA;F`, or an `I;16` variant.
        size: Output `(width, height)` in pixels.
        color: Fill value, channel tuple, or CSS color string.

    Returns:
        A new image filled with ``color``.

    Raises:
        ValueError: The mode, size, or color is invalid.

    Examples:
        ```python
        from blanket import Image

        image = Image.new("RGB", (64, 64), "navy")
        ```

    """
    if not isinstance(size, (list, tuple)) or len(size) != 2:
        raise ValueError("Size must be a list or tuple of length 2")
    dimensions = size if type(size) is tuple and type(size[0]) is int and type(size[1]) is int else tuple(index(v) for v in size)
    if dimensions[0] < 0 or dimensions[1] < 0:
        raise ValueError("Width and height must be >= 0")
    if mode in ("I", "I;16", "I;16L", "I;16B", "I;16N"):
        if isinstance(color, tuple) and len(color) == 1:
            color = color[0]
        value = 0 if color is None else index(cast("SupportsIndex", color))
        if mode == "I":
            pixel = (value & 0xFFFFFFFF).to_bytes(4, "little")
        else:
            pixel = (value & 0xFFFF).to_bytes(2, sys.byteorder if mode == "I;16N" else "big" if mode == "I;16B" else "little")
        return Image(image_new(mode, dimensions, pixel))
    if mode in ("F", "RGB;F", "RGBA;F"):
        return Image(image_new(mode, dimensions, _float_pixel(mode, color)))
    native_mode = "L" if mode == "P" else mode
    if mode not in ("1", "L", "LA", "La", "RGB", "RGBA", "RGBa", "RGBX", "P", "PA", "HSV", "CMYK", "YCbCr", "LAB"):
        raise ValueError(f"unsupported image mode {mode!r}")
    palette_color = mode == "P" and (isinstance(color, str) or (isinstance(color, tuple) and len(color) in (3, 4)))
    result = Image(image_new(native_mode, dimensions, color_pixel(0 if palette_color else cast("str | int | tuple[int, ...] | None", color), native_mode)))
    if mode in ("P", "PA"):
        result.putpalette(bytes(color_pixel(cast("str | tuple[int, ...]", color), "RGB")) if palette_color else b"")
    return result


def stack(bands: Iterable[Image]) -> NBandImage:
    """
    Stack equal-sized single-band images in input order.

    Each band retains its sample mode and bit depth. Call `split()` on a
    color image to extract its bands before stacking.

    Args:
        bands: Iterable of single-band images in mode `1`, `L`, `I`,
            any `I;16` variant, or `F`. Modes and bit depths may differ.

    Returns:
        An `NBandImage` that owns independent snapshots of its input bands.

    Raises:
        ValueError: The iterable is empty, a band is closed or has an
            unsupported mode, or the bands have different sizes.

    Examples:
        ```python
        from blanket import Image

        first = Image.new("RGB", (8, 8), (40, 100, 180))
        second = Image.new("RGB", (8, 8), (10, 20, 30))
        raster = Image.stack((*first.split(), *second.split()))
        assert len(raster) == 6
        ```

    """
    return NBandImage(bands)


def merge(mode: str, bands: Sequence[Image]) -> Image:
    """
    Interleave L bands, or copy a matching single-band image.

    The destination mode may be `1`, `L`, `LA`, `PA`, `RGB`, `RGBA`, `HSV`,
    `CMYK`, `YCbCr`, or `LAB`.

    Args:
        mode: Destination mode with as many channels as supplied L bands.
        bands: Sequence of single-channel L images, one per output band.

    Returns:
        A new image in ``mode``.

    Raises:
        ValueError: The band count, mode, or band sizes do not match.

    Examples:
        ```python
        from blanket import Image

        image = Image.new("RGB", (8, 8), (40, 100, 180))
        red, green, blue = image.split()
        result = Image.merge("RGB", (blue, green, red))
        ```

    """
    bands = tuple(bands)
    if len(bands) == 1 and bands[0].mode == mode and getmodebands(mode) == 1:
        return bands[0].copy()
    if any(band.mode != "L" for band in bands):
        raise ValueError("mode mismatch")
    snapshots: dict[int, _Image] = {}
    for band in bands:
        if id(band) not in snapshots:
            snapshots[id(band)] = band._native
    return Image(filter_merge(mode, [snapshots[id(band)] for band in bands]))


def blend(im1: Image, im2: Image, alpha: float) -> Image:
    """
    Interpolate equal-sized images of matching depth, clipping extrapolated values.

    Indexed `P` images are unsupported. `PA` images blend their palette
    colors and quantize the result to indexed alpha.

    Args:
        im1: First image; both inputs must have the same mode and dimensions.
        im2: Second image.
        alpha: Blending weight: 0 selects the first image and 1 the second; values outside this range extrapolate.

    Returns:
        A new interpolated image.

    Raises:
        ValueError: The images differ in mode, size, or depth.

    Examples:
        ```python
        from blanket import Image

        image = Image.new("RGB", (8, 8), (40, 100, 180))
        other = Image.new("RGB", image.size, "white")
        result = Image.blend(image, other, 0.25)
        ```

    """
    im1._ensure_loaded()
    im2._ensure_loaded()
    if im1.mode == "P" or im2.mode == "P":
        raise ValueError("image has wrong mode")
    if im1.mode == im2.mode == "PA":
        if im1.size != im2.size:
            raise ValueError("images do not match")
        if alpha in (0, 1):
            result = (im1 if alpha == 0 else im2).copy()
        else:
            first = im1.convert("RGBA")
            second = first if im1 is im2 else im2.convert("RGBA")
            result = Image(enhance_blend(first._native, second._native, alpha)).convert("PA")
    else:
        first_native, second_native = _native_pair(im1, im2)
        result = Image(enhance_blend(first_native, second_native, alpha))
    result._info = im1._metadata_info()
    return result


def composite(image1: Image, image2: Image, mask: Image) -> Image:
    """
    Select between images using an L or RGBA mask through native paste.

    Args:
        image1: First input image; its mode and dimensions must match the second image.
        image2: Second input image.
        mask: L or RGBA mask selecting pixels from the first image.

    Returns:
        A new image combining the inputs through ``mask``.

    Raises:
        ValueError: The images or mask are incompatible.

    Examples:
        ```python
        from blanket import Image

        image = Image.new("RGB", (8, 8), (40, 100, 180))
        other = Image.new("RGB", image.size, "white")
        mask = Image.new("L", image.size, 128)
        result = Image.composite(image, other, mask)
        ```

    """
    if image1.size != image2.size:
        raise ValueError("images do not match")
    result = image2.copy()
    result.paste(image1, (0, 0), mask)
    return result


def alpha_composite(im1: Image, im2: Image, *, linear_light: bool = False, transfer: str = "srgb", blend_mode: str = "normal") -> Image:
    """
    Return im2 over im1; inputs must be equal-sized RGBA or RGBA;F of matching depth.

    High-depth inputs use straight-alpha source-over with nearest-integer
    rounding and retain their sample depth.

    A blend function affects only the overlap of the two alpha coverages.
    Output alpha is source alpha plus backdrop alpha times one minus source
    alpha. The returned colors use straight alpha. Blend functions evaluate
    the overlap with color channels clamped to [0, 1], in the selected working
    space. Pixels with zero output alpha have zero color in the extended modes.

    Args:
        im1: First image; both inputs must have the same mode and dimensions.
        im2: Second image.
        linear_light: Decode the selected transfer before source-over blending.
        transfer: "srgb" or "linear"; applies when linear_light is true.
        blend_mode: "normal", "multiply", "screen", "overlay", or "soft_light".

    Returns:
        A new image with ``im2`` composited over ``im1``.

    Raises:
        ValueError: The images differ in mode, size, or depth, or ``transfer`` is invalid.

    Examples:
        ```python
        from blanket import Image

        background = Image.new("RGBA", (8, 8), "navy")
        overlay = Image.new("RGBA", (8, 8), (255, 0, 0, 128))
        result = Image.alpha_composite(background, overlay)
        ```

    """
    if transfer not in ("srgb", "linear"):
        raise ValueError("transfer must be 'srgb' or 'linear'")
    extended = linear_light or im1.mode == "RGBA;F" or blend_mode != "normal"
    first, second = _native_pair(im1, im2)
    if extended:
        result = Image(ops_color_composite(first, second, linear_light and transfer == "srgb", blend_mode))
    else:
        result = Image(image_alpha_composite(first, second))
    result._info = im1._metadata_info()
    return result


@dataclass(frozen=True)
class ImageHeader:
    """
    Image description and container metadata without a decoded raster.

    Mode uses the backend's header color conventions (some expose RGB/RGBA
    for converted or indexed storage). bit_depth reports header precision.
    Indexed PNG/GIF/XPM use P; packed PNG samples retain their encoded depth.
    For containers, describes the primary image, first TIFF page, GIF canvas,
    or largest ICO entry. Metadata uses the same keys as Image.info where
    available; frame timing and controls are not collected.

    Examples:
        ```python
        from blanket import Image

        header = Image.inspect("photo.png")
        print(header.size, header.mode, header.bit_depth)
        ```

    """

    format: str
    size: tuple[int, int]
    mode: str
    bit_depth: int
    info: dict[object, object]

    @property
    def width(self) -> int:
        """
        Image width in pixels.

        Returns:
            The width reported by the header.

        Examples:
            ```python
            from blanket import Image

            header = Image.inspect("photo.jpg")
            width = header.width
            ```

        """
        return self.size[0]

    @property
    def height(self) -> int:
        """
        Image height in pixels.

        Returns:
            The height reported by the header.

        Examples:
            ```python
            from blanket import Image

            header = Image.inspect("photo.jpg")
            height = header.height
            ```

        """
        return self.size[1]


def inspect(fp: str | bytes | os.PathLike[str] | os.PathLike[bytes] | BinaryIO, formats: list[str] | tuple[str, ...] | None = None) -> ImageHeader:
    """
    Read image headers and available metadata without decoding pixels.

    Accepts paths and binary streams, with an optional format allowlist.
    Reads the encoded file into memory and restores seekable stream positions.
    Inspection skips pixel decoding and later frames. Codec-specific
    header, metadata, and layout limits still apply. For DICOM the header
    describes the default 8-bit grayscale render.

    Args:
        fp: Image filename, path-like object, or binary stream.
        formats: Optional allowlist of format names to inspect.

    Returns:
        A header describing format, size, mode, depth, and metadata.

    Raises:
        TypeError: ``fp`` or ``formats`` has the wrong type.
        UnidentifiedImageError: The file is not a recognized image.

    Examples:
        ```python
        from io import BytesIO
        from blanket import Image

        stream = BytesIO()
        Image.new("RGB", (8, 6)).save(stream, "PNG")
        header = Image.inspect(stream)
        print(header.size, header.mode, header.bit_depth)
        ```

    """
    if formats is not None and not isinstance(formats, (list, tuple)):
        raise TypeError("formats must be a list or tuple")
    data = _read_bytes(fp, restore_position=True)
    format, size, mode, bit_depth = _inspect(data, formats)
    info = read_metadata(data, "HEIF" if format == "AVIF" else format)
    return ImageHeader(format, size, mode, bit_depth, info)


def open(
    fp: str | bytes | os.PathLike[str] | os.PathLike[bytes] | BinaryIO,
    mode: str = "r",
    formats: list[str] | tuple[str, ...] | None = None,
    *,
    lazy: bool | None = None,
    frame_cache_size: int | None = None,
    svg_size: tuple[int, int] | None = None,
    svg_dpi: float | None = None,
    progress: ProgressCallback | None = None,
    show_progress: bool = False,
) -> Image:
    """
    Open an image, optionally decoding sequence frames on demand.

    With the default permissive profile, eligible still JPEG, WebP, and
    8-bit non-indexed PNG images retain their encoded bytes until first
    pixel access. Metadata queries on these images leave pixels encoded.
    Other images and frame zero of lazy sequences decode immediately.

    Call `config.set_decode_profile("strict")` before opening files to load
    still images immediately and check JPEG, PNG/APNG, GIF, and WebP containers
    for truncation and unexpected optional chunks. Strict mode skips JPEG and
    APNG repairs. Later frames of lazy sequences still decode on demand.

    Single-frame monochrome DICOM renders to 8-bit `L` using its first
    stored window or the observed sample range. Use
    `ImageScientific.open_dicom` to set window and output depth.
    `ImageScientific.open_fits` selects FITS image extensions or planes and
    returns scaled sample values.

    Args:
        fp: Image filename, path-like object, or binary stream.
        mode: Read mode; only `r` is supported.
        formats: Optional allowlist of format names to attempt.
        lazy: Decode GIF, WebP, PNG/APNG, or TIFF frames on demand. Frame zero
            is decoded immediately; encoded input is retained until close.
            None uses `config.get_lazy_loading()` for supported formats.
        frame_cache_size: Maximum cached decoded frames, including the current
            frame. None uses `config.get_frame_cache_size()` (initially one).
            Only used for lazy sequences. Edits to pixels,
            palettes, and metadata survive only while a frame remains cached.
            Animation cache misses replay original preceding frames; edits do
            not affect composition of other frames.
        svg_size: Exact SVG raster dimensions. Scales each axis independently;
            cannot be combined with svg_dpi. Other formats reject this option.
        svg_dpi: SVG physical-unit resolution; default is 96. Does not change
            pixel or viewBox units. SVG is a single eager frame; lazy=True is
            unsupported. The decoded image does not retain its source document.
        progress: Decode callback, as in decode(). Passing it decodes still
            images eagerly. For lazy sequences it applies to frame zero.
        show_progress: Show decode checkpoints when tqdm is installed. With
            tqdm, still images decode eagerly and lazy sequences report frame zero.

    Returns:
        The opened image. Pixels may stay encoded until they are accessed.

    Raises:
        ValueError: A mode, cache size, or SVG option is invalid.
        OSError: The file or stream cannot be read.
        CorruptImageError: Strict container validation fails or the decoder
            detects corrupt input while opening the image.
        CodecResourceLimitError: Decoding would exceed a configured limit.
        UnidentifiedImageError: The file is not a recognized image.
        OperationCancelledError: ``progress`` returns false.

    Examples:
        ```python
        from blanket import Image

        image = Image.new("RGB", (8, 8), (40, 100, 180))
        from io import BytesIO

        encoded = BytesIO()
        image.save(encoded, format="PNG")
        encoded.seek(0)
        with Image.open(encoded) as reopened:
            print(reopened.size)
        ```

    """
    if mode != "r":
        raise ValueError(f"bad mode {mode!r}")
    from . import config

    validate_progress(progress, show_progress=show_progress)
    lazy, frame_cache_size = _decode_options(formats, lazy, frame_cache_size)
    svg_size, svg_dpi = _svg_options(svg_size, svg_dpi)
    data = _read_bytes(fp)
    header = None
    with progress_display(progress, show_progress=show_progress, description="Decoding") as report:
        if svg_size is None and svg_dpi is None:
            header = _checked_header(data, formats)
            if header is not None and report is None and not lazy and header.format in ("JPEG", "PNG", "WEBP") and config.get_decode_profile() == "permissive":
                image = _open_deferred(data, header)
                if image is not None:
                    if not hasattr(fp, "read"):
                        image.filename = os.fspath(cast("FilePath", fp))
                    return image
        image = _decode(data, formats, _use_lazy_frames(lazy, header), frame_cache_size, svg_size, svg_dpi, report)
    if not hasattr(fp, "read"):
        image.filename = os.fspath(cast("FilePath", fp))
    return image


def _checked_header(data: bytes, formats: list[str] | tuple[str, ...] | None) -> ImageHeader | None:
    """Check recognized dimensions before decoding; let the decoder diagnose errors."""
    try:
        format, size, pixel_mode, bit_depth = _inspect(data, formats)
    except (OSError, ValueError):
        return None
    if format != "TIFF":
        _decompression_bomb_check(size, format=format)
    return ImageHeader(format, size, pixel_mode, bit_depth, {})


def _open_deferred(data: bytes, header: ImageHeader) -> Image | None:
    """Retain still-image bytes when header and raster modes agree."""
    if header.bit_depth != 8 or (header.format == "PNG" and header.mode == "P"):
        return None
    if header.format == "PNG":
        position = 8
        while position + 8 <= len(data):
            chunk = data[position + 4 : position + 8]
            if chunk == b"acTL":
                return None
            if chunk == b"IDAT":
                break
            position += int.from_bytes(data[position : position + 4], "big") + 12
    if header.format == "WEBP" and int.from_bytes(data[4:8], "little") + 8 > len(data):
        return None
    if header.format != "JPEG":
        try:
            count, loop_count, _, _ = _index_sequence(data, [header.format])
        except (OSError, ValueError):
            return None
        if count != 1 or loop_count is not None:
            return None
    parsed = None
    if header.format == "JPEG":
        from ._jpeg import segments

        parsed = segments(data)
    info = read_metadata(data, header.format, jpeg_segments=parsed)
    if header.format == "PNG" and "transparency" in info:
        return None
    image = Image(header)
    image._info.update(info)
    if header.format == "JPEG":
        from ._jpeg import read_attributes, sanitize_jpeg

        cleaned, truncated = sanitize_jpeg(data)
        if truncated:
            # Preserve the existing truncated-stream recovery and load checks.
            return None
        image.__dict__.update(read_attributes(cleaned, parsed if cleaned is data else None))
        data = cleaned
        image._draft_source = data
        if "mp" in info:
            try:
                image._getmp()
            except SyntaxError:
                warnings.warn("Image appears to be a malformed MPO file, it will be interpreted as a base JPEG file", UserWarning, stacklevel=2)
    image._encoded = data
    if header.format == "WEBP":
        image._draft_source = data
    return image


def _encoded_snapshot(data: Buffer) -> bytes:
    """Reuse immutable whole-file buffers and snapshot other layouts."""
    if isinstance(data, bytes):
        return data
    view = memoryview(data)
    owner = view.obj
    if type(owner) is bytes and view.c_contiguous and view.nbytes == len(owner):
        return owner
    return view.tobytes()


def decode(
    data: Buffer,
    formats: list[str] | tuple[str, ...] | None = None,
    *,
    lazy: bool | None = None,
    frame_cache_size: int | None = None,
    svg_size: tuple[int, int] | None = None,
    svg_dpi: float | None = None,
    progress: ProgressCallback | None = None,
    show_progress: bool = False,
) -> Image:
    """
    Decode encoded bytes without a file or stream.

    The process-wide profile selected by `config.set_decode_profile()`
    defaults to `"permissive"`, which allows JPEG and APNG recovery.
    `"strict"` checks the original JPEG, PNG/APNG, GIF, or WebP container
    for truncation and unexpected optional chunks before decoding. With
    `lazy=True`, later frames can still raise errors when accessed.

    Args:
        data: Bytes or another buffer containing an encoded image.
        formats: Optional format allowlist, as in open().
        lazy: Decode sequence frames on demand. None uses the configured
            default for supported formats, as in open().
        frame_cache_size: Maximum cached frames for lazy decoding. None
            uses `config.get_frame_cache_size()`.
        svg_size: Exact SVG raster dimensions, as in open().
        svg_dpi: SVG physical-unit resolution, as in open(); exclusive with svg_size.
        progress: Callable receiving consecutive checkpoint numbers starting
            at zero, with a final checkpoint before the result is returned.
            Return False to raise OperationCancelledError, or return None or
            True to continue. Exceptions raised by the callback propagate.
            Each callback runs synchronously on the thread calling decode().
            Checkpoints occur between PNG row groups, TIFF strips or tiles
            where supported, and sequence frames. Whole-image decoders report
            at the start and end of the native operation.
        show_progress: Show decode checkpoints when tqdm is installed.

    Returns:
        The decoded image.

    Raises:
        TypeError: ``data`` is not a buffer.
        CorruptImageError: Strict container validation fails or the decoder
            detects corrupt input.
        CodecResourceLimitError: Decoding would exceed a configured limit.
        UnidentifiedImageError: The bytes are not a recognized image.
        OperationCancelledError: ``progress`` returns false.
        ValueError: An SVG or cache option is invalid.

    Examples:
        ```python
        from blanket import Image

        data = Image.new("RGB", (8, 6), "red").encode("PNG")
        image = Image.decode(data)
        ```

    """
    validate_progress(progress, show_progress=show_progress)
    lazy, frame_cache_size = _decode_options(formats, lazy, frame_cache_size)
    svg_size, svg_dpi = _svg_options(svg_size, svg_dpi)
    if not isinstance(data, bytes):
        try:
            data = _encoded_snapshot(data)
        except TypeError as error:
            raise TypeError("data must be a bytes-like object") from error
    header = None
    if svg_size is None and svg_dpi is None and (MAX_IMAGE_PIXELS is not None or lazy is None):
        header = _checked_header(data, formats)
    with progress_display(progress, show_progress=show_progress, description="Decoding") as report:
        return _decode(data, formats, _use_lazy_frames(lazy, header), frame_cache_size, svg_size, svg_dpi, report)


def _svg_options(size: tuple[int, int] | None, dpi: float | None) -> tuple[tuple[int, int] | None, float | None]:
    if size is not None and dpi is not None:
        raise ValueError("svg_size and svg_dpi are mutually exclusive")
    if size is not None:
        if not isinstance(size, (tuple, list)) or len(size) != 2:
            raise ValueError("svg_size must contain two positive integers")
        if any(isinstance(v, bool) for v in size):
            raise TypeError("svg_size must contain integers")
        size = (index(size[0]), index(size[1]))
        if min(size) <= 0:
            raise ValueError("svg_size must contain two positive integers")
        if max(size) > 4096:
            raise CodecResourceLimitError("SVG output dimensions exceed 4096", format="SVG", operation="decode")
    if dpi is not None:
        if isinstance(dpi, bool) or not isinstance(dpi, (int, float)):
            raise TypeError("svg_dpi must be a number")
        try:
            dpi = float(dpi)
        except OverflowError as error:
            raise ValueError("svg_dpi must be finite and positive") from error
        if not math.isfinite(dpi) or dpi <= 0:
            raise ValueError("svg_dpi must be finite and positive")
    return size, dpi


def _decode_options(formats: list[str] | tuple[str, ...] | None, lazy: bool | None, frame_cache_size: int | None) -> tuple[bool | None, int]:
    """Resolve defaults, leaving lazy unset only when it depends on the format."""
    from . import config

    if formats is not None and not isinstance(formats, (list, tuple)):
        raise TypeError("formats must be a list or tuple")
    if lazy is None:
        if not config.get_lazy_loading():
            lazy = False
    elif not isinstance(lazy, bool):
        raise TypeError("lazy must be a bool")
    size = config.get_frame_cache_size() if frame_cache_size is None else config._validate_frame_cache_size(frame_cache_size)
    return lazy, size


def _use_lazy_frames(lazy: bool | None, header: ImageHeader | None) -> bool:
    """Apply the configured default only to formats with a frame index."""
    if lazy is not None:
        return lazy
    return header is not None and header.format in ("GIF", "PNG", "WEBP", "TIFF")


def _decode(data: bytes, formats: list[str] | tuple[str, ...] | None, lazy: bool, frame_cache_size: int, svg_size: tuple[int, int] | None = None, svg_dpi: float | None = None, progress: ProgressCallback | None = None) -> Image:
    """Build images and frame metadata from an immutable encoded buffer."""
    from . import config

    if svg_size is not None or svg_dpi is not None:
        if lazy:
            raise UnsupportedCodecError("SVG rasterization does not support lazy=True", format="SVG", operation="decode")
        size_check = _check_svg_size if MAX_IMAGE_PIXELS is not None else None
        return Image(_decode_svg(data, formats, svg_size, 96.0 if svg_dpi is None else svg_dpi, progress, size_check))
    seek_error = None
    truncated_jpeg = False
    declared_frames = None
    if config.get_decode_profile() == "strict":
        from ._strict import validate_container

        validate_container(data, formats)
    elif data.startswith(b"\x89PNG\r\n\x1a\n") and (formats is None or any(f.upper() == "PNG" for f in formats)):
        from .PngImagePlugin import sanitize_apng

        data, seek_error, declared_frames = sanitize_apng(data)
    elif data.startswith(b"\xff\xd8") and (formats is None or any(f.upper() in ("JPEG", "JPG") for f in formats)):
        from ._jpeg import sanitize_jpeg

        data, truncated = sanitize_jpeg(data)
        if truncated and b"\xff\xda" in data:
            data = data + b"\xff\xd9"
            truncated_jpeg = True
    tiff_size_check = _check_tiff_size if MAX_IMAGE_PIXELS is not None else None
    if lazy:
        from ._lazy_frames import LazyFrames

        count, loop_count, default_image, tiff_offsets = _index_sequence(data, formats, tiff_size_check)
        storage = LazyFrames(data, count, frame_cache_size, loop_count, default_image, tiff_offsets)
        first = storage.get(0, progress)
        storage.retain(0, first)
        image = Image(first._native)
        image._info = first._info
        image.palette = first.palette
        image._lazy_frames = storage
        image._seek_error = seek_error
        image._declared_frames = declared_frames
        return image
    frames, controls, loop_count, default_image = _open_sequence(data, formats, None, progress, tiff_size_check)
    image = Image(frames[0])
    image._seek_error = seek_error
    image._truncated_jpeg = truncated_jpeg
    image._declared_frames = declared_frames

    metadata = read_tiff_metadata(data, len(frames), decoded=True) if image.format == "TIFF" else None
    parsed = None
    if image.format == "JPEG":
        from ._jpeg import segments

        parsed = segments(data)
    if metadata is None:
        image.info.update(read_metadata(data, image.format, jpeg_segments=parsed))
    decoded = [image] if len(frames) == 1 else [Image(frame) for frame in frames]
    for frame, (duration, disposal, blend) in zip(decoded, controls, strict=True):
        if metadata is not None:
            frame._info.update(next(metadata))
        elif frame is not image:
            frame._info = deepcopy(image.info)
        if duration is not None:
            frame._info["duration"] = duration
        if loop_count is not None:
            frame._info["loop"] = loop_count
        if default_image:
            frame._info["default_image"] = True
        if image.format == "GIF":
            frame._info["disposal"] = disposal
            if frame.mode != "P":
                frame._info.pop("transparency", None)
        elif image.format == "PNG" and (len(frames) > 1 or loop_count is not None):
            frame._info.update(disposal=disposal, blend=blend)
    if image.format == "PNG" and loop_count is not None:
        for frame in decoded:
            if frame.mode in ("LA", "RGBA"):
                frame._info.pop("transparency", None)
    image._frames = decoded if len(decoded) > 1 else None
    image._info = decoded[0]._info
    if image.format == "JPEG":
        from ._jpeg import read_attributes

        image.__dict__.update(read_attributes(data, parsed))
        image._draft_source = data
        if "mp" in image.info:
            try:
                image._getmp()
            except SyntaxError:
                warnings.warn("Image appears to be a malformed MPO file, it will be interpreted as a base JPEG file", UserWarning, stacklevel=2)
    return image


def open_region(
    fp: str | bytes | os.PathLike[str] | os.PathLike[bytes] | BinaryIO,
    box: tuple[int, int, int, int],
    *,
    fallback: str = "error",
    formats: list[str] | tuple[str, ...] | None = None,
    progress: ProgressCallback | None = None,
    show_progress: bool = False,
) -> Image:
    """
    Decode a nonempty region of the first image/page.

    TIFF unsigned 8/16-bit chunky L/RGB/straight RGBA reads only intersecting
    strips or tiles. Other layouts require fallback="full", which eagerly
    opens the source and crops frame zero. The default rejects fallback.
    Encoded input is read in full; normal source dimension limits still apply.

    Args:
        fp: Image filename, path-like object, or binary stream.
        box: Nonempty (left, top, right, bottom) rectangle inside the first image.
        fallback: "error" raises NotImplementedError for unsupported layouts;
            "full" permits full decoding followed by a crop.
        formats: Optional allowlist of format names.
        progress: Decode callback at strip or tile boundaries, as in decode().
        show_progress: Show region decode checkpoints when tqdm is installed.

    Returns:
        The decoded region.

    Raises:
        NotImplementedError: The layout needs a full decode and ``fallback`` is ``"error"``.
        TypeError: ``fp`` or ``box`` has the wrong type.
        ValueError: ``box`` is empty or outside the image.

    Examples:
        ```python
        from io import BytesIO
        from blanket import Image

        data = Image.new("RGB", (8, 8), "red").encode("TIFF")
        region = Image.open_region(BytesIO(data), (1, 2, 5, 6))
        assert region.size == (4, 4)
        ```

    """
    validate_progress(progress, show_progress=show_progress)
    if fallback not in ("error", "full"):
        raise ValueError("fallback must be 'error' or 'full'")
    if formats is not None and not isinstance(formats, (list, tuple)):
        raise TypeError("formats must be a list or tuple")
    bounds = tuple(index(v) for v in box)
    if len(bounds) != 4:
        raise ValueError("box must contain four integers")
    left, top, right, bottom = bounds
    box = (left, top, right, bottom)
    data = _read_bytes(fp)
    format, size, _, _ = _inspect(data, formats)
    if not (0 <= left < right <= size[0] and 0 <= top < bottom <= size[1]):
        raise ValueError("region must be a nonempty rectangle inside the image")
    _decompression_bomb_check(size, error_only=True, format=format)
    with progress_display(progress, show_progress=show_progress, description="Decoding region") as report:
        native = _decode_region(data, box, formats, report)
        if native is None:
            if fallback == "error":
                raise NotImplementedError("region decoding unavailable; use fallback='full'")
            if format != "TIFF":
                _decompression_bomb_check(size, format=format)
            with _decode(data, formats, False, 1, progress=report) as source:
                result = source.crop(box)
        else:
            _decompression_bomb_check(size, format=format)
            result = Image(native)
            result.info.update(read_metadata(data, result.format))
    result.info["decode_region"] = box
    result.info["decode_fallback"] = native is None
    return result


def _raw_args(mode: str, codec_name: str, args: tuple[object, ...]) -> tuple[str, int, int]:
    """Normalize Pillow-style raw codec arguments."""
    if codec_name != "raw":
        raise ValueError("only the raw encoder and decoder are supported")
    if len(args) == 1 and isinstance(args[0], tuple):
        args = args[0]
    if len(args) > 3:
        raise TypeError("raw codec expects at most three arguments")
    rawmode = args[0] if args else mode
    if not isinstance(rawmode, str):
        raise TypeError("raw mode must be a string")
    stride = index(cast("SupportsIndex", args[1])) if len(args) > 1 else 0
    orientation = index(cast("SupportsIndex", args[2])) if len(args) > 2 else 1
    if stride < 0:
        raise ValueError("stride must be nonnegative")
    if orientation not in (-1, 1):
        raise ValueError("orientation must be 1 or -1")
    return rawmode, stride, orientation


def frombytes(mode: str, size: tuple[int, int], data: object, decoder_name: str = "raw", *args: object, bit_depth: int = 8) -> Image:
    """
    Create an image from bytes; mode 1 uses row-packed bits.

    Args:
        mode: Image mode, including `1` (row-packed bits), indexed, integer, float, and 8-bit color modes.
        size: Output `(width, height)` in pixels.
        data: Contiguous packed pixel buffer. `I` uses little-endian int32, `F` uses little-endian float32, and `I;16B` uses big-endian uint16.
        decoder_name: `raw`, `hex`, or `packbits`.
        args: Raw mode, byte stride (0 means packed), and orientation (1 top-down, -1 bottom-up).
            Supports the image mode at its sample depth, 8-bit BGR/BGRX to RGB, and BGRA to RGBA.
        bit_depth: Significant bits per channel: 8, 10, 12, or 16 for unsigned storage. Signed integer and float modes use 32 bits regardless of the default value.

    Returns:
        A new image filled from ``data``.

    Raises:
        TypeError: ``data`` is not a buffer.
        ValueError: The mode, size, decoder, or buffer length is invalid.

    Examples:
        ```python
        from blanket import Image

        image = Image.frombytes("RGB", (2, 1), bytes([255, 0, 0, 0, 255, 0]))
        ```

    """
    raw_view = None
    try:
        if not isinstance(data, bytes) and not hasattr(type(data), "__bytes__"):
            with suppress(TypeError):
                raw_view = memoryview(cast("Buffer", data))
            # bytes(count) allocates zeros instead of reading pixels.
            if raw_view is None and hasattr(type(data), "__index__"):
                raise TypeError("expected pixel data, got a byte count")
        if raw_view is None:
            raw = bytes(cast("BytesInput", data))
        else:
            raw = raw_view if decoder_name == "raw" else raw_view.tobytes()
    except (TypeError, ValueError) as error:
        raise TypeError("data must be a bytes-like object") from error
    rawmode, stride, orientation = _raw_args(mode, "raw" if decoder_name in ("hex", "packbits") else decoder_name, args)
    if isinstance(raw, memoryview):
        native = _native_frombuffer_copy("L" if mode == "P" else mode, size, raw, bit_depth, rawmode, stride, orientation)
    else:
        native = _native_frombytes("L" if mode == "P" else mode, size, raw, bit_depth, rawmode, stride, orientation, decoder_name)
    result = Image(native)
    if mode in ("P", "PA"):
        result.putpalette(b"")
    return result


def frombuffer(mode: str, size: tuple[int, int], data: Buffer, decoder_name: str = "raw", *args: object) -> Image:
    """
    Create an image referencing a buffer when its raw layout can be mapped.

    L, P, RGBX, RGBA, CMYK, I;16, I;16L, and I;16B buffers remain shared.
    Source changes remain visible until an image mutation detaches its pixels.
    Instance frombytes writes through writable mappings. Other raw layouts and
    decoders create an independent image.

    Args:
        mode: Requested image mode; mapped layouts use rawmode as the mode.
        size: Output (width, height) in pixels.
        data: Contiguous pixel buffer, including final-row padding for mappings.
        decoder_name: Decoder name; only raw layouts can be mapped.
        args: Raw mode, byte stride (0 means packed), and orientation (1 or -1).

    Returns:
        An image that shares ``data`` when the layout can be mapped.

    Raises:
        ValueError: The mode, size, or buffer cannot form an image.

    Examples:
        ```python
        from blanket import Image

        pixels = bytearray([10, 20])
        image = Image.frombuffer("L", (2, 1), pixels, "raw", "L", 0, 1)
        pixels[0] = 30
        assert image.getpixel((0, 0)) == 30
        image.putpixel((0, 0), 40)
        assert pixels[0] == 30
        ```

    """
    if len(args) == 1 and isinstance(args[0], tuple):
        args = args[0]
    if decoder_name != "raw":
        return frombytes(mode, size, data, decoder_name, *args)
    rawmode, stride, orientation = _raw_args(mode, decoder_name, args)
    if rawmode not in ("L", "P", "RGBX", "RGBA", "CMYK", "I;16", "I;16L", "I;16B"):
        return frombytes(mode, size, data, decoder_name, *args)
    if mode not in _BANDS:
        raise ValueError("unrecognized image mode")
    dimensions = tuple(index(value) for value in size)
    if len(dimensions) != 2:
        raise ValueError("size must be a sequence of length 2")
    size = (dimensions[0], dimensions[1])
    if min(size) < 0:
        raise ValueError("Width and height must be >= 0")
    view = memoryview(data).cast("B")
    pixel_bytes = 2 if rawmode.startswith("I;16") else len(_BANDS[rawmode])
    stride = max(stride, size[0] * pixel_bytes)
    required = stride * size[1]
    if len(view) < required:
        raise ValueError("buffer is not large enough")
    from ._buffer import BufferMap, MappedImage

    mapping = BufferMap(view[:required], rawmode, size, stride, orientation)
    return MappedImage(mapping)


def from_pillow(image: object, *, copy: bool = False) -> Image:
    """
    Import the current frame of a Pillow image, retaining palette and info.

    Share compatible contiguous storage through Pillow's Arrow interface by
    default, copying modes or row layouts that require conversion. No PyArrow
    dependency is needed. copy=True always creates independent pixels. Shared
    inputs must be treated as immutable by the caller; Blanket mutations detach.
    The shared allocation outlives the Pillow image, including close().

    Args:
        image: Pillow image. Only the current frame is imported.
        copy: Copy pixels into independent storage when true.

    Returns:
        A Blanket image of the current frame.

    Raises:
        ImportError: Pillow is not installed.
        TypeError: ``image`` is not a Pillow image, or ``copy`` is not a bool.

    Examples:
        ```python
        from PIL import Image as PillowImage
        from blanket import Image

        source = PillowImage.new("RGB", (32, 32), "navy")
        converted = Image.from_pillow(source)
        ```

    """
    if not isinstance(copy, bool):
        raise TypeError("copy must be a boolean")
    try:
        from PIL import Image as PillowImage
    except ImportError as error:
        raise ImportError("Pillow is required for from_pillow(); install pyblanket[test] or Pillow") from error
    if not isinstance(image, PillowImage.Image):
        raise TypeError("image must be a Pillow Image")
    image.load()
    result = None
    if not copy:
        try:
            view = pillow_buffer_view(image, image.mode, image.size)
        except (AttributeError, ValueError, NotImplementedError):
            pass
        else:
            from ._buffer import BufferMap, MappedImage

            depth = 32 if image.mode in ("I", "F") else 16 if image.mode.startswith("I;16") else 8
            pixel_bytes = depth // 8 * len(image.getbands())
            result = MappedImage(BufferMap(view, image.mode, image.size, image.width * pixel_bytes, 1, depth))
    if result is None:
        result = frombytes(image.mode, image.size, image.tobytes())
    if image.palette is not None and image.mode in ("P", "PA"):
        palette_mode, palette_data = image.palette.getdata()
        if result.readonly:
            from .ImagePalette import ImagePalette

            result.palette = ImagePalette(palette_mode, palette_data)
            result._bands = _BANDS[image.mode]
        else:
            result.putpalette(palette_data, palette_mode)
    result.info.update(cast("dict[object, object]", image.info))
    return result


def fromarray(obj: object, mode: str | None = None, *, bit_depth: int | None = None, copy: bool = True) -> Image:
    """
    Create an image from uint8, uint16, int32, float16, float32, or float64 samples.

    Args:
        obj: Object exposing the array interface with uint8, uint16, int32, float16, float32, or float64 samples. Float16 samples convert to float32 storage.
        mode: Optional mode matching the array's channel layout.
        bit_depth: Significant bits per channel: 8, 10, 12, or 16. None retains or infers the depth. Integer and float arrays map to `I` and `F`.
        copy: False retains compatible contiguous buffer storage. Source writes
            remain visible, image mutations detach, and direct pixel access is
            read-only. Instance frombytes writes through writable inputs, as
            with frombuffer. Native operations take owned snapshots. Unsupported
            layouts raise ValueError instead of copying; see buffer view docs.

    Returns:
        A new image using the array's samples.

    Raises:
        TypeError: ``obj`` does not expose a supported array interface.
        ValueError: The mode, depth, or layout is unsupported.

    Examples:
        ```python
        import numpy as np
        from blanket import Image

        pixels = np.zeros((8, 8, 3), dtype=np.uint8)
        image = Image.fromarray(pixels)
        ```

    """
    if not isinstance(copy, bool):
        raise TypeError("copy must be a boolean")
    if not copy:
        from ._buffer import from_array_view

        return from_array_view(obj, mode, bit_depth)
    # Only share storage when array inference preserves both mode and depth.
    if type(obj) is Image and obj._decoded is not None and "tobytes" not in vars(obj) and obj.mode not in ("1", "LAB"):
        source_mode = obj.mode
        depth = obj.bit_depth
        if mode is None:
            if source_mode == "L":
                same_mode = depth == 8 or bit_depth is not None
            elif source_mode in ("I;16", "I;16B"):
                same_mode = bit_depth is None
            else:
                same_mode = source_mode in ("LA", "RGB", "RGBA", "I", "F", "RGB;F", "RGBA;F")
        else:
            same_mode = type(mode) is str and mode == source_mode and mode not in ("P", "PA")
        same_depth = depth in (8, 16, 32) if bit_depth is None else type(bit_depth) is int and bit_depth == depth
        if same_mode and same_depth:
            return Image(obj._native.copy())
        shape, typestr = obj._array_layout()
        interface = {"shape": shape, "typestr": typestr}
        pixels = image_buffer_view(obj._native)
    else:
        interface = getattr(obj, "__array_interface__", None)
        pixels = obj
        if interface is not None:
            if "typestr" not in interface:
                raise TypeError("array interface must provide typestr")
            if type(obj) is Image:
                pixels = interface["data"]
            elif interface.get("strides") is not None and not callable(getattr(obj, "tobytes", None)):
                try:
                    pixels = memoryview(cast("Buffer", obj))
                except TypeError as error:
                    raise ValueError("strided array interface requires a buffer or tobytes()") from error
    result = Image(_native_fromarray(pixels, "L" if mode == "P" else mode, bit_depth, interface))
    if mode == "P":
        result.putpalette(b"")
    return result


def _output_format(fp: str | bytes | os.PathLike[str] | os.PathLike[bytes] | Writable | None, requested: str | None) -> str:
    """Resolve a supported save format from an explicit name or filename extension."""
    if requested is not None:
        normalized = requested.upper().replace(" ", "")
        normalized = _FORMAT_ALIASES.get(normalized, normalized)
        if normalized not in _SAVE_OPTIONS:
            raise UnsupportedCodecError(f"unsupported image format {requested!r}", format=normalized, operation="encode")
        return normalized
    if hasattr(fp, "write"):
        raise ValueError("unknown file extension; specify format")
    filename = os.fspath(cast("FilePath", fp))
    extension = Path(os.fsdecode(filename)).suffix.lower()
    try:
        return _EXTENSIONS[extension]
    except KeyError as error:
        raise ValueError(f"unknown file extension: {extension}") from error


def _save_options(format: str, supplied: dict[str, object], image: Image | None = None) -> dict[str, object]:
    """Validate format-specific save options and supply native encoder defaults."""
    unknown = supplied.keys() - _SAVE_OPTIONS[format]
    if unknown:
        names = ", ".join(sorted(unknown))
        raise TypeError(f"unsupported {format} save option(s): {names}")

    lossless = supplied.get("lossless", False)
    if not isinstance(lossless, bool):
        raise TypeError("lossless must be a bool")
    jpeg_tables = supplied.get("qtables")
    jpeg_sampling = supplied.get("subsampling", -1)
    requested_quality = supplied.get("quality", -1)
    if format == "JPEG":
        from .JpegPresets import presets

        if requested_quality == "keep":
            if image is None or image.format != "JPEG":
                raise ValueError("Cannot use 'keep' when original image is not a JPEG")
            from .JpegImagePlugin import get_sampling

            jpeg_sampling = get_sampling(image)
            jpeg_tables = "keep"
            quality = 75
        elif isinstance(requested_quality, str) and requested_quality in presets:
            preset = presets[requested_quality]
            jpeg_sampling = preset["subsampling"]
            jpeg_tables = preset["quantization"]
            quality = 75
        elif isinstance(requested_quality, int):
            quality = 75 if requested_quality == -1 else max(1, min(100, requested_quality))
        else:
            raise ValueError("Invalid quality setting")
    else:
        quality = 100 if lossless else _bounded_int("quality", supplied.get("quality", 90), 1, 100)
    compress_level = _bounded_int("compress_level", supplied.get("compress_level", 6), 0, 9)
    effort = _bounded_int("effort", supplied.get("effort", 7), 1, 10)

    values: dict[str, object] = {"quality": quality, "compress_level": compress_level, "lossless": lossless, "effort": effort}
    if format == "EXR":
        sample_type = supplied.get("exr_sample_type", "float")
        if not isinstance(sample_type, str):
            raise TypeError("exr_sample_type must be a string")
        if sample_type not in ("half", "float"):
            raise ValueError("exr_sample_type must be half or float")
        values["exr_sample_type"] = sample_type
    if format == "SVG":
        mode = supplied.get("svg_mode", "spline")
        if not isinstance(mode, str):
            raise TypeError("svg_mode must be a string")
        if mode not in ("pixel", "polygon", "spline"):
            raise ValueError("svg_mode must be pixel, polygon, or spline")
        values["svg_mode"] = mode
        for name, default, minimum, maximum in (("svg_color_precision", 6, 1, 8), ("svg_filter_speckle", 4, 0, 4096), ("svg_layer_difference", 16, 0, 765), ("svg_path_precision", 2, 0, 8), ("svg_alpha_threshold", 128, 1, 255)):
            values[name] = _bounded_int(name, supplied.get(name, default), minimum, maximum)
        for name, default, minimum, maximum in (("svg_corner_threshold", 60.0, 0.0, 180.0), ("svg_length_threshold", 4.0, 1.0, math.inf), ("svg_splice_threshold", 45.0, 0.0, 180.0)):
            value = supplied.get(name, default)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be a number")
            try:
                number = float(value)
            except OverflowError as error:
                raise ValueError(f"{name} must be finite") from error
            if not math.isfinite(number) or not minimum <= number <= maximum:
                raise ValueError(f"{name} must be finite and between {minimum} and {maximum}")
            values[name] = number
    if format == "JPEG":
        from ._jpeg import validate_qtables
        from .JpegPresets import presets

        subsampling = jpeg_sampling
        if isinstance(subsampling, str) and subsampling in presets:
            subsampling = presets[subsampling]["subsampling"]
        if subsampling == "keep":
            if image is None or image.format != "JPEG":
                raise ValueError("Cannot use 'keep' when original image is not a JPEG")
            from .JpegImagePlugin import get_sampling

            subsampling = get_sampling(image)
        if isinstance(subsampling, str):
            try:
                subsampling = {"4:4:4": 0, "4:2:2": 1, "4:2:0": 2, "4:1:1": 2}[subsampling]
            except KeyError as error:
                raise TypeError("unsupported JPEG subsampling") from error
        subsampling = index(cast("SupportsIndex", subsampling))
        if not -(2**31) <= subsampling < 2**31:
            raise OverflowError("subsampling does not fit in a C int")
        if supplied.get("keep_rgb") and image is not None and image.mode in ("RGB", "RGBX") and subsampling not in (-1, 0):
            raise OSError("RGB JPEG does not support chroma subsampling")
        values["jpeg_subsampling"] = subsampling if subsampling in (0, 1, 2) else -1
        if isinstance(jpeg_tables, str) and jpeg_tables in presets:
            jpeg_tables = presets[jpeg_tables]["quantization"]
        if jpeg_tables == "keep":
            if image is None or image.format != "JPEG":
                raise ValueError("Cannot use 'keep' when original image is not a JPEG")
            jpeg_tables = getattr(image, "quantization", None)
        values["jpeg_qtables"] = validate_qtables(jpeg_tables) or []
        values["jpeg_qtable_quality"] = quality if isinstance(requested_quality, int) and requested_quality != -1 else -1
        values["jpeg_keep_rgb"] = bool(supplied.get("keep_rgb", False))
        for name in ("restart_marker_blocks", "restart_marker_rows"):
            values[f"jpeg_{name}"] = index(cast("SupportsIndex", supplied.get(name, 0))) & 0xFFFFFFFF
        streamtype = index(cast("SupportsIndex", supplied.get("streamtype", 0)))
        if not -(2**31) <= streamtype < 2**31:
            raise OverflowError("streamtype does not fit in a C int")
        values["jpeg_streamtype"] = streamtype
        smooth = supplied.get("smooth", 0)
        if not isinstance(smooth, int):
            raise TypeError("smooth must be an int")
        if not -(2**31) <= smooth < 2**31:
            raise OverflowError("smooth does not fit in a C int")
        values["jpeg_smooth"] = smooth
        for name in ("progressive", "optimize"):
            value = supplied.get(name, False)
            if name == "progressive":
                value = value or supplied.get("progression", False)
            if not isinstance(value, int):
                raise TypeError(f"{name} must be an int")
            values[f"jpeg_{name}"] = bool(value)
    if format == "PDF":
        pdf_dpi = supplied.get("dpi", 72.0)
        if isinstance(pdf_dpi, bool) or not isinstance(pdf_dpi, (int, float)):
            raise TypeError("dpi must be a number")
        try:
            pdf_dpi = float(pdf_dpi)
        except OverflowError as error:
            raise ValueError("dpi must be finite and positive") from error
        if not math.isfinite(pdf_dpi) or pdf_dpi <= 0:
            raise ValueError("dpi must be finite and positive")
        values["pdf_dpi"] = pdf_dpi
    if format == "TIFF":
        compression = supplied.get("compression", "raw")
        methods = {"raw": 0, "tiff_lzw": 1, "tiff_adobe_deflate": 2, "tiff_deflate": 2, "deflate": 2, "jpeg": 3}
        if not isinstance(compression, str) or compression not in methods:
            raise UnsupportedCodecError(f"unsupported TIFF compression {compression!r}", format=format, operation="encode")
        values["tiff_compression"] = methods[compression]
        big = supplied.get("big_tiff", False)
        if not isinstance(big, bool):
            raise TypeError("big_tiff must be a bool")
        values["tiff_big"] = big
        tiles = supplied.get("tile_size")
        if tiles is not None:
            if not isinstance(tiles, (tuple, list)) or len(tiles) != 2:
                raise TypeError("tile_size must contain a width and height")
            width = _bounded_int("tile width", tiles[0], 16, (1 << 32) - 1)
            height = _bounded_int("tile height", tiles[1], 16, (1 << 32) - 1)
            if width % 16 or height % 16:
                raise ValueError("TIFF tile dimensions must be positive multiples of 16")
            values["tiff_tile_size"] = (width, height)
        predictor = supplied.get("predictor", "none")
        if isinstance(predictor, str):
            predictor = {"none": 1, "horizontal": 2, "floating_point": 3}.get(predictor, 0)
        values["tiff_predictor"] = _bounded_int("TIFF predictor", predictor, 1, 3)
    return values


def _png_key_samples(mode: str, value: object, maximum: int) -> list[int]:
    """Validate the samples of a grayscale or RGB transparency key."""
    if mode == "RGB":
        if not isinstance(value, (tuple, list)) or len(value) != 3:
            raise TypeError("RGB transparency must contain three samples")
        samples = value
    else:
        samples = (value,)
    return [_bounded_int("transparency", sample, 0, maximum) for sample in samples]


def _png_color_key(mode: str, value: object, depth: int = 8) -> bytes:
    """Encode a PNG transparency key in the same sample range as the encoded raster."""
    maximum = 1 if mode == "1" else (1 << depth) - 1
    keys = _png_key_samples(mode, value, maximum)
    if depth > 8:
        keys = [(sample * 65535 + maximum // 2) // maximum for sample in keys]
    return struct.pack(">H" if len(keys) == 1 else ">3H", *keys)


def _bounded_int(name: str, value: object, minimum: int, maximum: int) -> int:
    """Require a non-boolean integer within inclusive bounds."""
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an int, got {value!r}")
    if not minimum <= value <= maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}, got {value!r}")
    return value


__all__ = [
    "AFFINE",
    "BICUBIC",
    "BILINEAR",
    "BOX",
    "EXTENT",
    "FLIP_LEFT_RIGHT",
    "FLIP_TOP_BOTTOM",
    "HAMMING",
    "LANCZOS",
    "MESH",
    "MKS2013",
    "MKS2021",
    "MODES",
    "NEAREST",
    "PERSPECTIVE",
    "QUAD",
    "ROTATE_90",
    "ROTATE_180",
    "ROTATE_270",
    "TRANSPOSE",
    "TRANSVERSE",
    "BandStatistics",
    "Exif",
    "Image",
    "ImageTransformHandler",
    "NBandImage",
    "Resampling",
    "SupportsGetData",
    "Transform",
    "Transpose",
    "blend",
    "composite",
    "decode",
    "from_pillow",
    "fromarray",
    "frombuffer",
    "frombytes",
    "getmodebandnames",
    "getmodebands",
    "getmodebase",
    "getmodetype",
    "linear_gradient",
    "open",
    "stack",
]
