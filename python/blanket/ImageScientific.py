"""Read FITS image planes and render single-frame DICOM rasters."""

from __future__ import annotations

from dataclasses import dataclass
from operator import index
from typing import TYPE_CHECKING

from . import Image
from ._blanket import _fits_hdus, _open_dicom, _open_fits
from ._io import read_bytes

if TYPE_CHECKING:
    from typing import BinaryIO

    from ._typing import FilePath

__all__ = ["FitsImageHDU", "fits_hdus", "open_dicom", "open_fits"]


@dataclass(frozen=True, slots=True)
class FitsImageHDU:
    """
    Describe an uncompressed FITS HDU that contains image samples.

    Attributes:
        index: Absolute zero-based HDU index, including earlier tables
            and empty HDUs. Pass this index to `open_fits`.
        axes: Axis lengths in FITS order, starting with width and then
            height if present.
        bitpix: Stored FITS sample type. Negative values indicate
            floating-point samples.
        extname: Extension name from `EXTNAME`, or None if absent.
        extver: Extension version from `EXTVER`, or None if absent.

    """

    index: int
    axes: tuple[int, ...]
    bitpix: int
    extname: str | None
    extver: int | None


def fits_hdus(fp: FilePath | BinaryIO) -> list[FitsImageHDU]:
    """
    List nonempty uncompressed image HDUs in file order.

    Args:
        fp: FITS filename, path-like object, or binary stream. Seekable
            streams are read from the start and restored to their original position.

    Returns:
        Descriptors with absolute indexes and axes in FITS order. Table
        HDUs and empty image HDUs count toward the indexes.

    Raises:
        UnidentifiedImageError: The input lacks a FITS primary signature.
        CorruptImageError: A FITS header or payload is malformed or truncated.

    Examples:
        ```python
        from blanket import ImageScientific

        for hdu in ImageScientific.fits_hdus("observation.fits"):
            print(hdu.index, hdu.extname, hdu.axes)
        ```

    """
    return [FitsImageHDU(hdu, tuple(axes), bitpix, name, version) for hdu, axes, bitpix, name, version in _fits_hdus(read_bytes(fp, restore_position=True))]


def _check_fits_size(size: tuple[int, int]) -> None:
    Image._decompression_bomb_check(size, format="FITS")


def open_fits(fp: FilePath | BinaryIO, *, hdu: int = 0, plane: int = 0) -> Image.Image:
    """
    Decode one FITS image plane into physical sample values.

    Apply `BSCALE` and `BZERO` to stored values and map integer `BLANK`
    samples to NaN. Reverse FITS row order to match the orientation of
    `Image.open`. A one-dimensional plane has one row.

    Args:
        fp: FITS filename, path-like object, or binary stream. Seekable
            streams are read from the start.
        hdu: Absolute zero-based HDU index. Tables and empty HDUs count
            toward the index. Use `fits_hdus` to find image indexes.
        plane: Zero-based plane index within the selected HDU. Axis 3
            varies fastest, followed by axis 4 and any remaining axes.

    Returns:
        A single image in `L`, `I;16`, or `I` when the declared sample
        mapping fits. Floating-point, fractional, wider, and NaN-bearing
        data use `F` with float32 precision.

    Raises:
        IndexError: The HDU or plane index is negative or out of range,
            or the selected HDU contains no supported image plane.
        UnidentifiedImageError: The input lacks a FITS primary signature.
        CorruptImageError: A FITS header or payload is malformed or truncated.
        CodecResourceLimitError: The raster exceeds the native codec size limit.
        DecompressionBombError: The raster exceeds twice `Image.MAX_IMAGE_PIXELS`.

    Examples:
        ```python
        from blanket import ImageScientific

        [science] = [hdu for hdu in ImageScientific.fits_hdus("observation.fits") if hdu.extname == "SCI"]
        with ImageScientific.open_fits("observation.fits", hdu=science.index) as image:
            print(image.size, image.mode)
        ```

    """
    hdu, plane = index(hdu), index(plane)
    if hdu < 0 or plane < 0:
        raise IndexError("FITS HDU and plane indexes must be nonnegative")
    return Image.Image(_open_fits(read_bytes(fp), hdu, plane, _check_fits_size))


def _check_dicom_size(size: tuple[int, int]) -> None:
    Image._decompression_bomb_check(size, format="DICOM")


def open_dicom(fp: FilePath | BinaryIO, *, center: float | None = None, width: float | None = None, bit_depth: int = 8) -> Image.Image:
    """
    Render a single monochrome DICOM Part 10 frame.

    Accept native 8- or 16-bit pixels in Implicit VR Little Endian,
    Explicit VR Little Endian, or Explicit VR Big Endian, and 8-bit
    Baseline JPEG. Apply rescale slope and intercept before windowing.
    Invert MONOCHROME1 after windowing.

    Args:
        fp: DICOM filename, path-like object, or binary stream. Seekable
            streams are read from the start.
        center: Finite center of an explicit DICOM `LINEAR` window in
            rescaled sample units. Supply it together with width.
        width: Finite width of the explicit window in rescaled units,
            at least one. With both window arguments omitted, use the
            first stored `LINEAR`, `LINEAR_EXACT`, or `SIGMOID` window.
            With no stored window, map the observed sample range across
            the output range and map a constant range to zero before inversion.
        bit_depth: Output precision, either 8 or 16.

    Returns:
        A windowed grayscale image in `L` for 8-bit output or `I;16`
        for 16-bit output.

    Raises:
        ValueError: The explicit window or output depth is invalid.
        UnidentifiedImageError: The input lacks a DICOM Part 10 signature.
        UnsupportedCodecError: The transfer syntax, frame layout, or
            required LUT transformation is unsupported.
        CorruptImageError: The DICOM file or its JPEG stream is malformed.
        CodecResourceLimitError: A native codec size or parsing limit is exceeded.
        DecompressionBombError: The raster exceeds twice `Image.MAX_IMAGE_PIXELS`.

    Examples:
        ```python
        from blanket import ImageScientific

        with ImageScientific.open_dicom("scan.dcm", center=40, width=400, bit_depth=16) as image:
            image.save("scan.png")
        ```

    """
    bit_depth = index(bit_depth)
    if bit_depth not in (8, 16):
        raise ValueError("DICOM output bit depth must be 8 or 16")
    return Image.Image(_open_dicom(read_bytes(fp), center, width, bit_depth, _check_dicom_size))
