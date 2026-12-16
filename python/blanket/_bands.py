"""Planar rasters with independently typed bands."""

from __future__ import annotations

from dataclasses import dataclass
from operator import index
from typing import TYPE_CHECKING

from ._blanket import stat_band, stat_bands

if TYPE_CHECKING:
    from collections.abc import Iterable
    from typing import SupportsIndex

    from .Image import Image


@dataclass(frozen=True, slots=True)
class BandStatistics:
    """
    Statistics over the finite, selected samples of one band.

    Attributes:
        count: Number of samples included in the calculation.
        extrema: The ``(minimum, maximum)`` sample values, or None when count is zero.
        mean: Arithmetic mean of the samples, or None when count is zero.
        variance: Population variance, calculated by dividing the sum of squared
            deviations from the mean by count. None when count is zero.

    """

    count: int
    extrema: tuple[float, float] | None
    mean: float | None
    variance: float | None


class NBandImage:
    """
    An ordered raster of one or more equal-sized, single-band images.

    Each band retains its sample mode and bit depth. The raster owns snapshots
    of its input planes, and extracted planes can be edited independently.
    Band indices run from zero through ``len(raster) - 1``.

    Examples:
        ```python
        from blanket import Image

        raster = Image.stack(Image.new("L", (8, 8), value) for value in range(6))
        assert len(raster) == 6
        assert raster.size == (8, 8)
        ```

    """

    __slots__ = ("_planes",)

    def __init__(self, bands: Iterable[Image]) -> None:
        """
        Snapshot bands in input order, requiring a common size.

        Args:
            bands: Iterable of single-band images in mode `1`, `L`, `I`,
                any `I;16` variant, or `F`. Modes and bit depths may differ.

        Raises:
            ValueError: The iterable is empty, a band is closed or has an
                unsupported mode, or the bands have different sizes.

        """
        planes = tuple(plane.copy() for plane in bands)
        if not planes:
            raise ValueError("stack requires at least one band")
        size = planes[0].size
        for plane in planes:
            if plane.mode == "P" or len(plane.getbands()) != 1:
                raise ValueError("stack requires single-band sample images")
            if plane.size != size:
                raise ValueError("stack requires bands of the same size")
        self._planes = planes

    @property
    def size(self) -> tuple[int, int]:
        """
        Return the common dimensions of the bands.

        Returns:
            The ``(width, height)`` of each band in pixels.

        """
        return self._planes[0].size

    def __len__(self) -> int:
        """Return the number of bands."""
        return len(self._planes)

    def getchannel(self, channel: SupportsIndex) -> Image:
        """
        Extract an independent image at a zero-based band index.

        Args:
            channel: Index of the band to extract.

        Returns:
            A single-band image with the original mode and bit depth.

        Raises:
            TypeError: The channel is not an integer index.
            ValueError: The index is negative or greater than or equal to the band count.

        Examples:
            ```python
            from blanket import Image

            raster = Image.stack(Image.new("L", (8, 8), value) for value in range(6))
            sixth = raster.getchannel(5)
            assert sixth.getpixel((0, 0)) == 5
            ```

        """
        return self._planes[self._band_index(channel)].copy()

    def split(self) -> tuple[Image, ...]:
        """
        Extract independent single-band images in raster order.

        Returns:
            One editable image per band, with each band's original mode and bit depth.

        Examples:
            ```python
            from blanket import Image

            raster = Image.stack([Image.new("L", (8, 8), 40), Image.new("F", (8, 8), 0.5)])
            grayscale, floats = raster.split()
            assert (grayscale.mode, floats.mode) == ("L", "F")
            ```

        """
        return tuple(plane.copy() for plane in self._planes)

    def select(self, channels: Iterable[SupportsIndex]) -> NBandImage:
        """
        Select bands in the requested order, allowing repeats.

        Args:
            channels: Zero-based band indices in output order.

        Returns:
            A raster with one band for each index, including repeated indices.

        Raises:
            TypeError: A channel is not an integer index.
            ValueError: The iterable is empty or an index is out of range.

        Examples:
            ```python
            from blanket import Image

            raster = Image.stack(Image.new("L", (8, 8), value) for value in range(6))
            selection = raster.select([5, 0, 5])
            assert [band.mean for band in selection.statistics()] == [5.0, 0.0, 5.0]
            ```

        """
        planes = tuple(self._planes[self._band_index(channel)] for channel in channels)
        if not planes:
            raise ValueError("select requires at least one band")
        return self._from_planes(planes)

    @staticmethod
    def _from_planes(planes: tuple[Image, ...]) -> NBandImage:
        """Share already validated snapshot planes between selections."""
        selected = object.__new__(NBandImage)
        selected._planes = planes
        return selected

    def reorder(self, channels: Iterable[SupportsIndex]) -> NBandImage:
        """
        Reorder every band in the raster.

        Args:
            channels: A permutation of the zero-based band indices.

        Returns:
            A raster with the same bands in the requested order.

        Raises:
            TypeError: A channel is not an integer index.
            ValueError: An index is out of range, missing, or repeated.

        Examples:
            ```python
            from blanket import Image

            raster = Image.stack(Image.new("L", (8, 8), value) for value in range(6))
            reversed_bands = raster.reorder(reversed(range(len(raster))))
            assert reversed_bands.getchannel(0).getpixel((0, 0)) == 5
            ```

        """
        order = tuple(self._band_index(channel) for channel in channels)
        if len(order) != len(self) or len(set(order)) != len(self):
            raise ValueError("reorder requires each band index exactly once")
        return self._from_planes(tuple(self._planes[i] for i in order))

    def statistics(self, mask: Image | None = None) -> tuple[BandStatistics, ...]:
        """
        Compute sample statistics for each band in raster order.

        Floating-point bands exclude NaNs and positive and negative infinity.
        Other samples are measured at their original depth.

        Args:
            mask: Optional equal-sized image in mode `1` or 8-bit `L`.
                Nonzero mask pixels select the corresponding sample in every band.

        Returns:
            One `BandStatistics` record per band. If no samples contribute,
            the count is zero and the extrema, mean, and variance are None.

        Raises:
            ValueError: The mask is closed or has an unsupported mode, depth, or size.

        Examples:
            ```python
            from blanket import Image

            raster = Image.stack(Image.new("F", (2, 1), value) for value in range(6))
            mask = Image.frombytes("L", (2, 1), bytes([255, 0]))
            last = raster.statistics(mask)[-1]
            assert (last.count, last.extrema, last.mean, last.variance) == (1, (5.0, 5.0), 5.0, 0.0)
            ```

        """
        native_mask = None
        if mask is not None:
            mask = mask.copy()
            if mask.mode not in ("1", "L") or mask.bit_depth != 8 or mask.size != self.size:
                raise ValueError("bad mask mode or size")
            native_mask = mask._native
        if len(self._planes) == 1:
            return (BandStatistics(*stat_band(self._planes[0]._native, native_mask)),)
        planes = [plane._native for plane in self._planes]
        # select() may repeat the same native snapshot many times.
        unique = list(dict.fromkeys(planes))
        results = stat_bands(unique, native_mask)
        if len(unique) != len(planes):
            by_plane = dict(zip(unique, results, strict=True))
            return tuple(BandStatistics(*by_plane[plane]) for plane in planes)
        return tuple(BandStatistics(*result) for result in results)

    def _band_index(self, channel: SupportsIndex) -> int:
        channel = index(channel)
        if not 0 <= channel < len(self):
            raise ValueError("band index out of range")
        return channel
