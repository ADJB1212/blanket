"""Per-band image statistics backed by native histogram and reduction kernels."""

from __future__ import annotations

from functools import cached_property
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ._blanket import _StatHistogram

from . import Image
from ._blanket import stat_count, stat_extrema, stat_histogram, stat_median, stat_normalize, stat_snapshot, stat_sqrt, stat_sum, stat_variance

__all__ = ["Global", "Stat"]


class Stat:
    """Calculate statistics from an image or a list of histogram counts.

    Supported image modes include `1`, `L`, `LA`, `P`, `PA`, `RGB`, `RGBA`,
    `HSV`, `CMYK`, `YCbCr`, and `LAB`. A mask selects pixels with any nonzero
    1 or L value. Histograms contain 256 nonnegative integer counts per band, each
    fitting in an unsigned 64-bit integer. Results are computed lazily and
    cached, as in Pillow.

    High-depth `L`/`RGB`/`RGBA` and `I;16` variants use full sample values,
    including alpha. Their `h` histogram has `2 ** bit_depth` bins per band.
    Empty extrema are `(maximum, 0)` and the empty median is `maximum`.
    Histogram-list input continues to use 256 bins per band.
    """

    def __init__(self, image_or_list: Image.Image | list[int], mask: Image.Image | None = None) -> None:
        """Configure Stat.

        Args:
            image_or_list: An image or a histogram with 256 nonnegative integer counts per band.
            mask: Optional 1 or 8-bit L mask; zero mask values are excluded.

        Raises:
            TypeError: The first argument is neither an image nor a histogram list.
            ValueError: The histogram length is not a multiple of the bin count.

        Examples:
            ```python
            from blanket import Image, ImageStat

            image = Image.new("RGB", (8, 8), (40, 100, 180))
            statistics = ImageStat.Stat(image)
            print(statistics.mean)
            ```
        """
        self._bins = 256
        self._histogram: list[int] | _StatHistogram
        if isinstance(image_or_list, list):
            self.h = image_or_list
        elif isinstance(image_or_list, Image.Image):
            if type(image_or_list) is Image.Image:
                image_or_list.load()
                if mask is not None:
                    mask.load()
                if image_or_list.bit_depth in (10, 12, 16):
                    self._bins = 1 << image_or_list.bit_depth
                self._histogram = stat_snapshot(image_or_list._native, mask._native if mask is not None else None)
            elif image_or_list.bit_depth in (10, 12, 16):
                self._bins = 1 << image_or_list.bit_depth
                self.h = stat_histogram(image_or_list._native, mask._native if mask is not None else None)
            else:
                self.h = image_or_list.histogram(mask)
        else:
            raise TypeError("first argument must be image or list")
        length = len(self._histogram)
        if length % self._bins:
            raise ValueError("histogram must contain 256 bins per band")
        self._band_count = length // self._bins

    @property
    def h(self) -> list[int]:
        """Materialize the mutable histogram only when it is requested.

        Returns:
            Bin counts for every band.

        Examples:
            ```python
            from blanket import Image, ImageStat

            image = Image.new("L", (4, 4), 128)
            histogram = ImageStat.Stat(image).h
            count = histogram[128]
            ```
        """
        histogram = self._histogram
        if not isinstance(histogram, list):
            histogram = histogram.tolist()
            self._histogram = histogram
        return histogram

    @h.setter
    def h(self, histogram: list[int]) -> None:
        """Retain a mutable histogram for subsequent uncached calculations.

        Args:
            histogram: Replacement bin counts.
        """
        self._histogram = histogram

    def __getstate__(self) -> dict[str, object]:
        """Serialize native histogram storage as a list for pickling."""
        state = self.__dict__.copy()
        histogram = self._histogram
        state["_histogram"] = histogram if isinstance(histogram, list) else histogram.tolist()
        return state

    @cached_property
    def bands(self) -> list[int]:
        """Band indices, materialized only when requested.

        Examples:
            ```python
            from blanket import Image, ImageStat

            image = Image.new("RGB", (8, 8), (40, 100, 180))
            statistics = ImageStat.Stat(image)
            print(statistics.bands)
            ```

        Returns:
            Band indexes from zero through the last band.
        """
        return list(range(self._band_count))

    @cached_property
    def extrema(self) -> list[tuple[int, int]]:
        """Lowest and highest occupied bin per band; (maximum, 0) if empty.

        Examples:
            ```python
            from blanket import Image, ImageStat

            image = Image.new("RGB", (8, 8), (40, 100, 180))
            statistics = ImageStat.Stat(image)
            print(statistics.extrema)
            ```

        Returns:
            ``(minimum, maximum)`` occupied bins for each band.
        """
        return stat_extrema(self._histogram, self._bins)

    @cached_property
    def count(self) -> list[int]:
        """Number of selected pixels in each band.

        Examples:
            ```python
            from blanket import Image, ImageStat

            image = Image.new("RGB", (8, 8), (40, 100, 180))
            statistics = ImageStat.Stat(image)
            print(statistics.count)
            ```

        Returns:
            Selected pixel counts, one per band.
        """
        return stat_count(self._histogram, self._bins)

    @cached_property
    def sum(self) -> list[int | float]:
        """Sum of pixel values in each band.

        Examples:
            ```python
            from blanket import Image, ImageStat

            image = Image.new("RGB", (8, 8), (40, 100, 180))
            statistics = ImageStat.Stat(image)
            print(statistics.sum)
            ```

        Returns:
            Sums of selected samples, one per band.
        """
        return stat_sum(self._histogram, False, self._bins)

    @cached_property
    def sum2(self) -> list[int | float]:
        """Sum of squared pixel values in each band.

        Examples:
            ```python
            from blanket import Image, ImageStat

            image = Image.new("RGB", (8, 8), (40, 100, 180))
            statistics = ImageStat.Stat(image)
            print(statistics.sum2)
            ```

        Returns:
            Sums of squared selected samples, one per band.
        """
        return stat_sum(self._histogram, True, self._bins)

    @cached_property
    def mean(self) -> list[float]:
        """Arithmetic mean in each band, or zero for empty bands.

        Examples:
            ```python
            from blanket import Image, ImageStat

            image = Image.new("RGB", (8, 8), (40, 100, 180))
            statistics = ImageStat.Stat(image)
            print(statistics.mean)
            ```

        Returns:
            Arithmetic means, or zero for an empty band.
        """
        return stat_normalize(self.sum, self.count)

    @cached_property
    def median(self) -> list[int]:
        """Upper median in each band, or the maximum sample value if empty.

        Examples:
            ```python
            from blanket import Image, ImageStat

            image = Image.new("RGB", (8, 8), (40, 100, 180))
            statistics = ImageStat.Stat(image)
            print(statistics.median)
            ```

        Returns:
            Upper medians, or the maximum sample value for an empty band.
        """
        return stat_median(self._histogram, self.count, self._bins)

    @cached_property
    def rms(self) -> list[float]:
        """Root mean square in each band, or zero for empty bands.

        Examples:
            ```python
            from blanket import Image, ImageStat

            image = Image.new("RGB", (8, 8), (40, 100, 180))
            statistics = ImageStat.Stat(image)
            print(statistics.rms)
            ```

        Returns:
            Root-mean-square values, or zero for an empty band.
        """
        return stat_sqrt(stat_normalize(self.sum2, self.count))

    @cached_property
    def var(self) -> list[float]:
        """Population variance in each band, or zero for empty bands.

        Examples:
            ```python
            from blanket import Image, ImageStat

            image = Image.new("RGB", (8, 8), (40, 100, 180))
            statistics = ImageStat.Stat(image)
            print(statistics.var)
            ```

        Returns:
            Population variances, or zero for an empty band.
        """
        if self._bins > 256:
            return stat_variance(self._histogram, self.count, self.sum, self._bins)
        return stat_normalize(self.sum2, self.count, self.sum)

    @cached_property
    def stddev(self) -> list[float]:
        """Population standard deviation in each band.

        Examples:
            ```python
            from blanket import Image, ImageStat

            image = Image.new("RGB", (8, 8), (40, 100, 180))
            statistics = ImageStat.Stat(image)
            print(statistics.stddev)
            ```

        Returns:
            Population standard deviations, one per band.
        """
        return stat_sqrt(self.var)


Global = Stat
