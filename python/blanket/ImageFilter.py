"""Pillow-compatible filters backed by native Rust pixel kernels.

Convolution, rank, and blur filters operate on 8-bit images, including `1`,
`LA`, `PA`, `HSV`, `CMYK`, `YCbCr`, and `LAB`.
They also support 10/12/16-bit `L`/`RGB`/`RGBA` and `I;16` variants without
reducing precision. Kernel offsets and unsharp thresholds use sample units;
rounding and border rules follow the corresponding 8-bit filters. Color3DLUT
normalizes high-depth RGB/RGBA inputs and retains their depth on output.
Signed I images support convolution and rank filters; F images support rank
filters. Convolution clips negative I results to zero and saturates overflow.
Nonfinite convolution intermediates use saturating casts, with NaN becoming zero.
"""

from __future__ import annotations

__lazy_modules__ = {"collections.abc", "blanket._blanket", "itertools", "math"}

from abc import ABC, abstractmethod
from dataclasses import dataclass
from itertools import product
from math import isfinite
from typing import TYPE_CHECKING, cast

from . import Image, ImagePath
from ._blanket import (
    filter_bilateral,
    filter_blur,
    filter_canny,
    filter_clahe,
    filter_corners,
    filter_distance_field,
    filter_edge_paths,
    filter_gradients,
    filter_hough_circles,
    filter_hough_lines,
    filter_inpaint,
    filter_isolines,
    filter_kernel,
    filter_lut,
    filter_mode,
    filter_radon,
    filter_rank,
    filter_richardson_lucy,
    filter_unsharp,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator, Sequence
    from typing import Protocol, Self, SupportsInt

    from ._blanket import _Image

    class _FlatTable(Protocol):
        def __len__(self) -> int: ...

        def __iter__(self) -> Iterator[float]: ...

        def __getitem__(self, key: slice, /) -> Sequence[float]: ...

    class _ArrayTable(Protocol):
        def __len__(self) -> int: ...

        @property
        def shape(self) -> tuple[int, ...]: ...

        def copy(self) -> Self: ...

        def reshape(self, size: int, /) -> Self: ...


@dataclass(frozen=True, slots=True)
class HoughLine:
    """A line detected by its normal angle and signed offset.

    Attributes:
        rho: Signed distance in pixels from the image center along the normal.
        theta: Normal angle in degrees from positive x toward positive y.
        votes: Number of edge pixels that voted for the selected detector bin.
        score: Fraction of visible pixels in that bin that voted, from zero to one.
    """

    rho: float
    theta: float
    votes: int
    score: float


@dataclass(frozen=True, slots=True)
class HoughCircle:
    """A circle peak with an in-image center and a visible-support score.

    Attributes:
        x: Center column in pixels from the left edge.
        y: Center row in pixels from the top edge.
        radius: Radius in pixels.
        votes: Number of edge pixels on the rasterized perimeter.
        score: Fraction of the visible perimeter covered by edge pixels,
            from zero to one. A clipped circle can score one.
    """

    x: int
    y: int
    radius: int
    votes: int
    score: float


def inpaint(image: Image.Image, mask: Image.Image, *, patch_radius: int = 1, search_radius: int = 24) -> Image.Image:
    """Fill small holes by copying samples from nearby exemplar patches.

    Start at the hole boundary with the most known neighbors. Compare the
    known part of that patch to fully unmasked candidate patches by squared
    sample error. Break ties by distance and then row-major order. Reuse
    restored samples as context, and copy donor samples from the original
    image. Keep the original mode, depth, palette, and unmasked pixels.

    Args:
        image: Source image in any supported raster mode. Indexed images are
            matched in index units. All stored bands participate in matching.
        mask: Same-sized mode `1` or 8-bit `L` image. Nonzero pixels mark holes.
        patch_radius: Radius of a square patch in pixels, from 1 to 5.
        search_radius: Maximum offset on either axis between patch centers,
            from 1 to 64 pixels.

    Returns:
        An independent image with the masked pixels filled.

    Raises:
        ValueError: The mask or radii are invalid, a hole has no eligible donor
            in its search window, or the mask or patch comparison exceeds the
            work limit. The mask may cover at most 4,096 pixels.

    Examples:
        ```python
        from blanket import Image, ImageFilter

        image = Image.new("L", (9, 9), 120)
        mask = Image.new("1", image.size)
        mask.putpixel((4, 4), 255)
        image.putpixel((4, 4), 0)
        restored = ImageFilter.inpaint(image, mask)
        assert restored.getpixel((4, 4)) == 120
        ```
    """
    image.load()
    mask.load()
    result = Image.Image(filter_inpaint(image._native, mask._native, patch_radius, search_radius))
    result.info.update(image._metadata_info())
    return result


def richardson_lucy(image: Image.Image, psf: Sequence[Sequence[float]], *, iterations: int = 10) -> Image.Image:
    """Deblur a float image with a caller-supplied point-spread function.

    Use zero extension outside the image and normalize the adjoint update for
    the observations available at each location. Treat NaN and infinities as
    missing observations and preserve them at their original positions in
    the result. Alpha is copied unchanged. Restored samples retain float units
    and can exceed the largest observed sample.

    Args:
        image: `F`, `RGB;F`, or `RGBA;F` image. Finite color samples must be
            nonnegative. RGB channels are restored independently.
        psf: Rectangular rows of finite, nonnegative blur weights. Each
            dimension must be odd and at most 63. The center is the kernel
            origin. Positive weights are normalized to sum to one.
        iterations: Number of updates from 1 to 100. More iterations can
            recover detail and amplify noise.

    Returns:
        A new float image of the same mode and dimensions as the source.

    Raises:
        ValueError: The image, PSF, or iteration count is invalid, or the
            convolution work exceeds its limit.

    Examples:
        ```python
        from blanket import Image, ImageFilter

        image = Image.new("F", (12, 12), 1.0)
        restored = ImageFilter.richardson_lucy(image, [[0.25, 0.5, 0.25]], iterations=5)
        ```
    """
    image.load()
    result = Image.Image(filter_richardson_lucy(image._native, [list(row) for row in psf], iterations))
    result.info.update(image._metadata_info())
    return result


def radon(image: Image.Image, angles: Sequence[float]) -> Image.Image:
    """Project scalar samples into a Radon sinogram.

    A sample contributes to its two neighboring detector bins in proportion
    to its projected position. Nonfinite samples are skipped.

    Args:
        image: Nonempty scalar raster in mode `1`, `L`, `I`, `F`,
            or an `I;16` variant. Projection uses stored sample values.
        angles: Nonempty sequence of finite angles in degrees from positive
            x toward positive y. Rows follow the supplied order.

    Returns:
        An `F` image with one row per angle and signed detector offsets
        in pixels across columns. Zero is at the middle column.

    Raises:
        ValueError: The image or angles are invalid, or the projection exceeds
            4,194,304 detector cells or 134,217,728 pixel-angle pairs.

    Examples:
        ```python
        from blanket import Image, ImageFilter

        image = Image.new("L", (5, 5))
        image.putpixel((3, 2), 1)
        sinogram = ImageFilter.radon(image, [0, 90])
        assert sinogram.get_flattened_data().count(1.0) == 2
        ```
    """
    return Image.Image(filter_radon(image._native, list(angles)))


def hough_lines(edge_mask: Image.Image, *, angles: Sequence[float] | None = None, min_votes: int = 1, max_results: int = 10) -> list[HoughLine]:
    """Find line peaks in an edge mask using a Hough transform.

    Args:
        edge_mask: Nonempty `1` or `L` image. Nonzero samples mark edges.
        angles: Candidate normal angles in degrees in the interval
            `[0, 180)`. Defaults to the integer angles from 0 through 179.
        min_votes: Positive minimum number of votes required per peak.
        max_results: Maximum number of peaks to return, from 1 to 128.

    Returns:
        Line records ordered by descending votes after suppression of nearby
        peaks. An empty list indicates that no peak met the vote threshold.

    Raises:
        ValueError: The mask, angles, or controls are invalid, or the
            accumulator or voting work exceeds its limit.

    Examples:
        ```python
        from blanket import Image, ImageFilter

        edges = Image.new("1", (5, 5))
        for y in range(5):
            edges.putpixel((2, y), 255)
        [line] = ImageFilter.hough_lines(edges, angles=[0], min_votes=5)
        assert (line.rho, line.theta, line.votes, line.score) == (0, 0, 5, 1)
        ```
    """
    records = filter_hough_lines(edge_mask._native, None if angles is None else list(angles), min_votes, max_results)
    return [HoughLine(*record) for record in records]


def hough_circles(edge_mask: Image.Image, radii: Sequence[int], *, min_votes: int = 1, max_results: int = 10) -> list[HoughCircle]:
    """Find circle peaks for specified radii using a Hough transform.

    Args:
        edge_mask: Nonempty `1` or `L` image. Nonzero samples mark edges.
        radii: Nonempty sequence of candidate integer radii from 1 to 8192 pixels.
        min_votes: Positive minimum number of votes required per peak.
        max_results: Maximum number of peaks to return, from 1 to 128.

    Returns:
        Circle records ordered by descending votes after suppression of nearby
        peaks. Centers use the image's top-left origin and can lie on its border.
        An empty list indicates that no peak met the vote threshold.

    Raises:
        ValueError: The mask, radii, or controls are invalid, or the
            accumulator or voting work exceeds its limit.

    Examples:
        ```python
        from blanket import Image, ImageFilter

        edges = Image.new("L", (5, 5))
        for point in [(2, 1), (1, 2), (3, 2), (2, 3)]:
            edges.putpixel(point, 255)
        [circle] = ImageFilter.hough_circles(edges, [1], min_votes=4)
        assert (circle.x, circle.y, circle.radius) == (2, 2, 1)
        ```
    """
    return [HoughCircle(*record) for record in filter_hough_circles(edge_mask._native, list(radii), min_votes, max_results)]


def bilateral(image: Image.Image, radius: int = 2, *, range_sigma: float = 0.1, spatial_sigma: float | None = None, border: str = "reflect") -> Image.Image:
    """Smooth local variations while preserving edges with large color differences.

    Args:
        image: Nonempty L, LA, RGB, RGBA, or I;16 variant image.
        radius: Half-width of the square window in pixels, from 0 to 32.
            A radius of zero returns a copy.
        range_sigma: Finite positive standard deviation in normalized color units.
            Color distance uses grayscale intensity or Euclidean RGB distance
            after scaling samples by the maximum for their bit depth.
        spatial_sigma: Finite positive standard deviation in pixels.
            Defaults to the larger of one pixel and half the radius.
        border: ``clamp`` repeats the closest pixel, ``reflect`` mirrors with
            repeated edge pixels, and ``wrap`` tiles the image.

    The result keeps the current frame's mode, dimensions, bit depth, and
    metadata. Explicit alpha samples are copied and hidden colors participate
    in filtering. Convert color-key transparency to an alpha channel first
    to preserve its coverage.

    Examples:
        ```python
        from blanket import ImageFilter

        smoothed = ImageFilter.bilateral(image, radius=3, range_sigma=0.08)
        ```
    """
    if not isinstance(image, Image.Image):
        raise TypeError("image must be a Blanket Image")
    image.load()
    result = Image.Image(filter_bilateral(image._native, radius, range_sigma, spatial_sigma, border))
    result.info.update(image._metadata_info())
    return result


def clahe(image: Image.Image, *, tiles: tuple[int, int] = (8, 8), clip_limit: float = 2.0) -> Image.Image:
    """Adjust local contrast with contrast-limited adaptive histogram equalization.

    Args:
        image: Nonempty L, LA, RGB, RGBA, or I;16 variant image.
        tiles: Grid of ``(columns, rows)`` with 1 to 64 tiles per axis.
            Counts are capped at the image dimensions.
        clip_limit: Finite nonnegative multiplier of the mean histogram bin count.
            Positive limits clip at a minimum of one count per bin before evenly
            redistributing the excess. Zero disables clipping.

    Each tile builds a 256-bin cumulative histogram of grayscale intensity or
    RGB value (the largest channel). Tile mappings blend bilinearly between
    tile centers. A tile with constant intensity or value uses an identity
    mapping. Wide samples interpolate within each histogram bin. RGB channels
    scale together to the new value, and black maps to neutral gray when lifted.

    The result keeps the current frame's mode, dimensions, bit depth, and
    metadata. Explicit alpha samples are copied and hidden colors participate
    in filtering. Convert color-key transparency to an alpha channel first
    to preserve its coverage.

    Examples:
        ```python
        from blanket import ImageFilter

        adjusted = ImageFilter.clahe(image, tiles=(4, 6), clip_limit=2.0)
        ```
    """
    if not isinstance(image, Image.Image):
        raise TypeError("image must be a Blanket Image")
    image.load()
    result = Image.Image(filter_clahe(image._native, tiles, clip_limit))
    result.info.update(image._metadata_info())
    return result


def distance_field(mask: Image.Image, *, threshold: float = 0.5, max_distance: float | None = None) -> Image.Image:
    """Return signed distances in pixels as a mode F image.

    Bilevel masks use their on/off samples. L masks use normalized intensity
    and LA, RGBA, and RGBA;F masks use alpha. Samples at or above the threshold
    are inside. Each distance is the Euclidean distance to the closest pixel
    center of the opposite class, minus half a pixel. Values are positive
    inside and negative outside.

    The absolute value is capped at `max_distance`, which defaults to the
    image diagonal. Uniform masks take this cap everywhere with the
    corresponding sign. Pixels beyond the image bounds are ignored.

    Args:
        mask: A nonempty bilevel, grayscale, or alpha mask.
        threshold: Inclusive inside cutoff in [0, 1] for grayscale or alpha.
        max_distance: Optional finite positive distance cap in pixels.

    Returns:
        A mode F image with the mask's dimensions.

    Examples:
        ```python
        from blanket import Image, ImageFilter

        mask = Image.new("L", (9, 9))
        mask.paste(255, (2, 2, 7, 7))
        field = ImageFilter.distance_field(mask, max_distance=4)
        ```
    """
    if not isinstance(mask, Image.Image):
        raise TypeError("mask must be a Blanket Image")
    mask.load()
    result = Image.Image(filter_distance_field(mask._native, threshold, max_distance))
    result.info.update(mask._metadata_info())
    return result


def _gradients(image: Image.Image, operator: str) -> tuple[Image.Image, Image.Image]:
    """Wrap native derivatives and retain source metadata."""
    if not isinstance(image, Image.Image):
        raise TypeError("image must be a Blanket Image")
    image.load()
    gx, gy = filter_gradients(image._native, operator)
    results = Image.Image(gx), Image.Image(gy)
    for result in results:
        result.info.update(image._metadata_info())
    return results


def sobel(image: Image.Image) -> tuple[Image.Image, Image.Image]:
    """Return signed x/y Sobel derivatives as two mode ``F`` images.

        Args:
            image: Nonempty L, LA, RGB, RGBA, I;16 variant, F, RGB;F, or RGBA;F image.

        Integer samples are normalized by their depth (8/10/12/16 bits); float
        color samples must be finite and in [0, 1]. RGB luminance uses
        0.299 R + 0.587 G + 0.114 B. Alpha, ICC, and EXIF orientation are ignored.
        Composite first to include transparency in the displayed appearance.

        Use the 3x3 x kernel [-1, 0, 1; -2, 0, 2; -1, 0, 1] divided by 8,
        and its transpose for y. Positive derivatives point right and down.
        Borders replicate the nearest pixel, including for one-pixel dimensions.
    Output size and metadata match the current frame; the source is unchanged.

    Returns:
        Horizontal and vertical derivative images in mode ``F``.

    Raises:
        ValueError: The image is empty or its mode is unsupported.

    Examples:
            ```python
            from blanket import Image, ImageFilter

            image = Image.new("L", (32, 32))
            gx, gy = ImageFilter.sobel(image)
            ```
    """
    return _gradients(image, "sobel")


def scharr(image: Image.Image) -> tuple[Image.Image, Image.Image]:
    """Return signed x/y Scharr derivatives as two mode ``F`` images.

        Args:
            image: Nonempty image in one of the modes supported by ``sobel``.

        Use the 3x3 x kernel [-3, 0, 3; -10, 0, 10; -3, 0, 3] divided by 32,
        and its transpose for y. Sample normalization, luminance, alpha handling,
    replicated borders, and metadata follow ``sobel``.

    Returns:
        Horizontal and vertical derivative images in mode ``F``.

    Raises:
        ValueError: The image is empty or its mode is unsupported.

    Examples:
            ```python
            from blanket import Image, ImageFilter

            image = Image.new("L", (32, 32))
            gx, gy = ImageFilter.scharr(image)
            ```
    """
    return _gradients(image, "scharr")


def canny(image: Image.Image, low_threshold: float = 0.1, high_threshold: float = 0.2, *, sigma: float = 1.0) -> Image.Image:
    """Return Canny edges as a mode ``L`` mask containing only 0 and 255.

    Args:
        image: Nonempty image in one of the modes supported by ``sobel``.
        low_threshold: Weak-edge threshold in normalized gradient units.
        high_threshold: Strong-edge threshold; 0 <= low <= high <= 1, both finite.
        sigma: Gaussian standard deviation in pixels, finite and in [0, 32].
            Zero disables smoothing; otherwise support is ceil(3 * sigma).

    Sample normalization, luminance, and alpha handling follow ``sobel``.
    Apply separable Gaussian smoothing with replicated borders, normalized
    Sobel gradients, Euclidean magnitude, four-direction nonmaximum suppression,
    and eight-connected hysteresis. Threshold comparisons are inclusive, but
    zero magnitude never forms an edge. Equal adjacent maxima keep the first
    along the selected positive neighbor offset. The outermost border is zero;
    dimensions below three therefore produce a blank mask. Output retains the
    current frame's size and metadata without editing the source.

    Returns:
        A mode ``L`` mask whose samples are only 0 or 255.

    Raises:
        TypeError: ``image`` is not a Blanket image.
        ValueError: A threshold, sigma, or image mode is unsupported.

    Examples:
        ```python
        from blanket import Image, ImageFilter

        image = Image.new("L", (32, 32))
        edges = ImageFilter.canny(image, 0.1, 0.2, sigma=1.0)
        ```
    """
    if not isinstance(image, Image.Image):
        raise TypeError("image must be a Blanket Image")
    image.load()
    result = Image.Image(filter_canny(image._native, low_threshold, high_threshold, sigma))
    result.info.update(image._metadata_info())
    return result


def edge_paths(image: Image.Image, low_threshold: float = 0.1, high_threshold: float = 0.2, *, sigma: float = 1.0) -> list[ImagePath.Path]:
    """Trace Canny edges as subpixel polylines in current-frame coordinates.

    Refine each retained pixel by fitting a parabola to the gradient magnitude
    along the same direction used by Canny's nonmaximum suppression. Split
    paths at junctions and omit diagonal shortcuts where an orthogonal edge
    already connects the pixels. Closed paths repeat their first vertex.
    Isolated edge pixels produce one-vertex paths.

    Args:
        image: Nonempty image in one of the modes supported by ``canny``.
        low_threshold: Weak-edge threshold in normalized gradient units.
        high_threshold: Strong-edge threshold, with 0 <= low <= high <= 1.
        sigma: Gaussian standard deviation in pixels, from 0 to 32.

    Returns:
        Polylines with pixel centers at integer coordinates, x right and y down.

    Examples:
        ```python
        from blanket import Image, ImageDraw, ImageFilter

        image = Image.new("L", (64, 64))
        ImageDraw.Draw(image).rectangle((16, 16, 47, 47), fill=255)
        paths = ImageFilter.edge_paths(image, low_threshold=0.1, high_threshold=0.2)
        vertices = paths[0].tolist()
        ```
    """
    if not isinstance(image, Image.Image):
        raise TypeError("image must be a Blanket Image")
    return [ImagePath.Path(points) for points in filter_edge_paths(image._native, low_threshold, high_threshold, sigma)]


def isolines(image: Image.Image, level: float = 0.5) -> list[ImagePath.Path]:
    """Trace connected constant-level curves with marching squares.

    Interpolate crossing positions along grid edges between pixel centers.
    Samples equal to the level are classified with higher samples. Resolve
    saddle cells with the bilinear asymptotic decider. At an exact saddle
    tie, the top-left and bottom-right regions connect through the cell.
    Closed paths repeat their first vertex. Curves ending at the image
    boundary stay open.

    Args:
        image: Nonempty bilevel image, finite scalar ``F`` image, or a mode
            supported by ``sobel``. Bilevel samples are 0 or 1, scalar ``F``
            keeps its sample values, and other modes use normalized luminance.
        level: Finite contour level in the resulting sample units.

    Returns:
        Polylines with pixel centers at integer coordinates, x right and y down.

    Examples:
        ```python
        from blanket import Image, ImageFilter

        gradient = Image.linear_gradient("L")
        curves = ImageFilter.isolines(gradient, level=0.5)
        midpoint_curve = curves[0].tolist()
        ```
    """
    if not isinstance(image, Image.Image):
        raise TypeError("image must be a Blanket Image")
    return [ImagePath.Path(points) for points in filter_isolines(image._native, level)]


def corners(image: Image.Image, *, method: str = "harris", threshold: float | None = None) -> ImagePath.Path:
    """Return subpixel Harris or FAST-9 corner points in order of response strength.

    Harris uses normalized Sobel gradients and a 3x3 structure tensor with
    k = 0.04. FAST uses a radius-three ring and looks for nine consecutive
    samples strictly brighter or darker than the center by the threshold.
    Both apply 3x3 nonmaximum suppression, preferring the earlier pixel in
    row-major order on ties, and refine each axis with a local parabolic fit
    where neighboring response samples are available.

    Args:
        image: Nonempty image in one of the modes supported by ``sobel``.
        method: "harris" or "fast".
        threshold: Finite value in [0, 1]. For Harris it is an inclusive
            fraction of the peak positive response (default 0.01). For FAST
            it is a normalized intensity difference (default 0.15).

    Returns:
        A path containing independent points, strongest first. Pixel centers
        have integer coordinates, with x right and y down.

    Examples:
        ```python
        from blanket import Image, ImageDraw, ImageFilter

        image = Image.new("L", (64, 64))
        ImageDraw.Draw(image).rectangle((16, 16, 47, 47), fill=255)
        points = ImageFilter.corners(image, method="harris").tolist()
        ```
    """
    if not isinstance(image, Image.Image):
        raise TypeError("image must be a Blanket Image")
    if not isinstance(method, str):
        raise TypeError("method must be a string")
    if method not in ("harris", "fast"):
        raise ValueError("method must be 'harris' or 'fast'")
    if threshold is None:
        threshold = 0.01 if method == "harris" else 0.15
    return ImagePath.Path(filter_corners(image._native, method, threshold))


class Filter(ABC):
    """Base class for filters applied to individual image bands.

    Examples:
        ```python
        from blanket import Image, ImageFilter


        class IdentityFilter(ImageFilter.Filter):
            def filter(self, image):
                return image


        image = Image.new("RGB", (8, 8), (40, 100, 180))
        result = image.filter(IdentityFilter())
        ```
    """

    @abstractmethod
    def filter(self, image: _Image) -> _Image:
        """Filter a native image band and return a native image.

        Args:
            image: Native image supplied by ``Image.filter``.

        Returns:
            The filtered native image.

        Raises:
            NotImplementedError: The subclass does not implement filtering.

        Examples:
            ```python
            from blanket import Image, ImageFilter


            class IdentityFilter(ImageFilter.Filter):
                def filter(self, image):
                    return image


            result = Image.linear_gradient("L").filter(IdentityFilter())
            ```
        """
        raise NotImplementedError


class MultibandFilter(Filter):
    """A filter receiving all image bands together."""


class BuiltinFilter(MultibandFilter):
    """Apply a convolution defined by the filterargs class attribute.

    Examples:
        ```python
        from blanket import Image, ImageFilter


        class MeanFilter(ImageFilter.BuiltinFilter):
            name = "Mean"
            filterargs = (3, 3), 9, 0, (1,) * 9


        image = Image.new("RGB", (8, 8), (40, 100, 180))
        result = image.filter(MeanFilter())
        ```
    """

    name: str
    filterargs: tuple[tuple[int, int], float, float, Sequence[float]]

    def filter(self, image: _Image) -> _Image:
        """Return a native image convolved with the configured kernel.

        Args:
            image: Native image supplied by `Image.filter`.

        Examples:
            ```python
            from blanket import Image, ImageFilter

            image = Image.new("RGB", (8, 8), (40, 100, 180))
            result = image.filter(ImageFilter.BLUR)
            ```

        Returns:
            The convolved native image.

        Raises:
            ValueError: The image uses a palette mode.
        """
        if image.mode == "P":
            raise ValueError("cannot filter palette images")
        return filter_kernel(image, *self.filterargs)


class Kernel(BuiltinFilter):
    """A 3x3 or 5x5 convolution, with vertically flipped kernel rows."""

    name = "Kernel"

    def __init__(self, size: tuple[int, int], kernel: Sequence[float], scale: float | None = None, offset: float = 0) -> None:
        """Configure Kernel.

        Args:
            size: Kernel dimensions: `(3, 3)` or `(5, 5)`.
            kernel: Row-major convolution coefficients for a 3 by 3 or 5 by 5 kernel.
            scale: Divisor for the kernel coefficients; None uses their sum.
            offset: Value added after scaling.

        Raises:
            ValueError: The kernel length does not match ``size``.

        Examples:
            ```python
            from blanket import Image, ImageFilter

            image = Image.new("RGB", (8, 8), (40, 100, 180))
            result = image.filter(ImageFilter.Kernel((3, 3), [1] * 9, scale=9))
            ```
        """
        if scale is None:
            scale = sum(kernel)
        if size[0] * size[1] != len(kernel):
            raise ValueError("not enough coefficients in kernel")
        self.filterargs = size, scale, offset, kernel


class RankFilter(Filter):
    """Select the zero-based rank in an odd-sized, edge-extended window."""

    name = "Rank"

    def __init__(self, size: int, rank: int) -> None:
        """Configure RankFilter.

        Args:
            size: Odd neighborhood width in pixels.
            rank: Zero-based rank within the window, from 0 through size squared minus 1.

        Raises:
            ValueError: ``size`` is even or too large, or ``rank`` is outside the window.

        Examples:
            ```python
            from blanket import Image, ImageFilter

            image = Image.new("RGB", (8, 8), (40, 100, 180))
            result = image.filter(ImageFilter.RankFilter(size=3, rank=4))
            ```
        """
        if size % 2 == 0:
            raise ValueError("bad filter size")
        if size * size * 4 > 2**31 - 1:
            raise ValueError("filter size too large")
        if rank < 0 or rank >= size * size:
            raise ValueError("bad rank value")
        self.size = size
        self.rank = rank

    def filter(self, image: _Image) -> _Image:
        """Return a native image with each pixel replaced by its local rank value.

        Args:
            image: Native image supplied by `Image.filter`.

        Returns:
            The ranked native image.

        Raises:
            ValueError: The kernel size is invalid or the image uses a palette mode.

        Examples:
            ```python
            from blanket import Image, ImageFilter

            image = Image.new("RGB", (8, 8), (40, 100, 180))
            result = image.filter(ImageFilter.RankFilter(size=3, rank=4))
            ```
        """
        if self.size * self.size * 4 > 2**31 - 1:
            raise ValueError("filter size too large")
        if self.size < 0:
            raise ValueError("bad kernel size")
        if image.mode == "P":
            raise ValueError("cannot filter palette images")
        return filter_rank(image, self.size, self.rank)


class MedianFilter(RankFilter):
    """Replace each pixel with the median value in an odd-sized window.

    Examples:
        ```python
        from blanket import Image, ImageFilter

        image = Image.new("RGB", (8, 8), (40, 100, 180))
        result = image.filter(ImageFilter.MedianFilter(size=3))
        ```
    """

    name = "Median"

    def __init__(self, size: int = 3) -> None:
        """Configure MedianFilter.

        Args:
            size: Odd neighborhood width in pixels.

        Examples:
            ```python
            from blanket import Image, ImageFilter

            image = Image.new("RGB", (8, 8), (40, 100, 180))
            result = image.filter(ImageFilter.MedianFilter(size=3))
            ```
        """
        super().__init__(size, size * size // 2)


class MinFilter(RankFilter):
    """Replace each pixel with the minimum value in an odd-sized window.

    Examples:
        ```python
        from blanket import Image, ImageFilter

        image = Image.new("RGB", (8, 8), (40, 100, 180))
        result = image.filter(ImageFilter.MinFilter(size=3))
        ```
    """

    name = "Min"

    def __init__(self, size: int = 3) -> None:
        """Configure MinFilter.

        Args:
            size: Odd neighborhood width in pixels.

        Examples:
            ```python
            from blanket import Image, ImageFilter

            image = Image.new("RGB", (8, 8), (40, 100, 180))
            result = image.filter(ImageFilter.MinFilter(size=3))
            ```
        """
        super().__init__(size, 0)


class MaxFilter(RankFilter):
    """Replace each pixel with the maximum value in an odd-sized window.

    Examples:
        ```python
        from blanket import Image, ImageFilter

        image = Image.new("RGB", (8, 8), (40, 100, 180))
        result = image.filter(ImageFilter.MaxFilter(size=3))
        ```
    """

    name = "Max"

    def __init__(self, size: int = 3) -> None:
        """Configure MaxFilter.

        Args:
            size: Odd neighborhood width in pixels.

        Examples:
            ```python
            from blanket import Image, ImageFilter

            image = Image.new("RGB", (8, 8), (40, 100, 180))
            result = image.filter(ImageFilter.MaxFilter(size=3))
            ```
        """
        super().__init__(size, size * size - 1)


class ModeFilter(Filter):
    """Use the most frequent nearby value when it appears at least three times."""

    name = "Mode"

    def __init__(self, size: int = 3) -> None:
        """Configure ModeFilter.

        Args:
            size: Odd neighborhood width in pixels.

        Examples:
            ```python
            from blanket import Image, ImageFilter

            image = Image.new("RGB", (8, 8), (40, 100, 180))
            result = image.filter(ImageFilter.ModeFilter(size=3))
            ```
        """
        self.size = size

    def filter(self, image: _Image) -> _Image:
        """Return a native image filtered by the most frequent nearby value.

        Args:
            image: Native image supplied by `Image.filter`.

        Returns:
            The filtered native image.

        Examples:
            ```python
            from blanket import Image, ImageFilter

            image = Image.new("RGB", (8, 8), (40, 100, 180))
            result = image.filter(ImageFilter.ModeFilter(size=3))
            ```
        """
        return filter_mode(image, self.size)


def _radii(radius: float | Sequence[float]) -> tuple[float, float]:
    """Normalize a scalar radius or a two-element sequence to a horizontal and vertical pair."""
    if isinstance(radius, (int, float)):
        values = radius, radius
    else:
        if len(radius) != 2:
            raise TypeError(f"argument 1 must be sequence of length 2, not {len(radius)}")
        values = radius[0], radius[1]
    if any(abs(value) >= 2**31 or not isfinite(value) for value in values):
        raise ValueError("radius must be finite and less than 2**31")
    return values


class GaussianBlur(MultibandFilter):
    """Approximate Gaussian blur with three extended box passes per axis."""

    name = "GaussianBlur"

    def __init__(self, radius: float | Sequence[float] = 2) -> None:
        """Configure GaussianBlur.

        Args:
            radius: Nonnegative blur radius, or separate horizontal and vertical radii.

        Examples:
            ```python
            from blanket import Image, ImageFilter

            image = Image.new("RGB", (8, 8), (40, 100, 180))
            result = image.filter(ImageFilter.GaussianBlur(radius=2))
            ```
        """
        self.radius = radius

    def filter(self, image: _Image) -> _Image:
        """Return a native image blurred with the configured Gaussian radii.

        Args:
            image: Native image supplied by `Image.filter`.

        Returns:
            The blurred native image.

        Examples:
            ```python
            from blanket import Image, ImageFilter

            image = Image.new("RGB", (8, 8), (40, 100, 180))
            result = image.filter(ImageFilter.GaussianBlur(radius=2))
            ```
        """
        return filter_blur(image, _radii(self.radius), True)


class BoxBlur(MultibandFilter):
    """Blur with a fractional box radius, in linear time per pass."""

    name = "BoxBlur"

    def __init__(self, radius: float | Sequence[float]) -> None:
        """Configure BoxBlur.

        Args:
            radius: Nonnegative blur radius, or separate horizontal and vertical radii.

        Raises:
            ValueError: A radius is negative or too large.

        Examples:
            ```python
            from blanket import Image, ImageFilter

            image = Image.new("RGB", (8, 8), (40, 100, 180))
            result = image.filter(ImageFilter.BoxBlur(radius=2))
            ```
        """
        xy = radius if isinstance(radius, (tuple, list)) else (cast("float", radius),) * 2
        if not all(value >= 0 for value in xy):
            raise ValueError("radius must be >= 0")
        if any(value >= 2**31 for value in xy):
            raise ValueError("radius too large")
        self.radius = radius

    def filter(self, image: _Image) -> _Image:
        """Return a native image blurred with the configured box radii.

        Args:
            image: Native image supplied by `Image.filter`.

        Returns:
            The blurred native image.

        Examples:
            ```python
            from blanket import Image, ImageFilter

            image = Image.new("RGB", (8, 8), (40, 100, 180))
            result = image.filter(ImageFilter.BoxBlur(radius=2))
            ```
        """
        return filter_blur(image, _radii(self.radius), False)


class UnsharpMask(MultibandFilter):
    """Sharpen an image by amplifying differences from a Gaussian-blurred copy.

    Examples:
        ```python
        from blanket import Image, ImageFilter

        image = Image.new("RGB", (8, 8), (40, 100, 180))
        result = image.filter(ImageFilter.UnsharpMask(radius=2, percent=150, threshold=3))
        ```
    """

    name = "UnsharpMask"

    def __init__(self, radius: float = 2, percent: int = 150, threshold: int = 3) -> None:
        """Configure UnsharpMask.

        Args:
            radius: Nonnegative Gaussian blur radius.
            percent: Sharpening strength as a percentage.
            threshold: Intensity threshold, on the 0 through 255 scale.

        Examples:
            ```python
            from blanket import Image, ImageFilter

            image = Image.new("RGB", (8, 8), (40, 100, 180))
            result = image.filter(ImageFilter.UnsharpMask(radius=2, percent=150, threshold=3))
            ```
        """
        self.radius = radius
        self.percent = percent
        self.threshold = threshold

    def filter(self, image: _Image) -> _Image:
        """Return a native image sharpened with the configured unsharp mask.

        Args:
            image: Native image supplied by `Image.filter`.

        Returns:
            The sharpened native image.

        Examples:
            ```python
            from blanket import Image, ImageFilter

            image = Image.new("RGB", (8, 8), (40, 100, 180))
            result = image.filter(ImageFilter.UnsharpMask(radius=2, percent=150, threshold=3))
            ```
        """
        return filter_unsharp(image, self.radius, self.percent, self.threshold)


class BLUR(BuiltinFilter):
    """Blur with a fixed 5 by 5 convolution.

    This filter takes no parameters. Pass the class or an instance to Image.filter.

    Examples:
        ```python
        from blanket import Image, ImageFilter

        image = Image.new("RGB", (8, 8), (40, 100, 180))
        result = image.filter(ImageFilter.BLUR)
        ```
    """

    name = "Blur"
    filterargs = (5, 5), 16, 0, (1, 1, 1, 1, 1, 1, 0, 0, 0, 1, 1, 0, 0, 0, 1, 1, 0, 0, 0, 1, 1, 1, 1, 1, 1)


class CONTOUR(BuiltinFilter):
    """Emphasize outlines with a 3 by 3 contour kernel.

    This filter takes no parameters. Pass the class or an instance to Image.filter.

    Examples:
        ```python
        from blanket import Image, ImageFilter

        image = Image.new("RGB", (8, 8), (40, 100, 180))
        result = image.filter(ImageFilter.CONTOUR)
        ```
    """

    name = "Contour"
    filterargs = (3, 3), 1, 255, (-1, -1, -1, -1, 8, -1, -1, -1, -1)


class DETAIL(BuiltinFilter):
    """Enhance fine detail with a 3 by 3 convolution.

    This filter takes no parameters. Pass the class or an instance to Image.filter.

    Examples:
        ```python
        from blanket import Image, ImageFilter

        image = Image.new("RGB", (8, 8), (40, 100, 180))
        result = image.filter(ImageFilter.DETAIL)
        ```
    """

    name = "Detail"
    filterargs = (3, 3), 6, 0, (0, -1, 0, -1, 10, -1, 0, -1, 0)


class EDGE_ENHANCE(BuiltinFilter):
    """Enhance edges with a 3 by 3 convolution.

    This filter takes no parameters. Pass the class or an instance to Image.filter.

    Examples:
        ```python
        from blanket import Image, ImageFilter

        image = Image.new("RGB", (8, 8), (40, 100, 180))
        result = image.filter(ImageFilter.EDGE_ENHANCE)
        ```
    """

    name = "Edge-enhance"
    filterargs = (3, 3), 2, 0, (-1, -1, -1, -1, 10, -1, -1, -1, -1)


class EDGE_ENHANCE_MORE(BuiltinFilter):
    """Apply a stronger 3 by 3 edge enhancement.

    This filter takes no parameters. Pass the class or an instance to Image.filter.

    Examples:
        ```python
        from blanket import Image, ImageFilter

        image = Image.new("RGB", (8, 8), (40, 100, 180))
        result = image.filter(ImageFilter.EDGE_ENHANCE_MORE)
        ```
    """

    name = "Edge-enhance More"
    filterargs = (3, 3), 1, 0, (-1, -1, -1, -1, 9, -1, -1, -1, -1)


class EMBOSS(BuiltinFilter):
    """Create an embossed appearance.

    This filter takes no parameters. Pass the class or an instance to Image.filter.

    Examples:
        ```python
        from blanket import Image, ImageFilter

        image = Image.new("RGB", (8, 8), (40, 100, 180))
        result = image.filter(ImageFilter.EMBOSS)
        ```
    """

    name = "Emboss"
    filterargs = (3, 3), 1, 128, (-1, 0, 0, 0, 1, 0, 0, 0, 0)


class FIND_EDGES(BuiltinFilter):
    """Extract edges with a 3 by 3 convolution.

    This filter takes no parameters. Pass the class or an instance to Image.filter.

    Examples:
        ```python
        from blanket import Image, ImageFilter

        image = Image.new("RGB", (8, 8), (40, 100, 180))
        result = image.filter(ImageFilter.FIND_EDGES)
        ```
    """

    name = "Find Edges"
    filterargs = (3, 3), 1, 0, (-1, -1, -1, -1, 8, -1, -1, -1, -1)


class SHARPEN(BuiltinFilter):
    """Sharpen with a fixed 3 by 3 convolution.

    This filter takes no parameters. Pass the class or an instance to Image.filter.

    Examples:
        ```python
        from blanket import Image, ImageFilter

        image = Image.new("RGB", (8, 8), (40, 100, 180))
        result = image.filter(ImageFilter.SHARPEN)
        ```
    """

    name = "Sharpen"
    filterargs = (3, 3), 16, 0, (-2, -2, -2, -2, 32, -2, -2, -2, -2)


class SMOOTH(BuiltinFilter):
    """Smooth with a fixed 3 by 3 convolution.

    This filter takes no parameters. Pass the class or an instance to Image.filter.

    Examples:
        ```python
        from blanket import Image, ImageFilter

        image = Image.new("RGB", (8, 8), (40, 100, 180))
        result = image.filter(ImageFilter.SMOOTH)
        ```
    """

    name = "Smooth"
    filterargs = (3, 3), 13, 0, (1, 1, 1, 1, 5, 1, 1, 1, 1)


class SMOOTH_MORE(BuiltinFilter):
    """Apply stronger smoothing with a 5 by 5 convolution.

    This filter takes no parameters. Pass the class or an instance to Image.filter.

    Examples:
        ```python
        from blanket import Image, ImageFilter

        image = Image.new("RGB", (8, 8), (40, 100, 180))
        result = image.filter(ImageFilter.SMOOTH_MORE)
        ```
    """

    name = "Smooth More"
    filterargs = (5, 5), 100, 0, (1, 1, 1, 1, 1, 1, 5, 5, 5, 1, 1, 5, 44, 5, 1, 1, 5, 5, 5, 1, 1, 1, 1, 1, 1)


class Color3DLUT(MultibandFilter):
    """A mutable three-dimensional color table with native trilinear interpolation."""

    name = "Color 3D LUT"

    def __init__(self, size: int | tuple[int, int, int], table: object, channels: int = 3, target_mode: str | None = None, **kwargs: bool) -> None:
        """Configure Color3DLUT.

        Args:
            size: Grid size from 2 through 65, or separate sizes for the red, green, and blue axes.
            table: Flat or nested RGB/RGBA values for every table point, with red varying fastest; values use the 0 through 1 scale.
            channels: Number of output channels, 3 or 4.
            target_mode: Optional output mode, such as `RGB` or `RGBA`.
            **kwargs: Internal table-copy option; leave omitted for normal use.

        Raises:
            ValueError: The size, channel count, or table length is invalid.

        Examples:
            ```python
            from blanket import Image, ImageFilter

            image = Image.new("RGB", (8, 8), (40, 100, 180))
            table = [(r, g, b) for b in (0, 1) for g in (0, 1) for r in (0, 1)]
            lut = ImageFilter.Color3DLUT(2, table)
            result = image.filter(lut)
            ```
        """
        if channels not in (3, 4):
            raise ValueError("Only 3 or 4 output channels are supported")
        self.size = self._check_size(size)
        self.channels = channels
        self.mode = target_mode
        items = self.size[0] * self.size[1] * self.size[2]
        copy_table = kwargs.get("_copy_table", True)
        wrong_size = False
        # Array adaptation does not import or require NumPy at runtime.
        if hasattr(table, "shape") and hasattr(table, "reshape"):
            array = cast("_ArrayTable", table)
            if copy_table:
                array = array.copy()
            if array.shape in ((items * channels,), (items, channels), (*reversed(self.size), channels)):
                table = array.reshape(items * channels)
            else:
                table = array
                wrong_size = True
        else:
            entries = list(cast("Iterable[float | Sequence[float]]", table)) if copy_table else cast("Sequence[float | Sequence[float]]", table)
            if entries and isinstance(entries[0], (list, tuple)):
                flattened = []
                for pixel in cast("Sequence[Sequence[float]]", entries):
                    if len(pixel) != channels:
                        raise ValueError(f"The elements of the table should have a length of {channels}.")
                    flattened.extend(pixel)
                table = flattened
            else:
                table = entries
        if wrong_size or len(table) != items * channels:
            raise ValueError(f"The table should have either channels * size**3 float items or size**3 items of channels-sized tuples with floats. Table should be: {channels}x{self.size[0]}x{self.size[1]}x{self.size[2]}. Actual length: {len(table)}")
        self.table = cast("_FlatTable", table)

    @staticmethod
    def _check_size(size: int | tuple[int, int, int]) -> tuple[int, int, int]:
        """Validate 3D LUT dimensions and return a three-element tuple in the range [2, 65]."""
        if isinstance(size, int):
            x = y = z = size
        else:
            try:
                x, y, z = size
            except ValueError as error:
                raise ValueError("Size should be either an integer or a tuple of three integers.") from error
            except TypeError:
                x = y = z = cast("SupportsInt", size)
        dimensions = int(x), int(y), int(z)
        if any(not 2 <= value <= 65 for value in dimensions):
            raise ValueError("Size should be in [2, 65] range.")
        return dimensions

    @classmethod
    def generate(cls, size: int | tuple[int, int, int], callback: Callable[[float, float, float], tuple[float, ...]], channels: int = 3, target_mode: str | None = None) -> Color3DLUT:
        """Create a color lookup table by evaluating a callback on a regular grid.

        Args:
            size: Grid size from 2 through 65, or separate sizes for the red, green, and blue axes.
            callback: Callable receiving normalized red, green, blue coordinates and returning one output tuple.
            channels: Number of output channels, 3 or 4.
            target_mode: Optional output mode, such as `RGB` or `RGBA`.

        Returns:
            A table filled by ``callback``.

        Raises:
            ValueError: The size or channel count is invalid.

        Examples:
            ```python
            from blanket import Image, ImageFilter

            image = Image.new("RGB", (8, 8), (40, 100, 180))
            lut = ImageFilter.Color3DLUT.generate(3, lambda r, g, b: (1 - r, g, b))
            result = image.filter(lut)
            ```
        """
        dimensions = cls._check_size(size)
        if channels not in (3, 4):
            raise ValueError("Only 3 or 4 output channels are supported")
        table = [0.0] * (dimensions[0] * dimensions[1] * dimensions[2] * channels)
        offset = 0
        axes = [[value / (length - 1) for value in range(length)] for length in dimensions]
        for b, g, r in product(axes[2], axes[1], axes[0]):
            table[offset : offset + channels] = callback(r, g, b)
            offset += channels
        return cls(dimensions, table, channels, target_mode, _copy_table=False)

    def transform(self, callback: Callable[..., tuple[float, ...]], with_normals: bool = False, channels: int | None = None, target_mode: str | None = None) -> Color3DLUT:
        """Return a new lookup table by transforming the current table entries.

        Args:
            callback: Callable receiving current table channel values and returning new output values.
            with_normals: Prepend normalized red, green, blue coordinates to the callback's input channel values.
            channels: Output channel count, or None to retain the existing count.
            target_mode: Optional output mode, such as `RGB` or `RGBA`.

        Returns:
            A new table with the transformed entries.

        Raises:
            ValueError: The channel count is not 3 or 4.

        Examples:
            ```python
            from blanket import Image, ImageFilter

            image = Image.new("RGB", (8, 8), (40, 100, 180))
            lut = ImageFilter.Color3DLUT.generate(3, lambda r, g, b: (r, g, b))
            adjusted = lut.transform(lambda r, g, b: (r * 0.8, g, b))
            result = image.filter(adjusted)
            ```
        """
        if channels not in (None, 3, 4):
            raise ValueError("Only 3 or 4 output channels are supported")
        channels = channels or self.channels
        table = [0.0] * (self.size[0] * self.size[1] * self.size[2] * channels)
        source = destination = 0
        if with_normals:
            axes = [[value / (length - 1) for value in range(length)] for length in self.size]
            for b, g, r in product(axes[2], axes[1], axes[0]):
                values = self.table[source : source + self.channels]
                table[destination : destination + channels] = callback(r, g, b, *values)
                source += self.channels
                destination += channels
        else:
            for source in range(0, self.size[0] * self.size[1] * self.size[2] * self.channels, self.channels):
                table[destination : destination + channels] = callback(*self.table[source : source + self.channels])
                destination += channels
        return type(self)(self.size, table, channels, target_mode or self.mode, _copy_table=False)

    def __repr__(self) -> str:
        """Return a representation describing the table storage and dimensions.

        Examples:
            ```python
            from blanket import ImageFilter

            lut = ImageFilter.Color3DLUT.generate(3, lambda r, g, b: (r, g, b))
            print(repr(lut))
            ```
        """
        text = f"{type(self).__name__} from {type(self.table).__name__} size={self.size[0]}x{self.size[1]}x{self.size[2]} channels={self.channels}"
        if self.mode:
            text += f" target_mode={self.mode}"
        return f"<{text}>"

    def filter(self, image: _Image) -> _Image:
        """Return a native image mapped through this table using trilinear interpolation.

        Args:
            image: Native image supplied by `Image.filter`.

        Returns:
            The color-mapped native image.

        Examples:
            ```python
            from blanket import Image, ImageFilter

            image = Image.new("RGB", (8, 8), (40, 100, 180))
            lut = ImageFilter.Color3DLUT.generate(3, lambda r, g, b: (1 - r, g, b))
            result = image.filter(lut)
            ```
        """
        return filter_lut(image, self.mode or image.mode, self.channels, self.size, self.table)
