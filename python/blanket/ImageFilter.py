"""
Pillow-compatible filters backed by native Rust pixel kernels.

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

import sys
from abc import ABC, abstractmethod
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
from math import isfinite
from typing import TYPE_CHECKING, cast

from . import Image, ImagePath
from ._blanket import (
    _corner_path,
    _edge_paths,
    _isoline_paths,
    filter_bilateral,
    filter_blur,
    filter_canny,
    filter_clahe,
    filter_distance_field,
    filter_domain_transform,
    filter_estimate_chromatic_aberration,
    filter_estimate_vignetting,
    filter_exposure_fusion,
    filter_fft2,
    filter_focus_stack,
    filter_frequency,
    filter_frequency_mask,
    filter_gradients,
    filter_guided,
    filter_hough_circles,
    filter_hough_lines,
    filter_ifft2,
    filter_inpaint,
    filter_kernel,
    filter_lut,
    filter_mode,
    filter_non_local_means,
    filter_power_spectrum,
    filter_radon,
    filter_rank,
    filter_richardson_lucy,
    filter_unsharp,
    ops_phase_correlate,
)

if TYPE_CHECKING:
    from collections.abc import Buffer, Callable, Iterable, Iterator, Sequence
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
    """
    A line detected by its normal angle and signed offset.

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
    """
    A circle peak with an in-image center and a visible-support score.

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
    """
    Fill small holes by copying samples from nearby exemplar patches.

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
    source = _restore_image(image, load=True)
    holes = source if mask is image else _restore_image(mask, "mask", load=True)
    return _restored(image, filter_inpaint(source, holes, patch_radius, search_radius))


def richardson_lucy(image: Image.Image, psf: Sequence[Sequence[float]], *, iterations: int = 10) -> Image.Image:
    """
    Deblur a float image with a caller-supplied point-spread function.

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
    source = _restore_image(image, load=True)
    return _restored(image, filter_richardson_lucy(source, [list(row) for row in psf], iterations))


def _projection_values[T](values: Sequence[T]) -> Sequence[T]:
    """Keep ranges compact while snapshotting mutable or one-shot inputs."""
    return values if isinstance(values, range) else tuple(values)


def radon(image: Image.Image, angles: Sequence[float]) -> Image.Image:
    """
    Project scalar samples into a Radon sinogram.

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
    return Image.Image(filter_radon(_restore_image(image), _projection_values(angles)))


def hough_lines(edge_mask: Image.Image, *, angles: Sequence[float] | None = None, min_votes: int = 1, max_results: int = 10) -> list[HoughLine]:
    """
    Find line peaks in an edge mask using a Hough transform.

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
    mask = _restore_image(edge_mask, "edge_mask")
    records = filter_hough_lines(mask, None if angles is None else _projection_values(angles), min_votes, max_results)
    return [HoughLine(*record) for record in records]


def hough_circles(edge_mask: Image.Image, radii: Sequence[int], *, min_votes: int = 1, max_results: int = 10) -> list[HoughCircle]:
    """
    Find circle peaks for specified radii using a Hough transform.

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
    mask = _restore_image(edge_mask, "edge_mask")
    return [HoughCircle(*record) for record in filter_hough_circles(mask, _projection_values(radii), min_votes, max_results)]


def bilateral(image: Image.Image, radius: int = 2, *, range_sigma: float = 0.1, spatial_sigma: float | None = None, border: str = "reflect") -> Image.Image:
    """
    Smooth local variations while preserving edges with large color differences.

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
    image._ensure_loaded()
    result = Image.Image(filter_bilateral(image._native, radius, range_sigma, spatial_sigma, border))
    result.info.update(image._metadata_info())
    return result


def clahe(image: Image.Image, *, tiles: tuple[int, int] = (8, 8), clip_limit: float = 2.0) -> Image.Image:
    """
    Adjust local contrast with contrast-limited adaptive histogram equalization.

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
    image._ensure_loaded()
    result = Image.Image(filter_clahe(image._native, tiles, clip_limit))
    result.info.update(image._metadata_info())
    return result


def _restore_image(image: Image.Image, name: str = "image", *, load: bool = False) -> _Image:
    if not isinstance(image, Image.Image):
        raise TypeError(f"{name} must be a Blanket Image")
    if load:
        image._ensure_loaded()
    return image._native


def _restored(source: Image.Image, native: _Image) -> Image.Image:
    result = Image.Image(native)
    result._info = source._metadata_info()
    return result


def fft2(image: Image.Image) -> tuple[Image.Image, Image.Image]:
    """
    Return the unnormalized 2D discrete Fourier transform of a finite F image.

    The transform accepts odd and non-square dimensions. Split a float
    color image into separate bands to analyze each channel.

    Args:
        image: A nonempty mode `F` image with finite samples. The transform
            operates on the current frame and keeps its original sample scale.

    Returns:
        A pair of mode `F` images containing the real and imaginary
        coefficients. Both have the source dimensions and metadata. The
        coefficients are in FFT order with DC at `(0, 0)`.

    Raises:
        TypeError: The input is not a Blanket image.
        ValueError: The input mode or dimensions are unsupported, or the
            samples or coefficients exceed the finite float32 range.

    Examples:
        ```python
        from blanket import Image, ImageFilter

        plane = Image.new("F", (9, 5), 0.5)
        real, imaginary = ImageFilter.fft2(plane)
        ```

    """
    real, imaginary = filter_fft2(_restore_image(image))
    first = _restored(image, real)
    return first, _restored(first, imaginary)


def ifft2(real: Image.Image, imaginary: Image.Image) -> tuple[Image.Image, Image.Image]:
    """
    Invert two equal-sized F coefficient planes in FFT order.

    Apply the reciprocal of the pixel count as the inverse normalization.

    Args:
        real: The real part of the spectrum as a nonempty mode `F` image.
        imaginary: The imaginary part of the spectrum as a same-sized mode
            `F` image. Both inputs use FFT order and require finite samples.

    Returns:
        The real and imaginary spatial planes as mode `F` images. Both
        inherit metadata from `real`. For a spectrum from `fft2`, the real
        plane reconstructs the original within float32 precision.

    Raises:
        TypeError: Either plane is not a Blanket image.
        ValueError: Either plane has an unsupported mode, the dimensions
            are empty or differ, or an input or output sample is nonfinite.

    Examples:
        ```python
        from blanket import Image, ImageFilter

        plane = Image.new("F", (9, 5), 0.5)
        reconstructed, residual = ImageFilter.ifft2(*ImageFilter.fft2(plane))
        ```

    """
    spatial_real, spatial_imaginary = filter_ifft2(_restore_image(real), _restore_image(imaginary))
    first = _restored(real, spatial_real)
    return first, _restored(first, spatial_imaginary)


def power_spectrum(real: Image.Image, imaginary: Image.Image, *, centered: bool = True) -> Image.Image:
    """
    Return power per frequency bin as an F image.

    Power is the squared coefficient magnitude divided by the pixel count.

    Args:
        real: A nonempty mode `F` image of real coefficients in FFT order.
        imaginary: A same-sized mode `F` image of imaginary coefficients
            in FFT order. Both planes require finite samples.
        centered: Move DC to `(width // 2, height // 2)` for display. Set
            to `False` to keep DC at `(0, 0)`.

    Returns:
        A mode `F` image with the size and metadata of `real`.

    Raises:
        TypeError: Either plane is not a Blanket image.
        ValueError: Either plane has an unsupported mode, the dimensions are
            empty or differ, or an input or output sample is nonfinite.

    Examples:
        ```python
        from blanket import Image, ImageFilter

        plane = Image.new("F", (9, 5), 0.5)
        centered_power = ImageFilter.power_spectrum(*ImageFilter.fft2(plane))
        ```

    """
    return _restored(real, filter_power_spectrum(_restore_image(real), _restore_image(imaginary), centered))


def frequency_mask(size: tuple[int, int], *, bandpass: tuple[float, float] | None = None, notches: Iterable[tuple[float, float, float]] = ()) -> Image.Image:
    """
    Build an F frequency mask in FFT order.

    Frequencies and radii are in cycles per pixel. The mask starts with unit
    gain, applies the passband, then blocks any bins covered by a notch.

    Args:
        size: Positive `(width, height)` of the transform.
        bandpass: Inclusive `(low, high)` radial frequencies satisfying
            `0 <= low <= high <= sqrt(0.5)`. `None` keeps the full range.
        notches: An iterable of `(fx, fy, radius)` triples. Each center
            coordinate is in `[-0.5, 0.5]` and each radius is finite and
            positive. Remove a disk at the stated frequency and its conjugate.
            Disks wrap across the Nyquist boundary.

    Returns:
        A conjugate-symmetric mode `F` mask with gains of zero or one and
        DC at `(0, 0)`, ready for `frequency_filter`.

    Raises:
        ValueError: A dimension is zero, or a passband or notch is invalid.
        OverflowError: A dimension is outside the unsigned 32-bit range.

    Examples:
        ```python
        from blanket import ImageFilter

        mask = ImageFilter.frequency_mask((80, 60), notches=[(0.125, 0, 0.01)])
        ```

    """
    return Image.Image(filter_frequency_mask(size, bandpass, list(notches)))


def frequency_filter(image: Image.Image, mask: Image.Image) -> Image.Image:
    """
    Apply a frequency mask to a finite, nonempty F image.

    Args:
        image: A nonempty mode `F` image with finite samples.
        mask: A same-sized mode `F` mask in FFT order. Gains must lie in
            `[0, 1]` and be equal at conjugate bins so the inverse is real.

    Returns:
        A mode `F` image containing the filtered spatial samples in their
        original signed scale. The image keeps the source size and metadata.

    Raises:
        TypeError: Either input is not a Blanket image.
        ValueError: An input mode, size, sample, or mask gain is invalid, or
            an output sample exceeds the finite float32 range.

    Examples:
        ```python
        from blanket import Image, ImageFilter

        plane = Image.new("F", (80, 60), 0.5)
        lowpass = ImageFilter.frequency_mask(plane.size, bandpass=(0, 0.1))
        smoothed = ImageFilter.frequency_filter(plane, lowpass)
        ```

    """
    return _restored(image, filter_frequency(_restore_image(image), _restore_image(mask)))


def guided(image: Image.Image, guide: Image.Image | None = None, *, radius: int = 4, epsilon: float = 0.001) -> Image.Image:
    """
    Smooth an image with local linear models learned from a grayscale or RGB guide.

    Running box sums keep the cost independent of radius. For joint
    upsampling, the filter averages the guide onto the source grid,
    interpolates the fitted coefficients, and evaluates them against the
    full-resolution guide.

    Args:
        image: A nonempty `L`, `LA`, `RGB`, `RGBA`, `I;16` variant,
            `F`, `RGB;F`, or `RGBA;F` image. Unsigned color is normalized
            by sample depth. Float color must be finite and in `[0, 1]`.
        guide: An image in any of the modes and sample ranges listed for
            `image`. Its size must equal or exceed the source on both
            axes. `None` uses the source as its own guide. Guide alpha
            is ignored.
        radius: Nonnegative half-width of the clipped square window, in
            source pixels. Zero copies an equal-sized source or applies
            ordinary bilinear upsampling for a larger guide.
        epsilon: Finite positive regularizer in squared normalized sample
            units. Larger values strengthen smoothing. Values below
            `1e-12` use that minimum internally.

    Returns:
        An image with the guide dimensions and the source mode, sample
        depth, and metadata. Color is clipped to the sample range. Source
        alpha is copied at equal size and bilinearly upsampled otherwise.

    Raises:
        TypeError: The source or guide is not a Blanket image.
        ValueError: An input is empty, has an unsupported mode or float
            color, or the guide dimensions, radius, or epsilon are invalid.

    Examples:
        ```python
        from blanket import Image, ImageFilter

        low_resolution = Image.new("L", (4, 4), 40)
        low_resolution.paste(200, (2, 0, 4, 4))
        guide = Image.new("L", (12, 12), 30)
        guide.paste(220, (6, 0, 12, 12))
        enlarged = ImageFilter.guided(low_resolution, guide, radius=2)
        ```

    """
    source = _restore_image(image)
    guidance = source if guide is None or guide is image else _restore_image(guide)
    return _restored(image, filter_guided(source, guidance, radius, epsilon))


def domain_transform(image: Image.Image, guide: Image.Image | None = None, *, spatial_sigma: float = 4.0, range_sigma: float = 0.1, iterations: int = 3) -> Image.Image:
    """
    Apply recursive edge-aware smoothing using an equal-sized guide.

    Each iteration makes horizontal and vertical passes in both directions.
    Work per iteration stays constant as the spatial sigma grows.

    Args:
        image: A nonempty image with one of the sample modes and ranges
            supported by `guided`.
        guide: An equal-sized grayscale or RGB image with the sample
            requirements of `guided`. `None` uses the source as the guide.
            Guide alpha is ignored.
        spatial_sigma: Finite positive spatial scale in pixels.
        range_sigma: Finite positive scale in normalized grayscale or RGB
            units. Smaller values reduce mixing across guide edges.
        iterations: Number of bidirectional passes per axis, from 1 to 8.

    Returns:
        A smoothed image with the source size, mode, depth, alpha, and
        metadata.

    Raises:
        TypeError: The source or guide is not a Blanket image.
        ValueError: The images have incompatible dimensions or unsupported
            samples, or a sigma or iteration count is invalid.

    Examples:
        ```python
        from blanket import Image, ImageFilter

        image = Image.new("L", (8, 1))
        image.putdata([32, 40, 45, 36, 209, 217, 212, 208])
        smoothed = ImageFilter.domain_transform(image, spatial_sigma=3, range_sigma=0.08)
        ```

    """
    source = _restore_image(image)
    guidance = source if guide is None or guide is image else _restore_image(guide)
    return _restored(image, filter_domain_transform(source, guidance, spatial_sigma, range_sigma, iterations))


def non_local_means(image: Image.Image, *, patch_radius: int = 1, search_radius: int = 3, strength: float = 0.08, chroma_strength: float | None = None) -> Image.Image:
    """
    Denoise with weighted averages of pixels whose patches resemble the current patch.

    Patches reflect at image edges, and candidate centers lie within the
    image. RGB is processed as luma and two color-difference channels.

    Args:
        image: A nonempty image with one of the sample modes and ranges
            supported by `guided`.
        patch_radius: Half-width of each square comparison patch in pixels,
            from 0 to 16. Zero compares individual pixels.
        search_radius: Half-width of the square search window in pixels,
            from 0 to 32. Zero returns a copy.
        strength: Finite nonnegative scale for luma patch differences in
            normalized sample units. Larger values let less similar patches
            contribute. Zero keeps source luma before output rounding.
        chroma_strength: Finite nonnegative scale for the joint luma and
            chroma patch distance. `None` uses `strength`, and zero keeps
            the original color differences before output clipping and
            rounding. Applies to RGB color.

    Returns:
        A denoised image with the source size, mode, bit depth, alpha, and
        metadata.

    Raises:
        TypeError: The input is not a Blanket image.
        ValueError: The input is empty or has unsupported samples, a radius
            or strength is out of range, or the search exceeds the work limit.

    Examples:
        ```python
        from blanket import Image, ImageFilter

        with Image.open("noisy.png") as image:
            denoised = ImageFilter.non_local_means(image, patch_radius=2, chroma_strength=0.12)
        ```

    """
    source = _restore_image(image)
    return _restored(image, filter_non_local_means(source, patch_radius, search_radius, strength, strength if chroma_strength is None else chroma_strength))


def estimate_chromatic_aberration(image: Image.Image, red: Iterable[tuple[float, float]], green: Iterable[tuple[float, float]], blue: Iterable[tuple[float, float]], *, center: tuple[float, float] | None = None) -> tuple[float, float]:
    """
    Fit red and blue radial source-coordinate scales from corresponding RGB edge points.

    Supply the same edge locations in each channel and in the same order.
    The least-squares fit gives samples farther from the optical center
    more leverage. Coordinates use pixel centers at `(x + 0.5, y + 0.5)`.

    Args:
        image: An open image that supplies the calibration dimensions.
        red: Measured `(x, y)` positions for the red channel.
        green: Corresponding positions for the green reference channel.
            Include at least one point away from the optical center.
        blue: Corresponding positions for the blue channel. Points in
            all three channels must be finite and within the image.
        center: Finite optical center `(cx, cy)` in pixel coordinates.
            `None` uses `(width / 2, height / 2)`.

    Returns:
        Positive `(red_scale, blue_scale)` relative to green, ready to
        pass as `chromatic` to `Image.lens_correct` with the same center.

    Raises:
        TypeError: The calibration image has an unsupported type.
        ValueError: The image is closed or empty, edge coordinates are
            invalid, or the samples do not determine positive scales.

    Examples:
        ```python
        from blanket import Image, ImageFilter

        image = Image.new("RGB", (16, 16))
        green = [(3.5, 8.0), (12.5, 8.0)]
        red = [(3.4, 8.0), (12.6, 8.0)]
        blue = [(3.6, 8.0), (12.4, 8.0)]
        scales = ImageFilter.estimate_chromatic_aberration(image, red, green, blue)
        corrected = image.lens_correct(chromatic=scales)
        ```

    """
    if not isinstance(image, Image.Image):
        raise TypeError("image must be a Blanket Image")
    image._check_open()
    center, _ = image._lens_geometry(center, None)
    return filter_estimate_chromatic_aberration(image.size, center, list(red), list(green), list(blue))


def estimate_vignetting(flat_field: Image.Image, *, center: tuple[float, float] | None = None, focal: tuple[float, float] | None = None) -> tuple[float, float]:
    """
    Fit a radial brightness falloff from a uniformly lit grayscale or RGB flat field.

    The fit uses grayscale intensity or RGB luma, ignores alpha, and
    normalizes the estimated center response to one.

    Args:
        flat_field: A nonempty grayscale or RGB image of a uniformly
            illuminated field, with finite nonnegative linear intensities
            and at least three distinct radial distances. Accepts `L`,
            `LA`, `RGB`, `RGBA`, `I;16` variants, `F`, `RGB;F`,
            and `RGBA;F`.
        center: Finite optical center `(cx, cy)` in pixel coordinates.
            `None` uses `(width / 2, height / 2)`.
        focal: Finite positive `(fx, fy)` normalization lengths in pixels.
            `None` uses `max(width, height) / 2` on both axes.

    Returns:
        `(v1, v2)` for the relative response `1 + v1*r² + v2*r⁴`, where
        `r² = ((x - cx)/fx)² + ((y - cy)/fy)²`. Pass the pair as
        `vignetting` to `Image.lens_correct` with the same geometry.

    Raises:
        TypeError: The flat field has an unsupported type.
        ValueError: The image or geometry is invalid, the radii fail to
            constrain the fit, or the fitted response is nonpositive or
            nonfinite.

    Examples:
        ```python
        from blanket import Image, ImageFilter

        flat_field = Image.new("F", (5, 5))
        flat_field.putdata([0.7 - 0.01 * ((x - 2) ** 2 + (y - 2) ** 2) for y in range(5) for x in range(5)])
        falloff = ImageFilter.estimate_vignetting(flat_field)
        corrected_flat_field = flat_field.lens_correct(vignetting=falloff)
        ```

    """
    source = _restore_image(flat_field)
    center, focal = flat_field._lens_geometry(center, focal)
    return filter_estimate_vignetting(source, center, focal)


def _bracket(images: Iterable[Image.Image], levels: int | None) -> tuple[Image.Image, ...]:
    frames = tuple(images)
    if not frames:
        raise ValueError("the bracket must contain at least one image")
    if any(not isinstance(frame, Image.Image) for frame in frames):
        raise TypeError("bracket frames must be Blanket Images")
    size, mode, depth = frames[0].size, frames[0].mode, frames[0].bit_depth
    if any((frame.size, frame.mode, frame.bit_depth) != (size, mode, depth) for frame in frames):
        raise ValueError("bracket frames must have the same size, mode, and bit depth")
    if levels is not None and levels <= 0:
        raise ValueError("levels must be positive")
    return frames


def _bracket_snapshots(frames: tuple[Image.Image, ...]) -> list[_Image]:
    snapshots: dict[int, _Image] = {}
    native = []
    for frame in frames:
        key = id(frame)
        if key not in snapshots:
            snapshots[key] = frame._native
        native.append(snapshots[key])
    return native


def _focus_offsets(frames: tuple[Image.Image, ...], native: list[_Image]) -> list[tuple[float, float]]:
    first = frames[0]
    width, height = first.size
    if min(width, height) < 3 or len(frames) == 1:
        return [(0.0, 0.0)] * len(frames)
    scale = min(1.0, 1024 / max(width, height))
    size = (max(3, round(width * scale)), max(3, round(height * scale)))

    def shift(value: float) -> float:
        integer = round(value)
        return float(integer) if abs(value - integer) < 0.001 else value

    def analysis(index: int) -> _Image:
        if size == first.size:
            return native[index]
        return frames[index].resize(size, Image.Resampling.BILINEAR)._native

    reference = analysis(0)
    offsets = [(0.0, 0.0)]
    for i in range(1, len(frames)):
        dx, dy, _, _ = ops_phase_correlate(reference, analysis(i), 0.0, 1.0, "hann")
        offsets.append((shift(dx * width / size[0]), shift(dy * height / size[1])))
    return offsets


def focus_stack(images: Iterable[Image.Image], *, align: bool = True, focus_radius: int = 2, levels: int | None = None) -> Image.Image:
    """
    Blend a focus bracket into a single image with extended depth of field.

    A local modified Laplacian measures sharpness. Gaussian weight pyramids
    blend Laplacian image pyramids.

    Args:
        images: A nonempty iterable of focus frames with matching size, mode,
            and depth and the same sample requirements as `guided`. The
            first frame is the registration reference.
        align: Estimate translations relative to the first frame by phase
            correlation, then sample with bilinear interpolation. Use
            `False` for registered frames. Images with an axis shorter
            than three pixels are treated as registered.
        focus_radius: Nonnegative half-width of the local averaging window
            for the sharpness measure, in pixels. Zero uses pointwise scores.
        levels: A positive cap on the number of pyramid levels, including
            the full-resolution level. `None` continues down to one pixel.

    Returns:
        The blended common overlap when aligning, or a full-sized image
        for a registered bracket. The first frame supplies the mode, depth,
        alpha coverage, and metadata.

    Raises:
        TypeError: A frame has an unsupported type.
        ValueError: The bracket is empty or incompatible, the frames
            cannot be registered to a common overlap, or a control is invalid.

    Examples:
        ```python
        from blanket import Image, ImageFilter

        with Image.open("near.png") as near, Image.open("far.png") as far:
            all_in_focus = ImageFilter.focus_stack([near, far])
        ```

    """
    frames = _bracket(images, levels)
    native = _bracket_snapshots(frames)
    offsets = _focus_offsets(frames, native) if align else [(0.0, 0.0)] * len(frames)
    return _restored(frames[0], filter_focus_stack(native, offsets, focus_radius, levels))


def exposure_fusion(images: Iterable[Image.Image], *, contrast: float = 1.0, saturation: float = 1.0, well_exposedness: float = 1.0, levels: int | None = None) -> Image.Image:
    """
    Fuse an aligned exposure bracket into an SDR image using Mertens weights.

    Blend Gaussian weight pyramids with Laplacian image pyramids. Each
    weight exponent is in `[0, 8]`. Zero disables its measure.

    Args:
        images: A nonempty iterable of already aligned exposure frames
            with matching size, mode, and depth and the same sample
            requirements as `guided`.
        contrast: Exponent for the absolute luminance Laplacian.
        saturation: Exponent for the standard deviation across RGB channels.
            Grayscale ignores this measure.
        well_exposedness: Exponent for the product of per-channel Gaussian
            weights centered at normalized intensity 0.5 with sigma 0.2.
        levels: A positive cap on the number of pyramid levels, including
            the full-resolution level. `None` continues down to one pixel.

    Returns:
        A blended frame with color clipped to the SDR sample range. The
        first frame supplies size, mode, depth, alpha, and metadata.

    Raises:
        TypeError: A frame has an unsupported type.
        ValueError: The bracket is empty or incompatible, or a weight
            exponent or level cap is invalid.

    Examples:
        ```python
        from blanket import Image, ImageFilter

        with Image.open("dark.png") as dark, Image.open("normal.png") as normal, Image.open("bright.png") as bright:
            sdr = ImageFilter.exposure_fusion([dark, normal, bright])
        ```

    """
    frames = _bracket(images, levels)
    return _restored(frames[0], filter_exposure_fusion(_bracket_snapshots(frames), (contrast, saturation, well_exposedness), levels))


def distance_field(mask: Image.Image, *, threshold: float = 0.5, max_distance: float | None = None) -> Image.Image:
    """
    Return signed distances in pixels as a mode F image.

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
    mask._ensure_loaded()
    return _restored(mask, filter_distance_field(mask._native, threshold, max_distance))


def _gradients(image: Image.Image, operator: str) -> tuple[Image.Image, Image.Image]:
    """Wrap native derivatives and retain source metadata."""
    if not isinstance(image, Image.Image):
        raise TypeError("image must be a Blanket Image")
    image._ensure_loaded()
    gx, gy = filter_gradients(image._native, operator)
    # Copy the serialized metadata so each gradient owns its mutable lists.
    horizontal = _restored(image, gx)
    return horizontal, _restored(horizontal, gy)


def sobel(image: Image.Image) -> tuple[Image.Image, Image.Image]:
    """
    Return signed x/y Sobel derivatives as two mode ``F`` images.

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
    """
    Return signed x/y Scharr derivatives as two mode ``F`` images.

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
    """
    Return Canny edges as a mode ``L`` mask containing only 0 and 255.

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
    image._ensure_loaded()
    result = Image.Image(filter_canny(image._native, low_threshold, high_threshold, sigma))
    result.info.update(image._metadata_info())
    return result


def edge_paths(image: Image.Image, low_threshold: float = 0.1, high_threshold: float = 0.2, *, sigma: float = 1.0) -> list[ImagePath.Path]:
    """
    Trace Canny edges as subpixel polylines in current-frame coordinates.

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
    return [ImagePath.Path._from_native(points) for points in _edge_paths(image._native, low_threshold, high_threshold, sigma)]


def isolines(image: Image.Image, level: float = 0.5) -> list[ImagePath.Path]:
    """
    Trace connected constant-level curves with marching squares.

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
    return [ImagePath.Path._from_native(points) for points in _isoline_paths(image._native, level)]


def corners(image: Image.Image, *, method: str = "harris", threshold: float | None = None) -> ImagePath.Path:
    """
    Return subpixel Harris or FAST-9 corner points in order of response strength.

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
    return ImagePath.Path._from_native(_corner_path(image._native, method, threshold))


class Filter(ABC):
    """
    Base class for filters applied to individual image bands.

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
        """
        Filter a native image band and return a native image.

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
    """
    Apply a convolution defined by the filterargs class attribute.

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
        """
        Return a native image convolved with the configured kernel.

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
        """
        Configure Kernel.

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
        expected = size[0] * size[1]
        actual = len(kernel)
        if actual != expected:
            problem = "not enough" if actual < expected else "too many"
            raise ValueError(f"{problem} coefficients in kernel, expected {expected}, got {actual}")
        if scale is None:
            scale = sum(kernel)
        self.filterargs = size, scale, offset, kernel


def _validate_rank(size: int, rank: int) -> None:
    if size * size * 4 > 2**31 - 1:
        raise ValueError(f"filter size too large, maximum odd size is 23169, got {size}")
    if size <= 0 or size % 2 == 0:
        raise ValueError(f"filter size must be positive and odd, got {size}")
    if not 0 <= rank < size * size:
        raise ValueError(f"rank must be between 0 and {size * size - 1}, got {rank}")


class RankFilter(Filter):
    """Select the zero-based rank in an odd-sized, edge-extended window."""

    name = "Rank"

    def __init__(self, size: int, rank: int) -> None:
        """
        Configure RankFilter.

        Args:
            size: Odd neighborhood width in pixels.
            rank: Zero-based rank within the window, from 0 through size squared minus 1.

        Raises:
            ValueError: ``size`` is nonpositive, even or too large, or ``rank`` is outside the window.

        Examples:
            ```python
            from blanket import Image, ImageFilter

            image = Image.new("RGB", (8, 8), (40, 100, 180))
            result = image.filter(ImageFilter.RankFilter(size=3, rank=4))
            ```

        """
        _validate_rank(size, rank)
        self.size = size
        self.rank = rank

    def filter(self, image: _Image) -> _Image:
        """
        Return a native image with each pixel replaced by its local rank value.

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
        size, rank = self.size, self.rank
        if type(size) is not int or type(rank) is not int:
            _validate_rank(size, rank)
        try:
            return filter_rank(image, size, rank)
        except (ValueError, OverflowError):
            # Preserve detailed errors for mutated filters and oversized integers.
            _validate_rank(size, rank)
            if image.mode == "P":
                raise ValueError("cannot filter palette images") from None
            raise


class MedianFilter(RankFilter):
    """
    Replace each pixel with the median value in an odd-sized window.

    Examples:
        ```python
        from blanket import Image, ImageFilter

        image = Image.new("RGB", (8, 8), (40, 100, 180))
        result = image.filter(ImageFilter.MedianFilter(size=3))
        ```

    """

    name = "Median"

    def __init__(self, size: int = 3) -> None:
        """
        Configure MedianFilter.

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
    """
    Replace each pixel with the minimum value in an odd-sized window.

    Examples:
        ```python
        from blanket import Image, ImageFilter

        image = Image.new("RGB", (8, 8), (40, 100, 180))
        result = image.filter(ImageFilter.MinFilter(size=3))
        ```

    """

    name = "Min"

    def __init__(self, size: int = 3) -> None:
        """
        Configure MinFilter.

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
    """
    Replace each pixel with the maximum value in an odd-sized window.

    Examples:
        ```python
        from blanket import Image, ImageFilter

        image = Image.new("RGB", (8, 8), (40, 100, 180))
        result = image.filter(ImageFilter.MaxFilter(size=3))
        ```

    """

    name = "Max"

    def __init__(self, size: int = 3) -> None:
        """
        Configure MaxFilter.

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
        """
        Configure ModeFilter.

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
        """
        Return a native image filtered by the most frequent nearby value.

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
        return radius, radius
    if len(radius) != 2:
        raise TypeError(f"argument 1 must be sequence of length 2, not {len(radius)}")
    return radius[0], radius[1]


def _validate_radii(values: tuple[float, float]) -> None:
    if any(abs(value) >= 2**31 or not isfinite(value) for value in values):
        raise ValueError("radius must be finite and less than 2**31")


def _blur(image: _Image, radius: float | Sequence[float], gaussian: bool) -> _Image:
    values = _radii(radius)
    if type(values[0]) not in (int, float) or type(values[1]) not in (int, float):
        _validate_radii(values)
    try:
        return filter_blur(image, values, gaussian)
    except (OverflowError, ValueError):
        # Huge integers can overflow before the native radius check.
        _validate_radii(values)
        raise


class GaussianBlur(MultibandFilter):
    """Approximate Gaussian blur with three extended box passes per axis."""

    name = "GaussianBlur"

    def __init__(self, radius: float | Sequence[float] = 2) -> None:
        """
        Configure GaussianBlur.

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
        """
        Return a native image blurred with the configured Gaussian radii.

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
        return _blur(image, self.radius, True)


class BoxBlur(MultibandFilter):
    """Blur with a fractional box radius, in linear time per pass."""

    name = "BoxBlur"

    def __init__(self, radius: float | Sequence[float]) -> None:
        """
        Configure BoxBlur.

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
        values = _radii(radius)
        _validate_radii(values)
        if values[0] < 0 or values[1] < 0:
            raise ValueError("radius must be >= 0")
        self.radius = radius

    def filter(self, image: _Image) -> _Image:
        """
        Return a native image blurred with the configured box radii.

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
        return _blur(image, self.radius, False)


class UnsharpMask(MultibandFilter):
    """
    Sharpen an image by amplifying differences from a Gaussian-blurred copy.

    Examples:
        ```python
        from blanket import Image, ImageFilter

        image = Image.new("RGB", (8, 8), (40, 100, 180))
        result = image.filter(ImageFilter.UnsharpMask(radius=2, percent=150, threshold=3))
        ```

    """

    name = "UnsharpMask"

    def __init__(self, radius: float = 2, percent: int = 150, threshold: int = 3) -> None:
        """
        Configure UnsharpMask.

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
        """
        Return a native image sharpened with the configured unsharp mask.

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
    """
    Blur with a fixed 5 by 5 convolution.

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
    """
    Emphasize outlines with a 3 by 3 contour kernel.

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
    """
    Enhance fine detail with a 3 by 3 convolution.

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
    """
    Enhance edges with a 3 by 3 convolution.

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
    """
    Apply a stronger 3 by 3 edge enhancement.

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
    """
    Create an embossed appearance.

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
    """
    Extract edges with a 3 by 3 convolution.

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
    """
    Sharpen with a fixed 3 by 3 convolution.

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
    """
    Smooth with a fixed 3 by 3 convolution.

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
    """
    Apply stronger smoothing with a 5 by 5 convolution.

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


@lru_cache(maxsize=128)
def _lut_dimensions(x: int, y: int, z: int) -> tuple[int, int, int]:
    if not (2 <= x <= 65 and 2 <= y <= 65 and 2 <= z <= 65):
        raise ValueError("Size should be in [2, 65] range.")
    return x, y, z


@lru_cache(maxsize=64)
def _lut_axis(length: int) -> tuple[float, ...]:
    if not 2 <= length <= 65:
        raise ValueError("Size should be in [2, 65] range.")
    return tuple(value / (length - 1) for value in range(length))


def _lut_entry(values: tuple[float, ...], channels: int) -> tuple[float, ...]:
    if len(values) != channels:
        raise ValueError(f"invalid LUT callback result, expected {channels} channels, got {len(values)}")
    return values


class Color3DLUT(MultibandFilter):
    """A mutable three-dimensional color table with native trilinear interpolation."""

    name = "Color 3D LUT"

    def __init__(self, size: int | tuple[int, int, int], table: object, channels: int = 3, target_mode: str | None = None, **kwargs: bool) -> None:
        """
        Configure Color3DLUT.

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
        return _lut_dimensions(int(x), int(y), int(z))

    @classmethod
    def generate(cls, size: int | tuple[int, int, int], callback: Callable[[float, float, float], tuple[float, ...]], channels: int = 3, target_mode: str | None = None) -> Color3DLUT:
        """
        Create a color lookup table by evaluating a callback on a regular grid.

        Args:
            size: Grid size from 2 through 65, or separate sizes for the red, green, and blue axes.
            callback: Callable receiving normalized red, green, blue coordinates and returning one output tuple.
            channels: Number of output channels, 3 or 4.
            target_mode: Optional output mode, such as `RGB` or `RGBA`.

        Returns:
            A table filled by ``callback``.

        Raises:
            ValueError: The size or channel count is invalid, or a callback result has the wrong length.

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
        table: list[float] = []
        red, green, blue = map(_lut_axis, dimensions)
        for b, g, r in product(blue, green, red):
            table.extend(_lut_entry(callback(r, g, b), channels))
        return cls(dimensions, table, channels, target_mode, _copy_table=False)

    def transform(self, callback: Callable[..., tuple[float, ...]], with_normals: bool = False, channels: int | None = None, target_mode: str | None = None) -> Color3DLUT:
        """
        Return a new lookup table by transforming the current table entries.

        Args:
            callback: Callable receiving current table channel values and returning new output values.
            with_normals: Prepend normalized red, green, blue coordinates to the callback's input channel values.
            channels: Output channel count, or None to retain the existing count.
            target_mode: Optional output mode, such as `RGB` or `RGBA`.

        Returns:
            A new table with the transformed entries.

        Raises:
            ValueError: The channel count is not 3 or 4, or a callback result has the wrong length.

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
        table: list[float] = []
        if with_normals:
            red, green, blue = map(_lut_axis, self.size)
            for index, (b, g, r) in enumerate(product(blue, green, red)):
                source = index * self.channels
                values = self.table[source : source + self.channels]
                table.extend(_lut_entry(callback(r, g, b, *values), channels))
        else:
            for source in range(0, self.size[0] * self.size[1] * self.size[2] * self.channels, self.channels):
                values = self.table[source : source + self.channels]
                table.extend(_lut_entry(callback(*values), channels))
        return type(self)(self.size, table, channels, target_mode or self.mode, _copy_table=False)

    def __repr__(self) -> str:
        """
        Return a representation describing the table storage and dimensions.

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
        """
        Return a native image mapped through this table using trilinear interpolation.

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
        table = self.table
        if type(table) is getattr(sys.modules.get("numpy"), "ndarray", None):
            # Preserve custom iteration for array subclasses and non-native formats.
            view = memoryview(cast("Buffer", table))
            if view.ndim == 1 and view.format in ("f", "d"):
                table = cast("_FlatTable", view)
        return filter_lut(image, self.mode or image.mode, self.channels, self.size, table)
