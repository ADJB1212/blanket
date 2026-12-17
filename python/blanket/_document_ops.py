"""Projective alignment and document geometry for ImageOps."""

from __future__ import annotations

from dataclasses import dataclass
from math import hypot, isfinite
from operator import index
from typing import TYPE_CHECKING

from . import Image
from ._blanket import _homography_points, filter_corners, ops_homography, ops_match_luminance, ops_match_patches, ops_page_quad, ops_panorama_geometry, ops_projective_warp, ops_rotation_geometry, ops_skew_angle, ops_stitch, ops_trim_bounds

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from ._blanket import _Image

type _Point = tuple[float, float]
type _Box = tuple[int, int, int, int]
type _Quad = tuple[_Point, _Point, _Point, _Point]
type _Matrix = tuple[float, float, float, float, float, float, float, float, float]
type _Fill = float | Sequence[float]

_SAMPLE_MODES = frozenset(("L", "LA", "RGB", "RGBA", "F", "RGB;F", "RGBA;F", "I;16", "I;16L", "I;16B", "I;16N"))
_FEATURE_SIDE = 1024


def _crop_result(image: Image.Image, box: _Box | None) -> tuple[_Box | None, Image.Image]:
    return box, image.crop((0, 0, 0, 0) if box is None else box)


def trim_border(image: Image.Image, color: _Fill | None = None, *, tolerance: float = 0.0) -> tuple[_Box | None, Image.Image]:
    """
    Crop away margins matching a background sample.

    The bounding box encloses all pixels that differ in any band. Pixels
    matching the background inside that box remain part of the crop.

    Args:
        image: Source image. Indexed images are compared by palette index.
        color: Background sample in stored band units. Supply one value for
            a single-band image or a sequence of values for a multiband
            image. The default uses the current frame's top-left pixel.
        tolerance: Maximum absolute per-band difference considered background.
            Identical infinities and pairs of NaNs match regardless of tolerance.

    Returns:
        The exclusive ``(left, top, right, bottom)`` bounds in source
        coordinates and an independent crop. An entirely matching or empty
        image yields ``(None, empty_crop)``.

    Raises:
        ValueError: The tolerance is negative or nonfinite, or the number of
            background samples differs from the image's band count.

    Examples:
        ```python
        from blanket import Image, ImageOps

        image = Image.new("L", (10, 10), 0)
        image.paste(255, (2, 3, 8, 9))
        box, cropped = ImageOps.trim_border(image)
        assert box == (2, 3, 8, 9) and cropped.size == (6, 6)
        ```

    """
    image._ensure_loaded()
    values = None if color is None else [color] if isinstance(color, (int, float)) else list(color)
    return _crop_result(image, ops_trim_bounds(image._native, values, tolerance, False))


def trim_alpha(image: Image.Image, *, threshold: float = 0.0) -> tuple[_Box | None, Image.Image]:
    """
    Crop transparent margins using the source alpha or transparency data.

    Args:
        image: Source image. Palette transparency and color keys are expanded
            for detection. A source without transparency is fully visible.
        threshold: A pixel is visible when its alpha is finite and strictly
            greater than this nonnegative cutoff in native units. For
            example, use byte units for 8-bit alpha and normalized units for
            float alpha. The default includes every nonzero finite alpha.

    Returns:
        The exclusive ``(left, top, right, bottom)`` bounds and an independent
        crop in the original mode and depth. A fully transparent or empty
        image yields ``(None, empty_crop)``.

    Raises:
        ValueError: The threshold is negative or nonfinite.

    """
    if not isfinite(threshold) or threshold < 0:
        raise ValueError("threshold must be finite and nonnegative")
    image._ensure_loaded()
    if not all(image.size):
        return _crop_result(image, None)
    if not image.has_transparency_data:
        return _crop_result(image, (0, 0, *image.size))
    alpha_source = image if any(band in ("A", "a") for band in image.getbands()) else image.convert("RGBA")
    return _crop_result(image, ops_trim_bounds(alpha_source._native, None, threshold, True))


@dataclass(frozen=True, slots=True)
class Homography:
    """
    Describe a source-to-destination projective transformation.

    Coordinates use pixel edges, so the top-left pixel center is ``(0.5, 0.5)``.

    Attributes:
        matrix: Nine row-major coefficients of the homogeneous 3-by-3 matrix.
            Divide the first two transformed coordinates by the third.
        inliers: Indices of accepted correspondence pairs in their input order.
        rms_error: Root-mean-square reprojection error in destination pixels.

    """

    matrix: _Matrix
    inliers: tuple[int, ...]
    rms_error: float

    def transform_points(self, points: Iterable[_Point]) -> list[_Point]:
        """
        Project source points into destination coordinates.

        Args:
            points: Finite ``(x, y)`` pairs in source pixel-edge coordinates.

        Returns:
            Destination ``(x, y)`` pairs in input order.

        Raises:
            ValueError: A point projects to a nonfinite destination.

        """
        if type(points) is not tuple:
            points = list(points)
        if len(points) >= 64:
            return _homography_points(points, self.matrix)
        a, b, c, d, e, f, g, h, i = self.matrix
        result = []
        for x, y in points:
            divisor = g * x + h * y + i
            if divisor == 0 or not isfinite(divisor):
                raise ValueError("point projects to a nonfinite destination")
            u, v = (a * x + b * y + c) / divisor, (d * x + e * y + f) / divisor
            if not (isfinite(u) and isfinite(v)):
                raise ValueError("point projects to a nonfinite destination")
            result.append((u, v))
        return result


def _estimate(pairs: Iterable[tuple[_Point, _Point]], threshold: float, trials: int) -> Homography:
    matrix, inliers, error = ops_homography(list(pairs), threshold, trials)
    return Homography(tuple(matrix), tuple(inliers), error)


def estimate_homography(source: Iterable[_Point], destination: Iterable[_Point], *, threshold: float = 2.0, trials: int = 512) -> Homography:
    """
    Fit a projective warp from corresponding points with deterministic RANSAC.

    Normalize point coordinates before fitting and refine using the consensus
    inliers. Four nondegenerate correspondences determine an exact warp.

    Args:
        source: Between 4 and 4,096 source points as finite ``(x, y)`` pairs.
        destination: Corresponding destination points in the same order.
        threshold: Positive inlier distance in destination pixels.
        trials: Maximum candidate samples, from 1 to 4,096.

    Returns:
        A source-to-destination homography, inlier indices, and RMS residual.

    Raises:
        ValueError: The point counts, coordinates, or controls are invalid,
            or the correspondences do not establish a nondegenerate warp.

    Examples:
        ```python
        from blanket import ImageOps

        source = [(0, 0), (10, 0), (10, 10), (0, 10)]
        moved = [(x + 4, y + 2) for x, y in source]
        homography = ImageOps.estimate_homography(source, moved)
        ```

    """
    return _estimate(zip(source, destination, strict=True), threshold, trials)


def _analysis_image(image: Image.Image, scale: float = 1.0) -> Image.Image:
    image._ensure_loaded()
    if not all(image.size):
        raise ValueError("analysis requires a nonempty image")
    source = image if image.mode in _SAMPLE_MODES else image.convert("F" if image.mode == "I" else "L")
    size = tuple(max(1, round(dim * scale)) for dim in source.size)
    if size == source.size:
        return source
    return source.resize((size[0], size[1]), Image.Resampling.BILINEAR, premultiply_alpha=False)


def match_homography(reference: Image.Image, image: Image.Image, *, threshold: float = 3.0, max_features: int = 512) -> Homography:
    """
    Estimate the projective warp from a moving image to a fixed reference.

    Match mean-centered 9-by-9 luminance patches around Harris corners. A
    match must be distinctive and agree in both directions. The patch
    descriptor works best on overlaps with similar scale and orientation.
    Analyze both images at a common scale, reducing the longest side to at
    most 1,024 pixels, and fit the warp in original image coordinates.

    Args:
        reference: Fixed image defining destination coordinates.
        image: Moving image to align.
        threshold: Positive RANSAC inlier distance in reference pixels.
        max_features: Maximum Harris corners to consider per image, from 4 to 512.

    Returns:
        A homography from ``image`` to ``reference``. Inlier indices refer to
        the internal patch correspondences ordered by descriptor similarity.

    Raises:
        ValueError: The inputs or controls are invalid, or the images lack
            sufficient distinctive overlapping features.

    """
    max_features = index(max_features)
    if not 4 <= max_features <= 512:
        raise ValueError("max_features must be in [4, 512]")
    scale = min(1.0, _FEATURE_SIDE / max(1, *reference.size, *image.size))
    fixed = _analysis_image(reference, scale)
    moving = fixed if image is reference else _analysis_image(image, scale)
    moving_pixels, fixed_pixels = Image._native_pair(moving, fixed)

    def points(frame: _Image) -> list[_Point]:
        normalized = ops_match_luminance(frame) if frame.mode in ("F", "RGB;F", "RGBA;F") else frame
        return filter_corners(normalized, "harris", 0.005, max_features)

    # Detect corners and sample patches from the same mapped snapshots.
    moving_points = points(moving_pixels)
    fixed_points = moving_points if moving is fixed else points(fixed_pixels)
    pairs = ops_match_patches(moving_pixels, fixed_pixels, (moving_points, fixed_points))
    if len(pairs) < 4:
        raise ValueError("the images lack sufficient distinctive overlapping features")
    sx, sy = image.width / moving.width, image.height / moving.height
    rx, ry = reference.width / fixed.width, reference.height / fixed.height
    return _estimate((((x * sx, y * sy), (u * rx, v * ry)) for (x, y), (u, v) in pairs), threshold, 512)


def stitch(reference: Image.Image, image: Image.Image, *, homography: Homography | Sequence[float] | None = None, feather: float = 32.0, resample: int = Image.Resampling.BILINEAR) -> Image.Image:
    """
    Stitch a fixed reference and a moving image onto their combined canvas.

    Blend overlapping pixels with normalized distance-to-edge weights.
    In images with alpha, visible samples receive weights proportional to
    coverage. Uncovered canvas pixels are zero in each band. Work in stored
    sample units, and preserve the common mode and sample depth. Grayscale
    or RGB inputs with a color key expand to RGBA.

    Args:
        reference: Fixed image in a mode supported by ``Image.Image.remap``.
        image: Moving image with the same mode and sample depth.
        homography: Moving-to-reference ``Homography`` or nine row-major
            coefficients. The default estimates the warp with ``match_homography``.
        feather: Finite positive edge-distance cap in source pixels.
        resample: NEAREST, BILINEAR, or BICUBIC for the moving image.

    Returns:
        The panorama on the integer canvas enclosing both warped images.

    Raises:
        ValueError: The modes, feathering, or warp are invalid, matching
            fails, or the canvas exceeds 67,108,864 pixels.

    Examples:
        ```python
        from blanket import Image, ImageOps

        left = Image.new("RGB", (12, 8), "red")
        right = Image.new("RGB", (12, 8), "blue")
        panorama = ImageOps.stitch(left, right, homography=(1, 0, 8, 0, 1, 0, 0, 0, 1))
        assert panorama.size == (20, 8)
        ```

    """
    if homography is None:
        homography = match_homography(reference, image)
    matrix = homography.matrix if isinstance(homography, Homography) else tuple(homography)
    reference._ensure_loaded()
    image._ensure_loaded()
    if reference.mode == image.mode and reference.mode in ("L", "RGB") and (reference.has_transparency_data or image.has_transparency_data):
        same = reference is image
        reference = reference.convert("RGBA")
        image = reference if same else image.convert("RGBA")
    canvas = ops_panorama_geometry(reference.size, image.size, matrix)
    result = Image.Image(ops_stitch(*Image._native_pair(reference, image), canvas, resample, feather))
    result.info.update(reference._metadata_info())
    return result


def _warp(image: Image.Image, size: tuple[int, int], matrix: Sequence[float], resample: int, fill: _Fill) -> Image.Image:
    if image.mode in ("L", "RGB") and image.has_transparency_data:
        image = image.convert("RGBA")
    if image.mode in _SAMPLE_MODES:
        values = [float(fill)] * len(image.getbands()) if isinstance(fill, (int, float)) else list(fill)
        result = Image.Image(ops_projective_warp(image._native, size, tuple(matrix), resample, values))
        result.info.update(image._metadata_info())
        return result
    if not matrix[8]:
        raise ValueError("the image mode requires a nonzero final homography coefficient")
    color = round(fill) if isinstance(fill, (int, float)) else tuple(round(value) for value in fill)
    return image.transform(size, Image.Transform.PERSPECTIVE, tuple(v / matrix[8] for v in matrix[:8]), resample=resample, fillcolor=color)


def deskew(image: Image.Image, *, max_angle: float = 15.0, step: float = 0.25, resample: int = Image.Resampling.BILINEAR, expand: bool = False, fill: _Fill | None = None) -> tuple[float, Image.Image]:
    """
    Detect and correct the dominant skew of text rows or horizontal grid lines.

    Estimate skew by maximizing the concentration of foreground luminance in
    horizontal rows. Foreground is measured relative to the median frame edge.
    Analyze a reduced copy when the longer dimension exceeds 1,024 pixels.
    Apply the selected angle to the original current frame.

    Args:
        image: Source document or grid image.
        max_angle: Largest correction to try in either direction, from 0 to
            30 degrees. A zero limit disables the angle search.
        step: Positive angle increment, with at most 120 intervals per direction.
        resample: NEAREST, BILINEAR, or BICUBIC for the output warp.
        expand: Enlarge the canvas to include the entire rotated frame.
        fill: Sample value or per-band values for uncovered pixels. The default
            uses the top-left sample of the source.

    Returns:
        The counterclockwise correction in degrees and a new image. Blank
        images and images with too little foreground return zero correction.

    Raises:
        ValueError: The input is empty or the angle, sampling, or fill is invalid.

    """
    frame = _analysis_image(image, min(1.0, _FEATURE_SIDE / max(1, *image.size)))
    angle = ops_skew_angle(frame._native, max_angle, step)
    if angle == 0:
        return 0.0, image.copy()
    if image.mode in ("L", "RGB") and image.has_transparency_data:
        image = image.convert("RGBA")
    size, affine = ops_rotation_geometry(image.size, angle, expand, None, None)
    color = image.getpixel((0, 0)) if fill is None else fill
    return angle, _warp(image, size, (*affine, 0.0, 0.0, 1.0), resample, color)


def document_corners(image: Image.Image) -> _Quad | None:
    """
    Detect a contrasting quadrilateral page against its surrounding background.

    Find the largest connected foreground region relative to the image border,
    then simplify its convex hull to four points. Analyze images with a
    longer side above 1,024 pixels at reduced resolution.

    Args:
        image: Current frame containing a page with a visible, contrasting boundary.

    Returns:
        Four approximate corners in top-left, top-right, bottom-right,
        bottom-left order, in original pixel-edge coordinates. Returns
        ``None`` when a suitable boundary is absent.

    Raises:
        ValueError: The input is empty or its luminance contains nonfinite values.

    """
    frame = _analysis_image(image, min(1.0, _FEATURE_SIDE / max(1, *image.size)))
    quad = ops_page_quad(frame._native)
    if quad is None:
        return None
    sx, sy = image.width / frame.width, image.height / frame.height
    tl, tr, br, bl = [(x * sx, y * sy) for x, y in quad]
    return tl, tr, br, bl


def rectify_document(image: Image.Image, corners: Sequence[_Point] | None = None, *, size: tuple[int, int] | None = None, resample: int = Image.Resampling.BILINEAR, fill: _Fill = 0) -> Image.Image:
    """
    Warp a quadrilateral page to an upright rectangular canvas.

    Args:
        image: Source frame containing the page.
        corners: Four page points in top-left, top-right, bottom-right,
            bottom-left order, in source pixel-edge coordinates. The default
            detects a page with ``document_corners``.
        size: Positive output dimensions in ``(width, height)`` order. By
            default, use the longer of each pair of opposite edges and round
            to the nearest integer pixel.
        resample: NEAREST, BILINEAR, or BICUBIC for the projective warp.
        fill: Sample value or per-band values for regions outside the source.

    Returns:
        A new image of the upright page.

    Raises:
        ValueError: Page detection fails, the corners do not form a convex
            quadrilateral, or the output dimensions or sampling are invalid.

    Examples:
        ```python
        from blanket import Image, ImageOps

        image = Image.new("L", (80, 60), 255)
        corners = [(8, 4), (68, 8), (72, 53), (5, 55)]
        page = ImageOps.rectify_document(image, corners, size=(64, 48))
        ```

    """
    quad = document_corners(image) if corners is None else tuple((float(x), float(y)) for x, y in corners)
    if quad is None:
        raise ValueError("no contrasting page quadrilateral was detected")
    if len(quad) != 4:
        raise ValueError("corners must contain four ordered points")
    for i, (x, y) in enumerate(quad):
        u, v = quad[(i + 1) % 4]
        w, z = quad[(i + 2) % 4]
        if not (isfinite(x) and isfinite(y) and (u - x) * (z - y) > (v - y) * (w - x)):
            raise ValueError("corners must form a finite convex quadrilateral in top-left clockwise order")
    if size is None:
        tl, tr, br, bl = quad

        def distance(a: _Point, b: _Point) -> float:
            return hypot(a[0] - b[0], a[1] - b[1])

        size = (max(1, round(max(distance(tl, tr), distance(bl, br)))), max(1, round(max(distance(tl, bl), distance(tr, br)))))
    width, height = (index(dim) for dim in size)
    if width < 1 or height < 1 or width * height > 67_108_864:
        raise ValueError("rectified canvas must be positive and at most 67108864 pixels")
    rectangle = [(0.0, 0.0), (float(width), 0.0), (float(width), float(height)), (0.0, float(height))]
    inverse = estimate_homography(rectangle, quad)
    image._ensure_loaded()
    return _warp(image, (width, height), inverse.matrix, resample, fill)
