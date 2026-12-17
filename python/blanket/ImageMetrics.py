"""
Native focus and full-reference perceptual quality metrics for SDR images.

Comparison metrics require current frames with matching dimensions. Supported modes are L, LA,
RGB, RGBA (8/10/12/16-bit where available), I;16 variants, F, RGB;F, and RGBA;F.
Integer samples are normalized by their depth; float color samples must be
finite and in [0, 1]. For comparisons, grayscale is replicated to RGB and
inputs may differ in mode and depth. Other modes require explicit conversion.

Alpha is ignored. Hidden color samples still contribute. Composite both images onto
the same background first to score their displayed appearance. Samples are
assumed to be SDR sRGB; no ICC, cICP, gamma, or EXIF orientation is applied.
SSIM and MS-SSIM operate on encoded channels; SSIMULACRA2 linearizes sRGB and
uses XYB internally. Pixels, metadata, and frame positions are unchanged.
"""

from __future__ import annotations

from math import inf, log10, sqrt
from typing import cast

from . import Image
from ._blanket import _Image, image_error, image_focus_measure, image_metric

__all__ = ["difference_map", "focus_measure", "mae", "ms_ssim", "mse", "psnr", "rmse", "ssim", "ssimulacra2"]


def _error(reference: Image.Image, distorted: Image.Image, algorithm: str) -> tuple[float, _Image | None]:
    if not isinstance(reference, Image.Image) or not isinstance(distorted, Image.Image):
        raise TypeError("reference and distorted must be Blanket Images")
    return image_error(*Image._native_pair(reference, distorted), algorithm)


def mae(reference: Image.Image, distorted: Image.Image) -> float:
    """Return mean absolute error across normalized encoded RGB samples."""
    return _error(reference, distorted, "mae")[0]


def mse(reference: Image.Image, distorted: Image.Image) -> float:
    """Return mean squared error across normalized encoded RGB samples."""
    return _error(reference, distorted, "mse")[0]


def rmse(reference: Image.Image, distorted: Image.Image) -> float:
    """Return root mean squared error in normalized sample units."""
    return sqrt(mse(reference, distorted))


def psnr(reference: Image.Image, distorted: Image.Image) -> float:
    """Return peak signal-to-noise ratio in dB with unit peak, or infinity for zero error."""
    error = mse(reference, distorted)
    return -10 * log10(error) if error else inf


def difference_map(reference: Image.Image, distorted: Image.Image) -> Image.Image:
    """Return per-channel absolute normalized errors as an RGB;F image."""
    _, raster = _error(reference, distorted, "map")
    return Image.Image(cast("_Image", raster))


def focus_measure(image: Image.Image) -> float:
    """
    Return the variance of the four-neighbor Laplacian of the current frame.

    Convert normalized RGB to grayscale using weights (0.299, 0.587, 0.114).
    Use grayscale samples directly. Compute the sum of the four orthogonal
    neighbors minus four times the center. Take the population variance over
    interior pixels, omitting the one-pixel border.

    Higher values indicate stronger local detail. Both noise and sharper edges
    can raise the score, so compare frames of the same scene and resolution.
    Constant images score zero.

    Args:
        image: SDR image at least 3x3 pixels, in a supported mode.

    Returns:
        Nonnegative focus score.

    Raises:
        TypeError: The argument is not a Blanket image.
        ValueError: The mode, dimensions, or sample values are unsupported.

    Examples:
        ```python
        from blanket import Image, ImageMetrics

        with Image.open("photo.jpg") as image:
            score = ImageMetrics.focus_measure(image)
        ```

    """
    if not isinstance(image, Image.Image):
        raise TypeError("image must be a Blanket Image")
    return image_focus_measure(image._native)


def _score(reference: Image.Image, distorted: Image.Image, algorithm: str) -> float:
    if not isinstance(reference, Image.Image) or not isinstance(distorted, Image.Image):
        raise TypeError("reference and distorted must be Blanket Images")
    return image_metric(*Image._native_pair(reference, distorted), algorithm)


def ssim(reference: Image.Image, distorted: Image.Image) -> float:
    """
    Return mean structural similarity, from -1 to 1 (higher is better).

    Use an 11x11 Gaussian window with sigma 1.5, population covariance,
    K1=0.01 and K2=0.03. Average valid window centers, then RGB channels.
    Both dimensions must be at least 11. Identical images score 1.
    No automatic pre-downsampling is applied.

    Args:
        reference: Original image. Both dimensions must be at least 11.
        distorted: Image to score. Size must match ``reference``.

    Returns:
        Mean structural similarity in the range -1 through 1.

    Raises:
        TypeError: Either argument is not a Blanket image.
        ValueError: A mode, depth, size, or sample value is unsupported.

    Examples:
        ```python
        from blanket import Image, ImageMetrics

        reference = Image.new("RGB", (64, 64), "navy")
        distorted = Image.new("RGB", reference.size, "royalblue")
        score = ImageMetrics.ssim(reference, distorted)
        ```

    """
    return _score(reference, distorted, "ssim")


def ms_ssim(reference: Image.Image, distorted: Image.Image) -> float:
    """
    Return five-scale structural similarity, from 0 to 1 (higher is better).

    Use SSIM's window/statistics at each scale and weights
    (0.0448, 0.2856, 0.3001, 0.2363, 0.1333). Multiply contrast-structure
    terms at the first four scales and SSIM at the last, per channel, then
    average RGB. Negative terms are clamped to zero before exponentiation.
    Downsample with 2x2 averages, replicating odd right/bottom edges.
    Both dimensions must be at least 161. Identical images score 1.

    Args:
        reference: Original image. Both dimensions must be at least 161.
        distorted: Image to score. Size must match ``reference``.

    Returns:
        Five-scale structural similarity in the range 0 through 1.

    Raises:
        TypeError: Either argument is not a Blanket image.
        ValueError: A mode, depth, size, or sample value is unsupported.

    Examples:
        ```python
        from blanket import Image, ImageMetrics

        reference = Image.new("RGB", (192, 192), "navy")
        distorted = Image.new("RGB", reference.size, "royalblue")
        score = ImageMetrics.ms_ssim(reference, distorted)
        ```

    """
    return _score(reference, distorted, "ms_ssim")


def ssimulacra2(reference: Image.Image, distorted: Image.Image) -> float:
    """
    Return SSIMULACRA2 quality (higher is better; identical images score 100).

    The reference is the original and distorted is its modified/encoded copy;
    this metric is asymmetric. Very poor matches can have negative scores.
    Both dimensions must be at least 8. Uses the native Rust ssimulacra2
    implementation; floating-point results may vary slightly by platform.

    Args:
        reference: Original image. Both dimensions must be at least 8.
        distorted: Modified or encoded copy. Size must match ``reference``.

    Returns:
        SSIMULACRA2 quality. Identical images score 100; poor matches can be negative.

    Raises:
        TypeError: Either argument is not a Blanket image.
        ValueError: A mode, depth, size, or sample value is unsupported.

    Examples:
        ```python
        from blanket import Image, ImageMetrics

        reference = Image.new("RGB", (64, 64), "navy")
        distorted = Image.new("RGB", reference.size, "royalblue")
        score = ImageMetrics.ssimulacra2(reference, distorted)
        ```

    """
    return _score(reference, distorted, "ssimulacra2")
