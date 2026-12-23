"""
Perceptual image hashes for deduplication and similarity search.

The spatial algorithms convert to 8-bit L and resize with Lanczos. Color and
crop-resistant hashes use orderless histograms without resizing the image.
Alpha is discarded, orientation is not applied, and ICC profiles are not used.
Compare hashes produced with the same algorithm and settings. These are visual
fingerprints, not cryptographic hashes or guarantees of identical pixels.
"""

from __future__ import annotations

__lazy_modules__ = {"math"}

import re
import sys
from array import array
from contextlib import ExitStack
from dataclasses import dataclass
from math import isfinite, isqrt
from typing import TYPE_CHECKING

from . import Image
from ._blanket import hash_cluster_images, hash_group, hash_nearest_neighbors, image_hash_native, image_histogram_hash_native

if TYPE_CHECKING:
    from collections.abc import Iterable

__all__ = ["ImageHash", "average_hash", "cluster_images", "colorhash", "crop_resistant_hash", "dhash", "group_hashes", "hex_to_hash", "nearest_neighbors", "phash"]


_HEX_DIGITS = re.compile(r"[0-9A-Fa-f]+")


def _size(hash_size: int) -> int:
    """Validate hash side length between 2 and 64."""
    if isinstance(hash_size, bool) or not isinstance(hash_size, int):
        raise TypeError("hash_size must be an integer")
    if not 2 <= hash_size <= 64:
        raise ValueError("hash_size must be between 2 and 64")
    return hash_size


@dataclass(frozen=True, slots=True)
class ImageHash:
    """
    Immutable square bit hash, stored as an integer and side length.

    Bits are ordered by row, with the top-left bit most significant.
    ``str(value)`` returns lowercase hex padded to fit ``hash_size ** 2`` bits.
    Subtraction returns Hamming distance; values can also be dictionary keys.
    The algorithm is not stored in the value.
    """

    value: int
    hash_size: int = 8

    def __post_init__(self) -> None:
        """Validate hash size and integer bit capacity."""
        _size(self.hash_size)
        if isinstance(self.value, bool) or not isinstance(self.value, int):
            raise TypeError("value must be an integer")
        if self.value < 0 or int.bit_length(self.value) > len(self):
            raise ValueError("value does not fit the hash size")

    def __len__(self) -> int:
        """Return the number of bits."""
        return self.hash_size**2

    def __str__(self) -> str:
        """Return the zero-padded hexadecimal representation."""
        return f"{self.value:0{(len(self) + 3) // 4}x}"

    def __sub__(self, other: ImageHash) -> int:
        """Return the number of differing bits; require matching sizes."""
        if not isinstance(other, ImageHash):
            return NotImplemented
        if self.hash_size != other.hash_size:
            raise ValueError("hash sizes must match")
        return (self.value ^ other.value).bit_count()


def hex_to_hash(hexstr: str, hash_size: int | None = None) -> ImageHash:
    """
    Restore a hash from hex, optionally specifying its square side length.

    If omitted, the side length is inferred from the number of hex digits.
    Leading zero digits must be retained. Nonzero padding bits are rejected.

    Args:
        hexstr: Lowercase or uppercase hexadecimal digits, including leading zeros.
        hash_size: Square side from 2 to 64, or None to infer it from ``hexstr``.

    Returns:
        An image hash whose integer value is ``hexstr``.

    Raises:
        TypeError: ``hexstr`` is not a string, or ``hash_size`` is not an integer.
        ValueError: The text is not hexadecimal, or its length does not match the side.

    Examples:
        ```python
        from blanket import ImageHash

        restored = ImageHash.hex_to_hash("00000000000000ff", hash_size=8)
        ```

    """
    if not isinstance(hexstr, str):
        raise TypeError("hexstr must be a string")
    if _HEX_DIGITS.fullmatch(hexstr) is None:
        raise ValueError("expected hexadecimal digits")
    size = _size(isqrt(len(hexstr) * 4) if hash_size is None else hash_size)
    if len(hexstr) != (size**2 + 3) // 4:
        raise ValueError("hex length does not match hash size")
    return ImageHash(int(hexstr, 16), size)


def _validate_max_distance(max_distance: int) -> None:
    if isinstance(max_distance, bool) or not isinstance(max_distance, int):
        raise TypeError("max_distance must be an integer")
    if max_distance < 0:
        raise ValueError("max_distance must be nonnegative")


def _pack_hashes(hashes: Iterable[ImageHash], hash_size: int | None = None) -> tuple[bytes, int]:
    width = 0 if hash_size is None else (hash_size**2 + 7) // 8
    packed = bytearray()
    words = array("Q")
    for fingerprint in hashes:
        if not isinstance(fingerprint, ImageHash):
            raise TypeError("hashes must contain ImageHash objects")
        if hash_size is None:
            hash_size = fingerprint.hash_size
            width = (hash_size**2 + 7) // 8
        elif fingerprint.hash_size != hash_size:
            raise ValueError("hash sizes must match")
        if width == 8:
            words.append(fingerprint.value)
        else:
            packed.extend(int.to_bytes(fingerprint.value, width, "big"))
    if width == 8:
        if sys.byteorder == "little":
            words.byteswap()
        return words.tobytes(), width
    return bytes(packed), width


def nearest_neighbors(query: ImageHash, hashes: Iterable[ImageHash], max_distance: int) -> list[tuple[int, int]]:
    """
    Return ``(index, distance)`` pairs within the inclusive Hamming radius.

    Indices are zero-based positions in ``hashes``. Sort by distance, breaking
    ties by input order. Every occurrence of a matching hash is returned.
    Use hashes from the same algorithm and settings. All sizes must match
    the query, and ``max_distance`` must be a nonnegative integer.

    Args:
        query: Hash to compare against every entry.
        hashes: Candidate hashes. Every size must match ``query``.
        max_distance: Inclusive Hamming radius. Negative values are rejected.

    Returns:
        ``(index, distance)`` pairs sorted by distance, then input order.

    Raises:
        TypeError: ``query`` or an entry is not an ``ImageHash``, or ``max_distance`` is not an integer.
        ValueError: A hash size differs from the query, or ``max_distance`` is negative.

    Examples:
        ```python
        from blanket import ImageHash

        query = ImageHash.hex_to_hash("0", hash_size=2)
        candidates = [ImageHash.hex_to_hash(value, hash_size=2) for value in ("1", "f")]
        matches = ImageHash.nearest_neighbors(query, candidates, max_distance=1)
        ```

    """
    _validate_max_distance(max_distance)
    if not isinstance(query, ImageHash):
        raise TypeError("query must be an ImageHash")
    packed, width = _pack_hashes(hashes, query.hash_size)
    query_bytes = int.to_bytes(query.value, width, "big")
    return hash_nearest_neighbors(query_bytes, packed, min(max_distance, width * 8))


def group_hashes(hashes: Iterable[ImageHash], max_distance: int) -> list[list[int]]:
    """
    Group zero-based input positions linked within the Hamming radius.

    Two positions share a group if a chain of pairs at distance at most
    ``max_distance`` connects them. Include singletons and duplicate positions.
    Order positions within each group by input order and groups by their first
    position. Use hashes from the same algorithm and settings. All sizes must
    match, and ``max_distance`` must be a nonnegative integer.

    Grouping may compare every pair of distinct hashes in the worst case.

    Args:
        hashes: Hashes to cluster. Every size must match.
        max_distance: Inclusive Hamming radius linking positions into a group.

    Returns:
        Groups of zero-based input positions, ordered by first position.

    Raises:
        TypeError: An entry is not an ``ImageHash``, or ``max_distance`` is not an integer.
        ValueError: Hash sizes differ, or ``max_distance`` is negative.

    Examples:
        ```python
        from blanket import ImageHash

        hashes = [ImageHash.hex_to_hash(value, hash_size=2) for value in ("0", "1", "f")]
        groups = ImageHash.group_hashes(hashes, max_distance=1)
        ```

    """
    _validate_max_distance(max_distance)
    packed, width = _pack_hashes(hashes)
    if not packed:
        return []
    return hash_group(packed, width, min(max_distance, width * 8))


def cluster_images(images: Iterable[Image.Image], max_distance: int = 8, *, metric: str = "ssim", min_score: float | None = None) -> list[list[int]]:
    """
    Group images connected by pairs that pass both pHash and metric checks.

    Compute the default 64-bit pHash of each current frame. Verify pairs of
    equal dimensions within the Hamming radius using the selected native
    metric at the original sample depth. SSIMULACRA2 must pass in both
    directions. Modes, minimum dimensions, and color interpretation follow
    ``ImageMetrics``. Color samples are validated when a pair is scored.

    Groups are connected components, so two members may be linked through
    intermediate images. Include singletons and repeated input positions.
    Indices within each group and groups by their first index follow input
    order. The search may examine every pair of equal-sized images.

    Args:
        images: Blanket images with modes and dimensions accepted by the metric.
        max_distance: Inclusive Hamming radius. Use 64 to verify all equal-sized candidates.
        metric: "ssim" or "ssimulacra2".
        min_score: Inclusive score floor. Defaults to 0.95 for SSIM and 80
            for SSIMULACRA2. Must be finite and within the metric's range.

    Returns:
        Groups of zero-based input positions.

    Raises:
        TypeError: An image or option has an invalid type.
        ValueError: An image or option falls outside its supported range.

    Examples:
        ```python
        from blanket import Image, ImageHash

        reference = Image.new("RGB", (64, 64), "navy")
        groups = ImageHash.cluster_images([reference, reference.copy()], min_score=0.98)
        ```

    """
    _validate_max_distance(max_distance)
    if not isinstance(metric, str):
        raise TypeError("metric must be a string")
    if metric not in ("ssim", "ssimulacra2"):
        raise ValueError("metric must be 'ssim' or 'ssimulacra2'")
    if min_score is None:
        min_score = 0.95 if metric == "ssim" else 80.0
    elif isinstance(min_score, bool) or not isinstance(min_score, (int, float)):
        raise TypeError("min_score must be a real number")
    try:
        min_score = float(min_score)
    except OverflowError as exc:
        raise ValueError("min_score must be finite") from exc
    if not isfinite(min_score):
        raise ValueError("min_score must be finite")
    if metric == "ssim" and not -1 <= min_score <= 1:
        raise ValueError("min_score for SSIM must be between -1 and 1")
    if metric == "ssimulacra2" and min_score > 100:
        raise ValueError("min_score for SSIMULACRA2 must be at most 100")

    from ._buffer import MappedImage

    rasters = []
    fingerprints = bytearray()
    for image in images:
        if isinstance(image, MappedImage) or (type(images) not in (list, tuple) and isinstance(image, Image.Image)):
            # External storage and reused iterator frames can change before scoring.
            image = image.copy()
        fingerprints.extend(_hash_bytes(image, 8, 32, "perceptual"))
        rasters.append(image._native)
    return hash_cluster_images(rasters, bytes(fingerprints), min(max_distance, 64), metric, min_score)


def _hash(image: Image.Image, hash_size: int, side: int, algorithm: str) -> ImageHash:
    """Compute an image hash with the given algorithm and dimensions."""
    return ImageHash(int.from_bytes(_hash_bytes(image, hash_size, side, algorithm), "big"), hash_size)


def _hash_bytes(image: Image.Image, hash_size: int, side: int, algorithm: str) -> bytes:
    if not isinstance(image, Image.Image):
        raise TypeError("image must be a Blanket Image")
    size = image.size
    if 0 in size:
        raise ValueError("cannot hash an empty image")
    width, height = (hash_size + 1, hash_size) if algorithm == "difference" else (side, side)
    if size == (width, height) and image.mode == "L" and image.bit_depth == 8:
        return image_hash_native(image._native, hash_size, side, algorithm)
    with ExitStack() as cleanup:
        thumbnail = _hash_raster(image, "L", cleanup)
        if thumbnail.size != (width, height):
            thumbnail = thumbnail.resize((width, height), Image.Resampling.LANCZOS)
            cleanup.callback(thumbnail.close)
        return image_hash_native(thumbnail._native, hash_size, side, algorithm)


def average_hash(image: Image.Image, hash_size: int = 8) -> ImageHash:
    """
    Return aHash: each bit is true when a sample exceeds the thumbnail mean.

    ``hash_size`` is a side length from 2 to 64; the default produces 64 bits.

    Args:
        image: Nonempty source image. Alpha, orientation, and ICC are ignored.
        hash_size: Square side from 2 to 64.

    Returns:
        A square bit hash of the grayscale thumbnail.

    Raises:
        TypeError: ``image`` is not a Blanket image, or ``hash_size`` is not an integer.
        ValueError: The image is empty, or ``hash_size`` is outside 2 through 64.

    Examples:
        ```python
        from blanket import Image, ImageHash

        with Image.open("photo.jpg") as image:
            average = ImageHash.average_hash(image)
        ```

    """
    size = _size(hash_size)
    return _hash(image, size, size, "average")


def _hash_raster(image: Image.Image, mode: str, cleanup: ExitStack) -> Image.Image:
    """Use common eight-bit conversion for spatial and histogram hashes."""
    if mode == "L" and image.mode in ("RGB;F", "RGBA;F"):
        image = image.convert("RGB", bit_depth=8)
        cleanup.callback(image.close)
    if image.mode == mode and image.bit_depth == 8:
        return image
    converted = image.convert(mode, bit_depth=8)
    cleanup.callback(converted.close)
    return converted


def _histogram_hash(image: Image.Image, hash_size: int, algorithm: str, mode: str) -> ImageHash:
    """Convert the current frame and project its native histogram to bits."""
    size = _size(hash_size)
    if not isinstance(image, Image.Image):
        raise TypeError("image must be a Blanket Image")
    image._ensure_loaded()
    if 0 in image.size:
        raise ValueError("cannot hash an empty image")
    if (image.mode == mode or (algorithm == "color" and image.mode in ("RGBA", "RGBX"))) and image.bit_depth == 8:
        packed = image_histogram_hash_native(image._native, size, algorithm)
        return ImageHash(int.from_bytes(packed, "big"), size)
    with ExitStack() as cleanup:
        converted = _hash_raster(image, mode, cleanup)
        packed = image_histogram_hash_native(converted._native, size, algorithm)
        return ImageHash(int.from_bytes(packed, "big"), size)


def colorhash(image: Image.Image, hash_size: int = 8) -> ImageHash:
    """
    Hash the color distribution without retaining spatial arrangement.

    Convert the current frame to 8-bit RGB without resizing. Count a 4x4x4
    RGB histogram (each channel divided into four equal bins), take square
    roots of its counts, and project onto fixed deterministic sign vectors.
    Positive projections set bits; ties leave bits clear. Square-root weights
    reduce the influence of dominant colors. Pixel order does not matter.

    Alpha is discarded and hidden colors still contribute. ICC and orientation are
    ignored. Quantization boundaries can change bits abruptly; different
    arrangements of the same colors collide. This is Blanket's algorithm,
    with no promise of bit compatibility with other color-hash libraries.

    Args:
        image: Nonempty source image; the current frame stays unchanged.
        hash_size: Square side from 2 to 64; the default produces 64 bits.

    Returns:
        A square bit hash of the color histogram.

    Raises:
        TypeError: ``image`` is not a Blanket image, or ``hash_size`` is not an integer.
        ValueError: The image is empty, or ``hash_size`` is outside 2 through 64.

    Examples:
        ```python
        from blanket import Image, ImageHash

        with Image.open("photo.jpg") as image:
            colors = ImageHash.colorhash(image)
        ```

    """
    return _histogram_hash(image, hash_size, "color", "RGB")


def crop_resistant_hash(image: Image.Image, hash_size: int = 8) -> ImageHash:
    """
    Hash local grayscale texture while discarding spatial arrangement.

    Convert the current frame to 8-bit L without resizing (float color goes
    through 8-bit RGB first). For each interior
    pixel, compare its eight neighbors with the center (greater or equal),
    starting at northwest and proceeding clockwise, least significant bit
    first. Count the resulting 256 local binary patterns and project their
    square-root counts onto fixed deterministic sign vectors, setting bits
    for positive projections and clearing ties.

    Crops retaining similar texture distributions tend to have small Hamming
    distances. This does not match arbitrary crops, and resizing can change
    local texture. Spatially different scenes with the same texture can
    collide; all constant grayscale images share a hash. Alpha, ICC, and
    orientation are ignored. This is a single fixed-size Blanket fingerprint,
    not a segmented multi-hash compatible with other libraries.

    Args:
        image: Source at least 3x3 pixels; the current frame stays unchanged.
        hash_size: Square side from 2 to 64; the default produces 64 bits.

    Returns:
        A square bit hash of the local binary-pattern histogram.

    Raises:
        TypeError: ``image`` is not a Blanket image, or ``hash_size`` is not an integer.
        ValueError: The image is smaller than 3x3, or ``hash_size`` is outside 2 through 64.

    Examples:
        ```python
        from blanket import Image, ImageHash

        with Image.open("photo.jpg") as image:
            texture = ImageHash.crop_resistant_hash(image)
        ```

    """
    return _histogram_hash(image, hash_size, "crop-resistant", "L")


def dhash(image: Image.Image, hash_size: int = 8) -> ImageHash:
    """
    Return horizontal dHash: a bit is true when the right sample is brighter.

    The thumbnail is ``(hash_size + 1, hash_size)``. Side lengths are 2 to 64.

    Args:
        image: Nonempty source image. Alpha, orientation, and ICC are ignored.
        hash_size: Square side from 2 to 64.

    Returns:
        A square bit hash of horizontal brightness changes.

    Raises:
        TypeError: ``image`` is not a Blanket image, or ``hash_size`` is not an integer.
        ValueError: The image is empty, or ``hash_size`` is outside 2 through 64.

    Examples:
        ```python
        from blanket import Image, ImageHash

        with Image.open("photo.jpg") as image:
            difference = ImageHash.dhash(image)
        ```

    """
    size = _size(hash_size)
    return _hash(image, size, size, "difference")


def phash(image: Image.Image, hash_size: int = 8, highfreq_factor: int = 4) -> ImageHash:
    """
    Return pHash using a separable, unnormalized two-dimensional DCT-II.

    Resize to ``hash_size * highfreq_factor`` square, then threshold the top-left
    ``hash_size`` square coefficients against their median, including DC.
    Near-zero AC coefficients are rounded to zero to suppress numerical noise.
    Side lengths are 2 to 64; the positive integer factor must keep the resized
    side at most 256. Default settings produce a 64-bit hash from 32x32 samples.

    Args:
        image: Nonempty source image. Alpha, orientation, and ICC are ignored.
        hash_size: Square side from 2 to 64.
        highfreq_factor: Positive integer resize factor. ``hash_size * highfreq_factor`` must be at most 256.

    Returns:
        A square bit hash of the low-frequency DCT coefficients.

    Raises:
        TypeError: ``image`` is not a Blanket image, or a size argument is not an integer.
        ValueError: The image is empty, or a size argument is outside its allowed range.

    Examples:
        ```python
        from blanket import Image, ImageHash

        with Image.open("photo.jpg") as image:
            perceptual = ImageHash.phash(image)
        ```

    """
    size = _size(hash_size)
    if isinstance(highfreq_factor, bool) or not isinstance(highfreq_factor, int):
        raise TypeError("highfreq_factor must be an integer")
    side = size * highfreq_factor
    if highfreq_factor < 1 or side > 256:
        raise ValueError("highfreq_factor must be positive and hash_size * highfreq_factor must not exceed 256")
    return _hash(image, size, side, "perceptual")
