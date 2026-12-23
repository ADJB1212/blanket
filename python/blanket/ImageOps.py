"""
Pillow-shaped image operations, backed by native Blanket pixel kernels.

Geometry, canvas, and resampling work on the current Image modes, including
`1`, `LA`, `PA`, integer, float, and print/luma/chroma modes.
Equalize and autocontrast accept `L` and `RGB`; reference transfers also
accept unsigned grayscale/RGB with alpha and high sample depths.
Invert, posterize, and solarize also transform P palettes while preserving
indices and palette alpha.
"""

from __future__ import annotations

__lazy_modules__ = {"collections.abc", "operator"}

from dataclasses import dataclass
from functools import lru_cache
from operator import index
from typing import TYPE_CHECKING, Protocol, cast, overload

if TYPE_CHECKING:
    from collections.abc import Buffer, Iterable
    from typing import Literal, SupportsIndex

    from ._blanket import _Image

from . import Image, ImageChops
from ._blanket import (
    _max_image_pixels,
    ops_adaptive_threshold,
    ops_adjust_oklch,
    ops_apply_tone_table,
    ops_assemble,
    ops_auto_levels,
    ops_auto_white_balance,
    ops_autocontrast,
    ops_autocontrast_lut,
    ops_bit_plane,
    ops_blend_oklab,
    ops_canvas,
    ops_color_wheels,
    ops_colorize_stops,
    ops_connected_components,
    ops_contain_size,
    ops_cover_size,
    ops_embed_lsb,
    ops_equalize,
    ops_extract_lsb,
    ops_fit_box,
    ops_histogram,
    ops_mesh,
    ops_pad_offset,
    ops_phase_correlate,
    ops_reference_transfer,
    ops_scale_size,
    ops_scientific_color,
    ops_smart_crop_box,
    ops_smart_crop_size,
    ops_split_tone,
    ops_tone_lut,
    ops_transpose,
    ops_white_balance,
    palette_lut,
)
from ._color import _rgb, color_pixel
from ._document_ops import Homography, deskew, document_corners, estimate_homography, match_homography, rectify_document, stitch, trim_alpha, trim_border
from ._exif import transpose_metadata

__all__ = [
    "Alignment",
    "Homography",
    "SupportsGetMesh",
    "adaptive_threshold",
    "adjust_oklch",
    "auto_levels",
    "auto_white_balance",
    "autocontrast",
    "bit_plane",
    "blend_oklab",
    "closing",
    "color_transfer",
    "color_wheels",
    "colorize",
    "colorize_scientific",
    "connected_components",
    "contact_sheet",
    "contain",
    "cover",
    "crop",
    "deform",
    "deskew",
    "dilate",
    "document_corners",
    "embed_lsb",
    "equalize",
    "erode",
    "estimate_homography",
    "exif_transpose",
    "expand",
    "extract_lsb",
    "fit",
    "flip",
    "grayscale",
    "invert",
    "match_histogram",
    "match_homography",
    "mirror",
    "opening",
    "pad",
    "phase_correlate",
    "posterize",
    "rectify_document",
    "scale",
    "smart_crop",
    "solarize",
    "split_tone",
    "sprite_atlas",
    "stitch",
    "trim_alpha",
    "trim_border",
    "white_balance",
]

Color = str | int | tuple[int, ...]
Border = int | tuple[int, ...]
type _Box = tuple[int, int, int, int]
type _Background = str | float | tuple[float, ...] | None


def _require_image(image: object, name: str = "image") -> None:
    if not isinstance(image, Image.Image):
        raise TypeError(f"{name} must be a Blanket Image")


def _assemble(images: Iterable[Image.Image], layout: str, extent: int | None, padding: int, background: _Background) -> tuple[Image.Image, list[_Box]]:
    padding = Image._bounded_int("padding", padding, 0, 0xFFFFFFFF)
    sources = []
    for image in images:
        _require_image(image)
        image._check_open()
        if sources and image.bit_depth != sources[0].bit_depth:
            raise ValueError("images must have matching sample depths")
        # An iterator may reuse or close the same image on every iteration.
        sources.append(image.copy() if image.is_animated or type(images) not in (list, tuple) else image)
    if not sources:
        raise ValueError("at least one image is required")
    first = sources[0]
    modes = {source.mode for source in sources}
    expand_alpha = any(source.mode in ("P", "PA") or source._control("transparency") is not None for source in sources)
    if len(modes) > 1 or expand_alpha:
        if first.bit_depth > 16 or any(mode.startswith("I") for mode in modes):
            raise ValueError("integer and float images must have matching modes")
        for i, source in enumerate(sources):
            if source.mode == "La":
                source = source.convert("LA")
            if source.mode != "RGBA":
                sources[i] = source.convert("RGBA", bit_depth=first.bit_depth)
    fill = _canvas_color(sources[0], background)
    sheet, boxes = ops_assemble([source._native for source in sources], fill, padding, _max_image_pixels(), layout, extent)
    return Image.Image(sheet), boxes


def contact_sheet(images: Iterable[Image.Image], columns: int | None = None, *, padding: int = 0, background: _Background = None) -> tuple[Image.Image, list[_Box]]:
    """
    Arrange current frames in a row-major grid without resizing.

    Align each image to the top left of a cell as wide and tall as the
    largest input dimensions. Preserve a common mode and depth, expanding
    palettes, color keys and mixed color modes to RGBA.

    Args:
        images: Nonempty images of equal sample depth. Integer and float modes must match.
        columns: Maximum images per row. Defaults to the square root of the count rounded up.
        padding: Nonnegative gap between cells in pixels.
        background: Fill for gaps and unused space. Defaults to zero in all channels.

    Returns:
        A new sheet and exclusive ``(left, top, right, bottom)`` crop boxes
        in source order, excluding padding and unused cell space.

    Examples:
        ```python
        from blanket import Image, ImageOps

        images = [Image.new("RGB", (4, 3), color) for color in ("red", "blue")]
        sheet, boxes = ImageOps.contact_sheet(images, columns=2, padding=1)
        assert sheet.crop(boxes[1]).tobytes() == images[1].tobytes()
        ```

    """
    if columns is not None:
        columns = Image._bounded_int("columns", columns, 1, 0xFFFFFFFF)
    return _assemble(images, "grid", columns, padding, background)


def sprite_atlas(images: Iterable[Image.Image], max_width: int | None = None, *, padding: int = 0, background: _Background = None) -> tuple[Image.Image, list[_Box]]:
    """
    Pack sprites into horizontal shelves without rotating or resizing.

    Place taller sprites first, retaining input order for ties. Start a new
    shelf when the next sprite would exceed the width limit. Trim unused
    space at the right and bottom edges of the atlas.

    Args:
        images: Current frames with the same mode and depth rules as ``contact_sheet``.
        max_width: Width limit in pixels, at least the widest sprite.
            Defaults to an estimate based on the total padded area.
        padding: Nonnegative gap between sprites and shelves in pixels.
        background: Fill for unused space. Defaults to zero in all channels.

    Returns:
        The atlas and exclusive ``(left, top, right, bottom)`` crop boxes
        in original source order.

    Examples:
        ```python
        from blanket import Image, ImageOps

        sprites = [Image.new("RGBA", size, "red") for size in ((3, 2), (4, 5))]
        atlas, boxes = ImageOps.sprite_atlas(sprites, max_width=8, padding=1)
        assert boxes == [(5, 0, 8, 2), (0, 0, 4, 5)]
        ```

    """
    if max_width is not None:
        max_width = Image._bounded_int("max_width", max_width, 1, 0xFFFFFFFF)
    return _assemble(images, "shelf", max_width, padding, background)


def erode(image: Image.Image, size: int = 3) -> Image.Image:
    """Take the per-band minimum in an odd square with replicated edges."""
    from . import ImageFilter

    _require_image(image)
    return image.filter(ImageFilter.MinFilter(index(size)))


def dilate(image: Image.Image, size: int = 3) -> Image.Image:
    """Take the per-band maximum in an odd square with replicated edges."""
    from . import ImageFilter

    _require_image(image)
    return image.filter(ImageFilter.MaxFilter(index(size)))


def opening(image: Image.Image, size: int = 3) -> Image.Image:
    """Erode then dilate to remove small bright features."""
    return dilate(erode(image, size), size)


def closing(image: Image.Image, size: int = 3) -> Image.Image:
    """Dilate then erode to fill small dark gaps."""
    return erode(dilate(image, size), size)


def connected_components(image: Image.Image, connectivity: int = 8) -> tuple[Image.Image, int]:
    """Label nonzero scalar regions in scan order, returning an I image and foreground count. Use 4 or 8 neighbors."""
    _require_image(image)
    labels, count = ops_connected_components(image._native, index(connectivity))
    return Image.Image(labels), count


def adaptive_threshold(image: Image.Image, size: int = 3, offset: float = 0) -> Image.Image:
    """Return an L mask where scalar samples exceed the clipped local square mean minus offset in sample units."""
    _require_image(image)
    size = index(size)
    if size <= 0:
        raise ValueError(f"size must be positive, got {size}")
    return Image.Image(ops_adaptive_threshold(image._native, size, offset))


def colorize_scientific(image: Image.Image, colormap: str, *, vmin: float, vmax: float, nan_color: tuple[int, int, int] = (0, 0, 0)) -> Image.Image:
    """
    Map scalar samples to RGB using a scientific colormap.

    Interpolate between palette entries. Samples below or above the
    normalization range, including infinities, use the nearest endpoint.

    Args:
        image: A scalar raster in mode `L`, `I`, `F`, or an `I;16` variant.
        colormap: Case-insensitive palette name. Choose Viridis, Magma, Turbo,
            or RdBu.
        vmin: Finite sample value mapped to the first palette entry.
        vmax: Finite sample value mapped to the last palette entry.
            Must be greater than vmin.
        nan_color: RGB color for NaN samples, with channels from 0 to 255.
            Defaults to black.

    Returns:
        An 8-bit RGB image with the current frame's dimensions.

    Raises:
        ValueError: The image is closed, its mode is unsupported, the palette
            name is unknown, or the normalization bounds are invalid.
        OverflowError: A NaN color channel is outside the byte range.

    Examples:
        ```python
        from blanket import Image, ImageOps

        values = Image.new("F", (2, 1))
        values.putdata([0.0, 1.0])
        colored = ImageOps.colorize_scientific(values, "viridis", vmin=0, vmax=1)
        assert colored.getpixel((0, 0)) == (68, 1, 84)
        ```

    """
    _require_image(image)
    return Image.Image(ops_scientific_color(image._native, colormap, vmin, vmax, nan_color))


def bit_plane(image: Image.Image, bit: SupportsIndex = 0, *, channel: SupportsIndex | str = 0) -> Image.Image:
    """
    Render a single bit of each sample in one band.

    Supports `L`, `LA`, `RGB`, `RGBA`, and `I;16` variants at their native
    depths. Samples are read in the current frame at their stored precision.

    Args:
        image: Image to inspect.
        bit: Zero-based bit index, starting at the least significant bit.
        channel: Band name or zero-based index. The default uses the first band.

    Returns:
        An 8-bit `L` image of the same size, with 255 for a set bit and 0 otherwise.

    Raises:
        TypeError: A bit or numeric band index does not implement integer indexing.
        ValueError: The image mode, bit index, or band is invalid, or the image is closed.

    Examples:
        ```python
        from blanket import Image, ImageOps

        image = Image.frombytes("L", (2, 1), bytes([10, 11]))
        assert ImageOps.bit_plane(image).tobytes() == bytes([0, 255])
        ```

    """
    _require_image(image)
    native = image._native
    bit = index(bit)
    if not 0 <= bit < image.bit_depth:
        raise ValueError(f"bit index must be between 0 and {image.bit_depth - 1}, got {bit}")
    return Image.Image(ops_bit_plane(native, image._channel_index(channel), bit))


def extract_lsb(image: Image.Image, length: SupportsIndex, *, channel: SupportsIndex | str = 0) -> bytes:
    """
    Read an explicit number of bytes from one band's least significant bits.

    Supports `L`, `LA`, `RGB`, `RGBA`, and `I;16` variants at their native
    depths. Start at the top-left pixel of the current frame and scan left
    to right, top to bottom. Each group of eight pixels yields one byte,
    with the first pixel supplying the byte's most significant bit.

    Args:
        image: Image to inspect.
        length: Number of bytes to read. The capacity is ``width * height // 8``.
        channel: Band name or zero-based index. The default uses the first band.

    Returns:
        The requested bytes, without interpreting their contents. A zero length
        returns empty bytes.

    Raises:
        TypeError: The length or numeric band index does not implement integer indexing.
        ValueError: The mode or band is invalid, the length is negative or exceeds
            capacity, or the image is closed.

    Examples:
        ```python
        from blanket import Image, ImageOps

        image = Image.frombytes("L", (4, 2), bytes([1, 0, 1, 0, 0, 1, 0, 1]))
        assert ImageOps.extract_lsb(image, 1) == bytes([0xA5])
        ```

    """
    _require_image(image)
    native = image._native
    length = index(length)
    if length < 0:
        raise ValueError(f"payload length must be nonnegative, got {length}")
    try:
        return ops_extract_lsb(native, image._channel_index(channel), length)
    except (TypeError, ValueError, OverflowError):
        # Keep the public capacity diagnostic, including lengths beyond usize.
        _check_capacity(image, length)
        raise


def _check_capacity(image: Image.Image, length: int) -> None:
    width, height = image.size
    capacity = width * height // 8
    if length > capacity:
        raise ValueError(f"payload exceeds the selected band's capacity of {capacity} bytes, got {length}")


def embed_lsb(image: Image.Image, payload: Buffer, *, channel: SupportsIndex | str = 0) -> Image.Image:
    """
    Write explicit payload bytes into one band's least significant bits.

    Supports `L`, `LA`, `RGB`, `RGBA`, and `I;16` variants at their native
    depths. Start at the top-left pixel of the current frame and scan left
    to right, top to bottom. Write each byte most significant bit first over
    eight pixels. Keep the payload length separately for extraction.
    Use sample-preserving storage for the result. Lossy encoding, resampling,
    and sample-depth conversion can change the embedded bits.

    Args:
        image: Source image to copy.
        payload: Bytes-like payload. The capacity is ``width * height // 8``.
        channel: Band name or zero-based index. The default uses the first band.

    Returns:
        An independent image with the same mode, size, and depth. Only the
        selected band's least significant bits covered by the payload can change.

    Raises:
        TypeError: The payload does not support the buffer protocol, or a
            numeric band index does not implement integer indexing.
        ValueError: The mode or band is invalid, the payload exceeds capacity,
            or the image is closed.

    Examples:
        ```python
        from blanket import Image, ImageOps

        source = Image.new("RGB", (8, 8), (20, 40, 60))
        marked = ImageOps.embed_lsb(source, b"test", channel="B")
        assert ImageOps.extract_lsb(marked, 4, channel="B") == b"test"
        ```

    """
    _require_image(image)
    native = image._native
    if not isinstance(payload, bytes):
        with memoryview(payload) as view:
            # Reject oversized views before materializing strided data.
            _check_capacity(image, view.nbytes)
            payload = view.tobytes()
    try:
        result = ops_embed_lsb(native, image._channel_index(channel), payload)
    except (TypeError, ValueError, OverflowError):
        _check_capacity(image, len(payload))
        raise
    return _result(image, result)


@dataclass(frozen=True, slots=True)
class Alignment:
    """
    Correction to align the moving image to its reference.

    Rotate counterclockwise by ``rotation`` degrees about the image center,
    then translate by ``dx`` pixels right and ``dy`` pixels down.
    ``confidence`` is the normalized phase-correlation peak in [0, 1],
    not a probability. Flat inputs return zero offsets and confidence.
    """

    dx: float
    dy: float
    rotation: float
    confidence: float


def phase_correlate(reference: Image.Image, image: Image.Image, *, max_rotation: float = 0.0, rotation_step: float = 1.0, window: Literal["hann"] | None = "hann") -> Alignment:
    """
    Estimate translation and optionally a small rotation to a reference.

    Require equal dimensions, each at least 3, and at most 4,194,304 pixels.
    Accept L, LA, RGB, RGBA, I;16 variants and F/RGB;F/RGBA;F, at their
    supported depths. Color samples must be finite; alpha is ignored.
    Analyze encoded Rec.601 luma with mean removal and optional Hann window.
    No ICC or EXIF orientation is applied. Current frames, metadata and
    navigation are preserved. No runtime Python dependencies are required.

    Return the correction to apply to image: rotate about its center, then
    translate. Translation is cyclic in [-width/2, width/2) and
    [-height/2, height/2), with approximate subpixel parabolic refinement.
    A half-size displacement is reported negative. Large shifts can alias;
    repeated patterns, cropping, occlusion or unrelated images can be ambiguous.
    Confidence is the inverse cross-power peak divided by pixel count in
    [0, 1], with weak frequencies suppressed. Higher is better, not a
    calibrated probability. Inspect confidence before applying a correction.

    Args:
        reference: Fixed reference image.
        image: Moving image to align, without editing it.
        max_rotation: Search both directions up to 15 degrees; zero disables.
        rotation_step: Positive search interval in degrees, including endpoints
            and zero; at most 60 intervals per direction. Rotation uses bilinear
            sampling with zero fill after mean removal. Choose a smaller step
            for finer rotation estimates at greater computational cost.
        window: Use "hann" to reduce border effects, or None for cyclic data.
            Axes with only three samples keep uniform weights.

    Returns:
        The translation and optional rotation that aligns ``image`` to ``reference``.

    Raises:
        TypeError: An argument has the wrong type.
        ValueError: The dimensions, mode, or rotation settings are unsupported.

    Examples:
        ```python
        from blanket import Image, ImageOps

        reference = Image.frombytes("L", (32, 32), bytes((i * 37 + i // 32) % 256 for i in range(1024)))
        alignment = ImageOps.phase_correlate(reference, reference.copy())
        print(alignment.dx, alignment.dy, alignment.confidence)
        ```

    """
    if not isinstance(reference, Image.Image) or not isinstance(image, Image.Image):
        raise TypeError("reference and image must be Blanket Images")
    return Alignment(*ops_phase_correlate(*Image._native_pair(reference, image), max_rotation, rotation_step, window))


def match_histogram(image: Image.Image, reference: Image.Image, *, mode: Literal["channels", "luminance"] = "channels") -> Image.Image:
    """
    Match the source's cumulative histogram to a reference image.

    Accept unsigned L, LA, RGB, RGBA and I;16 variants, at supported depths
    through 16 bits. Reference size and depth may differ. Channels mode
    requires matching color channel counts; luminance mode also permits a
    grayscale reference for RGB. Use the smallest reference sample whose CDF
    reaches the source CDF, scaling to the source depth and rounding half up.
    A deterministic lookup table cannot split equal source samples.

    Luminance is rounded encoded Rec.601 luma (0.299 R + 0.587 G + 0.114 B).
    Apply its change equally to RGB channels, clipping to the source range.
    Alpha is preserved; zero-alpha pixels are excluded and left unchanged,
    and all other pixels have equal weight. Color-key transparency is expanded
    to an alpha channel in L and RGB images. Wide grayscale uses RGBA so it
    retains its sample depth. Empty or fully transparent inputs
    raise ValueError. Geometry, depth and remaining source metadata are preserved.
    ICC profiles and EXIF orientation are not applied.

    Args:
        image: Source image, processed without editing it.
        reference: Image supplying the target distribution.
        mode: Match individual channels or luminance.

    Returns:
        A new image with the source geometry and matched sample distribution.

    Raises:
        ValueError: The modes are incompatible or an input has no opaque samples.

    Examples:
        ```python
        from blanket import Image, ImageOps

        image = Image.new("RGB", (8, 8), (40, 80, 120))
        reference = Image.new("L", (4, 4), 100)
        result = ImageOps.match_histogram(image, reference, mode="luminance")
        ```

    """
    return _reference_transfer(image, reference, mode, "histogram")


def color_transfer(image: Image.Image, reference: Image.Image, *, mode: Literal["channels", "luminance"] = "channels") -> Image.Image:
    """
    Transfer a reference image's mean and population standard deviation.

    Use the same modes, depth scaling, alpha policy and luminance adjustment
    as match_histogram. Transform encoded samples by
    ``(sample - source_mean) * reference_std / source_std + reference_mean``,
    then round half up and clip. A constant source maps to the reference mean;
    a constant reference removes source variation. Clipping and quantization
    can prevent the output from attaining the reference moments exactly.
    Inputs are not edited and geometry and source metadata are preserved.

    Args:
        image: Source image, processed without editing it.
        reference: Image supplying the target moments.
        mode: Transfer individual channel or luminance moments.

    Returns:
        A new image with the source geometry and transferred color moments.

    Raises:
        ValueError: The modes are incompatible or an input has no opaque samples.

    Examples:
        ```python
        from blanket import Image, ImageOps

        image = Image.new("RGB", (8, 8), (40, 80, 120))
        reference = Image.new("RGB", (4, 4), (60, 100, 140))
        result = ImageOps.color_transfer(image, reference)
        ```

    """
    return _reference_transfer(image, reference, mode, "moments")


def _reference_transfer(image: Image.Image, reference: Image.Image, mode: str, method: str) -> Image.Image:
    """Expand transparency before computing statistics or changing color samples."""
    if not isinstance(image, Image.Image) or not isinstance(reference, Image.Image):
        raise TypeError("image and reference must be Blanket Images")
    source_key = image.mode in ("L", "RGB") and image._control("transparency") is not None
    reference_key = reference.mode in ("L", "RGB") and reference._control("transparency") is not None
    source_wide_gray = source_key and image.mode == "L" and image.bit_depth > 8
    reference_wide_gray = reference_key and reference.mode == "L" and reference.bit_depth > 8
    if mode == "channels" and (source_wide_gray or reference_wide_gray):
        if image.mode in ("RGB", "RGBA") or reference.mode in ("RGB", "RGBA"):
            raise ValueError("channel matching requires the same number of color channels")
        mode = "luminance"
    same = image is reference
    if source_key:
        image = image.convert("LA" if image.mode == "L" and not source_wide_gray else "RGBA")
    if same:
        reference = image
    elif reference_key:
        reference = reference.convert("LA" if reference.mode == "L" and not reference_wide_gray else "RGBA")
    return _result(image, ops_reference_transfer(*Image._native_pair(image, reference), mode, method))


def auto_white_balance(image: Image.Image, *, method: Literal["gray-world", "white-patch"] = "gray-world", cutoff: float = 0) -> Image.Image:
    """
    Estimate and remove a color cast from unsigned RGB or RGBA samples.

    Gray-world scales channel means to their average. White-patch scales
    channel maxima to the largest of the three. Both operate on stored
    samples and clip at the original depth. A zero estimate in any channel
    leaves the colors unchanged. RGB transparency keys expand to RGBA.

    Args:
        image: Source at 8, 10, 12, or 16 bits. Hidden pixels are ignored
            and preserved. All nonzero alpha values have equal weight.
        method: Use "gray-world" for a neutral average or "white-patch"
            when the scene contains a white object.
        cutoff: Percentage of brightest samples to omit per channel when
            estimating the gains, rounded down to a whole sample count.

    Returns:
        A new image with the original alpha and corrected colors.

    Raises:
        ValueError: Invalid method, cutoff outside [0, 100), unsupported
            image, or no visible pixels.

    """
    source = _grading_source(image)
    return _result(source, ops_auto_white_balance(source._native, method, cutoff))


def auto_levels(image: Image.Image, *, cutoff: float | tuple[float, float] = 1, mode: Literal["luminance", "channels"] = "luminance") -> Image.Image:
    """
    Stretch the retained sample range to black and white.

    Use rounded Rec.601 luma and add its change equally to each RGB
    channel, or stretch each channel independently. Clip to the source
    depth and leave collapsed ranges unchanged. Ignore and preserve hidden
    pixels. Expand L and RGB transparency keys to alpha, using RGBA for
    high-depth L.

    Args:
        image: Unsigned grayscale or RGB image through 16 bits, with optional alpha.
        cutoff: Percentage to discard at each end, or a (low, high) pair.
            Round each count down. Percentages must be nonnegative and total less than 100.
        mode: Stretch "luminance" or individual "channels".

    Returns:
        A new image with adjusted levels and unchanged alpha.

    Raises:
        ValueError: Invalid controls, unsupported image, or no visible pixels.

    """
    _require_image(image)
    source_mode = image.mode
    if source_mode in ("L", "RGB") and image._control("transparency") is not None:
        image = image.convert("LA" if source_mode == "L" and image.bit_depth == 8 else "RGBA")
    tails = cutoff if isinstance(cutoff, tuple) else (cutoff, cutoff)
    if len(tails) != 2:
        raise ValueError("cutoff must be a percentage or a pair of percentages")
    return _result(image, ops_auto_levels(image._native, mode, tails))


def white_balance(image: Image.Image, *, temperature: float | None = None, tint: float = 0.0, neutral: tuple[int, int] | tuple[int, int, int] | None = None, transfer: Literal["srgb", "linear"] = "srgb") -> Image.Image:
    """
    Correct a color cast with Bradford chromatic adaptation to D65.

    Specify the lighting temperature and tint, or choose a sample that
    should appear gray. The sample keeps its linear luminance. Clip each
    corrected linear sRGB channel to [0, 1] before encoding and rounding.
    The current unsigned RGB or RGBA frame retains its depth, metadata
    and alpha. RGB color keys expand to RGBA and hidden colors are preserved.

    Args:
        image: Source image at 8, 10, 12, or 16 bits per channel.
        temperature: Source illuminant in kelvin from 2000 to 25000. The
            default 6500 is neutral. Lower values cool the image.
        tint: Correction from -1 (green) to +1 (magenta).
        neutral: Pixel coordinates (x, y) or an RGB triple at the input
            depth. Omit temperature and leave tint at zero when sampling.
        transfer: Use "srgb" for encoded samples or "linear" for linear samples.

    Returns:
        A new image with the corrected colors.

    Raises:
        ValueError: The mode or controls are invalid, or the sample is
            black or fully transparent.
        IndexError: The sample coordinates are outside the image.

    Examples:
        ```python
        from blanket import Image, ImageOps

        image = Image.new("RGB", (8, 8), (160, 120, 80))
        balanced = ImageOps.white_balance(image, neutral=(4, 4))
        corrected = ImageOps.white_balance(image, temperature=3200, tint=0.1)
        ```

    """
    source = _grading_source(image)
    if neutral is not None and len(neutral) == 2:
        pixel = source.getpixel(neutral)
        if not isinstance(pixel, tuple) or len(pixel) < 3:
            raise ValueError("white balance requires unsigned RGB or RGBA images")
        if source.mode == "RGBA" and pixel[3] == 0:
            raise ValueError("neutral cannot be fully transparent")
        neutral = (pixel[0], pixel[1], pixel[2])
    return _result(source, ops_white_balance(source._native, temperature, tint, neutral, transfer))


def color_wheels(
    image: Image.Image, *, lift: tuple[float, float, float] = (0.0, 0.0, 0.0), gamma: tuple[float, float, float] = (1.0, 1.0, 1.0), gain: tuple[float, float, float] = (1.0, 1.0, 1.0), transfer: Literal["srgb", "linear"] = "srgb"
) -> Image.Image:
    """
    Adjust lift, gamma, and gain independently for each RGB channel.

    For a normalized linear sample ``x``, compute
    ``max(0, x + (1 - x) * lift) ** (1 / gamma) * gain``.
    Lift has its strongest effect at black, gamma controls the midtones,
    and gain scales the result, setting the white point. Clip the result
    to [0, 1], then encode it with the input transfer and round to its depth.

    Accept unsigned RGB and RGBA at 8, 10, 12, or 16 bits. Process the
    current frame and retain its geometry, depth, alpha and metadata. RGB
    color keys expand to RGBA, and fully transparent pixels keep their
    original colors. Transfer is explicit and independent of metadata.

    Args:
        image: Source image, processed without editing it.
        lift: RGB offsets in [-1, 1]. Zero is neutral.
        gamma: Positive finite RGB gamma values. One is neutral.
        gain: Nonnegative finite RGB gains. One is neutral.
        transfer: Use "srgb" for encoded samples or "linear" for linear samples.

    Returns:
        A new image with the adjusted colors.

    Raises:
        ValueError: The image mode or grading parameters are unsupported.

    Examples:
        ```python
        from blanket import Image, ImageOps

        image = Image.new("RGB", (8, 8), (40, 80, 120))
        result = ImageOps.color_wheels(image, lift=(0.0, 0.01, 0.02), gamma=(1.1, 1.0, 1.0))
        ```

    """
    source = _grading_source(image)
    return _result(source, ops_color_wheels(source._native, lift, gamma, gain, transfer))


def split_tone(image: Image.Image, *, shadows: tuple[float, float, float] = (0.0, 0.0, 0.0), highlights: tuple[float, float, float] = (0.0, 0.0, 0.0), pivot: float = 0.5, transfer: Literal["srgb", "linear"] = "srgb") -> Image.Image:
    """
    Apply separate linear RGB tints to shadows and highlights.

    Measure the original pixel's linear Rec.709 luminance. Each tint
    contributes its full offset at its endpoint (black for shadows, white
    for highlights) and fades to zero at the pivot. The fade uses smoothstep
    ``t * t * (3 - 2 * t)``, where ``t`` is the fractional distance from the
    pivot to the endpoint. Clip to [0, 1], encode and round to the input depth.
    The modes, transparency and metadata handling are the same as color_wheels.

    Args:
        image: Source image, processed without editing it.
        shadows: Signed RGB offsets in [-1, 1] below the pivot.
        highlights: Signed RGB offsets in [-1, 1] above the pivot.
        pivot: Untinted linear luminance, strictly between zero and one.
        transfer: Use "srgb" for encoded samples or "linear" for linear samples.

    Returns:
        A new image with the applied tints.

    Raises:
        ValueError: The image mode or grading parameters are unsupported.

    Examples:
        ```python
        from blanket import Image, ImageOps

        image = Image.new("RGB", (8, 8), (40, 80, 120))
        result = ImageOps.split_tone(image, shadows=(0.0, 0.0, 0.03), highlights=(0.0, -0.02, -0.06))
        ```

    """
    source = _grading_source(image)
    return _result(source, ops_split_tone(source._native, shadows, highlights, pivot, transfer))


def adjust_oklch(image: Image.Image, *, saturation: float = 1.0, hue: float = 0.0, transfer: Literal["srgb", "linear"] = "srgb") -> Image.Image:
    """
    Scale chroma and rotate hue in Oklch while preserving OKLab lightness.

    Convert to OKLab using sRGB primaries and a D65 white point. If the
    adjusted color falls outside sRGB, reduce chroma at fixed lightness and
    hue until the color fits. Encode and round once to the input sample depth.

    Args:
        image: Current frame of an unsigned RGB or RGBA image at 8, 10, 12,
            or 16 bits per sample. An RGB color key expands to explicit alpha.
        saturation: Finite, nonnegative chroma multiplier. Zero produces gray,
            one keeps the original chroma, and values above one increase it.
            Neutral pixels stay neutral for every multiplier.
        hue: Finite rotation in degrees, wrapping every 360 degrees. Positive
            angles rotate from red toward yellow. Zero keeps the original hue.
        transfer: Use "srgb" for encoded samples or "linear" for linear-light
            samples. The choice is independent of embedded color profiles.

    Returns:
        A new image with the source geometry, sample depth, and frame metadata.
        Alpha and the original colors of fully transparent pixels are preserved.

    Raises:
        ValueError: The image is closed, the mode or transfer is unsupported,
            or a saturation or hue value is outside its accepted range.

    Examples:
        ```python
        from blanket import Image, ImageOps

        red = Image.new("RGB", (1, 1), "red")
        gray = ImageOps.adjust_oklch(red, saturation=0)
        assert gray.getpixel((0, 0)) == (136, 136, 136)
        ```

    """
    source = _grading_source(image)
    return _result(source, ops_adjust_oklch(source._native, saturation, hue, transfer))


def blend_oklab(image: Image.Image, other: Image.Image, fraction: float, *, transfer: Literal["srgb", "linear"] = "srgb") -> Image.Image:
    """
    Interpolate two current frames along a straight line in OKLab.

    Interpolate alpha linearly and weight each OKLab color by its alpha
    contribution. When both pixels are transparent, intermediate blends retain
    the first pixel's hidden color. For out-of-gamut results, reduce chroma at
    fixed lightness and hue before encoding and rounding to the source depth.

    Args:
        image: First unsigned RGB or RGBA frame at 8, 10, 12, or 16 bits per
            sample, with sRGB primaries and a D65 white point.
        other: Second image. Its current frame must match the first in mode,
            size, and sample depth and use the same primaries and transfer.
        fraction: Contribution of the second frame in [0, 1]. Zero returns
            the first frame's pixels, and one returns the second frame's pixels.
        transfer: Use "srgb" for encoded samples or "linear" for linear-light
            samples. The choice applies to both images, independently of metadata.

    Returns:
        A new image with the first frame's geometry, sample depth, and metadata.
        A color key on either RGB input expands both inputs to RGBA.

    Raises:
        ValueError: Either image is closed, the frames are incompatible, the
            mode or transfer is unsupported, or the fraction is outside [0, 1]
            or nonfinite.

    Examples:
        ```python
        from blanket import Image, ImageOps

        red = Image.new("RGB", (1, 1), "red")
        blue = Image.new("RGB", (1, 1), "blue")
        midpoint = ImageOps.blend_oklab(red, blue, 0.5)
        assert midpoint.getpixel((0, 0)) == (140, 83, 162)
        ```

    """
    _require_image(image)
    _require_image(other, "other")
    if image.mode != other.mode:
        raise ValueError(f"blend images must have matching modes, got {image.mode} and {other.mode}")
    left = _expand_rgb_key(image)
    right = left if other is image else _expand_rgb_key(other)
    if left.mode != right.mode:
        if left.mode == "RGB":
            left = left.convert("RGBA")
        else:
            right = right.convert("RGBA")
    return _result(left, ops_blend_oklab(*Image._native_pair(left, right), fraction, transfer))


def _grading_source(image: Image.Image) -> Image.Image:
    """Expand an RGB color key before grading changes sample values."""
    _require_image(image)
    return _expand_rgb_key(image)


def _expand_rgb_key(image: Image.Image) -> Image.Image:
    if image.mode == "RGB" and image._control("transparency") is not None:
        return image.convert("RGBA")
    return image


def _result(image: Image.Image, native: _Image) -> Image.Image:
    """Wrap a native result and copy metadata from the source image."""
    result = Image.Image(native)
    result._info = image._metadata_info()
    return result


def _canvas_color(image: Image.Image, color: str | float | tuple[float, ...] | None) -> list[int]:
    """Adapt scalar canvas fills without narrowing integer samples."""
    if image.mode == "P":
        if isinstance(color, str):
            color = _rgb(color)
        if isinstance(color, tuple) and len(color) in (3, 4):
            if image.palette is None:
                raise ValueError("image has no palette")
            color = image.palette.getcolor(cast("tuple[int, ...]", color), image)
            image._sync_palette()
        return [0 if color is None else index(cast("SupportsIndex", color))]
    if image.mode in ("I", "I;16", "I;16L", "I;16B", "I;16N"):
        if isinstance(color, tuple):
            if len(color) != 1:
                raise TypeError("color must be an integer or a single-element tuple")
            color = color[0]
        return [0 if color is None else index(cast("SupportsIndex", color))]
    if image.mode in ("F", "RGB;F", "RGBA;F"):
        return list(Image._float_pixel(image.mode, color))
    return color_pixel(cast("Color | None", color), image.mode, image.bit_depth)


def _tone_result(image: Image.Image, native: _Image, key: bytes | None) -> Image.Image:
    """Attach the mapped key and other source metadata to a tone result."""
    result = _result(image, native)
    result._set_lut_transparency(key)
    return result


@lru_cache(maxsize=265)
def _tone_table(operation: str, value: int = 0) -> bytes:
    return ops_tone_lut(operation, value)


def _lut(image: Image.Image, table: bytes, *, palette: bool = False) -> Image.Image:
    """Apply a clamped 8-bit lookup table to an L or RGB image."""
    if image.mode == "P":
        if not palette:
            raise NotImplementedError("mode P support coming soon")
        result = image.copy()
        if result.palette is None:
            raise ValueError("image has no palette")
        mode = result.palette.mode
        entries = result.palette.tobytes()
        result.putpalette(palette_lut(entries, len(mode), table), mode)
        return result
    if image.mode not in ("L", "RGB"):
        raise OSError(f"not supported for mode {image.mode}")
    native, key = ops_apply_tone_table(image._native, table, image._lut_transparency())
    return _tone_result(image, native, key)


def _border(border: Border) -> tuple[int, int, int, int]:
    """Expand a border specification to left, top, right, and bottom widths."""
    if isinstance(border, tuple):
        if len(border) == 2:
            return border[0], border[1], border[0], border[1]
        if len(border) == 4:
            return border[0], border[1], border[2], border[3]
        raise ValueError(f"border must be an integer, or a tuple of two or four elements, got {border!r}")
    return border, border, border, border


def autocontrast(image: Image.Image, cutoff: float | tuple[float, float] = 0, ignore: int | Iterable[int] | None = None, mask: Image.Image | None = None, preserve_tone: bool = False) -> Image.Image:
    """
    Stretch histogram endpoints with optional masks, ignored values and tails.

    ``cutoff`` is a percentage, or separate (low, high) percentages.
    ``preserve_tone`` uses one luminance histogram for all color channels.

    Args:
        image: Input image.
        cutoff: Percentage discarded from histogram tails, or separate `(low, high)` percentages.
        ignore: Pixel value or iterable of values excluded from every band's histogram.
        mask: Optional L mask; pixels with a zero mask value are excluded.
        preserve_tone: Use a shared luminance histogram to preserve relative channel tone.

    Returns:
        A new image with stretched histogram endpoints.

    Raises:
        NotImplementedError: The image mode is unsupported.
        ValueError: A cutoff or mask is invalid.

    Examples:
        ```python
        from blanket import Image, ImageOps

        image = Image.new("RGB", (8, 8), (40, 100, 180))
        result = ImageOps.autocontrast(image, cutoff=1)
        ```

    """
    _require_image(image)
    if mask is not None:
        _require_image(mask, "mask")
    if image.mode == "P":
        raise NotImplementedError("mode P support coming soon")
    ignored = () if ignore is None else (ignore,) if isinstance(ignore, int) else ignore
    if isinstance(cutoff, tuple):
        tails = cutoff
        native_cutoff = len(tails) == 2 and all(isinstance(value, (int, float)) and 0 <= value <= 100 for value in tails)
    else:
        tails = (cutoff, cutoff)
        native_cutoff = isinstance(cutoff, (int, float)) and 0 <= cutoff <= 100
    if native_cutoff and (ignore is None or (isinstance(ignored, (tuple, list)) and all(isinstance(value, int) and -256 <= value < 256 for value in ignored))):
        native_tone = preserve_tone and image.mode == "RGB" and image.bit_depth == 8
        source = image.convert("L") if preserve_tone and image.mode != "L" and not native_tone else image
        raster, coverage = Image._native_with_mask(image, mask)
        native, key = ops_autocontrast(raster, raster if source is image else source._native, coverage, tails, ignored, native_tone, image._lut_transparency())
        return _tone_result(image, native, key)
    # Retain Python's permissive cutoff and index semantics outside the native fast path.
    source = image.convert("L") if preserve_tone and image.mode != "L" else image
    histogram = ops_histogram(*Image._native_with_mask(source, mask))
    indices = [index(value) for value in ignored]
    limits = tails[:2] if cutoff else ()
    table = b"".join(ops_autocontrast_lut(histogram[offset : offset + 256], limits, indices) for offset in range(0, len(histogram), 256))
    return _lut(image, table)


def colorize(image: Image.Image, black: Color, white: Color, mid: Color | None = None, blackpoint: int = 0, whitepoint: int = 255, midpoint: int = 127) -> Image.Image:
    """
    Map an L image to an RGB gradient with two or three color stops.

    A grayscale transparency key follows the same color mapping.

    Args:
        image: Input image.
        black: Color mapped to the black point.
        white: Color mapped to the white point.
        mid: Optional color at the midpoint for a three-color gradient.
        blackpoint: Input intensity mapped to black, in 0 through 255.
        whitepoint: Input intensity mapped to white, in 0 through 255.
        midpoint: Input intensity mapped to the middle color.

    Returns:
        A new color image mapped from the grayscale input.

    Raises:
        ValueError: The image is not grayscale or a color point is invalid.

    Examples:
        ```python
        from blanket import Image, ImageOps

        image = Image.new("RGB", (8, 8), (40, 100, 180))
        result = ImageOps.colorize(image.convert("L"), "navy", "white")
        ```

    """
    _require_image(image)
    if image.mode != "L":
        raise ValueError(f"mode must be L, not {image.mode}")
    if not 0 <= blackpoint <= whitepoint <= 255:
        raise ValueError(f"blackpoint and whitepoint must each be between 0 and 255, with blackpoint <= whitepoint, got {blackpoint} and {whitepoint}")
    if mid is not None and not blackpoint <= midpoint <= whitepoint:
        raise ValueError(f"midpoint must be between or equal to blackpoint and whitepoint ({blackpoint} to {whitepoint}), got {midpoint}")
    stops = [(blackpoint, color_pixel(black, "RGB"))]
    if mid is not None:
        stops.append((midpoint, color_pixel(mid, "RGB")))
    stops.append((whitepoint, color_pixel(white, "RGB")))
    key = image._control("transparency")
    native, mapped_key = ops_colorize_stops(image._native, stops, key if isinstance(key, int) and 0 <= key <= 255 else None)
    result = _result(image, native)
    if mapped_key is None:
        result.info.pop("transparency", None)
    else:
        result.info["transparency"] = tuple(mapped_key)
    return result


def contain(image: Image.Image, size: tuple[int, int], method: int = Image.Resampling.BICUBIC) -> Image.Image:
    """
    Resize to fit inside size while preserving the aspect ratio.

    Args:
        image: Input image.
        size: Output `(width, height)` in pixels.
        method: Resampling filter from `Image.Resampling`.

    Returns:
        A new image that fits inside ``size``.

    Examples:
        ```python
        from blanket import Image, ImageOps

        image = Image.new("RGB", (8, 8), (40, 100, 180))
        result = ImageOps.contain(image, (4, 6))
        ```

    """
    _require_image(image)
    size = ops_contain_size(image.size, size)
    if min(size) == 0:
        return image.crop((0, 0, *size))
    return image.resize(size, method)


def cover(image: Image.Image, size: tuple[int, int], method: int = Image.Resampling.BICUBIC) -> Image.Image:
    """
    Resize to cover size while preserving the aspect ratio.

    Args:
        image: Input image.
        size: Output `(width, height)` in pixels.
        method: Resampling filter from `Image.Resampling`.

    Returns:
        A new image that covers ``size``. The aspect ratio is preserved.

    Examples:
        ```python
        from blanket import Image, ImageOps

        image = Image.new("RGB", (8, 8), (40, 100, 180))
        result = ImageOps.cover(image, (4, 6))
        ```

    """
    _require_image(image)
    target = ops_cover_size(image.size, size)
    if image.height == 0 or size[1] == 0:
        return image.crop((0, 0, *target))
    return image.resize(target, method)


def pad(image: Image.Image, size: tuple[int, int], method: int = Image.Resampling.BICUBIC, color: str | float | tuple[float, ...] | None = None, centering: tuple[float, float] = (0.5, 0.5)) -> Image.Image:
    """
    Contain the image and pad it to size with the selected background.

    High-depth numeric colors use native sample units.

    Args:
        image: Input image.
        size: Output `(width, height)` in pixels.
        method: Resampling filter from `Image.Resampling`.
        color: Fill value, channel tuple, or CSS color string.
        centering: Horizontal and vertical alignment in 0 through 1; 0.5 centers each axis.

    Returns:
        A new image of exactly ``size``.

    Examples:
        ```python
        from blanket import Image, ImageOps

        image = Image.new("RGB", (8, 8), (40, 100, 180))
        result = ImageOps.pad(image, (12, 8), color="white")
        ```

    """
    resized = contain(image, size, method)
    if resized.size == tuple(size):
        return resized
    offset = ops_pad_offset(resized.size, size, centering)
    fill = _canvas_color(resized, color)
    return _result(resized, ops_canvas(resized._native, size, offset, fill))


def crop(image: Image.Image, border: Border = 0) -> Image.Image:
    """
    Remove ``border`` pixels from each side of the image.

    Like Pillow, also accepts (horizontal, vertical) or (left, top, right,
    bottom) border tuples. Use image.crop(box) to select a rectangle instead.

    Args:
        image: Input image.
        border: Border width in pixels.

    Returns:
        A new image with the border removed.

    Examples:
        ```python
        from blanket import Image, ImageOps

        image = Image.new("RGB", (8, 8), (40, 100, 180))
        result = ImageOps.crop(image, border=1)
        ```

    """
    _require_image(image)
    left, top, right, bottom = _border(border)
    return image.crop((left, top, image.width - right, image.height - bottom))


def scale(image: Image.Image, factor: float, resample: int = Image.Resampling.BICUBIC) -> Image.Image:
    """
    Resize by a positive scale factor, rounding dimensions to pixels.

    Args:
        image: Input image.
        factor: Positive multiplier for both image dimensions.
        resample: Resampling filter from `Image.Resampling`; supported filters depend on the operation.

    Returns:
        A new image scaled by ``factor``.

    Raises:
        ValueError: ``factor`` is nonpositive or NaN.
        OverflowError: The scaled dimensions are too large or infinite.

    Examples:
        ```python
        from blanket import Image, ImageOps

        image = Image.new("RGB", (8, 8), (40, 100, 180))
        result = ImageOps.scale(image, 0.5)
        ```

    """
    _require_image(image)
    if factor == 1:
        return image.copy()
    return image.resize(ops_scale_size(image.size, factor), resample)


class SupportsGetMesh(Protocol):
    """A deformer returning destination boxes and source TL, BL, BR, TR quads."""

    def getmesh(self, image: Image.Image) -> list[tuple[tuple[int, int, int, int], tuple[float, float, float, float, float, float, float, float]]]:
        """
        Describe destination rectangles and their source quadrilaterals.

        Args:
            image: Image being deformed, used to determine source dimensions.

        Returns:
            Pairs of destination (left, top, right, bottom) rectangles and source
            coordinates in top-left, bottom-left, bottom-right, top-right order.

        Examples:
            ```python
            from blanket import Image, ImageOps


            class IdentityMesh:
                def getmesh(self, image):
                    width, height = image.size
                    return [((0, 0, width, height), (0, 0, 0, height, width, height, width, 0))]


            image = Image.new("RGB", (8, 8), "navy")
            result = ImageOps.deform(image, IdentityMesh())
            ```

        """
        ...


def deform(image: Image.Image, deformer: SupportsGetMesh, resample: int = Image.Resampling.BILINEAR) -> Image.Image:
    """
    Warp using a deformer mesh with nearest, bilinear or bicubic sampling.

    Args:
        image: Input image.
        deformer: Object implementing `getmesh(image)` and returning destination boxes with source quadrilaterals.
        resample: Resampling filter from `Image.Resampling`; supported filters depend on the operation.

    Returns:
        A new image warped by the mesh.

    Raises:
        ValueError: The resampling filter is unsupported.
        ZeroDivisionError: A destination box has zero width or height.

    Examples:
        ```python
        from blanket import Image, ImageOps

        image = Image.new("RGB", (8, 8), (40, 100, 180))


        class IdentityMesh:
            def getmesh(self, image):
                width, height = image.size
                return [((0, 0, width, height), (0, 0, 0, height, width, height, width, 0))]


        result = ImageOps.deform(image, IdentityMesh())
        ```

    """
    _require_image(image)
    mesh = deformer.getmesh(image)
    if any(box[0] == box[2] or box[1] == box[3] for box, _ in mesh):
        raise ZeroDivisionError("division by zero")
    if resample not in (0, 2, 3):
        raise ValueError(f"mesh transforms support NEAREST, BILINEAR and BICUBIC, got {resample!r}")
    image._ensure_loaded()
    return _result(image, ops_mesh(image._native, mesh, resample))


def equalize(image: Image.Image, mask: Image.Image | None = None) -> Image.Image:
    """
    Equalize each channel using the histogram selected by an optional mask.

    Args:
        image: Input image.
        mask: Optional L mask; pixels with a zero mask value are excluded.

    Returns:
        A new image with equalized channels.

    Examples:
        ```python
        from blanket import Image, ImageOps

        image = Image.new("RGB", (8, 8), (40, 100, 180))
        result = ImageOps.equalize(image)
        ```

    """
    _require_image(image)
    if mask is not None:
        _require_image(mask, "mask")
    if image.mode == "P":
        image = image.convert("RGB")
    native, key = ops_equalize(*Image._native_with_mask(image, mask), image._lut_transparency())
    return _tone_result(image, native, key)


def expand(image: Image.Image, border: Border = 0, fill: str | float | tuple[float, ...] | None = 0) -> Image.Image:
    """
    Add a border filled with a pixel value or CSS color.

    High-depth numeric colors use native sample units.

    Args:
        image: Input image.
        border: Integer, `(horizontal, vertical)`, or `(left, top, right, bottom)` widths.
        fill: Border value, channel tuple, or CSS color.

    Returns:
        A new image enlarged by ``border``.

    Raises:
        ValueError: The resulting width or height is negative.

    Examples:
        ```python
        from blanket import Image, ImageOps

        image = Image.new("RGB", (8, 8), (40, 100, 180))
        result = ImageOps.expand(image, border=2, fill="white")
        ```

    """
    _require_image(image)
    left, top, right, bottom = _border(border)
    size = (image.width + left + right, image.height + top + bottom)
    if min(size) < 0:
        raise ValueError(f"Width and height must be >= 0, got {size}")
    image._ensure_loaded()
    if image.mode == "P" and isinstance(fill, (str, tuple)):
        image = image.copy()
    color = _canvas_color(image, fill)
    return _result(image, ops_canvas(image._native, size, (left, top), color))


def fit(image: Image.Image, size: tuple[int, int], method: int = Image.Resampling.BICUBIC, bleed: float = 0.0, centering: tuple[float, float] = (0.5, 0.5)) -> Image.Image:
    """
    Crop to the requested aspect ratio and resize, with optional edge bleed.

    Args:
        image: Input image.
        size: Output `(width, height)` in pixels.
        method: Resampling filter from `Image.Resampling`.
        bleed: Fraction to remove from each edge before fitting; must be less than 0.5.
        centering: Horizontal and vertical alignment in 0 through 1; 0.5 centers each axis.

    Returns:
        A new image of exactly ``size``.

    Raises:
        ValueError: ``bleed`` is 0.5 or greater.

    Examples:
        ```python
        from blanket import Image, ImageOps

        image = Image.new("RGB", (8, 8), (40, 100, 180))
        result = ImageOps.fit(image, (4, 6))
        ```

    """
    _require_image(image)
    box = ops_fit_box(image.size, size, bleed, centering)
    if box is None:
        return image.crop((0, 0, *size))
    return image.resize(size, method, box)


def smart_crop(image: Image.Image, size: tuple[int, int], method: int = Image.Resampling.BICUBIC) -> Image.Image:
    """
    Crop around visual saliency and resize to exactly ``size``.

    Args:
        image: Nonempty input image; only the current frame is used.
        size: Positive integer output ``(width, height)`` in pixels.
        method: Resampling filter from ``Image.Resampling``.

    The largest rectangle with the requested aspect ratio is positioned using
    color contrast, edges, and visible alpha on an 8-bit RGBA thumbnail no
    larger than 128x128. Content near the crop center scores higher. Flat or
    fully transparent images use a centered crop. This heuristic does not
    detect faces or guarantee that every subject remains inside the crop.

    Output retains the source mode, depth, palette, and metadata. Analysis
    ignores ICC profiles and does not apply EXIF orientation; call
    ``exif_transpose`` first when needed. No optional dependencies are required.

    Returns:
        A new image of exactly ``size``.

    Raises:
        TypeError: ``image`` is not a Blanket image.
        ValueError: ``size`` is not two positive integers, or the image is empty.

    Examples:
        ```python
        from blanket import Image, ImageOps

        image = Image.new("RGB", (600, 400), "navy")
        thumbnail = ImageOps.smart_crop(image, (128, 128))
        ```

    """
    _require_image(image)
    if len(size) != 2:
        raise ValueError(f"size must contain two positive integers, got {size!r}")
    width, height = (index(value) for value in size)
    if width <= 0 or height <= 0:
        raise ValueError(f"size must contain two positive integers, got {size!r}")
    if image.width == 0 or image.height == 0:
        raise ValueError("cannot smart crop an empty image")
    analysis_size = ops_smart_crop_size(image.size, (width, height))
    if analysis_size is None:
        return image.resize((width, height), method)
    source = image.convert("LA") if image.mode == "La" else image
    analysis = source.convert("RGBA", bit_depth=8).resize(analysis_size, Image.Resampling.BOX)
    box = ops_smart_crop_box(analysis._native, image.size, (width, height))
    return image.resize((width, height), method, box)


def flip(image: Image.Image) -> Image.Image:
    """
    Flip vertically.

    Args:
        image: Input image.

    Returns:
        A new vertically flipped image.

    Examples:
        ```python
        from blanket import Image, ImageOps

        image = Image.new("RGB", (8, 8), (40, 100, 180))
        result = ImageOps.flip(image)
        ```

    """
    _require_image(image)
    return image.transpose(Image.Transpose.FLIP_TOP_BOTTOM)


def grayscale(image: Image.Image) -> Image.Image:
    """
    Convert to luminance mode `L`, retaining the input sample depth.

    Args:
        image: Input image.

    Returns:
        A new mode ``L`` image.

    Examples:
        ```python
        from blanket import Image, ImageOps

        image = Image.new("RGB", (8, 8), (40, 100, 180))
        result = ImageOps.grayscale(image)
        ```

    """
    _require_image(image)
    return image.convert("L")


def invert(image: Image.Image) -> Image.Image:
    """
    Subtract each channel value from the sample depth's maximum.

    Args:
        image: Input image.

    Returns:
        A new image with inverted channels.

    Examples:
        ```python
        from blanket import Image, ImageOps

        image = Image.new("RGB", (8, 8), (40, 100, 180))
        result = ImageOps.invert(image)
        ```

    """
    _require_image(image)
    if image.mode in ("1", "L", "RGB"):
        return ImageChops.invert(image)
    return _lut(image, _tone_table("invert"), palette=True)


def mirror(image: Image.Image) -> Image.Image:
    """
    Flip horizontally.

    Args:
        image: Input image.

    Returns:
        A new horizontally flipped image.

    Examples:
        ```python
        from blanket import Image, ImageOps

        image = Image.new("RGB", (8, 8), (40, 100, 180))
        result = ImageOps.mirror(image)
        ```

    """
    _require_image(image)
    return image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)


def posterize(image: Image.Image, bits: int) -> Image.Image:
    """
    Keep the highest bits of each channel (1 through 8).

    Args:
        image: Input image.
        bits: Number of high bits to retain per channel, from 1 through 8.

    Returns:
        A new image using only the retained high bits.

    Raises:
        ValueError: ``bits`` is outside 1 through 8.

    Examples:
        ```python
        from blanket import Image, ImageOps

        image = Image.new("RGB", (8, 8), (40, 100, 180))
        result = ImageOps.posterize(image, bits=4)
        ```

    """
    _require_image(image)
    bits = index(bits)
    try:
        table = _tone_table("posterize", bits)
    except (ValueError, OverflowError):
        raise ValueError(f"bits must be between or equal to 1 and 8, got {bits}") from None
    return _lut(image, table, palette=True)


def solarize(image: Image.Image, threshold: int = 128) -> Image.Image:
    """
    Invert channel values greater than or equal to threshold.

    Args:
        image: Input image.
        threshold: Intensity threshold, on the 0 through 255 scale.

    Returns:
        A new image with samples at or above ``threshold`` inverted.

    Examples:
        ```python
        from blanket import Image, ImageOps

        image = Image.new("RGB", (8, 8), (40, 100, 180))
        result = ImageOps.solarize(image, threshold=128)
        ```

    """
    _require_image(image)
    table = _tone_table("solarize", threshold) if type(threshold) is int and 0 <= threshold <= 255 else ops_tone_lut("solarize", threshold)
    return _lut(image, table, palette=True)


@overload
def exif_transpose(image: Image.Image, *, in_place: Literal[True]) -> None:
    """
    Apply EXIF orientation in-place and return None.

    Args:
        image: Input image.
        in_place: Must be true for this overload.

    Examples:
        ```python
        from blanket import Image, ImageOps

        image = Image.new("RGB", (8, 8), (40, 100, 180))
        ImageOps.exif_transpose(image, in_place=True)
        ```

    """


@overload
def exif_transpose(image: Image.Image, *, in_place: Literal[False] = False) -> Image.Image:
    """
    Apply EXIF orientation and return a transformed copy.

    Args:
        image: Input image.
        in_place: Must be false for this overload.

    Returns:
        A transformed copy with orientation metadata removed.

    Examples:
        ```python
        from blanket import Image, ImageOps

        image = Image.new("RGB", (8, 8), (40, 100, 180))
        result = ImageOps.exif_transpose(image)
        ```

    """


def exif_transpose(image: Image.Image, *, in_place: bool = False) -> Image.Image | None:
    """
    Apply EXIF orientation and remove it from EXIF and XMP metadata.

    Return a copy by default, or update the original and return None when
    ``in_place=True``. Other EXIF entries and their offsets are preserved.

    Args:
        image: Input image.
        in_place: Modify the input and return None when true; otherwise return a transformed copy.

    Returns:
        The transformed copy, or None when ``in_place`` is true.

    Examples:
        ```python
        from blanket import Image, ImageOps

        image = Image.new("RGB", (8, 8), (40, 100, 180))
        result = ImageOps.exif_transpose(image)
        ```

    """
    _require_image(image)
    image._ensure_loaded()
    orientation, info = transpose_metadata(image._metadata_info())
    if orientation in range(2, 9):
        native = ops_transpose(image._native, orientation)
        result = image if in_place else Image.Image(native)
        result._native = native
        result._info = info
        return None if in_place else result
    return None if in_place else image.copy()
