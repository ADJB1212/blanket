"""
Read and write Ultra HDR gain maps and render HDR images to SDR.

Use `open_ultra_hdr` to reconstruct linear float RGB from an SDR base and
an ISO 21496-1 gain map. Use `tone_map` for a standalone SDR image or
`save_ultra_hdr` for a JPEG that also carries the HDR rendition.
"""

from __future__ import annotations

from io import BytesIO
from typing import TYPE_CHECKING

from . import Image, _gain_map
from ._blanket import _gain_map as _read_gain_map, hdr_apply_gain, hdr_encode_gain, hdr_linear, hdr_tone_map
from ._io import read_bytes, write_bytes

if TYPE_CHECKING:
    from typing import BinaryIO

    from ._typing import FilePath, Writable

__all__ = ["open_ultra_hdr", "save_ultra_hdr", "tone_map"]


def open_ultra_hdr(fp: FilePath | BinaryIO, *, display_boost: float | None = None) -> Image.Image:
    """
    Reconstruct linear HDR pixels from a JPEG, HEIF, or AVIF gain map.

    The file must contain an SDR base and one ISO 21496-1 gain map in a
    JPEG MPF index or a HEIF/AVIF `tmap` item. Legacy XMP-only and Apple
    gain maps are unsupported. Use `Image.open` to read the SDR JPEG alone.

    The decoder assumes an sRGB-encoded base and sRGB primaries for gain
    calculations. It samples grayscale or RGB maps with bilinear
    interpolation when their size differs from the base. It does not
    perform ICC color conversion.

    Args:
        fp: Input path or readable binary stream. Seekable streams are read
            from the beginning and restored to their original position.
            Nonseekable streams are consumed from their current position.
            Caller-owned streams stay open.
        display_boost: Ratio of display peak luminance to SDR reference white.
            Supply a finite value of at least 1. A value of 1 gives the
            linearized SDR base. A value of 2 allows one stop of headroom.
            The gain weight varies logarithmically between the file's
            headroom limits. The default, `None`, applies the full gain.

    Returns:
        An independent `RGB;F` image at the base resolution, with linear
        sRGB cICP metadata. SDR reference white is 1.0 and brighter samples
        can exceed 1.0. The result has no alpha channel. It retains EXIF
        and DPI metadata when available.

    Raises:
        ValueError: The display boost is invalid, the gain map is missing
            or ambiguous, or the container or ISO parameters are invalid.
        OSError: The input cannot be read or a referenced image cannot be decoded.

    Examples:
        ```python
        from io import BytesIO
        from blanket import Image, ImageHdr

        stream = BytesIO()
        ImageHdr.save_ultra_hdr(Image.new("F", (32, 32), 4.0), stream)
        hdr = ImageHdr.open_ultra_hdr(stream)
        preview = ImageHdr.open_ultra_hdr(stream, display_boost=2.0)
        ```

    """
    data = read_bytes(fp, restore_position=True)
    with Image.open(BytesIO(data), formats=("JPEG", "HEIF", "AVIF")) as base:
        primary, gain, metadata = _read_gain_map(data, base.format)
        parameters, weight = _gain_map.parameters(metadata, display_boost)
        result = Image.Image(hdr_apply_gain(primary, gain, parameters, weight))
        for key in ("exif", "dpi"):
            if key in base.info:
                result.info[key] = base.info[key]
        result.info["cicp"] = (1, 8, 0, 1)
        return result


def save_ultra_hdr(
    image: Image.Image,
    fp: FilePath | Writable,
    *,
    operator: str = "reinhard",
    quality: int = 95,
    gain_quality: int = 95,
    transfer: str | None = None,
    primaries: str | None = None,
    exposure: float = 0.0,
    reference_white: float = 203.0,
    peak_luminance: float = 1000.0,
) -> None:
    """
    Write an SDR-compatible JPEG with an ISO 21496-1 RGB gain map.

    The current frame is tone-mapped to an 8-bit sRGB JPEG. The encoder
    computes a full-resolution RGB gain map against the decoded base to
    compensate for JPEG compression. Both JPEGs are lossy, even at quality
    100. The file includes MPF, ISO 21496-1, and Ultra HDR XMP metadata.
    The source pixels, metadata, and frame position stay unchanged.

    Args:
        image: `L`, `RGB`, `F`, `RGB;F`, or an unsigned `I;16` variant.
            Grayscale expands to RGB. Alpha and transparency keys are
            unsupported. Linear float samples use 1.0 as SDR reference white.
        fp: Destination path or writable binary stream. An existing path
            is overwritten. Streams stay open and receive the JPEG at their
            current position.
        operator: SDR tone curve, one of `"reinhard"` (default), `"aces"`,
            or `"filmic"`.
        quality: Integer base JPEG quality from 1 to 100, default 95.
        gain_quality: Integer gain JPEG quality from 1 to 100, default 95.
        transfer: Input transfer function, one of `"linear"`, `"srgb"`,
            `"pq"`, or `"hlg"`. Defaults to cICP or linear when untagged.
        primaries: Input primaries, `"srgb"` or `"bt2020"`. Defaults to cICP
            or sRGB when untagged. BT.2020 colors are converted to linear
            sRGB. No ICC transform is applied.
        exposure: Exposure adjustment in stops for the SDR base only.
            The default is 0. The HDR target retains its original exposure.
        reference_white: Positive, finite SDR reference white in nits for
            PQ and HLG normalization, default 203.
        peak_luminance: HLG display peak in nits from 400 to 10000, default 1000.

    Returns:
        `None` after writing the complete JPEG.

    Raises:
        ValueError: The input mode, transparency, cICP metadata, quality,
            or tone-mapping settings are unsupported.
        OSError: The source cannot be decoded, JPEG encoding fails, or the
            destination cannot be written.

    Examples:
        ```python
        from io import BytesIO
        from blanket import Image, ImageHdr

        source = Image.new("RGB;F", (32, 32), (0.25, 1.0, 4.0))
        stream = BytesIO()
        ImageHdr.save_ultra_hdr(source, stream, operator="aces", gain_quality=98)
        with Image.open(stream) as sdr:
            print(sdr.mode)
        ```

    """
    if image.mode not in ("L", "RGB", "F", "RGB;F", "I;16", "I;16L", "I;16B", "I;16N") or image._control("transparency") is not None:
        raise ValueError("Ultra HDR JPEG requires grayscale or RGB pixels without alpha")
    if any(type(q) is not int or not 1 <= q <= 100 for q in (quality, gain_quality)):
        raise ValueError("JPEG qualities must be integers from 1 to 100")
    transfer, primaries = _color_space(image, transfer, primaries)
    sdr = tone_map(image, operator, transfer=transfer, primaries=primaries, exposure=exposure, reference_white=reference_white, peak_luminance=peak_luminance)
    if sdr.mode == "L":
        sdr = sdr.convert("RGB")
    base = BytesIO()
    sdr.save(base, "JPEG", quality=quality, subsampling=0)
    with Image.open(base) as decoded:
        linear = hdr_linear(image._native, transfer, primaries, reference_white, peak_luminance)
        gain, low, high, peak = hdr_encode_gain(linear, decoded._native)
    secondary = BytesIO()
    Image.Image(gain).save(secondary, "JPEG", quality=gain_quality, subsampling=0)
    write_bytes(fp, _gain_map.assemble(base.getvalue(), secondary.getvalue(), low, high, peak))


def tone_map(image: Image.Image, operator: str = "reinhard", *, transfer: str | None = None, primaries: str | None = None, exposure: float = 0.0, reference_white: float = 203.0, peak_luminance: float = 1000.0, bit_depth: int = 8) -> Image.Image:
    """
    Render the current frame to SDR using Reinhard, ACES, or filmic curves.

    Negative and NaN color inputs are treated as black. The renderer clips
    negative channels after conversion to linear sRGB. Alpha bypasses the
    transfer and tone curves and is scaled to the output depth. Grayscale
    and RGB transparency keys become explicit alpha channels.

    The result drops stale ICC, HDR, gamma, and chromaticity metadata.
    No ICC transform is applied. Source pixels, metadata, and frame
    position stay unchanged.

    Args:
        image: `L`, `LA`, `RGB`, `RGBA`, `F`, `RGB;F`, `RGBA;F`, or an unsigned
            `I;16` variant. Integer samples are normalized by their depth.
            Linear float samples use 1.0 as reference white.
        operator: Per-channel curve, one of `"reinhard"` (default), `"aces"`
            (Narkowicz fit), or `"filmic"` (Hable curve with an 11.2 white point).
        transfer: `"linear"`, `"srgb"`, `"pq"`, or `"hlg"`. Defaults to cICP
            metadata or linear for untagged images. PQ uses absolute nits.
            HLG uses the BT.2100 display OOTF and peak-dependent system gamma.
        primaries: `"srgb"` or `"bt2020"`. Defaults to cICP or sRGB.
            BT.2020 is transformed to linear sRGB before tone mapping.
        exposure: Exposure adjustment in stops, applied in linear light.
            The default is 0. Each additional stop doubles the input light.
        reference_white: Positive, finite reference white in nits for PQ
            and HLG normalization, default 203.
        peak_luminance: HLG display peak in nits from 400 to 10000, default 1000.
        bit_depth: Output depth, 8 (default) or 16. `LA` supports only 8.

    Returns:
        A new sRGB-encoded `L`, `LA`, `RGB`, or `RGBA` image at the original
        resolution with sRGB cICP metadata. Float RGB and RGBA inputs
        produce integer RGB and RGBA output at the requested depth.

    Raises:
        ValueError: The mode, full-range RGB cICP metadata, transfer,
            primaries, curve, exposure, luminance, or output depth is invalid.
        OSError: The current frame cannot be decoded.

    Examples:
        ```python
        from blanket import Image, ImageHdr

        linear_hdr = Image.new("F", (32, 32), 4.0)
        sdr = ImageHdr.tone_map(linear_hdr, operator="aces", transfer="linear")
        ```

    """
    if image.mode not in ("L", "LA", "RGB", "RGBA", "F", "RGB;F", "RGBA;F", "I;16", "I;16L", "I;16B", "I;16N"):
        raise ValueError("tone mapping requires grayscale or RGB pixels")
    transfer, primaries = _color_space(image, transfer, primaries)
    if not 400 <= peak_luminance <= 10000:
        raise ValueError("peak_luminance must be between 400 and 10000 nits")
    source = image
    if image.mode in ("L", "RGB") and image._control("transparency") is not None:
        target = "LA" if image.mode == "L" and image.bit_depth == bit_depth == 8 else "RGBA"
        source = image.convert(target)
    result = Image.Image(hdr_tone_map(source._native, operator, transfer, primaries, exposure, reference_white, peak_luminance, bit_depth))
    stale = {"cicp", "mastering_display", "content_light_level", "icc_profile", "gamma", "chromaticity", "srgb", "transparency"}
    result.info.update({key: value for key, value in image._metadata_info().items() if key not in stale})
    result.info["cicp"] = (1, 13, 0, 1)
    return result


def _color_space(image: Image.Image, transfer: str | None, primaries: str | None) -> tuple[str, str]:
    """
    Resolve input color settings from explicit overrides and full-range RGB cICP.

    Args:
        image: Source of the optional four-byte cICP tuple.
        transfer: Explicit transfer name or `None` to infer it.
        primaries: Explicit primaries name or `None` to infer it.

    Returns:
        Transfer and primaries names, defaulting to linear and sRGB for
        untagged images. The native renderer validates explicit names.

    Raises:
        ValueError: The cICP fields are malformed, the range or matrix is
            unsupported, or a field that needs inference is unknown.

    """
    cicp = image.info.get("cicp")
    if cicp is not None:
        if not isinstance(cicp, (tuple, list)) or len(cicp) != 4 or any(isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 255 for value in cicp) or cicp[2:] not in ((0, 1), [0, 1]):
            raise ValueError("tone mapping requires full-range RGB cICP metadata")
        if transfer is None:
            transfer = {8: "linear", 13: "srgb", 16: "pq", 18: "hlg"}.get(cicp[1])
            if transfer is None:
                raise ValueError("unsupported cICP transfer; specify transfer explicitly")
        if primaries is None:
            primaries = {1: "srgb", 9: "bt2020"}.get(cicp[0])
            if primaries is None:
                raise ValueError("unsupported cICP primaries; specify primaries explicitly")
    return "linear" if transfer is None else transfer, "srgb" if primaries is None else primaries
