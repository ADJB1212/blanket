"""Runtime capabilities and backend versions for the installed Blanket build."""

from __future__ import annotations

__lazy_modules__ = {"platform", "warnings", "sys"}

import platform
import sys
import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ._blanket import _feature_info

if TYPE_CHECKING:
    from typing import TextIO

__all__ = ["EncodingCapabilities", "blanketinfo", "check", "check_codec", "check_feature", "check_module", "encoding_capabilities", "get_supported", "pilinfo", "version", "version_codec"]


@dataclass(frozen=True)
class EncodingCapabilities:
    """
    Encoding support for one format in the installed build.

    ``mode_depths`` pairs input modes with accepted significant sample depths.
    These describe direct raster encoding, excluding automatic integer-mode
    conversion and palette expansion. Depths describe input precision; PNG,
    TIFF and PNM promote 10/12-bit samples to 16-bit containers. Compression
    names describe methods, not keyword arguments (only TIFF uses
    ``compression=``). Animation options are accepted save keyword names.
    Multi-page PDF is reported separately from animation.

    Dimensions, metadata, and combinations of options can impose further
    restrictions. In particular TIFF JPEG compression requires 8-bit L/RGB.
    SVG uses lossy vector tracing with thresholded alpha; its method is "trace".
    """

    format: str
    mode_depths: tuple[tuple[str, tuple[int, ...]], ...]
    compression_methods: tuple[str, ...]
    animation_options: tuple[str, ...] = ()
    multipage: bool = False
    animation_mode_depths: tuple[tuple[str, tuple[int, ...]], ...] = ()


def encoding_capabilities(format: str) -> EncodingCapabilities | None:
    """
    Return encoding capabilities, or None for a known unavailable encoder.

    Names are case insensitive and accept feature aliases and format aliases.
    Unknown names raise ValueError. No images are allocated or encoded.

    Args:
        format: Format name or alias, matched case insensitively.

    Returns:
        Encoding support for a known encoder, or None when that encoder is unavailable.

    Raises:
        TypeError: ``format`` is not a string.
        ValueError: ``format`` is not a known encoding name.

    Examples:
        ```python
        from blanket import features

        capabilities = features.encoding_capabilities("PNG")
        assert capabilities is not None
        print(capabilities.mode_depths)
        ```

    """
    if not isinstance(format, str):
        raise TypeError("format must be a string")
    name = format.lower()
    name = {"tif": "libtiff", "jp2": "jpg_2000", "j2k": "jpg_2000", "j2c": "jpg_2000", "jpc": "jpg_2000", "targa": "tga", "ps": "eps", "jpeg xl": "jxl"}.get(name, _ALIASES.get(name, name))
    known = {feature: label for label, feature in _FORMATS}
    if name not in known:
        raise ValueError(f"unknown encoding format {format!r}")
    if name in ("dds", "dicom", "eps", "fits", "spider", "pixar", "sun"):
        return None
    if not check("heif_encoder" if name == "heif" else name):
        return None
    wide = (8, 10, 12, 16)
    modes: dict[str, tuple[int, ...]] = dict.fromkeys(("1", "L", "LA", "RGB", "RGBA"), (8,))
    methods = {
        "png": ("deflate",),
        "jpg": ("jpeg",),
        "jxl": ("lossless", "lossy"),
        "libtiff": ("raw", "tiff_lzw", "tiff_adobe_deflate", "jpeg"),
        "exr": ("zip",),
        "webp": ("lossless", "lossy"),
        "heif": ("lossless", "lossy"),
        "avif": ("lossy",),
        "gif": ("lzw",),
        "ico": ("deflate",),
        "bmp": ("raw",),
        "pdf": ("raw",),
        "svg": ("trace",),
        "ppm": ("raw",),
        "pam": ("raw",),
        "tga": ("raw",),
        "qoi": ("qoi",),
        "jpg_2000": ("lossless",),
        "pcx": ("rle",),
        "sgi": ("raw",),
        "xbm": ("raw",),
        "xpm": ("raw",),
        "msp": ("raw",),
        "palm": ("raw",),
    }[name]
    if name in ("png", "jxl", "libtiff", "ppm", "pam", "jpg_2000"):
        modes.update(dict.fromkeys(("L", "RGB", "RGBA"), wide))
    if name == "heif":
        modes = dict.fromkeys(("L", "RGB", "RGBA"), (8, 10, 12))
    elif name == "jpg":
        modes = dict.fromkeys(("L", "RGB", "CMYK", "YCbCr"), (8,))
    elif name == "libtiff":
        modes.pop("LA")
        modes.update({"CMYK": (8,), "LAB": (8,), "F": (32,), "RGB;F": (32,), "RGBA;F": (32,)})
    elif name == "exr":
        modes = dict.fromkeys(("RGB;F", "RGBA;F"), (32,))
    elif name in ("qoi", "ico"):
        modes = dict.fromkeys(("RGB", "RGBA"), (8,))
    elif name == "pdf":
        modes = dict.fromkeys(("L", "RGB", "RGBA", "CMYK"), (8,))
    elif name == "ppm":
        modes.pop("LA")
        modes.pop("RGBA")
    elif name == "pcx":
        modes = dict.fromkeys(("1", "L", "RGB"), (8,))
    elif name in ("sgi", "webp", "avif", "gif"):
        modes = dict.fromkeys(("L", "RGB", "RGBA"), (8,))
    elif name in ("xbm", "msp", "palm"):
        modes = {"1": (8,)}
        if name == "palm":
            modes["L"] = (8,)
    animation = ()
    if name in ("gif", "webp", "png"):
        animation = ("save_all", "append_images", "duration", "loop")
        if name in ("gif", "png"):
            animation += ("disposal",)
        if name == "png":
            animation += ("blend", "default_image")
        if name in ("gif", "png"):
            animation += ("optimize_frames", "shared_palette", "alpha_threshold")
    canonical = {"libtiff": "TIFF", "jpg": "JPEG", "jpg_2000": "JPEG2000", "ppm": "PPM", "heif": "HEIF"}.get(name, name.upper())
    animation_modes = ()
    if name in ("gif", "webp"):
        animation_modes = (("RGBA", (8,)),)
    elif name == "png":
        animation_modes = (("RGBA", wide),)
    return EncodingCapabilities(canonical, tuple(modes.items()), methods, animation, name == "pdf", animation_modes)


_FEATURES = (
    "svg",
    "pcx",
    "sgi",
    "xbm",
    "xpm",
    "fits",
    "dicom",
    "spider",
    "pixar",
    "msp",
    "palm",
    "sun",
    "blanket",
    "png",
    "jpg",
    "jxl",
    "libtiff",
    "exr",
    "webp",
    "avif",
    "libheif",
    "heif",
    "heif_decoder",
    "heif_encoder",
    "bmp",
    "gif",
    "ico",
    "pdf",
    "littlecms2",
    "libjpeg_turbo",
    "ppm",
    "pam",
    "tga",
    "dds",
    "eps",
    "qoi",
    "jpg_2000",
)
_ALIASES = {"jpeg": "jpg", "jpegxl": "jxl", "tiff": "libtiff", "openexr": "exr", "heic": "heif", "jpeg2000": "jpg_2000", "pbm": "ppm", "pgm": "ppm", "pnm": "ppm"}
_FORMATS = (
    ("SVG", "svg"),
    ("PCX", "pcx"),
    ("SGI", "sgi"),
    ("XBM", "xbm"),
    ("XPM", "xpm"),
    ("FITS", "fits"),
    ("DICOM", "dicom"),
    ("SPIDER", "spider"),
    ("PIXAR", "pixar"),
    ("MSP", "msp"),
    ("PALM", "palm"),
    ("SUN", "sun"),
    ("PPM/PGM/PBM", "ppm"),
    ("PAM", "pam"),
    ("TGA", "tga"),
    ("DDS", "dds"),
    ("EPS", "eps"),
    ("QOI", "qoi"),
    ("JPEG2000", "jpg_2000"),
    ("BMP", "bmp"),
    ("GIF", "gif"),
    ("ICO", "ico"),
    ("PNG", "png"),
    ("JPEG", "jpg"),
    ("JXL", "jxl"),
    ("TIFF", "libtiff"),
    ("EXR", "exr"),
    ("WEBP", "webp"),
    ("AVIF", "avif"),
    ("HEIF/HEIC", "heif"),
    ("PDF", "pdf"),
)


def _info(feature: str) -> tuple[bool, str | None] | None:
    """Query native feature availability and version using canonical names or aliases."""
    if not isinstance(feature, str):
        raise TypeError("feature must be a string")
    return _feature_info(_ALIASES.get(feature, feature))


def check(feature: str) -> bool:
    """
    Check whether the installed build supports a feature.

    Args:
        feature: A feature name, such as ``jpg``, ``jxl``, or ``heif``.

    Returns:
        Whether the feature is available. HEIF requires both an HEVC decoder
        and encoder; query ``heif_decoder`` or ``heif_encoder`` separately
        for one direction. PDF availability means writing only. Unknown
        names emit ``UserWarning`` and return False.

    Examples:
        >>> from blanket import features
        >>> features.check("png")
        True

    """
    info = _info(feature)
    if info is None:
        warnings.warn(f"Unknown feature '{feature}'.", stacklevel=2)
        return False
    return info[0]


def version(feature: str) -> str | None:
    """
    Return the installed backend's version, if available.

    Args:
        feature: A name accepted by :func:`check`.

    Returns:
        A native library version for JXL, WebP, libheif, or LittleCMS;
        a labeled Rust backend crate version for the other codecs; or
        None for unavailable, unknown, or unversioned features. JPEG reports
        the turbojpeg Rust wrapper, not the underlying libjpeg-turbo version.

    Examples:
        >>> from blanket import features
        >>> features.version("blanket") is not None
        True

    """
    info = _info(feature)
    return info[1] if info is not None and info[0] else None


def check_codec(codec: str) -> bool:
    """
    Return availability for a Pillow codec identifier.

    Args:
        codec: One of ``jpg``, ``jpg_2000``, ``zip``, or ``libtiff``.

    Returns:
        Whether the corresponding encoder is available. ``zip`` reports PNG support.

    Raises:
        ValueError: ``codec`` is not one of the Pillow codec identifiers.

    Examples:
        ```python
        from blanket import features

        print(features.check_codec("jpg"))
        ```

    """
    if codec not in ("jpg", "jpg_2000", "zip", "libtiff"):
        raise ValueError(f"Unknown codec {codec}")
    return check("png" if codec == "zip" else codec)


def version_codec(codec: str) -> str | None:
    """
    Return the native backend version for a Pillow codec identifier.

    Args:
        codec: One of ``jpg``, ``jpg_2000``, ``zip``, or ``libtiff``.

    Returns:
        The backend version when that codec is available, otherwise None.

    Raises:
        ValueError: ``codec`` is not one of the Pillow codec identifiers.

    Examples:
        ```python
        from blanket import features

        print(features.version_codec("jpg"))
        ```

    """
    if not check_codec(codec):
        return None
    return version("png" if codec == "zip" else codec)


def get_supported() -> list[str]:
    """
    List the available canonical feature names.

    Returns:
        Available feature names, without aliases.

    Examples:
        >>> from blanket import features
        >>> "png" in features.get_supported()
        True

    """
    return [feature for feature in _FEATURES if check(feature)]


def blanketinfo(out: TextIO | None = None, supported_formats: bool = True) -> None:
    """
    Print build, backend, and format diagnostics.

    Args:
        out: Text stream to receive the report. Defaults to current stdout.
        supported_formats: Include format read/write capabilities.

    Examples:
        >>> from io import StringIO
        >>> from blanket import features
        >>> report = StringIO()
        >>> features.blanketinfo(report, supported_formats=False)
        >>> "Blanket" in report.getvalue()
        True

    """
    if out is None:
        out = sys.stdout
    info = {feature: _info(feature) or (False, None) for feature in _FEATURES}
    print(f"Blanket {info['blanket'][1]}", file=out)
    print(f"Python {platform.python_version()}", file=out)
    print(f"Platform {platform.platform()}", file=out)
    print("Backend support:", file=out)
    for feature, (available, backend_version) in info.items():
        status = "available" if available else "unavailable"
        suffix = f" ({backend_version})" if backend_version is not None else ""
        print(f"  {feature}: {status}{suffix}", file=out)
    if supported_formats:
        print("Formats (single image; EXIF/XMP/ICC supported by JPEG, PNG, WebP, JXL, HEIF, TIFF):", file=out)
        for label, feature in _FORMATS:
            read = write = info[feature][0]
            if feature == "heif":
                read = info["heif_decoder"][0]
                write = info["heif_encoder"][0]
            elif feature == "pdf":
                read = False
            elif feature in ("dds", "eps"):
                write = False
            capabilities = [name for name, available in (("open", read), ("save", write)) if available]
            print(f"  {label}: {', '.join(capabilities) or 'unavailable'}", file=out)


pilinfo = blanketinfo


def check_feature(feature: str) -> bool | None:
    """
    Check whether an optional Pillow feature flag is enabled.

    Args:
        feature: A Pillow feature name such as ``libjpeg_turbo`` or ``raqm``.

    Returns:
        True when ``libjpeg_turbo`` is available, otherwise False for a known flag.

    Raises:
        ValueError: ``feature`` is not a known Pillow feature flag.

    Examples:
        ```python
        from blanket import features

        print(features.check_feature("libjpeg_turbo"))
        ```

    """
    if feature not in ("raqm", "fribidi", "harfbuzz", "libjpeg_turbo", "mozjpeg", "zlib_ng", "libimagequant", "xcb"):
        raise ValueError(f"Unknown feature {feature}")
    return feature == "libjpeg_turbo" and check("libjpeg_turbo")


def check_module(feature: str) -> bool:
    """
    Check if an optional module backend is available.

    Args:
        feature: A Pillow module name such as ``webp``, ``littlecms2``, or ``pil``.

    Returns:
        Whether this build provides that backend. Pillow-only modules return False.

    Raises:
        ValueError: ``feature`` is not a known module name.

    Examples:
        ```python
        from blanket import features

        print(features.check_module("webp"))
        ```

    """
    canonical = feature.lower().replace("-", "_")
    if canonical in ("pil", "tkinter", "tk", "freetype2", "freetype", "raqm", "fribidi"):
        return False
    if canonical in ("littlecms2", "lcms2", "littlecms"):
        return check("lcms2")
    if canonical in ("webp", "libwebp"):
        return check("webp")
    if canonical in ("avif", "libavif"):
        return check("avif")
    raise ValueError(f"Unknown module {feature}")
