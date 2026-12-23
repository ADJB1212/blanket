"""Validation and native adaptation for multi-frame saves."""

from __future__ import annotations

__lazy_modules__ = {"os", "collections.abc", "math", "itertools"}

import math
import os
from collections.abc import Iterable
from itertools import islice, repeat
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from ._typing import FilePath, Writable

from ._blanket import _encode_sequence, _png_frame_plan
from ._exif import save_metadata
from ._io import write_bytes
from .errors import UnsupportedCodecError
from .Image import Image, _bounded_int, _png_color_key, _save_options


def _png_regions(
    frames: list[Image], durations: list[float | int], disposals: list[float | int], blends: list[float | int], default_image: bool, duration_known: bool, *, optimize: bool = False, choose_disposal: bool = False
) -> tuple[list[Image], list[float], list[int], list[int], tuple[tuple[int, int], list[tuple[int, int]]]]:
    """Adapt APNG deltas and repeated frames using native raster operations."""
    for frame in frames:
        frame._sync_palette()
    canvas, records = _png_frame_plan([frame._native for frame in frames], durations, disposals, blends, [frame._control("transparency") for frame in frames], default_image, duration_known, optimize, choose_disposal)
    prepared = frames[: int(default_image)]
    offsets = [(0, 0)] * int(default_image)
    for position, bbox, _, _, _ in records:
        frame = frames[position]
        prepared.append(frame if bbox is None or bbox == (0, 0, *frame.size) else frame.crop(bbox))
        offsets.append((0, 0) if bbox is None else bbox[:2])
    if prepared[0].size != canvas:
        prepared[0] = prepared[0].crop((0, 0, *canvas))
    return (prepared, [0.0] * int(default_image) + [record[2] for record in records], [0] * int(default_image) + [record[3] for record in records], [0] * int(default_image) + [record[4] for record in records], (canvas, offsets))


def save_sequence(image: Image, fp: str | bytes | os.PathLike[str] | os.PathLike[bytes] | Writable | None, format: str, options: dict[str, object], compressor: object) -> bytes | None:
    """Encode or save frames, returning None for ordinary saves."""
    save_all = options.pop("save_all", False)
    if not isinstance(save_all, bool):
        raise TypeError("save_all must be a bool")
    appended = options.pop("append_images", ())
    optimization_keys = {"optimize_frames", "shared_palette", "alpha_threshold"}
    if optimization_keys & options.keys():
        if format not in ("GIF", "PNG"):
            raise TypeError(f"animation optimization is unsupported for {format}")
        if not save_all:
            raise ValueError("animation optimization requires save_all=True")
    optimize = options.pop("optimize_frames", False)
    if not isinstance(optimize, bool):
        raise TypeError("optimize_frames must be a bool")
    colors = _bounded_int("shared_palette", options.pop("shared_palette"), 1, 256) if "shared_palette" in options else None
    alpha_threshold = _bounded_int("alpha_threshold", options.pop("alpha_threshold"), 1, 255) if "alpha_threshold" in options else None
    if alpha_threshold is not None and colors is None:
        raise ValueError("alpha_threshold requires shared_palette")
    if not save_all and not {"duration", "loop", "disposal", "blend", "default_image"} & options.keys():
        return None
    if format not in ("GIF", "WEBP", "PNG", "PDF"):
        raise UnsupportedCodecError(f"multi-frame saving is not supported for {format}", format=format, operation="encode")
    if compressor is not None:
        raise UnsupportedCodecError("compression optimization is not supported for multi-frame saves", format=format, operation="encode")
    allowed = {"GIF": {"duration", "loop", "disposal"}, "WEBP": {"duration", "loop"}, "PNG": {"duration", "loop", "disposal", "blend", "default_image"}, "PDF": set()}[format]
    animation_keys = {"duration", "loop", "disposal", "blend", "default_image"}
    unsupported = options.keys() & (animation_keys - allowed)
    if unsupported:
        raise TypeError(f"unsupported {format} save option(s): {', '.join(sorted(unsupported))}")
    controls = {key: options.pop(key) for key in allowed if key in options}
    metadata = save_metadata(image, format, options)
    values = _save_options(format, options)
    sources = [image]
    if save_all:
        if not isinstance(appended, Iterable):
            raise TypeError("append_images must be an iterable of images")
        sources.extend(appended)
        if any(not isinstance(source, Image) for source in sources):
            raise TypeError("append_images must contain images")
        frames: list[Image] = []
        for source in sources:
            source._native.load()
            if source._seek_error is not None and source.n_frames > 1:
                raise source._seek_error
            source._sync_palette()
            if source._lazy_frames is not None:
                from .ImageSequence import all_frames

                frames.extend(all_frames(source))
            elif source._frames is None:
                frames.append(source)
            else:
                current = source._frames[source._frame]
                current._native, current.palette, current._info = source._native, source.palette, source._info
                current._bands = source._bands
                frames.extend(source._frames)
    else:
        frames = [image]
    if any(0 in frame.size for frame in frames):
        raise ValueError("cannot encode empty image")
    if colors is not None:
        from .ImageSequence import _quantize_frames, _validate_frames

        frames = _quantize_frames(_validate_frames(frames, matching_mode=False), colors, alpha_threshold)
    inherited_default = image._control("default_image", False) if len(frames) > 1 else False
    default_image = controls.get("default_image", inherited_default) if format == "PNG" else False
    if not isinstance(default_image, bool):
        raise TypeError("default_image must be a bool")
    start = int(default_image)
    count = len(frames) - start
    if count <= 0:
        raise ValueError("default_image requires at least one animation frame")

    def array(name: str, default: int, maximum: int | None = None) -> list[float | int]:
        """Normalize a frame control, padding a separate APNG default image with zero."""
        supplied = controls.get(name)
        if name not in controls and name != "duration" and format == "PNG" and not image.is_animated:
            supplied = image._control(name)
        if isinstance(supplied, (list, tuple)):
            if len(supplied) != count:
                raise ValueError(f"{name} must have one value per animation frame")
            result = supplied
        elif supplied is not None:
            result = repeat(supplied, count)
        elif name == "duration":
            result = (frame._control("duration", default) for frame in islice(frames, start, None))
        else:
            result = repeat(default, count)
        normalized: list[float | int] = [0] * start
        for value in result:
            if maximum is not None:
                normalized.append(_bounded_int(name, value, 0, maximum))
            else:
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise TypeError(f"{name} must contain numbers")
                if not math.isfinite(value) or value < 0:
                    raise ValueError(f"{name} must be finite and nonnegative")
                normalized.append(float(value))
        return normalized

    durations = array("duration", 0)
    disposals = array("disposal", 2 if format == "GIF" else 0, 3 if format == "GIF" else 2)
    blends = array("blend", 0, 1)
    loop = controls.get("loop", image._control("loop"))
    if loop is not None:
        loop = _bounded_int("loop", loop, 0, 65535 if format in ("GIF", "WEBP") else 0x7FFFFFFF)
    prepared: list[Image] = []
    png_depth = 8
    png_mode = "RGBA"
    png_palette = None
    canvas = max(frame.width for frame in frames), max(frame.height for frame in frames)
    if format == "PNG" and any(frame.bit_depth in (10, 12, 16) or frame.mode == "I" for frame in frames):
        png_depth = 16
    if format == "PNG" and all(frame.bit_depth == 8 for frame in frames):
        modes = {frame.mode for frame in frames}
        has_alpha = any(frame.has_transparency_data for frame in frames)
        if len(modes) == 1:
            png_mode = next(iter(modes))
            if png_mode not in ("RGBA", "RGB", "P", "LA", "L", "1"):
                png_mode = "RGBA"
            if png_mode in ("P", "1", "L", "RGB"):
                transparency = frames[0]._control("transparency")
                if any(frame._control("transparency") != transparency for frame in frames[1:]):
                    png_mode = "LA" if png_mode in ("1", "L") else "RGBA"
            if png_mode == "P":
                png_palette = frames[0].palette
                palette_values = frames[0].getpalette("RGBA")
                if any(frame.getpalette("RGBA") != palette_values for frame in frames[1:]):
                    png_mode = "RGBA" if has_alpha else "RGB"
        elif modes <= {"1", "L", "LA"}:
            png_mode = "LA" if has_alpha else "L"
        else:
            png_mode = "RGBA" if has_alpha else "RGB"
        if frames[0].size != canvas and png_mode in ("1", "L", "P", "RGB"):
            png_mode = "LA" if png_mode in ("1", "L") else "RGBA"
        if png_mode in ("1", "L", "RGB") and (transparency := frames[0]._control("transparency")) is not None and not any(chunk[0] == b"tRNS" for chunk in metadata[3]):
            metadata[3].append((b"tRNS", _png_color_key(png_mode, transparency), False))
    for source in frames:
        frame = source
        if frame.mode in ("HSV", "LAB", "F", "YCbCr", "La", "RGBa", "RGBX") or (frame.mode == "CMYK" and format != "PDF"):
            raise UnsupportedCodecError(f"cannot write mode {frame.mode} as {format}", format=format, operation="encode")
        if format == "PNG" and frame.mode in ("I", "I;16", "I;16L", "I;16B", "I;16N"):
            frame = frame.convert("L", bit_depth=16)
        if format == "PDF":
            if (frame.mode in ("L", "RGB") and frame._control("transparency") is None) or frame.mode == "CMYK":
                target = frame.mode
            elif frame.has_transparency_data:
                target = "RGBA"
            else:
                target = "L" if frame.mode in ("1", "I", "I;16", "I;16L", "I;16B", "I;16N") else "RGB"
        elif format == "PNG":
            target = png_mode
        elif format == "GIF" and colors is not None:
            target = "P"
        elif format == "WEBP" and frame.mode == "RGB" and frame._control("transparency") is None:
            target = "RGB"
        else:
            target = "RGBA"
        if frame.bit_depth != 8 and format != "PNG" and frame.mode not in ("I", "I;16", "I;16L", "I;16B", "I;16N"):
            raise UnsupportedCodecError("high-bit-depth images require explicit conversion for this format", format=format, operation="encode")
        if frame.mode != target:
            frame = frame.convert(target)
        if format == "PNG" and png_depth == 16 and frame.bit_depth != png_depth:
            frame = frame.convert(target, bit_depth=png_depth)
        prepared.append(frame)
    regions = None
    choose_disposal = optimize and not {"disposal", "blend"} & controls.keys()
    if format == "PNG":
        duration_known = "duration" in controls or any(frame._control("duration") is not None for frame in frames)
        prepared, durations, disposals, blends, regions = _png_regions(prepared, durations, disposals, blends, default_image, duration_known, optimize=optimize, choose_disposal=choose_disposal)
        if png_mode == "P" and png_palette is not None:
            prepared[0] = prepared[0].copy()
            prepared[0].putpalette(png_palette)
            transparency = frames[0]._control("transparency")
            if isinstance(transparency, int):
                prepared[0]._native.set_palette_alpha(index=transparency)
            elif isinstance(transparency, bytes):
                prepared[0]._native.set_palette_alpha(alpha=transparency)
    output = None if fp is None or hasattr(fp, "write") else os.fspath(cast("FilePath", fp))
    encoded = _encode_sequence(
        [frame._native for frame in prepared],
        format,
        durations,
        disposals,
        blends,
        loop,
        default_image,
        values["quality"],
        values["compress_level"],
        values["lossless"],
        regions,
        values.get("pdf_dpi", 72.0),
        output=output,
        metadata_exif=metadata[0],
        metadata_xmp=metadata[1],
        icc_profile=metadata[2],
        metadata_chunks=metadata[3],
        optimize_frames=optimize,
        choose_disposal=choose_disposal,
    )
    if encoded is None:
        return b""
    if fp is None:
        return encoded
    write_bytes(fp, encoded)
    return encoded
