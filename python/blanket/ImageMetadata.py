"""Metadata editing, physical units, previews, and auxiliary images."""

from __future__ import annotations

__lazy_modules__ = {"io", "collections.abc", "math", "pathlib", "os"}

import math
import os
import struct
from collections.abc import Mapping
from dataclasses import dataclass
from io import BytesIO
from operator import index
from pathlib import Path
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from collections.abc import Iterable
    from typing import BinaryIO, Literal

from . import Image
from ._blanket import _container_auxiliary, _container_previews, _get_c2pa, _get_geometry, _get_iptc, _inspect, _read_xmp_sidecar, _rewrite_iptc, _rewrite_metadata, _write_xmp_sidecar
from ._capture import GPS, get_capture_time, get_gps, set_capture_time, set_gps
from ._exif import _PROFILE_KEYS, _PngText, exif_source, read_metadata, tiff_header
from ._ifd import Exif
from ._io import read_bytes, write_bytes
from ._metadata_policy import MetadataPolicy
from ._resolution import Resolution, parse_resolution
from .errors import CorruptImageError
from .PngImagePlugin import PngInfo

__all__ = [
    "GPS",
    "AuxiliaryImage",
    "C2PAAssertion",
    "C2PAManifest",
    "C2PASigner",
    "ContentCredentials",
    "EmbeddedPreview",
    "GeoTIFF",
    "ImageGeometry",
    "MetadataPolicy",
    "Resolution",
    "get_auxiliary_images",
    "get_c2pa",
    "get_capture_time",
    "get_geometry",
    "get_geotiff",
    "get_gps",
    "get_iptc",
    "get_previews",
    "get_resolution",
    "read_xmp_sidecar",
    "rewrite",
    "rewrite_iptc",
    "set_capture_time",
    "set_gps",
    "write_xmp_sidecar",
]

type _File = str | bytes | os.PathLike[str] | os.PathLike[bytes] | BinaryIO
type _Bytes = bytes | bytearray | memoryview
_TEXT_ALIASES = {"XML:com.adobe.xmp", "Raw profile type exif"}
_GEO_TAGS = frozenset({33550, 33922, 34264, 34735, 34736, 34737})
_GEO_MODEL_TAGS = frozenset({33550, 33922, 34264})


@dataclass(frozen=True, slots=True)
class GeoTIFF:
    """
    Read-only model tags and horizontal CRS identification for a TIFF page.

    Attributes:
        pixel_scale: The three model-space scale values for the raster axes.
        tie_points: A tuple of `(i, j, k, x, y, z)` records mapping raster
            coordinates to corresponding model coordinates in file order.
        model_transformation: The model transformation as 16 row-major values.
        crs_name: The projected or geographic CRS citation from the file,
            with the general GeoTIFF citation as a fallback.
        epsg_code: The numeric EPSG identifier for the horizontal CRS.

    Each field is None when its metadata is absent.

    """

    pixel_scale: tuple[float, float, float] | None
    tie_points: tuple[tuple[float, ...], ...] | None
    model_transformation: tuple[float, ...] | None
    crs_name: str | None
    epsg_code: int | None


def _geotiff_record(tags: dict[int, object], types: dict[int, int]) -> GeoTIFF:
    def doubles(tag: int, length: int, *, multiple: bool = False) -> tuple[float, ...] | None:
        if tag not in tags:
            return None
        values = tags[tag]
        if types[tag] != 12 or not isinstance(values, tuple):
            raise ValueError(f"invalid GeoTIFF DOUBLE tag {tag}")
        if len(values) % length if multiple else len(values) != length:
            raise ValueError(f"invalid GeoTIFF values for tag {tag}")
        return cast("tuple[float, ...]", values)

    scale = doubles(33550, 3)
    ties = doubles(33922, 6, multiple=True)
    matrix = doubles(34264, 16)
    name = None
    epsg = None
    if 34735 in tags:
        keys = tags[34735]
        if types[34735] != 3 or not isinstance(keys, tuple) or len(keys) < 4:
            raise ValueError("invalid GeoTIFF key directory")
        version, revision, minor, count = keys[:4]
        end = 4 + 4 * count
        if (version, revision) != (1, 1) or minor not in (0, 1) or end > len(keys):
            raise ValueError("invalid GeoTIFF key directory header")
        ascii_values = tags.get(34737)
        doubles_values = tags.get(34736)
        entries: dict[int, int | str] = {}
        seen = set()
        for key, location, size, start in zip(keys[4:end:4], keys[5:end:4], keys[6:end:4], keys[7:end:4], strict=True):
            if key in seen or size == 0:
                raise ValueError("duplicate or empty GeoTIFF key")
            seen.add(key)
            if location == 0 and size == 1:
                entries[key] = start
            elif location == 34735 and start >= end and start + size <= len(keys):
                if size == 1:
                    entries[key] = keys[start]
            elif location == 34736 and types.get(location) == 12:
                length = len(doubles_values) if isinstance(doubles_values, tuple) else 1
                if start + size > length:
                    raise ValueError("GeoTIFF DOUBLE key exceeds its tag")
            elif location == 34737 and types.get(location) == 2 and isinstance(ascii_values, str) and start + size <= len(ascii_values):
                entries[key] = ascii_values[start : start + size].rstrip("|\0 ").strip()
            else:
                raise ValueError("invalid GeoTIFF key location or count")

        projected = entries.get(1024) == 1 or (1024 not in entries and 3072 in entries)
        code = entries.get(3072 if projected else 2048)
        epsg = code if isinstance(code, int) and 1024 <= code < 32767 else None
        for key in (3073 if projected else 2049, 1026):
            citation = entries.get(key)
            if isinstance(citation, str) and citation:
                name = citation
                break
    return GeoTIFF(cast("tuple[float, float, float] | None", scale), tuple(ties[i : i + 6] for i in range(0, len(ties), 6)) if ties is not None else None, matrix, name, epsg)


def get_geotiff(fp: _File, *, page: int = 0) -> GeoTIFF | None:
    """
    Read georeferencing tags from a page of a classic TIFF or BigTIFF.

    Read the selected directory without decoding the raster. Keep the
    original model coordinates and derive the CRS name from stored citations.

    Args:
        fp: TIFF filename, path-like object, or binary stream. Seekable
            streams are read from the start and restored to their original position.
        page: Zero-based index in the top-level TIFF directory chain.

    Returns:
        A `GeoTIFF` record with any pixel scale, tie points, model
        transformation, and CRS identifiers found on the page. Returns
        None when the page contains no GeoTIFF tags.

    Raises:
        IndexError: The page index is negative or out of range.
        UnidentifiedImageError: The input lacks a TIFF signature.
        CorruptImageError: The TIFF header, directory, or GeoTIFF tags
            are malformed or truncated.

    Examples:
        ```python
        from blanket import ImageMetadata

        geo = ImageMetadata.get_geotiff("survey.tif")
        if geo is not None:
            print(geo.epsg_code, geo.pixel_scale)
        ```

    """
    page = index(page)
    if page < 0:
        raise IndexError("TIFF page out of range")
    data = read_bytes(fp, restore_position=True)
    header = tiff_header(data)
    if header is None:
        if data.startswith((b"II*\0", b"MM\0*", b"II+\0", b"MM\0+")):
            raise CorruptImageError("invalid TIFF header", format="TIFF", operation="inspect")
        raise Image.UnidentifiedImageError("expected a TIFF file")
    endian, big, offset = header
    exif = Exif()
    exif.endian, exif.bigtiff, exif._raw = endian, big, data
    visited = set()
    try:
        for current in range(page + 1):
            if offset == 0:
                raise IndexError("TIFF page out of range")
            if offset in visited:
                raise ValueError("cyclic TIFF directory chain")
            visited.add(offset)
            tags, offset = exif._read_ifd(offset, 0, tags=_GEO_TAGS if current == page else frozenset(), finite_doubles=_GEO_MODEL_TAGS)
        return _geotiff_record(tags, exif._types[0]) if tags else None
    except (ValueError, struct.error) as error:
        raise CorruptImageError(str(error), format="TIFF", operation="inspect") from error


class _Unchanged:
    """Sentinel indicating an unchanged metadata category in rewrite()."""


_UNCHANGED = _Unchanged()


def _load(fp: _File) -> tuple[bytes, str, dict[object, object]]:
    """Inspect input bytes to determine format and read container metadata."""
    data = read_bytes(fp, restore_position=True)
    format, _, _, _ = _inspect(data, None)
    info = read_metadata(data, "HEIF" if format == "AVIF" else format)
    if "exif" not in info:
        raw_exif = exif_source(info)
        if isinstance(raw_exif, bytes):
            info["exif"] = raw_exif
    return data, format, info


def _bytes(value: object, name: str) -> bytes:
    """Validate and convert metadata values to raw bytes."""
    if value is None:
        return b""
    if name == "exif" and isinstance(value, Exif):
        return value.tobytes()
    if name == "xmp" and isinstance(value, str):
        return value.encode("utf-8")
    if not isinstance(value, (bytes, bytearray, memoryview)):
        alternatives = {"xmp": ", text, or None", "exif": ", an Exif object, or None"}.get(name, " or None")
        raise TypeError(f"{name} must be bytes{alternatives}")
    return bytes(value)


def _text(info: Mapping[object, object]) -> list[tuple[bytes, bytes, bool]]:
    """Convert text metadata mapping to PNG ancillary text chunks."""
    png = PngInfo()
    for key, value in info.items():
        if isinstance(key, str) and isinstance(value, str) and key not in _TEXT_ALIASES:
            png.add_text(key, value)
    return png.chunks


def _dpi(value: object) -> tuple[float, float] | None:
    """Validate and normalize a pair of positive finite numbers for DPI."""
    if value is None:
        return None
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        raise TypeError("dpi must contain two positive finite numbers or be None")
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in value):
        raise TypeError("dpi must contain two positive finite numbers")
    result = float(value[0]), float(value[1])
    if any(not math.isfinite(v) or v <= 0 for v in result):
        raise ValueError("dpi must contain two positive finite numbers")
    return result


def rewrite(
    fp: _File,
    output: _File | None = None,
    *,
    exif: Exif | _Bytes | _Unchanged | None = _UNCHANGED,
    xmp: str | _Bytes | _Unchanged | None = _UNCHANGED,
    icc_profile: _Bytes | _Unchanged | None = _UNCHANGED,
    text: Mapping[str, str] | _Unchanged | None = _UNCHANGED,
    dpi: tuple[float, float] | _Unchanged | None = _UNCHANGED,
    policy: MetadataPolicy | None = None,
) -> bytes:
    """
    Rewrite JPEG, PNG/APNG, WebP, or JPEG XL metadata without decoding pixels.

    Omitted categories are preserved; None removes a category. text replaces
    PNG text (XMP remains separate). dpi synchronizes EXIF and JPEG/PNG density;
    None removes physical density. Policy filtering applies after explicit edits.
    JPEG XL ICC changes require re-encoding and are rejected. TIFF/HEIF/AVIF
    rewrites are unsupported. Unknown ancillary data is retained.

    Reads paths or streams, restoring seekable source positions. Returns encoded
    bytes and optionally writes them to a path or stream after all edits succeed.
    Input bytes denote a path; wrap encoded bytes in BytesIO.

    Args:
        fp: Source path or binary stream.
        output: Optional destination path or stream (distinct from the input stream).
        exif: Replacement EXIF bytes or Exif object, or None to remove.
        xmp: Replacement XMP bytes/text, or None to remove.
        icc_profile: Replacement profile, or None to remove.
        text: Replacement PNG text mapping, or None to remove text.
        dpi: Physical resolution in dots per inch, or None to remove.
        policy: Optional retention policy, applied after explicit replacements.

    Returns:
        The rewritten encoded bytes. ``output`` receives the same bytes when it is set.

    Raises:
        TypeError: A replacement value has the wrong type.
        ValueError: The format or a replacement is unsupported, or the streams are not distinct.

    Examples:
        ```python
        from blanket import ImageMetadata

        ImageMetadata.rewrite("photo.jpg", "public.jpg", policy=ImageMetadata.MetadataPolicy(location=False))
        ```

    """
    if policy is not None and not isinstance(policy, MetadataPolicy):
        raise TypeError("policy must be a MetadataPolicy or None")
    if output is fp and hasattr(fp, "read"):
        raise ValueError("input and output streams must be distinct")
    data, format, info = _load(fp)
    original_icc = info.get("icc_profile")
    if format not in ("JPEG", "PNG", "WEBP", "JXL"):
        raise ValueError(f"metadata-only rewriting is not supported for {format}")
    if not isinstance(text, _Unchanged) and format != "PNG":
        raise ValueError("text replacement is supported only for PNG")
    edits = {"exif": exif, "xmp": xmp, "icc_profile": icc_profile}
    for key, value in edits.items():
        if not isinstance(value, _Unchanged):
            info[key] = _bytes(value, key)
    replace_text = not isinstance(text, _Unchanged)
    if replace_text:
        info = {k: v for k, v in info.items() if not (isinstance(v, str) and k not in _TEXT_ALIASES)}
        if text is not None:
            if not isinstance(text, Mapping) or any(not isinstance(k, str) or not isinstance(v, str) or k in _TEXT_ALIASES | {"xmp", "exif", "icc_profile"} for k, v in text.items()):
                raise TypeError("text must map PNG keywords to strings; EXIF and XMP use separate arguments")
            info.update(text)
    new_dpi = None
    remove_resolution = False
    if not isinstance(dpi, _Unchanged):
        new_dpi = _dpi(dpi)
        remove_resolution = dpi is None
        values = Exif()
        raw = info.get("exif")
        if isinstance(raw, bytes) and raw:
            values.load(raw)
        if new_dpi is None:
            for tag in (282, 283, 296):
                values.pop(tag, None)
        else:
            if format in ("WEBP", "JXL") and policy is not None and (not policy.exif or (policy.exif_tags is not None and not {282, 283} <= policy.exif_tags)):
                raise ValueError(f"{format} DPI requires retaining EXIF XResolution and YResolution")
            values[282], values[283], values[296] = new_dpi[0], new_dpi[1], 2
        info["exif"] = values.tobytes() if values or values.thumbnail is not None else b""
    if policy is not None:
        info = policy.apply(info)
    exif_changed = not isinstance(exif, _Unchanged) or not isinstance(dpi, _Unchanged) or (policy is not None and (not policy.exif or not policy.location or not policy.previews or policy.exif_tags is not None))
    xmp_changed = not isinstance(xmp, _Unchanged) or (policy is not None and (not policy.xmp or not policy.location or policy.xmp_fields is not None))
    icc_changed = not isinstance(icc_profile, _Unchanged) or (policy is not None and not policy.icc_profile)
    if policy is not None:
        if format == "JPEG":
            replace_text = not policy._keep_jpeg_comments
        elif format == "PNG":
            replace_text |= not policy.text or not policy.location or policy.text_keys is not None
    chunks = _text(info) if replace_text else None
    if format == "PNG":
        for key in _PROFILE_KEYS:
            if isinstance(info.get(key), _PngText):
                del info[key]
    exif_value = _bytes(info.get("exif"), "exif") if exif_changed else None
    xmp_value = _bytes(info.get("xmp", info.get("XML:com.adobe.xmp")), "xmp") if xmp_changed else None
    icc_value = _bytes(info.get("icc_profile"), "icc_profile") if icc_changed else None
    if format == "JXL" and icc_changed and icc_value == original_icc:
        icc_value = None
    encoded = _rewrite_metadata(data, format, exif_value, xmp_value, icc_value, chunks, new_dpi, remove_resolution)
    if output is not None:
        write_bytes(output, encoded)
    return encoded


def get_resolution(fp: _File, *, conflict: Literal["container", "exif", "error"] = "container") -> Resolution:
    """
    Normalize JPEG JFIF, PNG pHYs, BMP, and EXIF/TIFF physical units.

    DPI always means samples per inch; cm densities multiply by 2.54 and
    meter densities by 0.0254. Pixel aspect is physical pixel width/height
    (vertical density divided by horizontal density). Unitless densities supply
    aspect only. Physical densities take priority over unitless densities.
    Conflicts beyond 0.1 percent prefer container or EXIF, or raise on 'error'.
    Missing/invalid densities return dpi None and square pixels.

    Args:
        fp: Source path or binary stream.
        conflict: Conflict rule: container, exif, or error.

    Returns:
        Physical resolution and pixel aspect. Missing density uses square pixels.

    Raises:
        ValueError: ``conflict`` is ``"error"`` and the densities disagree.

    Examples:
        ```python
        from blanket import ImageMetadata

        resolution = ImageMetadata.get_resolution("photo.jpg")
        print(resolution.dpi, resolution.pixel_aspect)
        ```

    """
    data, format, info = _load(fp)
    return parse_resolution(data, format, info, conflict)


def get_iptc(fp: _File) -> tuple[tuple[int, int, bytes], ...]:
    """
    Read ordered (record, dataset, bytes) IIM fields in JPEG or classic TIFF.

    Repeated datasets and character-set declarations retain their original bytes.
    Missing records return an empty tuple. Malformed records raise ValueError.
    TIFF reads the first page. Seekable input positions are restored.

    Args:
        fp: JPEG or classic TIFF path or binary stream.

    Returns:
        Ordered ``(record, dataset, bytes)`` fields. Missing records return an empty tuple.

    Raises:
        ValueError: An IPTC record is malformed.

    Examples:
        ```python
        from blanket import ImageMetadata

        fields = ImageMetadata.get_iptc("press-photo.jpg")
        ```

    """
    data = read_bytes(fp, restore_position=True)
    return tuple(_get_iptc(data))


def rewrite_iptc(fp: _File, datasets: Iterable[tuple[int, int, bytes]], output: _File | None = None) -> bytes:
    """
    Replace an existing JPEG APP13 or first-page TIFF IPTC IIM record.

    Return encoded bytes and optionally write output after validation. An empty
    iterable clears the record. A missing record raises ValueError. JPEG retains
    other Photoshop resources and compressed scans; TIFF retains all directories
    and pixel offsets. TIFF appends larger values; old bytes may remain in the
    file. This is an edit, not a privacy wipe. BigTIFF is unsupported.

    Args:
        fp: JPEG or classic TIFF path or binary stream.
        datasets: Replacement ``(record, dataset, bytes)`` fields. An empty iterable clears the record.
        output: Optional destination path or stream, distinct from ``fp`` when ``fp`` is a stream.

    Returns:
        The rewritten encoded bytes.

    Raises:
        TypeError: A dataset value is not bytes.
        ValueError: A record is missing or invalid, or the streams are not distinct.

    Examples:
        ```python
        from blanket import ImageMetadata

        # The source JPEG already contains an IPTC record.
        ImageMetadata.rewrite_iptc("press-photo.jpg", [(2, 120, b"Updated caption")], "captioned.jpg")
        ```

    """
    if output is fp and hasattr(fp, "read"):
        raise ValueError("input and output streams must be distinct")
    fields = list(datasets)
    for record, dataset, value in fields:
        if isinstance(record, bool) or not isinstance(record, int) or isinstance(dataset, bool) or not isinstance(dataset, int) or not (0 <= record <= 255 and 0 <= dataset <= 255):
            raise ValueError("IPTC record and dataset numbers must be bytes")
        if not isinstance(value, bytes):
            raise TypeError("IPTC dataset values must be bytes")
    data = read_bytes(fp, restore_position=True)
    encoded = _rewrite_iptc(data, fields)
    if output is not None:
        write_bytes(output, encoded)
    return encoded


def _sidecar_packet(raw: bytes, policy: MetadataPolicy | None) -> bytes | None:
    """Apply the embedded XMP retention rules to a sidecar packet."""
    if policy is not None and not isinstance(policy, MetadataPolicy):
        raise TypeError("policy must be a MetadataPolicy or None")
    info: dict[object, object] = {"xmp": raw}
    value = (policy.apply(info) if policy is not None else info).get("xmp")
    return value if isinstance(value, bytes) and value else None


def read_xmp_sidecar(fp: str | bytes | os.PathLike[str] | os.PathLike[bytes], *, policy: MetadataPolicy | None = None) -> bytes | None:
    """
    Read the sibling .xmp packet with the embedded XMP policy rules.

    Missing, empty, or policy-discarded packets return None. Other filesystem
    errors propagate. Unfiltered packets retain their bytes; no embedded packet
    is merged or changed. The image itself need not exist.

    Args:
        fp: Image path whose sibling ``.xmp`` file is read. The image itself need not exist.
        policy: Optional retention policy. None returns the packet unchanged.

    Returns:
        The sidecar packet, or None when it is missing, empty, or discarded.

    Raises:
        TypeError: ``policy`` is not a ``MetadataPolicy``.
        OSError: The sidecar exists but cannot be read.

    Examples:
        ```python
        from blanket import ImageMetadata

        packet = ImageMetadata.read_xmp_sidecar("photo.jpg")
        ```

    """
    if policy is not None and not isinstance(policy, MetadataPolicy):
        raise TypeError("policy must be a MetadataPolicy or None")
    raw = _read_xmp_sidecar(os.fsdecode(fp))
    if raw is None:
        return None
    return _sidecar_packet(raw, policy)


def write_xmp_sidecar(fp: str | bytes | os.PathLike[str] | os.PathLike[bytes], xmp: str | _Bytes | None, *, policy: MetadataPolicy | None = None) -> Path:
    """
    Write the sibling .xmp using the same policy as embedded XMP.

    None, empty, and policy-discarded packets write an empty file, preventing an
    older packet from surviving. Returns the sidecar path. No image is opened.

    Args:
        fp: Image path whose sibling ``.xmp`` file is written.
        xmp: Replacement packet, or None to clear it.
        policy: Optional retention policy applied before writing.

    Returns:
        The sidecar path.

    Raises:
        TypeError: ``policy`` or ``xmp`` has the wrong type.

    Examples:
        ```python
        from blanket import ImageMetadata

        packet = ImageMetadata.read_xmp_sidecar("original.jpg")
        if packet is not None:
            ImageMetadata.write_xmp_sidecar("copy.jpg", packet)
        ```

    """
    raw = _sidecar_packet(_bytes(xmp, "xmp"), policy)
    return Path(_write_xmp_sidecar(os.fsdecode(fp), raw or b""))


@dataclass(frozen=True, slots=True)
class C2PASigner:
    """COSE algorithm identifier and DER certificate chain, with the signer first."""

    algorithm: int | None
    certificate_chain: tuple[bytes, ...]


@dataclass(frozen=True, slots=True)
class C2PAAssertion:
    """A JUMBF label, 16-byte type UUID, and ordered (FourCC, payload) pairs."""

    label: str
    content_type: bytes
    contents: tuple[tuple[bytes, bytes], ...]


@dataclass(frozen=True, slots=True)
class C2PAManifest:
    """
    A standard, update, timestamp, or compressed manifest.

    Compressed manifests expose their Brotli payload in ``compressed``.
    """

    label: str
    kind: str
    signer: C2PASigner | None
    assertions: tuple[C2PAAssertion, ...]
    compressed: bytes | None


@dataclass(frozen=True, slots=True)
class ContentCredentials:
    """The active manifest label and embedded manifests in store order."""

    active_manifest: str
    manifests: tuple[C2PAManifest, ...]


def get_c2pa(fp: _File) -> ContentCredentials | None:
    """
    Inspect embedded Content Credentials in JPEG, PNG, WebP, HEIF, or AVIF.

    Reads paths or binary streams and restores seekable stream positions.
    Returns None when no embedded store is present. The report contains
    unverified metadata, with assertion payloads in their original encodings.
    Compressed manifests expose their original Brotli bytes. Each store is
    limited to 64 MiB.

    Raises:
        OSError: The source cannot be read or identified.
        ValueError: The format is unsupported or a container or credential structure is malformed.

    Examples:
        ```python
        from blanket import ImageMetadata

        credentials = ImageMetadata.get_c2pa("photo.jpg")
        ```

    """
    report = _get_c2pa(read_bytes(fp, restore_position=True))
    if report is None:
        return None
    active, manifests = report
    return ContentCredentials(
        active,
        tuple(
            C2PAManifest(label, kind, C2PASigner(signer[0], tuple(signer[1])) if signer is not None else None, tuple(C2PAAssertion(name, uuid, tuple(contents)) for name, uuid, contents in assertions), compressed)
            for label, kind, signer, assertions, compressed in manifests
        ),
    )


def get_geometry(fp: _File) -> ImageGeometry:
    """
    Report unapplied JPEG/TIFF/HEIF aperture and physical pixel aspect.

    JPEG/TIFF use EXIF DefaultCropOrigin/DefaultCropSize and ActiveArea, with
    density-based aspect. HEIF/AVIF use only primary-item clap/pasp properties.
    Missing aperture returns None and missing aspect defaults to square pixels.
    Coordinates precede orientation, crop, and resize; no pixels are decoded.
    Malformed aperture fields raise ValueError. TIFF reads the first page.

    Args:
        fp: JPEG, TIFF, HEIF, or AVIF path or binary stream.

    Returns:
        The unapplied aperture and pixel aspect.

    Raises:
        ValueError: An aperture field is malformed.

    Examples:
        ```python
        from blanket import ImageMetadata

        geometry = ImageMetadata.get_geometry("scan.tiff")
        ```

    """
    data = read_bytes(fp, restore_position=True)
    format, _, _, _ = _inspect(data, None)
    aperture, native_aspect, source = _get_geometry(data, format)
    return ImageGeometry(aperture, native_aspect if native_aspect is not None else 1.0, source)


@dataclass(frozen=True)
class ImageGeometry:
    """
    Unapplied aperture and physical pixel width/height ratio.

    clean_aperture is (left, top, right, bottom) in stored-pixel coordinates, or
    None when absent. pixel_aspect defaults to 1.0. source identifies aperture
    metadata. Orientation, rotation, crop, and resize are never applied.
    """

    clean_aperture: tuple[float, float, float, float] | None = None
    pixel_aspect: float = 1.0
    source: str | None = None


@dataclass(frozen=True)
class EmbeddedPreview:
    """
    Independent encoded preview bytes with their format, size, and origin.

    HEIF/AVIF thumbnails are decoded independently and returned as lossless PNG;
    other previews retain their encoded bytes. WMF previews have no parsed size.
    """

    data: bytes
    format: str
    size: tuple[int, int] | None
    source: str

    def open(self) -> Image.Image:
        """
        Decode this preview as an independent image.

        Returns:
            A new image. The preview bytes are not changed.

        Examples:
            ```python
            from blanket import ImageMetadata

            previews = ImageMetadata.get_previews("photo.jpg")
            if previews:
                image = previews[0].open()
            ```

        """
        return Image.open(BytesIO(self.data))


@dataclass(frozen=True, slots=True)
class AuxiliaryImage:
    """An independently decoded image and its role in the source container.

    `kind` is `alpha`, `depth`, `gain_map`, `stereo_left`, `stereo_right`,
    `stereo` (JPEG MPF), or `other` for an auxiliary with an unspecified role.
    `item_id` is the HEIF/AVIF item ID or the one-based JPEG MP entry number.
    `group_id` associates the left and right members of a HEIF/AVIF stereo pair.
    """

    kind: str
    image: Image.Image
    item_id: int
    group_id: int | None = None


def get_auxiliary_images(fp: _File) -> tuple[AuxiliaryImage, ...]:
    """Decode auxiliary images from a HEIF, AVIF, or JPEG MPF file.

    Returns independent images at their decoded size and sample depth.
    HEIF and AVIF return auxiliary items attached to the primary image,
    its associated tone-map gain image, and explicitly grouped stereo views.
    JPEG MPF returns secondary pictures and a first image explicitly tagged
    as stereoscopic, in index order. MP thumbnails are excluded.
    Other formats and files without auxiliaries return an empty tuple.

    Args:
        fp: Source path or binary stream. Seekable streams retain their position.

    Raises:
        OSError: An auxiliary image could not be decoded.
        ValueError: Referenced container metadata is malformed.
    """
    data = read_bytes(fp, restore_position=True)
    format, _, _, _ = _inspect(data, None)
    return tuple(AuxiliaryImage(kind, Image.Image(image), item_id, group_id) for kind, item_id, group_id, image in _container_auxiliary(data, format))


def get_previews(fp: _File) -> tuple[EmbeddedPreview, ...]:
    """
    Extract EXIF JPEG thumbnails, HEIF/AVIF thumbnails, and EPS previews.

    Primary image pixels are never decoded. Only HEIF/AVIF thumbnail pixels are
    decoded, under the per-image and cumulative pixel budgets. Missing previews
    return an empty tuple. Malformed referenced previews raise an error.

    Args:
        fp: Source path or binary stream.

    Returns:
        Embedded previews. Missing previews return an empty tuple.

    Raises:
        ValueError: A referenced preview is malformed or exceeds a pixel budget.

    Examples:
        ```python
        from blanket import ImageMetadata

        for preview in ImageMetadata.get_previews("photo.jpg"):
            print(preview.source, preview.size)
        ```

    """
    data, format, info = _load(fp)
    result = []
    raw = info.get("exif")
    if isinstance(raw, bytes) and raw:
        exif = Exif()
        exif.load(raw)
        if exif.thumbnail:
            header = Image.inspect(BytesIO(exif.thumbnail))
            result.append(EmbeddedPreview(exif.thumbnail, header.format, header.size, "exif"))
        elif exif.get_ifd(1).get(514):
            raise ValueError("invalid EXIF thumbnail bounds")
    for name, encoded in _container_previews(data, format):
        size = None if name == "WMF" else Image.inspect(BytesIO(encoded)).size
        result.append(EmbeddedPreview(encoded, name, size, "container"))
    return tuple(result)
