from __future__ import annotations

import math
import struct
from io import BytesIO

import pytest
from PIL import Image as PillowImage

from blanket import Image, ImageFilter, ImageMetadata, ImageOps, ImageScientific, ImageStat, features
from blanket.errors import CorruptImageError, UnsupportedCodecError


def _tiff(endian: str, big: bool, tags: list[tuple[int, int, tuple[int | float, ...] | bytes]]) -> bytes:
    order = b"II" if endian == "<" else b"MM"
    offset_type, count_type = ("Q", "Q") if big else ("I", "H")
    slot = struct.calcsize(offset_type)
    header_size = 16 if big else 8
    header = order + (struct.pack(endian + "HHHQ", 43, 8, 0, header_size) if big else struct.pack(endian + "HI", 42, header_size))
    blank_page = struct.pack(endian + count_type + offset_type, 0, header_size + struct.calcsize(endian + count_type + offset_type))
    start = len(header + blank_page)
    payload_offset = start + struct.calcsize(endian + count_type + offset_type) + len(tags) * struct.calcsize(endian + "HH" + offset_type * 2)
    entries = bytearray()
    payload = bytearray()
    for tag, kind, values in sorted(tags):
        value = values if isinstance(values, bytes) else struct.pack(endian + {3: "H", 12: "d"}[kind] * len(values), *values)
        entries.extend(struct.pack(endian + "HH" + offset_type, tag, kind, len(values)))
        if len(value) <= slot:
            entries.extend(value.ljust(slot, b"\0"))
        else:
            entries.extend(struct.pack(endian + offset_type, payload_offset + len(payload)))
            payload.extend(value)
    return header + blank_page + struct.pack(endian + count_type, len(tags)) + entries + bytes(slot) + payload


@pytest.mark.parametrize("endian", ["<", ">"])
@pytest.mark.parametrize("big", [False, True])
def test_geotiff_pages_and_citations(endian: str, big: bool) -> None:
    citation = b"WGS 84 / UTM zone 10N|"
    tags = [(33550, 12, (30.0, 30.0, 0.0)), (33922, 12, (0, 0, 0, 10, 20, 0, 5, 5, 0, 160, -130, 0)), (34735, 3, (1, 1, 1, 4, 1024, 0, 1, 1, 2048, 0, 1, 4326, 3072, 0, 1, 32610, 3073, 34737, len(citation), 0)), (34737, 2, citation + b"\0")]
    stream = BytesIO(_tiff(endian, big, tags))
    stream.seek(3)
    assert ImageMetadata.get_geotiff(stream) is None
    assert ImageMetadata.get_geotiff(stream, page=1) == ImageMetadata.GeoTIFF((30.0, 30.0, 0.0), ((0, 0, 0, 10, 20, 0), (5, 5, 0, 160, -130, 0)), None, "WGS 84 / UTM zone 10N", 32610)
    assert stream.tell() == 3
    with pytest.raises(IndexError):
        ImageMetadata.get_geotiff(stream, page=2)
    with pytest.raises(CorruptImageError):
        ImageMetadata.get_geotiff(BytesIO(stream.getvalue()[:-2]), page=1)


def test_geotiff_code_and_transform_without_citation() -> None:
    matrix = (30, 0, 0, 150, 0, -30, 0, 60, 0, 0, 1, 0, 0, 0, 0, 1)
    tags = [(34264, 12, matrix), (34735, 3, (1, 1, 0, 2, 1024, 0, 1, 2, 2048, 0, 1, 4326))]
    assert ImageMetadata.get_geotiff(BytesIO(_tiff("<", False, tags)), page=1) == ImageMetadata.GeoTIFF(None, None, matrix, None, 4326)


@pytest.mark.parametrize("endian", ["<", ">"])
def test_geotiff_large_tie_point_tag_checks_vector_and_tail(endian: str) -> None:
    points = tuple(float(i) for i in range(42))
    data = _tiff(endian, False, [(33922, 12, points)])
    metadata = ImageMetadata.get_geotiff(BytesIO(data), page=1)
    assert metadata is not None
    assert metadata.tie_points == tuple(points[i : i + 6] for i in range(0, 42, 6))
    for invalid in (5, 41):
        values = (*points[:invalid], math.inf, *points[invalid + 1 :])
        with pytest.raises(CorruptImageError, match="DOUBLE"):
            ImageMetadata.get_geotiff(BytesIO(_tiff(endian, False, [(33922, 12, values)])), page=1)


def _hdu(payload: bytes = b"", **values: str | int) -> bytes:
    cards = [f"{key:<8}= {value:>20}".encode().ljust(80) for key, value in values.items()]
    header = b"".join([*cards, b"END".ljust(80)])
    return header.ljust((len(header) + 2879) // 2880 * 2880) + payload.ljust((len(payload) + 2879) // 2880 * 2880, b"\0")


def test_fits_cube_and_extension_after_table() -> None:
    cube = _hdu(bytes(range(16)), SIMPLE="T", BITPIX=8, NAXIS=4, NAXIS1=2, NAXIS2=2, NAXIS3=2, NAXIS4=2)
    table = _hdu(b"123456789", XTENSION="'BINTABLE'", BITPIX=8, NAXIS=2, NAXIS1=3, NAXIS2=2, PCOUNT=3, GCOUNT=1)
    science = _hdu(struct.pack(">4h", -5, -32768, 1, 3), XTENSION="'IMAGE   '", BITPIX=16, NAXIS=2, NAXIS1=2, NAXIS2=2, PCOUNT=0, GCOUNT=1, EXTNAME="'SCI / CCD''A'", EXTVER=2, BSCALE="2.5D0", BZERO=1, BLANK=-32768)
    data = cube + table + science
    stream = BytesIO(data)
    stream.seek(7)
    assert ImageScientific.fits_hdus(stream) == [ImageScientific.FitsImageHDU(0, (2, 2, 2, 2), 8, None, None), ImageScientific.FitsImageHDU(2, (2, 2), 16, "SCI / CCD'A", 2)]
    assert stream.tell() == 7
    with Image.open(BytesIO(data)) as primary:
        assert primary.get_flattened_data() == (2, 3, 0, 1)
        assert primary.n_frames == 1
    assert ImageScientific.open_fits(stream, plane=3).get_flattened_data() == (14, 15, 12, 13)
    image = ImageScientific.open_fits(stream, hdu=2)
    assert image.mode == "F"
    assert image.get_flattened_data()[:3] == (3.5, 8.5, -11.5)
    assert math.isnan(float(image.getpixel((1, 1))))
    for hdu, plane in [(0, 4), (1, 0), (3, 0), (-1, 0)]:
        with pytest.raises(IndexError):
            ImageScientific.open_fits(stream, hdu=hdu, plane=plane)
    with pytest.raises(CorruptImageError):
        ImageScientific.fits_hdus(BytesIO(data[:-1]))


def test_fits_empty_primary_and_unsigned_offset() -> None:
    empty = _hdu(SIMPLE="T", BITPIX=8, NAXIS=0)
    science = _hdu(struct.pack(">3h", -32768, 0, 32767), XTENSION="'IMAGE'", BITPIX=16, NAXIS=1, NAXIS1=3, PCOUNT=0, GCOUNT=1, BZERO=32768)
    stream = BytesIO(empty + science)
    assert [record.index for record in ImageScientific.fits_hdus(stream)] == [1]
    result = ImageScientific.open_fits(stream, hdu=1)
    assert (result.mode, result.size, result.get_flattened_data()) == ("I;16", (3, 1), (0, 32768, 65535))


@pytest.mark.parametrize(("bits", "code", "values", "mode"), [(16, "h", (-32768, 32767), "I"), (64, "q", (-(2**40), 2**40), "F"), (-64, "d", (-0.25, math.inf), "F")])
def test_fits_signed_and_floating_samples(bits: int, code: str, values: tuple[int | float, ...], mode: str) -> None:
    values = values * 8 + values[:1]
    data = _hdu(struct.pack(">17" + code, *values), SIMPLE="T", BITPIX=bits, NAXIS=1, NAXIS1=17)
    image = ImageScientific.open_fits(BytesIO(data))
    assert (image.mode, image.get_flattened_data()) == (mode, values)


def _element(tag: tuple[int, int], vr: str, value: bytes | None, endian: str, *, implicit: bool = False) -> bytes:
    header = struct.pack(endian + "HH", *tag)
    length = 0xFFFFFFFF if value is None else len(value)
    if implicit or tag[0] == 0xFFFE:
        header += struct.pack(endian + "I", length)
    elif vr in {"OB", "OW", "SQ"}:
        header += vr.encode() + bytes(2) + struct.pack(endian + "I", length)
    else:
        header += vr.encode() + struct.pack(endian + "H", length)
    return header + (value or b"")


def _dicom(
    payload: bytes,
    *,
    syntax: str = "1.2.840.10008.1.2.1",
    size: tuple[int, int] = (3, 1),
    layout: tuple[int, int, int, int] = (8, 8, 7, 0),
    photometric: str = "MONOCHROME2",
    text: dict[int, tuple[str, str]] | None = None,
    fragments: bool = False,
    pixel_vr: str = "OB",
    undefined_sequence: bool = False,
) -> bytes:
    def even(value: bytes, fill: bytes = b" ") -> bytes:
        return value.ljust((len(value) + 1) & ~1, fill)

    endian = ">" if syntax == "1.2.840.10008.1.2.2" else "<"
    implicit = syntax == "1.2.840.10008.1.2"
    meta = _element((2, 16), "UI", even(syntax.encode(), b"\0"), "<")
    body = bytearray()
    if undefined_sequence:
        body.extend(_element((0x0008, 0x1111), "SQ", None, endian, implicit=implicit))
        body.extend(_element((0xFFFE, 0xE000), "", None, endian))
        body.extend(_element((0x0028, 0x0010), "US", struct.pack(endian + "H", 1000), endian, implicit=implicit))
        body.extend(_element((0xFFFE, 0xE00D), "", b"", endian))
        body.extend(_element((0xFFFE, 0xE0DD), "", b"", endian))
    fields = {2: 1, 0x10: size[1], 0x11: size[0], **dict(enumerate(layout, 0x100))}
    attributes = {tag: ("US", struct.pack(endian + "H", value)) for tag, value in fields.items()}
    attributes.update({tag: (vr, even(value.encode())) for tag, (vr, value) in {4: ("CS", photometric), **(text or {})}.items()})
    for tag, (vr, value) in sorted(attributes.items()):
        body.extend(_element((0x0028, tag), vr, value, endian, implicit=implicit))
    body.extend(_element((0x7FE0, 0x0010), pixel_vr, None if fragments else even(payload, b"\0"), endian, implicit=implicit))
    if fragments:
        body.extend(payload)
    return bytes(128) + b"DICM" + meta + body


@pytest.mark.parametrize("suffix", ["", ".1", ".2"])
def test_dicom_native_window_and_signed_bits(suffix: str) -> None:
    endian = ">" if suffix == ".2" else "<"
    pixels = struct.pack(endian + "3H", 0xFFE0, 0x000F, 0x0010) * 3
    text = {0x1050: ("DS", "10\\30"), 0x1051: ("DS", "9\\2"), 0x1052: ("DS", "10"), 0x1053: ("DS", "2")}
    data = _dicom(pixels, size=(9, 1), syntax=f"1.2.840.10008.1.2{suffix}", layout=(16, 12, 14, 1), text=text, pixel_vr="OW", undefined_sequence=True)
    header = Image.inspect(BytesIO(data))
    assert (header.format, header.size, header.mode, header.bit_depth) == ("DICOM", (9, 1), "L", 8)
    result = Image.open(BytesIO(b"\xff\xff" + data[2:]), formats=["DICOM"])
    assert result.n_frames == 1
    assert result.get_flattened_data() == (0, 207, 255) * 3
    explicit = ImageScientific.open_dicom(BytesIO(data), center=10, width=1, bit_depth=16)
    assert (explicit.mode, explicit.get_flattened_data()) == ("I;16", (0, 65535, 65535) * 3)
    with pytest.raises(Image.UnidentifiedImageError):
        Image.open(BytesIO(data), formats=["JPEG"])
    assert features.check("dicom")
    assert features.encoding_capabilities("DICOM") is None
    with pytest.raises(UnsupportedCodecError):
        result.save(BytesIO(), format="DICOM")


def test_dicom_big_endian_byte_word_swapping_and_inversion() -> None:
    samples = bytes([0, 128, 255] * 3 + [0])
    swapped = bytes(samples[i ^ 1] for i in range(len(samples)))
    data = _dicom(swapped, size=(9, 1), syntax="1.2.840.10008.1.2.2", pixel_vr="OW", photometric="MONOCHROME1")
    assert ImageScientific.open_dicom(BytesIO(data)).get_flattened_data() == (255, 127, 0) * 3
    constant = _dicom(bytes([7] * 3), photometric="MONOCHROME1")
    assert ImageScientific.open_dicom(BytesIO(constant)).get_flattened_data() == (255, 255, 255)


@pytest.mark.parametrize("depth", [8, 16])
def test_dicom_vector_and_tail_match_single_sample_windows(depth: int) -> None:
    pixels = bytes(range(0, 240, 13))
    for width in (1, 172, None):
        data = _dicom(pixels, size=(len(pixels), 1))
        actual = ImageScientific.open_dicom(BytesIO(data), center=100 if width else None, width=width, bit_depth=depth)
        if width is None:
            scaled = (pixel / pixels[-1] * ((1 << depth) - 1) for pixel in pixels)
            expected = tuple(int(value) + (value % 1 >= 0.5) for value in scaled)
        else:
            expected = tuple(ImageScientific.open_dicom(BytesIO(_dicom(bytes([pixel]), size=(1, 1))), center=100, width=width, bit_depth=depth).getpixel((0, 0)) for pixel in pixels)
        assert actual.get_flattened_data() == expected


@pytest.mark.parametrize(("function", "expected"), [("LINEAR_EXACT", (0, 128, 255)), ("SIGMOID", (30, 128, 225))])
def test_dicom_file_window_functions(function: str, expected: tuple[int, int, int]) -> None:
    text = {0x1050: ("DS", "25"), 0x1051: ("DS", "40"), 0x1056: ("CS", function)}
    data = BytesIO(_dicom(bytes([5, 25, 45]), text=text))
    assert Image.open(data).get_flattened_data() == expected
    assert ImageScientific.open_dicom(data, center=26, width=41).get_flattened_data() == (0, 124, 252)


def test_dicom_explicit_window_overrides_file_window() -> None:
    data = BytesIO(_dicom(bytes([0, 128, 255]), text={0x1050: ("DS", "x"), 0x1051: ("DS", "10")}))
    with pytest.raises(CorruptImageError, match="decimal"):
        Image.open(data)
    assert ImageScientific.open_dicom(data, center=128, width=256).get_flattened_data() == (0, 128, 255)


@pytest.mark.parametrize("offset_table", [b"", bytes(4)])
def test_dicom_fragmented_baseline_jpeg(offset_table: bytes) -> None:
    original = PillowImage.frombytes("L", (3, 1), bytes([0, 127, 255]))
    jpeg = BytesIO()
    original.save(jpeg, format="JPEG", quality=93)
    compressed = jpeg.getvalue()
    first = len(compressed) // 4 * 2
    fragments = [offset_table, compressed[:first], compressed[first:].ljust((len(compressed) + 1) // 2 * 2 - first, b"\0")]
    payload = b"".join(_element((0xFFFE, 0xE000), "", fragment, "<") for fragment in fragments) + _element((0xFFFE, 0xE0DD), "", b"", "<")
    text = {0x1050: ("DS", "128"), 0x1051: ("DS", "256")}
    data = _dicom(payload, syntax="1.2.840.10008.1.2.4.50", fragments=True, text=text)
    expected = PillowImage.open(jpeg).tobytes()
    assert Image.open(BytesIO(data)).tobytes() == expected
    assert ImageScientific.open_dicom(BytesIO(data), center=128, width=256).tobytes() == expected
    with pytest.raises(CorruptImageError):
        Image.open(BytesIO(data[:-1]))
    with pytest.raises(CorruptImageError, match="dimensions"):
        Image.open(BytesIO(_dicom(payload, syntax="1.2.840.10008.1.2.4.50", size=(2, 1), fragments=True)))


def test_dicom_errors_and_pixel_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(UnsupportedCodecError, match="transfer syntax"):
        Image.open(BytesIO(_dicom(bytes(3), syntax="1.2.840.10008.1.2.4.90")))
    with pytest.raises(UnsupportedCodecError, match="frame count"):
        Image.open(BytesIO(_dicom(bytes(3), text={8: ("IS", "2")})))
    with pytest.raises(CorruptImageError, match="length"):
        Image.open(BytesIO(_dicom(bytes(2))))
    data = BytesIO(_dicom(bytes(3)))
    with pytest.raises(ValueError, match="together"):
        ImageScientific.open_dicom(data, center=0)
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 1)
    with pytest.raises(Image.DecompressionBombError):
        Image.open(data)
    with pytest.raises(Image.DecompressionBombError):
        ImageScientific.open_dicom(data)
    with pytest.raises(Image.DecompressionBombError):
        ImageScientific.open_fits(BytesIO(_hdu(bytes(3), SIMPLE="T", BITPIX=8, NAXIS=1, NAXIS1=3)))


@pytest.mark.parametrize(("name", "low", "high"), [("viridis", (68, 1, 84), (253, 231, 37)), ("Magma", (0, 0, 4), (252, 253, 191)), ("Turbo", (48, 18, 59), (122, 4, 3)), ("RdBu", (103, 0, 31), (5, 48, 97))])
def test_scientific_colormap_endpoints(name: str, low: tuple[int, ...], high: tuple[int, ...]) -> None:
    source = Image.frombytes("F", (5, 1), struct.pack("<5f", -math.inf, 0.0, math.nan, 1.0, math.inf))
    mapped = ImageOps.colorize_scientific(source, name, vmin=0, vmax=1, nan_color=(1, 2, 3))
    assert mapped.get_flattened_data() == (low, low, (1, 2, 3), high, high)


@pytest.mark.parametrize(("mode", "code"), [("L", "B"), ("I", "<i"), ("I;16", "<H"), ("I;16B", ">H")])
def test_scientific_colormap_interpolates_scalar_modes(mode: str, code: str) -> None:
    image = Image.frombytes(mode, (1, 1), struct.pack(code, 1))
    color = ImageOps.colorize_scientific(image, "RdBu", vmin=0, vmax=2)
    assert color.getpixel((0, 0)) == (247, 247, 247)
    with pytest.raises(ValueError, match="increasing"):
        ImageOps.colorize_scientific(image, "RdBu", vmin=1, vmax=1)


def test_radon_geometry_and_hough_visible_support() -> None:
    point = Image.new("L", (5, 5))
    point.putpixel((3, 2), 2)
    sinogram = ImageFilter.radon(point, [0.0, 45.0, 90.0])
    assert (sinogram.mode, sinogram.size) == ("F", (7, 3))
    assert sinogram.getpixel((4, 0)) == 2
    assert sinogram.getpixel((3, 2)) == 2
    assert sinogram.get_flattened_data()[10:12] == pytest.approx((2 - math.sqrt(2), math.sqrt(2)))

    line = Image.new("1", (9, 11))
    for y in range(11):
        line.putpixel((6, y), 255)
    assert ImageFilter.hough_lines(line, angles=[0.0, 90.0], min_votes=7) == [ImageFilter.HoughLine(2, 0, 11, 1)]
    circle = Image.new("L", (9, 9))
    for xy in [(2, 4), (0, 2), (0, 6), (1, 2), (1, 6), (2, 3), (2, 5)]:
        circle.putpixel(xy, 1)
    peaks = ImageFilter.hough_circles(circle, [2, 3], min_votes=6)
    assert peaks[0] == ImageFilter.HoughCircle(0, 4, 2, 7, 1)
    with pytest.raises(ValueError, match="work limit"):
        ImageFilter.hough_circles(Image.new("L", (4096, 1025)), [1])


@pytest.mark.parametrize("count", [63, 64, 65, 129])
def test_hough_edge_counts_and_vote_limit(count: int) -> None:
    for depth in (8, 16):
        sample = b"\x01" if depth == 8 else b"\x00\x01"
        mask = Image.frombytes("L", (1, count), sample * count, bit_depth=depth)
        assert ImageFilter.hough_lines(mask, angles=[0], min_votes=count) == [ImageFilter.HoughLine(0, 0, count, 1)]
        assert ImageFilter.hough_lines(mask, angles=[0], min_votes=count + 1) == []
        assert ImageFilter.hough_circles(mask, [1, 2], min_votes=count + 1) == []


@pytest.mark.parametrize("depth", [8, 10, 12, 16])
def test_sparse_hough_votes_across_empty_blocks_and_tail(depth: int) -> None:
    width, height = 129, 19
    sample = bytes([1]) if depth == 8 else bytes([0, 1])
    row = bytes((width - 1) * len(sample)) + sample
    mask = Image.frombytes("L", (width, height), row * height, bit_depth=depth)
    assert ImageFilter.hough_lines(mask, angles=[0], min_votes=height) == [ImageFilter.HoughLine(64, 0, height, 1)]
    assert ImageFilter.hough_lines(mask, angles=[0], min_votes=height + 1) == []


def test_hough_lines_parallel_angle_groups_match_single_angles() -> None:
    mask = Image.new("L", (151, 139), 255)
    angles = list(range(0, 175, 7))
    separate = [line for angle in angles for line in ImageFilter.hough_lines(mask, angles=[angle])]
    expected = sorted(separate, key=lambda line: -line.votes)[:10]
    assert ImageFilter.hough_lines(mask, angles=angles[::-1]) == expected


def test_hough_circles_preserve_radius_order_and_support() -> None:
    mask = Image.new("L", (97, 79), 255)
    radii = [8, 2, 4, 6, 4]
    separate = [circle for radius in sorted(set(radii)) for circle in ImageFilter.hough_circles(mask, [radius])]
    expected = sorted(separate, key=lambda circle: -circle.votes)[:10]
    assert ImageFilter.hough_circles(mask, radii) == expected


def test_hough_peak_order_with_tied_votes() -> None:
    mask = Image.new("L", (17, 13), 255)
    assert ImageFilter.hough_lines(mask, angles=[135, 90, 45, 0], min_votes=1, max_results=4) == [ImageFilter.HoughLine(-1, 45, 26, 1), ImageFilter.HoughLine(-1, 135, 26, 1), ImageFilter.HoughLine(-4, 45, 19, 1), ImageFilter.HoughLine(4, 45, 19, 1)]
    assert ImageFilter.hough_circles(mask, [3, 2], min_votes=1, max_results=5) == [ImageFilter.HoughCircle(x, y, 3, 16, 1) for x, y in [(3, 3), (6, 3), (9, 3), (12, 3), (3, 6)]]


def test_scientific_histograms_and_scopes() -> None:
    x = Image.frombytes("I;16B", (4, 1), struct.pack(">4H", 0, 65535, 65535, 0))
    y = Image.frombytes("F", (4, 1), struct.pack("<4f", -1, 1, math.nan, 2))
    with pytest.raises(ValueError, match="explicit"):
        ImageStat.histogram2d(x, y, bins=(2, 2))
    assert ImageStat.histogram2d(x, y, bins=(2, 2), ranges=((0, 65535), (-1, 1))) == [[1, 0], [0, 1]]
    rgb = Image.frombytes("RGBA", (2, 1), bytes([255, 0, 0, 0, 0, 0, 255, 255]))
    assert ImageStat.rgb_parade(rgb, columns=2, bins=2) == ([[0, 1], [1, 0]], [[1, 1], [0, 0]], [[1, 0], [0, 1]])
    assert ImageStat.vectorscope(rgb, bins=2) == [[0, 1], [1, 0]]
    wide = Image.frombytes("RGB", (2, 1), struct.pack("<6H", 4095, 0, 0, 0, 0, 4095), bit_depth=12)
    assert ImageStat.rgb_parade(wide, columns=2, bins=2) == ImageStat.rgb_parade(rgb, columns=2, bins=2)
    assert ImageStat.vectorscope(wide, bins=2) == ImageStat.vectorscope(rgb, bins=2)
    with pytest.raises(ValueError, match="1048576"):
        ImageStat.vectorscope(rgb, bins=1025)


def test_scientific_color_and_scope_vectors_match_scalar_tiles() -> None:
    samples = [0, 1, 100, 65534, 65535, 17, 255, 1024, 32768, 11, 3, 422, 54, 605, 299, 777, 19]
    gray = Image.frombytes("I;16B", (17, 1), struct.pack(">17H", *samples))
    tiles = [Image.frombytes("I;16B", (1, 1), struct.pack(">H", value)) for value in samples]
    color = ImageOps.colorize_scientific(gray, "viridis", vmin=17, vmax=46333)
    expected = [ImageOps.colorize_scientific(tile, "viridis", vmin=17, vmax=46333).getpixel((0, 0)) for tile in tiles]
    assert color.get_flattened_data() == tuple(expected)
    bins = 5
    large = ImageStat.histogram2d(gray, gray, bins=(bins, bins))
    chunks = [ImageStat.histogram2d(tile, tile, bins=(bins, bins)) for tile in tiles]
    assert large == [[sum(chunk[row][col] for chunk in chunks) for col in range(bins)] for row in range(bins)]
    byte_values = bytes(range(239, 256))
    gray8 = Image.frombytes("L", (17, 1), byte_values)
    direct = ImageStat.histogram2d(gray8, gray8)
    assert sum(map(sum, direct)) == 17
    assert [direct[i][i] for i in byte_values] == [1] * 17
    chroma = ImageStat.vectorscope(color, bins=bins)
    chunks = [ImageStat.vectorscope(color.crop((x, 0, x + 1, 1)), bins=bins) for x in range(17)]
    assert chroma == [[sum(chunk[row][col] for chunk in chunks) for col in range(bins)] for row in range(bins)]
    for i, panel in enumerate(ImageStat.rgb_parade(color, columns=17, bins=bins)):
        for x, pixel in enumerate(expected):
            assert isinstance(pixel, tuple)
            assert panel[min(bins - 1, pixel[i] * bins // 255)][x] == 1
    for i, panel in enumerate(ImageStat.rgb_parade(color, columns=17)):
        for x, pixel in enumerate(expected):
            assert isinstance(pixel, tuple)
            assert panel[pixel[i]][x] == 1


def test_projection_ranges_match_materialized_values() -> None:
    mask = Image.new("L", (19, 23), 1)
    angles = range(179, 0, -7)
    radii = range(2, 7)
    assert ImageFilter.radon(mask, angles) == ImageFilter.radon(mask, list(angles))
    assert ImageFilter.hough_lines(mask, angles=angles) == ImageFilter.hough_lines(mask, angles=tuple(angles))
    assert ImageFilter.hough_circles(mask, radii) == ImageFilter.hough_circles(mask, list(radii))


def test_radon_parallel_rows_match_individual_angles() -> None:
    values = (1.5, -2.25, math.nan, math.inf, -math.inf, 0.25, 0.0)
    image = Image.frombytes("F", (131, 105), struct.pack("<7f", *values) * (131 * 15))
    angles = [360.0, 35.25, -90.0, 35.25, 90.0, *range(18)]
    expected = b"".join(ImageFilter.radon(image, [angle]).tobytes() for angle in angles)
    assert ImageFilter.radon(image, angles).tobytes() == expected


def test_radon_vector_projection_keeps_sample_weight() -> None:
    image = Image.new("F", (19, 3))
    for x, value in [(0, 1), (15, 2), (16, 4), (18, -8)]:
        image.putpixel((x, 1), value)
    angles = [0, 33, 90]
    result = ImageFilter.radon(image, angles)
    center = result.width // 2
    assert [result.getpixel((center + dx, 0)) for dx in (-9, 6, 7, 9)] == [1, 2, 4, -8]
    for row, angle in enumerate(angles):
        projected = [0.0] * result.width
        for x, value in [(0, 1), (15, 2), (16, 4), (18, -8)]:
            pos = center + (x - 9) * math.cos(math.radians(angle))
            bin_index = int(pos)
            projected[bin_index] += value * (1 - (pos - bin_index))
            projected[bin_index + 1] += value * (pos - bin_index)
        assert result.get_flattened_data()[row * result.width : (row + 1) * result.width] == pytest.approx(projected)
