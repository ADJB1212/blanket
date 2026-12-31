from __future__ import annotations

import struct
from io import BytesIO
from typing import TYPE_CHECKING

import pytest
from helpers import encode_image

from blanket import Image, ImageHdr, ImageMetadata

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


def _segment(marker: int, payload: bytes) -> bytes:
    return bytes((255, marker)) + struct.pack(">H", len(payload) + 2) + payload


def _attach_mpf(primary: bytes, children: list[tuple[int, bytes]], endian: str, *, primary_type: int = 0x030000) -> bytes:
    count = len(children) + 1
    directory = struct.pack(endian + "HIHHHIIHHII", 42, 8, 2, 0xB001, 4, 1, count, 0xB002, 7, count * 16, 38)
    directory += bytes(4)
    header = (b"II" if endian == "<" else b"MM") + directory
    size = len(primary) + 8 + len(header) + 16 * count
    entries = struct.pack(endian + "IIIHH", 0x20000000 | primary_type, size, 0, 0, 0)
    offset = size
    for kind, child in children:
        entries += struct.pack(endian + "IIIHH", kind, len(child), offset - 10, 0, 0)
        offset += len(child)
    return primary[:2] + _segment(0xE2, b"MPF\0" + header + entries) + primary[2:] + b"".join(child for _, child in children)


@pytest.mark.parametrize("endian", ["<", ">"])
def test_jpeg_mpf_auxiliaries(endian: str, tmp_path: Path) -> None:
    base = encode_image(Image.new("RGB", (24, 16), "red"), "JPEG")
    gain = encode_image(Image.new("L", (6, 4), 60), "JPEG")
    depth = encode_image(Image.new("L", (7, 5), 90), "JPEG")
    stereo = encode_image(Image.new("RGB", (24, 16), "blue"), "JPEG")
    thumb = encode_image(Image.new("RGB", (3, 2), "green"), "JPEG")
    xmp = (
        b'<Container:Directory xmlns:Container="http://ns.google.com/photos/1.0/container/"'
        b' xmlns:Item="http://ns.google.com/photos/1.0/container/item/">'
        b'<Container:Item Item:Semantic="Primary"/>' + f'<Container:Item Item:Semantic="Thumbnail" Item:Length="{len(thumb)}"/>'.encode() + f'<Container:Item Item:Semantic="DepthMap" Item:Length="{len(depth)}"/>'.encode() + b"</Container:Directory>"
    )
    base = base[:2] + _segment(0xE1, b"http://ns.adobe.com/xap/1.0/\0" + xmp) + base[2:]
    thumbnail_type = 0x010001 if endian == "<" else 0
    data = _attach_mpf(base, [(thumbnail_type, thumb), (0, depth), (0x050000, gain), (0x020002, stereo)], endian)
    path = tmp_path / "aux.jpg"
    path.write_bytes(data)
    stream = BytesIO(data)
    stream.seek(9)
    images = ImageMetadata.get_auxiliary_images(stream)
    assert stream.tell() == 9
    assert [(item.kind, item.item_id, item.image.size) for item in images] == [("depth", 3, (7, 5)), ("gain_map", 4, (6, 4)), ("stereo", 5, (24, 16))]
    decoded = [Image.open(BytesIO(child)).tobytes() for child in (depth, gain, stereo)]
    assert [item.image.tobytes() for item in images] == decoded
    assert [item.image.tobytes() for item in ImageMetadata.get_auxiliary_images(path)] == decoded
    assert Image.open(path).n_frames == 1
    assert ImageMetadata.get_previews(stream) == ()
    assert ImageMetadata.get_auxiliary_images(BytesIO(base)) == ()
    with pytest.raises(ValueError, match="truncated metadata"):
        ImageMetadata.get_auxiliary_images(BytesIO(data[:-10]))


def test_jpeg_mpf_legacy_iso_gain_map() -> None:
    jpeg = encode_image(Image.new("L", (4, 4), 100), "JPEG")
    gain = jpeg[:2] + _segment(0xE2, b"urn:iso:std:iso:ts:21496:-1\0" + bytes(8)) + jpeg[2:]
    (result,) = ImageMetadata.get_auxiliary_images(BytesIO(_attach_mpf(jpeg, [(0, gain)], ">")))
    assert result.kind == "gain_map"
    assert result.image.getpixel((0, 0)) == 100


@pytest.mark.parametrize("endian", ["<", ">"])
def test_metadata_rewrites_keep_jpeg_mpf_images(endian: str) -> None:
    primary = encode_image(Image.new("RGB", (16, 16), "red"), "JPEG")
    children = [encode_image(Image.new("RGB", (16, 16), color), "JPEG") for color in ("blue", "green")]
    exif = _segment(0xE1, b"Exif\0\0MM\0*\0\0\0\x08\0\0\0\0\0\0" + bytes(200))
    iptc = b"\x1c\x02\x78\0\3old"
    record = _segment(0xED, b"Photoshop 3.0\x008BIM\x04\x04\0\0" + struct.pack(">I", len(iptc)) + iptc)
    primary = primary[:2] + exif + record + primary[2:]
    data = _attach_mpf(primary, [(0x020002, child) for child in children], endian)
    expected = [Image.open(BytesIO(child)).tobytes() for child in children]

    def check(encoded: bytes) -> None:
        assert [item.image.tobytes() for item in ImageMetadata.get_auxiliary_images(BytesIO(encoded))] == expected

    check(data)
    check(ImageMetadata.rewrite(BytesIO(data), exif=None))
    # New metadata precedes the index, so removing it again shifts the index too.
    tagged = ImageMetadata.rewrite(BytesIO(data), xmp=b"<x/>")
    check(tagged)
    assert ImageMetadata.rewrite(BytesIO(tagged), xmp=None) == data
    check(ImageMetadata.rewrite_iptc(BytesIO(data), [(2, 120, b"a longer caption")]))


def test_jpeg_mpf_stereo_pair() -> None:
    left = encode_image(Image.new("L", (8, 8), 24), "JPEG")
    right = encode_image(Image.new("L", (8, 8), 96), "JPEG")
    data = _attach_mpf(left, [(0x020002, right)], ">", primary_type=0x020002)
    result = ImageMetadata.get_auxiliary_images(BytesIO(data))
    assert [(item.kind, item.item_id, item.image.getpixel((0, 0))) for item in result] == [("stereo", 1, 24), ("stereo", 2, 96)]


@pytest.mark.parametrize(("format", "bit_depth"), [("AVIF", 8), ("HEIF", 8), ("HEIF", 10), ("HEIF", 12)])
def test_bmff_alpha_and_depth_images(format: str, bit_depth: int) -> None:
    size = (32, 32)
    depth_mask = (1 << bit_depth) - 1
    values = [(90, 90, 90, (i * 13) & depth_mask) for i in range(size[0] * size[1])]
    raw = b"".join(struct.pack("<4H" if bit_depth > 8 else "4B", *pixel) for pixel in values)
    image = Image.frombytes("RGBA", size, raw, bit_depth=bit_depth)
    options = {"quality": 100, "effort": 1} if format == "AVIF" else {"lossless": True}
    encoded = encode_image(image, format, **options)
    (auxiliary,) = ImageMetadata.get_auxiliary_images(BytesIO(encoded))
    assert (auxiliary.kind, auxiliary.image.mode, auxiliary.image.size, auxiliary.image.bit_depth) == ("alpha", "L", size, bit_depth)
    assert auxiliary.image.tobytes() == Image.open(BytesIO(encoded)).getchannel("A").tobytes()
    if format == "AVIF":
        alpha = b"urn:mpeg:mpegB:cicp:systems:auxiliary:alpha"
        depth = b"urn:mpeg:mpegB:cicp:systems:auxiliary:depth"
    else:
        alpha = b"urn:mpeg:hevc:2015:auxid:1"
        depth = b"urn:mpeg:hevc:2015:auxid:2"
    (result,) = ImageMetadata.get_auxiliary_images(BytesIO(encoded.replace(alpha, depth)))
    assert result.kind == "depth"
    assert result.image.tobytes() == auxiliary.image.tobytes()
    assert ImageMetadata.get_previews(BytesIO(encoded)) == ()


def _box(kind: bytes, data: bytes) -> bytes:
    return struct.pack(">I4s", len(data) + 8, kind) + data


def _replace_meta(data: bytes, update: Callable[[bytes], bytes]) -> bytes:
    start = data.index(b"meta", 4) - 4
    size = struct.unpack_from(">I", data, start)[0]
    end = start + size
    meta = data[start + 8 : end]
    return data[:start] + _box(b"free", bytes(len(meta))) + data[end:] + _box(b"meta", update(meta))


def test_avif_stereo_group() -> None:
    data = encode_image(Image.new("RGBA", (32, 32), (40, 60, 80, 100)), "AVIF", quality=100, effort=1)
    pair = _box(b"ster", struct.pack(">5I", 0, 42, 2, 1, 2))
    data = _replace_meta(data, lambda meta: meta + _box(b"grpl", pair))
    images = ImageMetadata.get_auxiliary_images(BytesIO(data))
    assert [(item.kind, item.item_id, item.group_id) for item in images] == [("alpha", 2, None), ("stereo_left", 1, 42), ("stereo_right", 2, 42)]
    assert images[2].image.tobytes() == images[0].image.tobytes()


def _tone_map_container(metadata: bytes | None = None) -> bytes:
    data = encode_image(Image.new("RGBA", (32, 32), (40, 60, 80, 100)), "AVIF", quality=100, effort=1)
    metadata_offset = len(data) + 8

    def update(meta: bytes) -> bytes:
        result = meta[:4]
        pos = 4
        while pos < len(meta):
            size, kind = struct.unpack_from(">I4s", meta, pos)
            content = meta[pos + 8 : pos + size]
            if kind == b"iinf":
                secondary = 6 + struct.unpack_from(">I", content, 6)[0]
                hidden_entry = content[secondary : secondary + 11] + b"\x01" + content[secondary + 12 :]
                tone_map = _box(b"infe", struct.pack(">IHH4s", 0x02000001, 3, 0, b"tmap") + b"\0")
                content = content[:4] + struct.pack(">H", 3) + content[6:secondary] + hidden_entry + tone_map
            elif kind == b"iref":
                content = content[:4] + _box(b"dimg", struct.pack(">4H", 3, 2, 1, 2))
            elif kind == b"iloc" and metadata is not None:
                assert content[:6] == b"\0\0\0\0\x44\0"
                content = content[:6] + struct.pack(">H", 3) + content[8:] + struct.pack(">HHHII", 3, 0, 1, metadata_offset, len(metadata))
            result += _box(kind, content)
            pos += size
        return result

    if metadata is not None:
        data += _box(b"mdat", metadata)
    return _replace_meta(data, update)


def test_avif_tone_map_gain_item() -> None:
    (result,) = ImageMetadata.get_auxiliary_images(BytesIO(_tone_map_container()))
    assert (result.kind, result.item_id, result.image.size, result.image.bit_depth) == ("gain_map", 2, (32, 32), 8)
    assert result.image.getpixel((0, 0)) == 100


def _iso_gain(channels: list[tuple[int, int, int, int, int]]) -> bytes:
    flags = 0x40 if len(channels) == 1 else 0xC0
    data = struct.pack(">HHBIIII", 0, 0, flags, 0, 1, 2, 1)
    return data + b"".join(struct.pack(">iI", value, 64) for channel in channels for value in channel)


def test_ldr_avif_gain_reconstruction() -> None:
    data = _tone_map_container(b"\0" + _iso_gain([(0, 128, 64, 0, 0)]))
    result = ImageHdr.open_ultra_hdr(BytesIO(data))
    assert result.mode == "RGB;F"
    base = Image.open(BytesIO(data)).getpixel((0, 0))
    assert isinstance(base, tuple)
    expected = [((v / 255 + 0.055) / 1.055) ** 2.4 * 2 ** (2 * 100 / 255) for v in base[:3]]
    assert result.getpixel((0, 0)) == pytest.approx(expected, abs=1e-5)


def _gain_jpeg(metadata: bytes) -> bytes:
    base = encode_image(Image.new("RGB", (8, 4), (128, 128, 128)), "JPEG", quality=100)
    gain = encode_image(Image.frombytes("L", (2, 1), bytes((0, 255))), "JPEG", quality=100)
    gain = gain[:2] + _segment(0xE2, b"urn:iso:std:iso:ts:21496:-1\0" + metadata) + gain[2:]
    return _attach_mpf(base, [(0, gain)], "<")


@pytest.mark.parametrize("boost", [1, 2, 4, 8, None])
def test_iso_gain_per_channel_gamma_offsets_and_interpolation(boost):
    metadata = _iso_gain([(-64, 64, 64, 1, 1), (0, 128, 128, 0, 0), (0, 64, 32, 2, 2)])
    data = _gain_jpeg(metadata)
    result = ImageHdr.open_ultra_hdr(BytesIO(data), display_boost=boost)
    assert result.size == (8, 4)
    linear = ((128 / 255 + 0.055) / 1.055) ** 2.4
    weight = {1: 0, 2: 0.5}.get(boost, 1)
    for x in range(8):
        t = min(1, max(0, (x + 0.5) / 4 - 0.5))
        stops = (-1 + 2 * t, 2 * t**0.5, t**2)
        expected = [(linear + offset) * 2 ** (gain * weight) - offset for gain, offset in zip(stops, [1 / 64, 0, 2 / 64], strict=True)]
        assert result.getpixel((x, 1)) == pytest.approx(expected, abs=1e-5)


def test_invalid_gain_map_metadata():
    valid = _iso_gain([(0, 64, 64, 0, 0)])
    for data in [b"", valid[:-1], b"\0\1" + valid[2:], valid[:-4] + bytes(4), _iso_gain([(0, 64, 0, 0, 0)]), _iso_gain([(64, 0, 64, 0, 0)])]:
        with pytest.raises(ValueError):
            ImageHdr.open_ultra_hdr(BytesIO(_gain_jpeg(data)))
    with pytest.raises(ValueError, match="gain map"):
        ImageHdr.open_ultra_hdr(BytesIO(encode_image(Image.new("RGB", (2, 2)), "JPEG")))
