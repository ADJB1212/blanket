from __future__ import annotations

import math
import struct
from io import BytesIO

import numpy as np
import pytest
from helpers import assert_raises, encode_image, float_samples, image_buffer
from PIL import Image as PillowImage

from blanket import Image, ImageHdr, ImageMetadata, PngImagePlugin
from blanket._exif import read_metadata
from blanket._hdr import decode_chunk, encode_chunk

MASTERING = (0.708, 0.292, 0.170, 0.797, 0.131, 0.046, 0.3127, 0.3290, 1000.0, 0.0005)


@pytest.mark.parametrize("operator", ["reinhard", "aces", "filmic"])
def test_ultra_hdr_jpeg_legacy_and_float_roundtrip(operator):
    colors = [(0.0, 0.0, 0.0), (0.125, 0.4, 0.8), (1.0, 2.5, 5.0), (10.0, 3.0, 0.25)]
    row = b"".join(struct.pack("<3f", *color) * 16 for color in colors)
    image = Image.frombytes("RGB;F", (64, 16), row * 16)
    stream = BytesIO()
    ImageHdr.save_ultra_hdr(image, stream, operator=operator, quality=100, gain_quality=100)
    assert image.tobytes() == row * 16
    assert not stream.closed
    stream.seek(5)
    result = ImageHdr.open_ultra_hdr(stream)
    assert stream.tell() == 5
    assert (result.mode, result.size, result.info["cicp"]) == ("RGB;F", image.size, (1, 8, 0, 1))
    (gain,) = ImageMetadata.get_auxiliary_images(stream)
    assert (gain.kind, gain.image.mode, gain.image.size) == ("gain_map", "RGB", image.size)
    expected = ImageHdr.tone_map(image, operator)
    assert ImageHdr.tone_map(result).mode == "RGB"
    with PillowImage.open(stream) as legacy:
        assert legacy.mode == "RGB"
        for i, color in enumerate(colors):
            point = (i * 16 + 8, 7)
            assert legacy.getpixel(point) == pytest.approx(expected.getpixel(point), abs=3)
            assert result.getpixel(point) == pytest.approx(color, rel=0.055, abs=0.01)


def test_ultra_hdr_pq_and_float_grayscale(tmp_path):
    path = tmp_path / "hdr.jpg"
    image = Image.new("RGB", (16, 16), (192, 192, 192))
    image.info["cicp"] = (9, 16, 0, 1)
    ImageHdr.save_ultra_hdr(image, path)
    pixel = ImageHdr.open_ultra_hdr(path).getpixel((0, 0))
    assert isinstance(pixel, tuple) and min(pixel) > 4
    ImageHdr.save_ultra_hdr(Image.new("F", (16, 16), 3.0), path, exposure=-1)
    assert ImageHdr.open_ultra_hdr(path).getpixel((0, 0)) == pytest.approx((3.0,) * 3, abs=0.05)
    for boost in [0, float("nan"), float("inf")]:
        with pytest.raises(ValueError, match="display_boost"):
            ImageHdr.open_ultra_hdr(path, display_boost=boost)


def test_ultra_hdr_rejects_invalid_inputs_before_writing():
    stream = BytesIO()
    with pytest.raises(ValueError, match="alpha"):
        ImageHdr.save_ultra_hdr(Image.new("RGBA", (4, 4)), stream)
    source = Image.new("F", (4, 4))
    with pytest.raises(ValueError):
        ImageHdr.save_ultra_hdr(source, stream, quality=0)
    with pytest.raises(ValueError):
        ImageHdr.save_ultra_hdr(source, stream, gain_quality=101)
    with pytest.raises(ValueError):
        ImageHdr.save_ultra_hdr(source, stream, operator="unknown")
    assert stream.getvalue() == b""


def test_png_hdr_wire_rounding_and_density_limits() -> None:
    payload = encode_chunk("content_light_level", (0.00025, 0.00035))
    assert payload == struct.pack(">2I", 2, 4)
    assert decode_chunk(b"cLLI", payload) == (0.0002, 0.0004)
    maximum = struct.pack(">2I", 0xFFFFFFFF, 0)
    assert encode_chunk("content_light_level", decode_chunk(b"cLLI", maximum)) == maximum
    for length in range(8):
        assert decode_chunk(b"cLLI", maximum[:length]) is None
    with pytest.raises(OverflowError):
        encode_chunk("content_light_level", (1e308, 0))


@pytest.mark.parametrize("cicp", [([9], 16, 0, 1), (9, {}, 0, 1), (True, 16, 0, 1), (9.0, 16, 0, 1), (9, 16, False, True), (256, 16, 0, 1)])
def test_tone_map_validates_cicp_fields(cicp):
    image = Image.new("RGB", (1, 1))
    image.info["cicp"] = cicp
    with pytest.raises(ValueError, match="cICP"):
        ImageHdr.tone_map(image, transfer="linear", primaries="srgb")


@pytest.mark.parametrize("mode,depth,output_depth", [("L", 8, 8), ("L", 12, 16), ("RGB", 8, 16), ("RGB", 16, 8)])
def test_tone_map_preserves_color_key_as_alpha(mode, depth, output_depth):
    source = Image.new(mode, (2, 1), "red").convert(mode, bit_depth=depth)
    key = source.getpixel((0, 0))
    source.info["transparency"] = key
    source.putpixel((1, 0), 0 if mode == "L" else (0, 0, 0))
    result = ImageHdr.tone_map(source, bit_depth=output_depth)
    target = "LA" if mode == "L" and depth == output_depth == 8 else "RGBA"
    expected = ImageHdr.tone_map(source.convert(target), bit_depth=output_depth)
    assert result.tobytes() == expected.tobytes()
    hidden, visible = result.getpixel((0, 0)), result.getpixel((1, 0))
    assert isinstance(hidden, tuple) and hidden[-1] == 0
    assert isinstance(visible, tuple) and visible[-1] == (1 << output_depth) - 1
    assert "transparency" not in result.info
    assert source.info["transparency"] == key


@pytest.mark.parametrize("mode,depth,transfer", [("RGB", 8, transfer) for transfer in ("srgb", "pq", "hlg")] + [("L", 8, "pq"), ("LA", 8, "hlg"), ("RGBA", 8, "srgb"), ("RGB", 10, "pq"), ("RGBA", 16, "hlg"), ("I;16B", 16, "pq")])
@pytest.mark.parametrize("operator", ["reinhard", "aces", "filmic"])
def test_transfer_tables_match_small_image_calculations(mode, depth, transfer, operator):
    channels = Image.getmodebands(mode)
    maximum = (1 << depth) - 1
    samples = [(i * 719 + i // 3) & maximum for i in range(17 * channels)]
    raw = bytes(samples) if depth == 8 else struct.pack(f"{'>' if mode == 'I;16B' else '<'}{len(samples)}H", *samples)
    small = Image.frombytes(mode, (17, 1), raw, bit_depth=depth if mode != "I;16B" else 8)
    repeats = 8193 if depth > 8 else 33
    large = Image.frombytes(mode, (17 * repeats, 1), raw * repeats, bit_depth=depth if mode != "I;16B" else 8)
    options = {"operator": operator, "transfer": transfer, "primaries": "bt2020", "exposure": 0.75, "reference_white": 100.0, "peak_luminance": 2000.0, "bit_depth": 8 if mode == "LA" else 16}
    expected = ImageHdr.tone_map(small, **options)
    result = ImageHdr.tone_map(large, **options)
    assert result.tobytes() == expected.tobytes() * repeats
    assert large.tobytes() == raw * repeats


def curve(value, operator):
    if operator == "reinhard":
        return value / (1 + value)
    if operator == "aces":
        return min(1, value * (2.51 * value + 0.03) / (value * (2.43 * value + 0.59) + 0.14))

    def hable(x):
        return (x * (0.15 * x + 0.05) + 0.004) / (x * (0.15 * x + 0.5) + 0.06) - 1 / 15

    return min(1, hable(value) / hable(11.2))


def encoded(value, depth=8):
    value = 12.92 * value if value <= 0.0031308 else 1.055 * value ** (1 / 2.4) - 0.055
    return math.floor(value * ((1 << depth) - 1) + 0.5)


@pytest.mark.parametrize("operator", ["reinhard", "aces", "filmic"])
@pytest.mark.parametrize("depth", [8, 10, 12, 16])
@pytest.mark.parametrize("output_depth", [8, 16])
def test_color_tone_mapping_matches_scalar(operator, depth, output_depth):
    maximum = (1 << depth) - 1
    values = ((np.arange(17 * 3 * 4, dtype=np.uint32) * 7919) % (maximum + 1)).astype("u1" if depth == 8 else "<u2").reshape(3, 17, 4)
    image = Image.fromarray(values, bit_depth=depth)
    result = ImageHdr.tone_map(image, operator, primaries="bt2020", exposure=1, bit_depth=output_depth)
    expected = []
    for r, g, b, a in values.reshape(-1, 4):
        r, g, b = float(r) / maximum, float(g) / maximum, float(b) / maximum
        rgb = (1.660491 * r - 0.587641 * g - 0.072850 * b, -0.124550 * r + 1.132900 * g - 0.008350 * b, -0.018151 * r - 0.100579 * g + 1.118730 * b)
        expected.append((*tuple(encoded(curve(max(0, v * 2), operator), output_depth) for v in rgb), math.floor(float(a) / maximum * ((1 << output_depth) - 1) + 0.5)))
    assert result.getdata() == expected


@pytest.mark.parametrize("operator", ["reinhard", "aces", "filmic"])
@pytest.mark.parametrize("depth", [8, 16])
def test_float_scene_values_match_reference(operator, depth):
    values = [0, 0.001, 0.25, 1, 4, 11.2, 100]
    image = Image.frombytes("F", (len(values), 1), struct.pack(f"<{len(values)}f", *values))
    result = ImageHdr.tone_map(image, operator, exposure=1, bit_depth=depth)
    expected = [encoded(curve(v * 2, operator), depth) for v in float_samples(image)]
    assert list(result.getdata()) == expected
    assert (result.mode, result.bit_depth) == ("L", depth)
    assert image.tobytes() == struct.pack(f"<{len(values)}f", *values)


@pytest.mark.parametrize("depth", [8, 10, 12, 16])
@pytest.mark.parametrize("mode", ["L", "RGB", "RGBA"])
def test_integer_normalization_and_alpha(mode, depth):
    channels = len(mode) if mode != "L" else 1
    maximum = (1 << depth) - 1
    samples = np.array([0, 1, maximum // 2, maximum], dtype="u1" if depth == 8 else "<u2")
    samples = np.repeat(samples[:, None], channels, axis=1).reshape(1, 4, channels)
    image = Image.fromarray(samples[:, :, 0] if mode == "L" else samples, bit_depth=depth)
    result = ImageHdr.tone_map(image, bit_depth=16)
    for x in range(4):
        source = int(samples[0, x, 0])
        value = encoded(curve(source / maximum, "reinhard"), 16)
        expected = value if mode == "L" else (value,) * 3 + ((round(source * 65535 / maximum),) if mode == "RGBA" else ())
        assert result.getpixel((x, 0)) == expected


@pytest.mark.parametrize("mode,layout", [("I;16", "<"), ("I;16L", "<"), ("I;16B", ">")])
def test_scalar_endianness(mode, layout):
    image = Image.frombytes(mode, (3, 1), struct.pack(layout + "3H", 0, 32768, 65535))
    assert list(ImageHdr.tone_map(image).getdata()) == [0, encoded(curve(32768 / 65535, "reinhard")), encoded(0.5)]


def test_la_alpha_and_nonfinite_float():
    image = Image.frombytes("LA", (2, 1), bytes([255, 71, 128, 0]))
    assert list(ImageHdr.tone_map(image).getdata()) == [(encoded(0.5), 71), (encoded(curve(128 / 255, "reinhard")), 0)]
    assert_raises(ValueError, lambda: ImageHdr.tone_map(image, bit_depth=16))
    image = Image.frombytes("F", (5, 1), struct.pack("<5f", -1, math.nan, -math.inf, math.inf, 3.4e38))
    assert list(ImageHdr.tone_map(image).getdata()) == [0, 0, 0, 255, 255]


@pytest.mark.parametrize("transfer,code", [("pq", 16), ("hlg", 18)])
def test_hdr_transfer_metadata_and_white(transfer, code):
    image = Image.new("RGB", (1, 1), (255, 255, 255))
    image.info.update(cicp=(9, code, 0, 1), mastering_display=MASTERING, content_light_level=(1000, 250), icc_profile=b"stale", gamma=0.45, label="keep")
    original = image.info.copy()
    automatic = ImageHdr.tone_map(image, reference_white=100)
    explicit = ImageHdr.tone_map(image, transfer=transfer, primaries="bt2020", reference_white=100)
    assert automatic.tobytes() == explicit.tobytes()
    assert automatic.getpixel((0, 0)) == (encoded(curve(100 if transfer == "pq" else 10, "reinhard")),) * 3
    assert automatic.info == {"cicp": (1, 13, 0, 1), "label": "keep"}
    assert image.info == original


def test_pq_100_nits_and_hlg_midpoint():
    pq = 0.508078421517399
    image = Image.frombytes("F", (1, 1), struct.pack("<f", pq))
    assert ImageHdr.tone_map(image, transfer="pq", reference_white=100).getpixel((0, 0)) == encoded(0.5)
    image = Image.frombytes("F", (1, 1), struct.pack("<f", 0.5))
    linear = (1 / 12) ** 1.2 * 1000 / 100
    assert ImageHdr.tone_map(image, transfer="hlg", reference_white=100).getpixel((0, 0)) == encoded(curve(linear, "reinhard"))


def test_bt2020_primaries_and_srgb_input():
    image = Image.new("RGB", (1, 1), (255, 0, 0))
    result = ImageHdr.tone_map(image, primaries="bt2020")
    assert result.getpixel((0, 0)) == (encoded(curve(1.660491, "reinhard")), 0, 0)
    image = Image.new("L", (1, 1), 128)
    linear = ((128 / 255 + 0.055) / 1.055) ** 2.4
    assert ImageHdr.tone_map(image, transfer="srgb").getpixel((0, 0)) == encoded(curve(linear, "reinhard"))


@pytest.mark.parametrize(
    "options", [{"operator": "invalid"}, {"transfer": ""}, {"primaries": "p3"}, {"bit_depth": 12}, {"exposure": math.nan}, {"exposure": 2000}, {"reference_white": 0}, {"reference_white": math.inf}, {"peak_luminance": 0}, {"peak_luminance": math.nan}]
)
def test_invalid_options(options):
    assert_raises(ValueError, lambda: ImageHdr.tone_map(Image.new("RGB", (1, 1)), **options))


@pytest.mark.parametrize("mode", ["1", "P", "PA", "I", "CMYK", "HSV", "LAB", "YCbCr"])
def test_unsupported_modes(mode):
    assert_raises(ValueError, lambda: ImageHdr.tone_map(Image.new(mode, (1, 1))))


def test_closed_and_unsupported_metadata():
    image = Image.new("RGB", (1, 1))
    for cicp in [(9, 16, 9, 0), (12, 16, 0, 1), (9, 2, 0, 1), (9,)]:
        image.info["cicp"] = cicp
        assert_raises(ValueError, lambda: ImageHdr.tone_map(image))
    image.info.clear()
    image.close()
    assert_raises(ValueError, lambda: ImageHdr.tone_map(image))


@pytest.mark.parametrize("code", [16, 18])
def test_png_hdr_metadata_roundtrip_and_pillow_interop(code):
    image = Image.fromarray(np.tile(np.array([11, 91, 203], dtype="<u2"), (2, 3, 1)), bit_depth=16)
    metadata = {"cicp": (9, code, 0, 1), "mastering_display": MASTERING, "content_light_level": (1000.0, 250.0)}
    image.info.update(metadata)
    for _ in range(2):
        data = encode_image(image, "PNG")
        assert data.index(b"cICP") < data.index(b"IDAT")
        assert data.index(b"mDCV") < data.index(b"IDAT")
        assert data.index(b"cLLI") < data.index(b"IDAT")
        assert data[data.index(b"mDCV") + 4 : data.index(b"mDCV") + 28] == struct.pack(">8H2I", 35400, 14600, 8500, 39850, 6550, 2300, 15635, 16450, 10000000, 5)
        reopened = Image.open(BytesIO(data))
        for key, value in metadata.items():
            assert reopened.info[key] == value
        assert reopened.tobytes() == image.tobytes()
        assert PillowImage.open(BytesIO(data)).size == image.size
        image = reopened


@pytest.mark.parametrize(
    "key,value",
    [
        ("cicp", (9, 16, 1, 1)),
        ("cicp", (9, 16, 0)),
        ("cicp", (9, 16, 0, 256)),
        ("mastering_display", (*MASTERING[:8], 1, 2)),
        ("mastering_display", (2, *MASTERING[1:])),
        ("content_light_level", (math.nan, 250)),
        ("content_light_level", (-1, 1)),
        ("content_light_level", (1e10, 0)),
    ],
)
def test_invalid_png_hdr_metadata(key, value):
    image = Image.new("RGB", (1, 1))
    assert_raises(ValueError, lambda: image.save(BytesIO(), "PNG", **{key: value}))


def test_metadata_overrides_removal_and_raw_chunk_validation():
    image = Image.new("RGB", (1, 1))
    image.info["cicp"] = (9, 16, 0, 1)
    output = image_buffer(image, "PNG", cicp=None)
    assert "cicp" not in Image.open(output).info
    assert_raises(TypeError, lambda: image.save(BytesIO(), "JPEG", cicp=(9, 16, 0, 1)))
    assert_raises(ValueError, lambda: Image.new("RGB", (1, 1)).save(BytesIO(), "PNG", mastering_display=MASTERING))
    for payload, after in [(b"bad", False), (bytes([9, 16, 0, 1]), True), (bytes([9, 16, 0, 1]), False)]:
        pnginfo = PngImagePlugin.PngInfo()
        pnginfo.add(b"cICP", payload, after)
        assert_raises(ValueError, lambda: image.save(BytesIO(), "PNG", pnginfo=pnginfo))
    pnginfo = PngImagePlugin.PngInfo()
    pnginfo.add(b"cICP", b"bad")
    # Malformed ancillary metadata is ignored without changing image pixels.
    data = b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 3) + b"cICPbad" + bytes(4)
    assert read_metadata(data, "PNG") == {}


def test_current_frame_and_parallel_chunk_boundaries():
    frames = [Image.new("RGB", (2, 1), (value,) * 3) for value in [64, 192]]
    output = image_buffer(frames[0], "PNG", save_all=True, append_images=frames[1:])
    image = Image.open(output)
    image.seek(1)
    expected = ImageHdr.tone_map(frames[1].convert(image.mode))
    assert ImageHdr.tone_map(image).tobytes() == expected.tobytes()
    assert image.tell() == 1
    # Cross native parallel chunk boundaries, including the final partial chunk.
    samples = (np.arange(513 * 1025 * 4, dtype=np.uint32) % 4096).astype("<u2").reshape(513, 1025, 4)
    image = Image.fromarray(samples, bit_depth=12)
    result = ImageHdr.tone_map(image, bit_depth=16)
    expected = samples.astype(np.float64) / 4095
    color = expected[:, :, :3]
    color = color / (1 + color)
    expected[:, :, :3] = np.where(color <= 0.0031308, color * 12.92, 1.055 * color ** (1 / 2.4) - 0.055)
    assert result.tobytes() == np.floor(expected * 65535 + 0.5).astype("<u2").tobytes()


@pytest.mark.parametrize("transfer", ["pq", "hlg"])
def test_extreme_reference_white_stays_finite(transfer):
    for value, expected in [(0, 0), (255, 255)]:
        result = ImageHdr.tone_map(Image.new("RGB", (1, 1), (value,) * 3), transfer=transfer, primaries="bt2020", reference_white=1e-320)
        assert result.getpixel((0, 0)) == (expected,) * 3
