from __future__ import annotations

from io import BytesIO, StringIO
from typing import TYPE_CHECKING

import pytest
from helpers import assert_raises, image_buffer
from PIL import features as pillow_features

from blanket import Image, __version__, features


@pytest.mark.parametrize("codec,feature", [("jpg", "jpg"), ("jpg_2000", "jpg_2000"), ("zip", "png"), ("libtiff", "libtiff")])
def test_pillow_codec_queries(codec: str, feature: str) -> None:
    assert features.check_codec(codec) == features.check(feature)
    assert features.version_codec(codec) == features.version(feature)
    assert_raises(ValueError, lambda: features.check_codec("unknown"), match="Unknown codec")
    assert_raises(ValueError, lambda: features.version_codec("unknown"), match="Unknown codec")


if TYPE_CHECKING:
    from collections.abc import Callable


@pytest.mark.parametrize("feature", ["blanket", "png", "jpg", "jxl", "libtiff", "webp", "avif", "libheif", "bmp", "gif", "ico", "pdf", "littlecms2", "libjpeg_turbo", "ppm", "pam", "tga", "dds", "qoi", "jpg_2000"])
def test_available_features(feature: str) -> None:
    assert features.check(feature) is True
    assert feature in features.get_supported()
    if feature != "pdf":
        assert isinstance(features.version(feature), str)
        assert features.version(feature)


@pytest.mark.parametrize("format", ["PNG", "JPEG", "JXL", "TIFF", "WEBP", "AVIF", "HEIF", "BMP", "GIF", "ICO", "PDF", "SVG", "PPM", "PAM", "TGA", "QOI", "JPEG2000", "PCX", "SGI", "XBM", "XPM", "MSP", "PALM"])
def test_encoding_capabilities_can_encode(format: str) -> None:
    capability = features.encoding_capabilities(format)
    if capability is None:
        assert format == "HEIF" and not features.check("heif_encoder")
        return
    assert capability.format == format
    assert capability.compression_methods
    for mode, depths in capability.mode_depths:
        for depth in depths:
            image = Image.new(mode, (32, 32))
            if depth in (10, 12, 16):
                image = image.convert(mode, bit_depth=depth)
            stream = image_buffer(image, format)
            assert stream.getvalue(), (format, mode, depth)


def test_encoding_query_validation_and_aliases(monkeypatch: pytest.MonkeyPatch) -> None:
    for alias, name in (("jpg", "JPEG"), ("tif", "TIFF"), ("jp2", "JPEG2000"), ("heic", "HEIF")):
        assert features.encoding_capabilities(alias) == features.encoding_capabilities(name)
    for name in ("DDS", "EPS", "FITS", "SPIDER", "PIXAR", "SUN"):
        assert features.encoding_capabilities(name) is None
    assert_raises(TypeError, lambda: features.encoding_capabilities(None))
    assert_raises(ValueError, lambda: features.encoding_capabilities("unknown"))
    monkeypatch.setattr(features, "_feature_info", lambda name: (name != "heif_encoder", None))
    assert features.encoding_capabilities("HEIF") is None


def test_encoding_animation_options() -> None:
    assert features.encoding_capabilities("PNG").animation_options == ("save_all", "append_images", "duration", "loop", "disposal", "blend", "default_image", "optimize_frames", "shared_palette", "alpha_threshold")
    assert features.encoding_capabilities("GIF").animation_options == ("save_all", "append_images", "duration", "loop", "disposal", "optimize_frames", "shared_palette", "alpha_threshold")
    assert features.encoding_capabilities("WEBP").animation_options == ("save_all", "append_images", "duration", "loop")
    assert features.encoding_capabilities("PDF").multipage
    assert not features.encoding_capabilities("PDF").animation_options


@pytest.mark.parametrize("format", ["PNG", "GIF", "WEBP"])
def test_reported_animation_depths_can_encode(format: str) -> None:
    capability = features.encoding_capabilities(format)
    for mode, depths in capability.animation_mode_depths:
        for depth in depths:
            first = Image.new(mode, (8, 8), (40, 80, 120, 255))
            second = Image.new(mode, (8, 8), (120, 80, 40, 255))
            if depth > 8:
                first = first.convert(mode, bit_depth=depth)
                second = second.convert(mode, bit_depth=depth)
            stream = image_buffer(first, format, save_all=True, append_images=[second], duration=[100, 200], loop=2)
            reopened = Image.open(BytesIO(stream.getvalue()))
            assert reopened.n_frames == 2
            assert reopened.info["loop"] == 2


def test_reported_tiff_compression_methods_can_encode() -> None:
    capability = features.encoding_capabilities("TIFF")
    for method in capability.compression_methods:
        stream = image_buffer(Image.new("RGB", (8, 8), (40, 80, 120)), "TIFF", compression=method)
        assert Image.open(BytesIO(stream.getvalue())).size == (8, 8)


@pytest.mark.parametrize(("alias", "name"), [("jpeg", "jpg"), ("jpegxl", "jxl"), ("tiff", "libtiff"), ("heic", "heif")])
def test_aliases(alias: str, name: str) -> None:
    assert features.check(alias) == features.check(name)
    assert features.version(alias) == features.version(name)
    assert alias not in features.get_supported()


def test_package_and_backend_versions() -> None:
    assert features.version("blanket") == __version__
    assert features.version("pdf") is None
    assert features.version("jpg") == features.version("libjpeg_turbo")
    for name in ("jxl", "webp", "libheif", "littlecms2"):
        version = features.version(name)
        assert version is not None
        assert all(part.isdecimal() for part in version.split("."))
    for name, prefix in (("png", "png "), ("jpg", "turbojpeg "), ("libtiff", "tiff "), ("gif", "gif "), ("bmp", "image "), ("avif", "libaom ")):
        assert features.version(name).startswith(prefix)


@pytest.mark.parametrize("feature", ["pil", "tkinter", "freetype2", "zlib", "raqm", "fribidi", "harfbuzz", "mozjpeg", "zlib_ng", "libimagequant", "xcb"])
def test_unavailable_pillow_features(feature: str) -> None:
    assert features.check(feature) is False
    assert features.version(feature) is None


def test_unknown_features_match_pillow() -> None:
    for module in (features, pillow_features):
        with pytest.warns(UserWarning, match="Unknown feature 'not_a_feature'"):
            assert module.check("not_a_feature") is False
        assert module.version("not_a_feature") is None


@pytest.mark.parametrize("value", [None, 1, [], {}])
@pytest.mark.parametrize("function", [features.check, features.version])
def test_feature_name_requires_string(function: Callable, value: object) -> None:
    assert_raises(TypeError, lambda: function(value), match="feature must be a string")


@pytest.mark.parametrize(("feature", "format"), [("png", "PNG"), ("jpg", "JPEG"), ("jxl", "JXL"), ("libtiff", "TIFF"), ("webp", "WEBP"), ("avif", "AVIF"), ("bmp", "BMP"), ("gif", "GIF"), ("ico", "ICO")])
def test_reported_codecs_can_save_and_open(feature: str, format: str) -> None:
    assert features.check(feature)
    stream = image_buffer(Image.new("RGB", (32, 32), (60, 120, 180)), format)
    assert Image.open(BytesIO(stream.getvalue())).size == (32, 32)


def test_heif_runtime_capabilities() -> None:
    decode, encode = features.check("heif_decoder"), features.check("heif_encoder")
    assert features.check("heif") == (decode and encode)
    for feature, available in (("heif_decoder", decode), ("heif_encoder", encode), ("heif", decode and encode)):
        assert features.version(feature) == (features.version("libheif") if available else None)
    if encode:
        stream = image_buffer(Image.new("RGB", (32, 32), (60, 120, 180)), "HEIF")
        if decode:
            assert Image.open(BytesIO(stream.getvalue())).size == (32, 32)


def test_blanketinfo_stream_and_default_stdout(capsys: pytest.CaptureFixture[str]) -> None:
    report = StringIO()
    assert features.blanketinfo(report) is None
    output = report.getvalue()
    assert f"Blanket {__version__}" in output
    assert "Python " in output
    assert "Platform " in output
    assert "png: available (png " in output
    assert "PNG: open, save" in output
    assert "PDF: save" in output
    assert "PDF: open" not in output
    features.blanketinfo(supported_formats=False)
    output = capsys.readouterr().out
    assert "Backend support:" in output
    assert "Formats " not in output


@pytest.mark.parametrize(("decode", "encode"), [(False, False), (True, False), (False, True), (True, True)])
def test_partial_heif_plugin_report(monkeypatch: pytest.MonkeyPatch, decode: bool, encode: bool) -> None:
    original = features._feature_info

    def info(feature: str) -> tuple[bool, str | None] | None:
        if feature in ("heif", "heif_decoder", "heif_encoder"):
            available = {"heif": decode and encode, "heif_decoder": decode, "heif_encoder": encode}[feature]
            return available, "1.2.3" if available else None
        return original(feature)

    monkeypatch.setattr(features, "_feature_info", info)
    assert features.check("heif") == (decode and encode)
    assert ("heif_decoder" in features.get_supported()) == decode
    assert ("heif_encoder" in features.get_supported()) == encode
    report = StringIO()
    features.blanketinfo(report)
    expected = ", ".join(name for name, available in (("open", decode), ("save", encode)) if available) or "unavailable"
    assert f"HEIF/HEIC: {expected}\n" in report.getvalue()
