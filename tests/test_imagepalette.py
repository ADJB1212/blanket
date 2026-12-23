from __future__ import annotations

import errno
import random
from array import array
from io import StringIO
from typing import TYPE_CHECKING

import pytest
from helpers import assert_raises
from PIL import Image as PillowImage, ImagePalette as PillowPalette

from blanket import Image, ImagePalette
from blanket._blanket import palette_remap

if TYPE_CHECKING:
    from pathlib import Path


def test_color_lookup_tracks_palette_layout():
    palette = ImagePalette.ImagePalette("RGB", bytes(range(12)))
    assert palette.colors[(0, 1, 2)] == 0
    palette.mode = "RGBA"
    assert palette.colors[(4, 5, 6, 7)] == 1
    palette.mode = "RGB"
    palette.rawmode = "BGR"
    assert palette.colors[(2, 1, 0)] == 0


def test_array_palette_does_not_require_scalar_truth():
    import numpy as np

    entries = np.arange(6, dtype=np.uint8)
    palette = ImagePalette.ImagePalette(palette=entries)
    assert palette.tobytes() == bytes(range(6))
    assert palette.getcolor((3, 4, 5)) == 1


def test_palette_copy_detaches_from_mutable_views():
    data = bytearray(range(6))
    original = ImagePalette.ImagePalette(palette=memoryview(data))
    copied = original.copy()
    data[0] = 99
    assert copied.tobytes() == bytes(range(6))
    assert original.tobytes()[0] == 99


def test_exhausted_reserved_palette_is_unchanged():
    image = Image.frombytes("P", (255, 1), bytes(range(255)))
    image.info["background"] = 255
    entries = bytes(255 * 3)
    palette = ImagePalette.ImagePalette(palette=entries)
    with pytest.raises(ValueError, match="256 colors"):
        palette.getcolor((1, 2, 3), image)
    assert palette.tobytes() == entries


@pytest.mark.parametrize("storage", [list, bytearray, lambda values: array("B", values)])
def test_color_lookup_tracks_mutable_entries(storage):
    entries = storage([1, 2, 3, 4, 5, 6])
    palette = ImagePalette.ImagePalette(palette=entries)
    assert palette.colors[(1, 2, 3)] == 0
    entries[0] = 7
    assert palette.getcolor((7, 2, 3)) == 0
    assert (1, 2, 3) not in palette.colors
    assert palette.getcolor((1, 2, 3)) == 2


def test_palette_remap_updates_background():
    image = Image.new("P", (1, 1))
    image.putpalette(bytes(range(9)))
    image.info["background"] = 1
    assert image.remap_palette([1, 0]).info["background"] == 0
    assert "background" not in image.remap_palette([2, 0]).info
    assert image.info["background"] == 1


@pytest.mark.parametrize("mode", ["BGR", "RGB;L", "RGBA"])
@pytest.mark.parametrize("wrapped", [False, True])
def test_putpalette_decodes_raw_entries(mode, wrapped):
    entries = bytes(range(12))
    image = Image.new("P", (1, 1))
    reference = PillowImage.new("P", (1, 1))
    if wrapped:
        raw = ImagePalette.raw(mode, entries)
        image.putpalette(raw)
        assert raw.rawmode == mode
    else:
        image.putpalette(entries, mode)
    reference.putpalette(entries, mode)
    assert image.palette.mode == reference.palette.mode
    assert image.getpalette(None) == reference.getpalette(None)


@pytest.mark.parametrize("mode", ["RGBA", "CMYK"])
def test_four_channel_palette_save_load(mode, tmp_path):
    palette = ImagePalette.ImagePalette(mode, bytes(range(256)) * 4)
    path = tmp_path / "colors.pal"
    palette.save(path)
    assert ImagePalette.load(path) == (palette.tobytes(), mode)


def test_gimp_palette_comments_do_not_truncate_entries(tmp_path):
    path = tmp_path / "colors.gpl"
    path.write_bytes(b"GIMP Palette\n" + b"# note\n" * 10 + b"1 2 3\n" * 256)
    assert ImagePalette.load(path) == (bytes([1, 2, 3]) * 256, "RGB")


@pytest.mark.parametrize("factory", [ImagePalette.negative, ImagePalette.wedge])
def test_grayscale_ramps_are_independent(factory):
    palette = factory("RGBA")
    expected = palette.tobytes()
    palette.palette[0] ^= 255
    assert factory("RGBA").tobytes() == expected


def test_sepia_palettes_are_independent_across_equivalent_colors() -> None:
    palette = ImagePalette.sepia("red")
    palette.palette[-3] = 0
    assert ImagePalette.sepia("#ff0000").palette[-3] == 255


def test_linear_tables_are_independent() -> None:
    first = ImagePalette.make_linear_lut(0, 123)
    first[-1] = 0
    assert ImagePalette.make_linear_lut(0, 123)[-1] == 123


def test_gamma_tables_are_independent() -> None:
    first = ImagePalette.make_gamma_lut(2.2)
    first[0] = 255
    assert ImagePalette.make_gamma_lut(2.2)[0] == 0


def test_native_remap_destination_limit() -> None:
    for count in (255, 256):
        mapping, entries = palette_remap(bytes(6), 3, [0] * (count - 1) + [1])
        assert mapping[1] == count - 1
        assert len(entries) == count * 3
    with pytest.raises(ValueError, match="256 entries"):
        palette_remap(bytes(6), 3, [0] * 256 + [1])


def test_gimp_palette_rejects_long_lines(tmp_path: Path) -> None:
    path = tmp_path / "invalid.gpl"
    path.write_bytes(b"GIMP Palette\n" + b"1" * 101 + b"\n")
    assert_raises(OSError, lambda: ImagePalette.load(path))


@pytest.mark.parametrize("container", [list, tuple])
@pytest.mark.parametrize("mode", ["RGB", "RGBA", "CMYK"])
def test_sequence_colors_keep_first_index_and_partial_entry(container, mode):
    entry = tuple(range(len(mode)))
    palette = ImagePalette.ImagePalette(mode, container(entry * 2 + (17, 23)))
    assert palette.colors == {entry: 0, (17, 23): 2}


def test_save_missing_directory(tmp_path: Path) -> None:
    path = tmp_path / "missing" / "palette.txt"
    with pytest.raises(OSError) as exc:
        ImagePalette.wedge().save(path)
    assert exc.value.errno == errno.ENOENT
    assert exc.value.filename == str(path)


def test_save_path(tmp_path: Path) -> None:
    path = tmp_path / "palette.pal"
    palette = ImagePalette.wedge()
    palette.save(path)
    assert ImagePalette.load(path) == (palette.tobytes(), palette.mode)


@pytest.mark.parametrize("segment", [b"", b"0 .5 1", b"0 .5 1 0 0 0 1 1 1 1 1 0", b"0 .5 1 0 0 0 1 1 1 1 1 5 0"])
def test_malformed_gradient_raises_oserror(tmp_path: Path, segment: bytes) -> None:
    path = tmp_path / "invalid.ggr"
    path.write_bytes(b"GIMP Gradient\n1\n" + segment + b"\n")
    with pytest.raises(OSError, match="cannot load palette"):
        ImagePalette.load(path)


def assert_palette(actual: ImagePalette.ImagePalette, expected: PillowPalette.ImagePalette) -> None:
    assert (actual.mode, actual.rawmode, actual.dirty) == (expected.mode, expected.rawmode, expected.dirty)
    assert type(actual.palette) is type(expected.palette)
    assert actual.palette == expected.palette
    try:
        colors = expected.colors
    except ValueError as error:
        with pytest.raises(ValueError, match=str(error)):
            _ = actual.colors
    else:
        assert actual.colors == colors
    assert actual.getdata() == expected.getdata()


@pytest.mark.parametrize("mode", ["RGB", "RGBA", "CMYK"])
@pytest.mark.parametrize("length", [0, 1, 7, 769])
def test_save_pads_partial_entries_and_truncates(mode: str, length: int) -> None:
    data = bytes(i % 256 for i in range(length))
    actual, expected = StringIO(), StringIO()
    ImagePalette.ImagePalette(mode, data).save(actual)
    PillowPalette.ImagePalette(mode, data).save(expected)
    assert actual.getvalue() == expected.getvalue()


@pytest.mark.parametrize("mode", ["RGB", "RGBA", "CMYK"])
@pytest.mark.parametrize("storage", [bytes, bytearray, list, tuple, lambda values: array("B", values)])
def test_storage_copy_and_cache(mode: str, storage: type) -> None:
    data = [1, 2, 3, 4, 1, 2, 3, 4, 1, 2]
    actual = ImagePalette.ImagePalette(mode, storage(data))
    expected = PillowPalette.ImagePalette(mode, storage(data))
    assert_palette(actual, expected)
    assert actual.colors is actual.colors
    assert actual.tostring() == expected.tostring() == bytes(data)
    actual.dirty = expected.dirty = 1
    copied = actual.copy()
    assert_palette(copied, expected.copy())
    assert copied.colors is not actual.colors
    actual.palette = expected.palette = bytearray([7] * len(mode))
    assert_palette(actual, expected)
    assert copied.tobytes() == bytes(data)
    custom = {(2, 4, 6): 17}
    actual.colors = custom
    assert actual.colors is custom


@pytest.mark.parametrize("data", [None, [], b"", bytearray()])
def test_empty_constructor(data: object) -> None:
    assert_palette(ImagePalette.ImagePalette(palette=data), PillowPalette.ImagePalette(palette=data))


@pytest.mark.parametrize("mode", ["RGB", "RGBA"])
def test_color_allocation(mode: str) -> None:
    actual = ImagePalette.ImagePalette(mode)
    expected = PillowPalette.ImagePalette(mode)
    for color in [(1, 2, 3), (1, 2, 3, 255), (4, 5, 6), (1, 2, 3)]:
        assert actual.getcolor(color) == expected.getcolor(color)
        assert_palette(actual, expected)


@pytest.mark.parametrize(("mode", "color"), [("RGB", ()), ("RGB", (1, 2)), ("RGB", (1, 2, 256)), ("RGBA", (1, 2, 3, 4, 5)), ("CMYK", (1, 2, 3))])
def test_invalid_color_leaves_reserved_slots_and_palette_unchanged(mode: str, color: tuple[int, ...]) -> None:
    palette = ImagePalette.ImagePalette(mode)
    image = Image.new("P", (1, 1))
    image.info["background"] = 0
    with pytest.raises(ValueError):
        palette.getcolor(color, image)
    assert palette.tobytes() == b""
    assert palette.colors == {}


def test_color_allocation_requires_mutable_storage(monkeypatch: pytest.MonkeyPatch) -> None:
    palette = ImagePalette.ImagePalette(palette=b"\x01\x02\x03")
    monkeypatch.setattr(palette, "_new_color_index", lambda *args: 1)
    assert_raises(TypeError, lambda: palette.getcolor((4, 5, 6)), match="color allocation requires a bytearray palette")


@pytest.mark.parametrize("color", ["red", [1, 2, 3], 0, None, (1, 2, 3, 0), (-1, 2, 3), (256, 2, 3), (1.0, 2, 3)])
def test_invalid_color(color: object) -> None:
    with pytest.raises(Exception) as reference:
        PillowPalette.ImagePalette().getcolor(color)
    with pytest.raises(type(reference.value)) as actual:
        ImagePalette.ImagePalette().getcolor(color)
    assert str(actual.value) == str(reference.value)


@pytest.mark.parametrize("reserved", [{}, {"background": 0}, {"background": 0, "transparency": 1}, {"transparency": (0, 0, 0)}])
def test_reserved_indices(reserved: dict[str, object]) -> None:
    actual = ImagePalette.ImagePalette()
    expected = PillowPalette.ImagePalette()
    image = PillowImage.new("P", (1, 1))
    image.info.update(reserved)
    for color in [(2, 4, 6), (7, 8, 9)]:
        assert actual.getcolor(color, image) == expected.getcolor(color, image)
        assert_palette(actual, expected)


def test_full_palette_reuse_ignores_pa_alpha_histogram() -> None:
    image = Image.new("PA", (1, 1), (255, 253))
    image.info["background"] = 254
    palette = ImagePalette.wedge()
    assert palette.getcolor((2, 4, 6), image) == 253
    assert len(palette.tobytes()) == 256 * 3


def test_full_palette_and_reuse() -> None:
    actual = ImagePalette.wedge()
    expected = PillowPalette.wedge()
    color = (2, 4, 6)
    for palette in (actual, expected):
        assert_raises(ValueError, lambda: palette.getcolor(color), match="cannot allocate more than 256 colors")
    image = PillowImage.new("P", (1, 1))
    image.info["transparency"] = 255
    actual_data, expected_data = actual.palette, expected.palette
    assert actual.getcolor(color, image) == expected.getcolor(color, image) == 254
    assert actual_data == expected_data
    assert_palette(actual, expected)
    full = PillowImage.frombytes("P", (256, 1), bytes(range(256)))
    for palette in (actual, expected):
        assert_raises(ValueError, lambda: palette.getcolor((5, 6, 7), full), match="cannot allocate more than 256 colors")
    # Blanket images can provide the same histogram/info allocation context.
    gray = Image.frombytes("L", (1, 1), b"\0")
    assert ImagePalette.wedge().getcolor(color, gray) == 255


@pytest.mark.parametrize("rawmode", ["RGB", "RGB;L", "RGBA", "BGR", "BGR;L"])
def test_raw_palette(rawmode: str) -> None:
    data = bytearray(range(24))
    actual, expected = ImagePalette.raw(rawmode, data), PillowPalette.raw(rawmode, data)
    assert_palette(actual, expected)
    assert isinstance(actual.getdata()[1], bytes)
    assert_palette(actual.copy(), expected.copy())
    if rawmode == "RGB":
        assert actual.tobytes() == bytes(data)
        return
    for operation in (actual.tobytes, actual.tostring, lambda: actual.getcolor((1, 2, 3)), lambda: actual.save(StringIO())):
        assert_raises(ValueError, operation, match="palette contains raw palette data")


@pytest.mark.parametrize("factory", ["wedge", "negative", "random"])
@pytest.mark.parametrize("mode", ["RGB", "RGBA", "CMYK"])
def test_factories(factory: str, mode: str) -> None:
    state = random.getstate()
    try:
        random.seed(17)
        actual = getattr(ImagePalette, factory)(mode)
        actual_state = random.getstate()
        random.seed(17)
        expected = getattr(PillowPalette, factory)(mode)
        assert random.getstate() == actual_state
        if mode:
            assert_palette(actual, expected)
        else:
            assert actual.palette == expected.palette
    finally:
        random.setstate(state)


@pytest.mark.parametrize("white", ["#fff0c0", "red", "rebeccapurple", "#123", "#1234", "rgb(10, 20, 30)", "hsl(120, 50%, 50%)"])
def test_sepia(white: str) -> None:
    assert_palette(ImagePalette.sepia(white), PillowPalette.sepia(white))


@pytest.mark.parametrize("white", [-100, 0, 1, 128, 255, 256, 12.5, 0.1, 10**30])
def test_linear_lut(white: float) -> None:
    assert ImagePalette.make_linear_lut(0, white) == PillowPalette.make_linear_lut(0, white)
    assert_raises(NotImplementedError, lambda: ImagePalette.make_linear_lut(1, white), match="unavailable when black is non-zero")


def test_linear_lut_all_byte_endpoints() -> None:
    for white in range(256):
        assert ImagePalette.make_linear_lut(0, white) == PillowPalette.make_linear_lut(0, white)


@pytest.mark.parametrize("white", [-(2**63), 2**63 - 1, -1, 256])
def test_native_linear_lut_wide_fallback(white: int) -> None:
    from blanket._blanket import palette_linear, palette_sepia

    assert palette_linear(white) == [white * value // 255 for value in range(256)]
    channels = (white, 240, 0)
    assert palette_sepia(channels) == [channel * value // 255 for value in range(256) for channel in channels]


@pytest.mark.parametrize("exp", [0, 0.01, 0.5, 1, 1.8, 2.2, 10, float("inf"), float("nan"), -1])
def test_gamma_lut(exp: float) -> None:
    try:
        expected = PillowPalette.make_gamma_lut(exp)
    except Exception as error:
        assert_raises(type(error), lambda: ImagePalette.make_gamma_lut(exp))
    else:
        assert ImagePalette.make_gamma_lut(exp) == expected


@pytest.mark.parametrize("mode", ["RGB", "RGBA", "CMYK"])
def test_save(mode: str, tmp_path: Path) -> None:
    actual = ImagePalette.ImagePalette(mode, [1, 2, 3, 4])
    expected = PillowPalette.ImagePalette(mode, [1, 2, 3, 4])
    stream, reference = StringIO(), StringIO()
    actual.save(stream)
    expected.save(reference)
    assert not stream.closed
    assert stream.getvalue() == reference.getvalue()
    path = tmp_path / "palette.pal"
    actual.save(str(path))
    assert path.read_text() == reference.getvalue()
    if mode == "RGB":
        assert ImagePalette.load(str(path)) == PillowPalette.load(str(path))


@pytest.mark.parametrize("mode", ["", "L", "custom"])
@pytest.mark.parametrize("factory", ["ImagePalette", "wedge", "negative", "random"])
def test_unsupported_palette_modes(mode: str, factory: str) -> None:
    for module in (ImagePalette, PillowPalette):
        assert_raises(ValueError, lambda: getattr(module, factory)(mode), match="unsupported palette mode")


@pytest.mark.parametrize(
    "payload",
    [
        b"",
        b"# comment\n",
        b"0 255 0 0\n17 10\n255 1 2 3\n256 9\n-1 0\n",
        b"GIMP Palette\nName: Example\nColumns: 2\n#\n255 0 0 Red\n0 255 0 Green\n",
        b"GIMP Palette\n",
        b"GIMP Palette\n" + b"1 2 3\n" * 270,
        b"garbage",
        b"\n",
        b"0 256 0 0\n",
        b"GIMP Palette\n1 2\n",
        b"1" * 101,
        b"GIMP Gradient\n0\n",
        b"GIMP Gradient\n1\n0 .5 1 0 0 0 1 1 1 1 1 0 1\n",
    ],
)
def test_load_formats_and_errors(payload: bytes, tmp_path: Path) -> None:
    path = tmp_path / "palette"
    path.write_bytes(payload)
    try:
        expected = PillowPalette.load(str(path))
    except Exception as error:
        with pytest.raises(type(error)) as actual:
            ImagePalette.load(str(path))
        assert str(actual.value) == str(error)
    else:
        assert ImagePalette.load(str(path)) == expected


@pytest.mark.parametrize("kind", range(5))
@pytest.mark.parametrize("middle", [0, 0.2, 0.5, 0.9])
@pytest.mark.parametrize("named", [False, True])
def test_gradient_blends(kind: int, middle: float, named: bool, tmp_path: Path) -> None:
    name = "Name: Sample\n" if named else ""
    payload = f"GIMP Gradient\n{name}2\n0 {middle * 0.5} .5 0 .2 .8 0 1 .7 .3 1 {kind} 0\n.5 .8 1 1 .7 .3 1 .1 .9 .4 .2 {kind} 0\n"
    path = tmp_path / "gradient.ggr"
    path.write_text(payload)
    assert ImagePalette.load(str(path)) == PillowPalette.load(str(path))
