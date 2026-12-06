from __future__ import annotations

import struct
import zlib
from io import BytesIO
from typing import TYPE_CHECKING

import pytest
from helpers import assert_image_properties, assert_pixels_equal, assert_raises, encode_image, image_buffer
from PIL import Image as PillowImage, PdfParser

from blanket import Image, ImageSequence, PngImagePlugin, UnidentifiedImageError
from blanket.Compressor import LosslessImageCompressor

if TYPE_CHECKING:
    from pathlib import Path


def animation(format: str = "PNG", **options: object) -> Image.Image:
    frames = [PillowImage.new("RGBA", (9, 7), color) for color in ("red", "green", "blue")]
    stream = image_buffer(frames[0], format, save_all=True, append_images=frames[1:], duration=[20, 40, 60], loop=2, **options)
    return Image.open(stream)


def test_apng_rgba_deltas_preserve_transparent_colors_and_sources() -> None:
    first = Image.new("RGBA", (17, 9), (10, 20, 30, 0))
    second = first.copy()
    second.putpixel((16, 8), (40, 50, 60, 0))
    third = second.copy()
    third.putpixel((0, 0), (70, 80, 90, 128))
    frames = [first, second, third, third.copy()]
    originals = [frame.tobytes() for frame in frames]
    stream = image_buffer(first, "PNG", save_all=True, append_images=frames[1:], duration=[10, 20, 30, 40], disposal=0, blend=0)
    actual = Image.open(stream)
    reference = PillowImage.open(stream)
    assert actual.n_frames == reference.n_frames == 3
    for position, duration in enumerate([10, 20, 70]):
        actual.seek(position)
        reference.seek(position)
        assert actual.tobytes() == reference.tobytes() == originals[position]
        assert actual.info["duration"] == reference.info["duration"] == duration
    assert [frame.tobytes() for frame in frames] == originals


@pytest.mark.parametrize("default_image", [False, True])
@pytest.mark.parametrize("depth", [8, 16])
def test_apng_optimized_frames_restore_previous_and_keep_timing(default_image: bool, depth: int) -> None:
    first = Image.new("RGBA", (51, 41), (10, 20, 30, 0))
    middle = first.copy()
    middle.paste((100, 200, 230, 127), (3, 4, 46, 39))
    last = first.copy()
    last.putpixel((5, 6), (40, 50, 60, 127))
    frames = [frame.convert("RGBA", bit_depth=depth) for frame in (first, middle, last, last)]
    fallback = [Image.new("RGBA", first.size, "red").convert("RGBA", bit_depth=depth)] if default_image else []
    source, *rest = fallback + frames
    durations = [23.5, 31, 47, 59]
    options = {"save_all": True, "append_images": rest, "default_image": default_image, "duration": durations, "loop": 3}
    data = source.encode("PNG", optimize_frames=True, **options)
    assert len(data) < len(source.encode("PNG", **options))
    for lazy in (False, True):
        with Image.decode(data, lazy=lazy) as image:
            assert image.n_frames == len(frames) + len(fallback)
            assert image.info["loop"] == 3
            for i, frame in enumerate(fallback + frames):
                image.seek(i)
                assert image.bit_depth == depth
                assert image.tobytes() == frame.tobytes()
                if i >= len(fallback):
                    assert image.info["duration"] == durations[i - len(fallback)]
                    assert image.info["disposal"] == (2 if i - len(fallback) == 1 else 0)
    if depth == 8:
        with PillowImage.open(BytesIO(data)) as image:
            for i, frame in enumerate(fallback + frames):
                image.seek(i)
                assert image.convert("RGBA").tobytes() == frame.tobytes()


@pytest.mark.parametrize("shared", [False, True])
def test_gif_optimized_rectangles_preserve_playback(shared: bool) -> None:
    first = Image.new("RGB", (64, 48), "red")
    second = first.copy()
    second.putpixel((34, 19), (0, 0, 255))
    frames = [first, second, second.copy(), first.copy()]
    options = {"save_all": True, "append_images": frames[1:], "duration": [20, 30, 40, 50], "loop": 2}
    if shared:
        options["shared_palette"] = 2
    data = first.encode("GIF", optimize_frames=True, **options)
    assert len(data) < len(first.encode("GIF", **options))
    with PillowImage.open(BytesIO(data)) as image:
        assert image.n_frames == 4
        for i, frame in enumerate(frames):
            image.seek(i)
            if i:
                assert image.tile[0][1] == ((34, 19, 35, 20) if i != 2 else (0, 0, 1, 1))
            assert image.convert("RGB").tobytes() == frame.tobytes()
            assert image.info["duration"] == (i + 2) * 10
        assert image.info["loop"] == 2
    assert [frame.convert("RGB").tobytes() for frame in ImageSequence.all_frames(Image.decode(data))] == [frame.tobytes() for frame in frames]


def test_gif_optimized_transparent_frame_preserves_explicit_disposal() -> None:
    first = Image.new("RGBA", (64, 48), "red")
    overlay = Image.new("RGBA", first.size)
    overlay.putpixel((34, 19), (0, 0, 255, 255))
    options = {"save_all": True, "append_images": [overlay, overlay], "duration": [30, 40, 50], "disposal": [1, 3, 2], "shared_palette": 3}
    baseline = Image.decode(first.encode("GIF", **options))
    data = first.encode("GIF", optimize_frames=True, **options)
    with PillowImage.open(BytesIO(data)) as image:
        image.seek(1)
        assert image.tile[0][1] == (34, 19, 35, 20)
        assert image.disposal_method == 3
        image.seek(2)
        assert image.tile[0][1] == (0, 0, 64, 48)
    with Image.decode(data, lazy=True) as image:
        for i, frame in enumerate(ImageSequence.all_frames(baseline)):
            image.seek(i)
            assert image.convert("RGBA").tobytes() == frame.convert("RGBA").tobytes()
            assert image.info["disposal"] == frame.info["disposal"]
            assert image.info["duration"] == frame.info["duration"]


@pytest.mark.parametrize("format", ["GIF", "PNG"])
def test_shared_palette_stability_transparency_and_interoperability(format: str) -> None:
    first = Image.new("RGBA", (12, 8), (255, 0, 0, 255))
    second = first.copy()
    first.putpixel((0, 0), (10, 20, 30, 25))
    second.putpixel((1, 1), (0, 0, 255, 255))
    second.putpixel((11, 7), (255, 0, 0, 0))
    with pytest.raises(ValueError, match="alpha_threshold"):
        ImageSequence.shared_palette([first, second], 3)
    with pytest.raises(ValueError, match="room for both"):
        ImageSequence.shared_palette([first, second], 1, alpha_threshold=128)
    indexed = ImageSequence.shared_palette([first, second], 3, alpha_threshold=128)
    assert indexed[0].getpalette("RGBA") == indexed[1].getpalette("RGBA")
    assert indexed[0].getpixel((3, 3)) == indexed[1].getpixel((3, 3))
    assert indexed[0].getpixel((0, 0)) == indexed[1].getpixel((11, 7)) == 0
    assert indexed[0].convert("RGBA").getpixel((3, 3)) == (255, 0, 0, 255)
    assert indexed[1].convert("RGBA").getpixel((1, 1)) == (0, 0, 255, 255)
    data = first.encode(format, save_all=True, append_images=[second], shared_palette=3, alpha_threshold=128, optimize_frames=True, duration=[20, 30])
    for opener in (Image.open, PillowImage.open):
        with opener(BytesIO(data)) as image:
            for i, frame in enumerate(indexed):
                image.seek(i)
                assert image.convert("RGBA").tobytes() == frame.convert("RGBA").tobytes()
    assert first.getpixel((0, 0)) == (10, 20, 30, 25)


@pytest.mark.parametrize("lazy", [False, True])
def test_sequence_edits_preserve_playback_and_positions(lazy: bool) -> None:
    fallback = Image.new("RGBA", (9, 7), "red")
    frames = [Image.new("RGBA", fallback.size, color) for color in ("green", "blue")]
    source = Image.decode(fallback.encode("PNG", save_all=True, append_images=frames, default_image=True, duration=[40, 60]), lazy=lazy)
    source.seek(2)
    trimmed = ImageSequence.trim(source, -1)
    assert len(trimmed) == 1
    assert trimmed[0].getpixel((0, 0)) == (0, 0, 255, 255)
    assert not {"default_image", "blend", "disposal"} & trimmed[0].info.keys()
    joined = ImageSequence.concatenate(trimmed, source)
    retimed = ImageSequence.retime(joined, 2)
    assert [frame.info["duration"] for frame in retimed] == [30, 20, 30]
    data = retimed[0].encode("PNG", save_all=True, append_images=retimed[1:], optimize_frames=True)
    assert [frame.info["duration"] for frame in ImageSequence.all_frames(Image.decode(data))] == [30, 20, 30]
    with pytest.raises(ValueError, match="matching"):
        ImageSequence.concatenate(source, Image.new("RGBA", (1, 1)))
    with pytest.raises(ValueError, match="at least one"):
        ImageSequence.trim(source, 0, 0)
    with pytest.raises(ValueError, match="finite and positive"):
        ImageSequence.retime(source, float("nan"))
    assert source.tell() == 2
    assert source.info["duration"] == 60


@pytest.mark.parametrize("first_mode,second_mode", [("RGB", "LA"), ("P", "L"), ("P", "LA"), ("RGB", "P"), ("L", "PA")])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("transparent_palette", [False, True])
def test_apng_mixed_modes_preserve_frame_colors(first_mode, second_mode, reverse, transparent_palette) -> None:
    colors = {"RGB": (200, 10, 20), "L": 1, "LA": (150, 0), "P": 0, "PA": (0, 73)}
    frames = [Image.new(mode, (2, 2), colors[mode]) for mode in (first_mode, second_mode)]
    for frame in frames:
        if frame.mode in ("P", "PA"):
            frame.putpalette([255, 0, 0, 0, 255, 0] + [0] * 762)
            if frame.mode == "P" and transparent_palette:
                frame.info["transparency"] = 0
    if reverse:
        frames.reverse()
    expected = [frame.convert("RGBA").tobytes() for frame in frames]
    data = frames[0].encode("PNG", save_all=True, append_images=frames[1:], duration=[10, 20], blend=0)
    for opener in (Image.open, PillowImage.open):
        with opener(BytesIO(data)) as image:
            assert image.n_frames == 2
            for position, pixels in enumerate(expected):
                image.seek(position)
                assert image.convert("RGBA").tobytes() == pixels
    assert [frame.convert("RGBA").tobytes() for frame in frames] == expected


@pytest.mark.parametrize("mode,palette_alpha", [("P", False), ("RGB", False), ("L", False), ("P", True)])
def test_apng_preserves_per_frame_transparency(mode, palette_alpha) -> None:
    first = Image.new(mode, (2, 2), (255, 0, 0) if mode == "RGB" else 0)
    if mode == "P":
        first.putpalette([255, 0, 0, 0, 255, 0] + [0] * 762)
    second = first.copy()
    if palette_alpha:
        first.putpalette([255, 0, 0, 255, 0, 255, 0, 255], "RGBA")
        second.putpalette([255, 0, 0, 0, 0, 255, 0, 255], "RGBA")
    else:
        first.info["transparency"] = (0, 255, 0) if mode == "RGB" else 1
        second.info["transparency"] = (255, 0, 0) if mode == "RGB" else 0
    expected = [frame.convert("RGBA").tobytes() for frame in (first, second)]
    data = first.encode("PNG", save_all=True, append_images=[second], duration=[10, 20], blend=0)
    for opener in (Image.open, PillowImage.open):
        with opener(BytesIO(data)) as image:
            assert image.n_frames == 2
            for position, pixels in enumerate(expected):
                image.seek(position)
                assert image.convert("RGBA").tobytes() == pixels


@pytest.mark.parametrize("format", ["GIF", "WEBP", "PNG"])
def test_navigation_metadata_mutation_and_copy(format: str) -> None:
    image = animation(format, **({"lossless": True} if format == "WEBP" else {}))
    assert image.n_frames == 3
    assert image.is_animated
    assert image.tell() == 0
    for i, duration in enumerate((20, 40, 60)):
        image.seek(i)
        assert image.tell() == i
        assert image.info["duration"] == duration
        assert image.info["loop"] == 2
    image.putpixel((0, 0), (50, 60, 70, 255))
    image.info["custom"] = "third"
    copied = image.copy()
    assert copied.n_frames == 1
    assert not copied.is_animated
    assert copied.tell() == 0
    image.seek(0)
    assert "custom" not in image.info
    image.seek(2)
    assert image.convert("RGBA").getpixel((0, 0)) == (50, 60, 70, 255)
    assert image.info["custom"] == "third"
    for frame in (-1, 3, 100):
        assert_raises(EOFError, lambda: image.seek(frame))
        assert image.tell() == 2
    assert_raises(TypeError, lambda: image.seek(1.5))
    image.close()
    for operation in (lambda: image.seek(0), image.tell, image.load):
        assert_raises(ValueError, operation, match="closed")
    assert copied.convert("RGBA").getpixel((0, 0)) == (50, 60, 70, 255)


def test_static_navigation_and_sequence_protocol() -> None:
    still = Image.new("L", (2, 3), 7)
    assert (still.n_frames, still.is_animated, still.tell()) == (1, False, 0)
    still.seek(0)
    assert_raises(EOFError, lambda: still.seek(1))
    image = animation()
    iterator = ImageSequence.Iterator(image)
    assert iter(iterator) is iterator
    assert iterator[1] is image
    assert image.tell() == 1
    assert [frame.tell() for frame in iterator] == [0, 1, 2]
    assert image.tell() == 2
    frames = ImageSequence.all_frames([still, image], lambda frame: frame.convert("RGB"))
    assert len(frames) == 4
    assert image.tell() == 2
    assert all(frame.n_frames == 1 and frame.mode == "RGB" for frame in frames)
    frames[-1].putpixel((0, 0), (1, 2, 3))
    assert image.getpixel((0, 0)) != (1, 2, 3, 255)

    def fail(frame: Image.Image) -> Image.Image:
        raise RuntimeError("callback")

    assert_raises(RuntimeError, lambda: ImageSequence.all_frames(image, fail), match="callback")
    assert image.tell() == 2


@pytest.mark.parametrize("lazy", [False, True])
def test_gif_keeps_transparent_index_only_on_palette_frames(lazy):
    first = Image.new("RGBA", (3, 2), (255, 0, 0, 0))
    first.putpixel((0, 0), (255, 0, 0, 255))
    second = Image.new("RGBA", first.size, "blue")
    data = first.encode("GIF", save_all=True, append_images=[second])

    with Image.decode(data, lazy=lazy) as image:
        assert image.mode == "P"
        transparent = image.info["transparency"]
        assert image.getpixel((1, 0)) == transparent
        image.seek(1)
        assert image.mode == "RGBA"
        assert "transparency" not in image.info
        assert image.tobytes() == second.tobytes()
        image.seek(0)
        assert image.info["transparency"] == transparent


@pytest.mark.parametrize("format", ["GIF", "WEBP", "PNG"])
@pytest.mark.parametrize("writer", ["pillow", "blanket"])
def test_animation_interoperability(format: str, writer: str) -> None:
    module = Image if writer == "blanket" else PillowImage
    frames = [module.new("RGBA", (11, 9), (0, 0, 0, 0)) for _ in range(3)]
    for i, frame in enumerate(frames):
        for y in range(2, 6):
            for x in range(i * 3, i * 3 + 3):
                frame.putpixel((x, y), ((255, 0, 0, 255), (0, 255, 0, 255), (0, 0, 255, 255))[i])
    stream = BytesIO()
    options = {"lossless": True} if format == "WEBP" else {"disposal": 2} if format == "GIF" and writer == "pillow" else {}
    frames[0].save(stream, format, save_all=True, append_images=frames[1:], duration=[20, 40, 60], loop=3, **options)
    actual = Image.open(stream)
    expected = PillowImage.open(stream)
    assert actual.n_frames == expected.n_frames == 3
    assert actual.info["loop"] == expected.info["loop"] == 3
    for i in range(3):
        actual.seek(i)
        expected.seek(i)
        assert actual.convert("RGBA").tobytes() == expected.convert("RGBA").tobytes()
        expected.load()
        assert actual.info["duration"] == expected.info["duration"]
        if writer == "blanket":
            assert actual.convert("RGBA").tobytes() == frames[i].convert("RGBA").tobytes()


@pytest.mark.parametrize(("format", "disposal"), [("GIF", 1), ("GIF", 2), ("GIF", 3), ("PNG", 0), ("PNG", 1), ("PNG", 2)])
def test_partial_frames_and_disposal(format: str, disposal: int) -> None:
    frames = [PillowImage.new("RGBA", (13, 7), (0, 0, 0, 0)) for _ in range(3)]
    frames[0].paste("red", (0, 0, 5, 5))
    frames[1].paste("green", (4, 2, 9, 7))
    frames[2].paste("blue", (8, 0, 13, 5))
    stream = image_buffer(frames[0], format, save_all=True, append_images=frames[1:], disposal=[disposal] * 3, duration=30)
    actual, expected = Image.open(stream), PillowImage.open(stream)
    for i in range(3):
        actual.seek(i)
        expected.seek(i)
        assert actual.convert("RGBA").tobytes() == expected.convert("RGBA").tobytes()


@pytest.mark.parametrize("writer", ["pillow", "blanket"])
def test_apng_separate_default_image(writer: str) -> None:
    module = Image if writer == "blanket" else PillowImage
    frames = [module.new("RGBA", (5, 3), color) for color in ("red", "green", "blue")]
    stream = image_buffer(frames[0], "PNG", save_all=True, append_images=frames[1:], default_image=True, duration=[40, 60], loop=4)
    actual = Image.open(stream)
    expected = PillowImage.open(stream)
    assert actual.n_frames == 3
    assert actual.info["default_image"] is True
    assert "duration" not in actual.info
    for i in range(3):
        actual.seek(i)
        expected.seek(i)
        assert actual.tobytes() == expected.tobytes() == frames[i].tobytes()
        if i:
            assert actual.info["duration"] == [40, 60][i - 1]


@pytest.mark.parametrize("depth", [8, 10, 12, 16])
def test_apng_sample_precision(depth: int) -> None:
    frames = []
    for i in (1, 2):
        maximum = (1 << depth) - 1
        raw = bytes([17 * i, 29 * i, 51 * i, 255]) if depth == 8 else struct.pack("<4H", 17 * i, maximum // 2, maximum - 1, maximum)
        frames.append(Image.frombytes("RGBA", (1, 1), raw, bit_depth=depth))
    stream = image_buffer(frames[0], "PNG", save_all=True, append_images=frames[1:], duration=30)
    reopened = Image.open(stream)
    assert reopened.bit_depth == (8 if depth == 8 else 16)
    for i, frame in enumerate(frames):
        reopened.seek(i)
        expected = frame.tobytes() if depth == 8 else struct.pack("<4H", *[(v * 65535 + maximum // 2) // maximum for (v,) in struct.iter_unpack("<H", frame.tobytes())])
        assert reopened.tobytes() == expected


@pytest.mark.parametrize("compression", ["raw", "tiff_lzw", "tiff_adobe_deflate", "jpeg"])
def test_tiff_pages_preserve_modes_and_dimensions(compression: str) -> None:
    frames = [PillowImage.new("RGB", (9, 7), "red"), PillowImage.new("L", (5, 3), 123), PillowImage.new("CMYK", (3, 5), (10, 20, 30, 40))]
    if compression == "jpeg":
        frames[-1] = frames[-1].convert("RGB")
    stream = image_buffer(frames[0], "TIFF", save_all=True, append_images=frames[1:], compression=compression)
    actual, expected = Image.open(stream), PillowImage.open(stream)
    assert actual.n_frames == 3
    assert actual.is_animated
    for i in range(3):
        actual.seek(i)
        expected.seek(i)
        assert_image_properties(actual, size=expected.size, mode=expected.mode, pixels=expected.tobytes())


def test_tiff_metadata_visits_each_page_once(monkeypatch) -> None:
    pages = [PillowImage.new("L", (i + 1, 2), i) for i in range(40)]
    stream = image_buffer(pages[0], "TIFF", save_all=True, append_images=pages[1:])
    read_ifd = Image.Exif._read_ifd
    offsets = []

    def tracked(self, offset, key):
        offsets.append(offset)
        return read_ifd(self, offset, key)

    monkeypatch.setattr(Image.Exif, "_read_ifd", tracked)
    actual = Image.open(stream)
    assert len(offsets) == len(pages)
    assert len(set(offsets)) == len(pages)
    for i in reversed(range(len(pages))):
        actual.seek(i)
        assert actual.getexif()[256] == i + 1
        assert actual.getexif()[257] == 2
        assert actual.tobytes() == pages[i].tobytes()


@pytest.mark.parametrize("mode", ["LAB", "F", "I;16"])
def test_tiff_special_mode_on_later_page(mode: str) -> None:
    first = PillowImage.new("RGB", (3, 2), "red")
    second = PillowImage.new(mode, (2, 4), (60, 120, 140) if mode == "LAB" else 123)
    stream = image_buffer(first, "TIFF", save_all=True, append_images=[second])
    actual = Image.open(stream)
    actual.seek(1)
    assert actual.mode == mode
    if mode == "I;16":
        assert actual.bit_depth == 16
    assert_pixels_equal(actual, second)


@pytest.mark.parametrize("duration", [0.0, 0.5, 1.25, 1000 / 3, 32768000, 65535000])
def test_apng_fractional_duration_matches_pillow(duration: float) -> None:
    frames = [Image.new("RGBA", (3, 2), color) for color in ("red", "blue")]
    reference = [PillowImage.new("RGBA", (3, 2), color) for color in ("red", "blue")]
    actual_data = image_buffer(frames[0], "PNG", save_all=True, append_images=frames[1:], duration=duration)
    expected_data = image_buffer(reference[0], "PNG", save_all=True, append_images=reference[1:], duration=duration)
    actual = Image.open(actual_data)
    expected = PillowImage.open(expected_data)
    for index in range(2):
        actual.seek(index)
        expected.seek(index)
        assert actual.info["duration"] == expected.info["duration"]
        assert actual.tobytes() == expected.tobytes()


@pytest.mark.parametrize("duration,expected", [(32_768_000.5, 32_768_000), (65_534_876.5, 65_535_000)])
def test_apng_fractional_duration_with_limited_numerator(duration, expected) -> None:
    frame = Image.new("RGBA", (3, 2), "red")
    following = Image.new("RGBA", frame.size, "blue")
    data = frame.encode("PNG", save_all=True, append_images=[following], duration=duration)
    assert Image.decode(data).info["duration"] == expected


@pytest.mark.parametrize("duration,count", [(0.5, 1), (32767500, 1), (32768000, 2), (65535000, 2)])
def test_apng_repeated_frames_respect_duration_capacity(duration: float, count: int) -> None:
    frame = Image.new("RGBA", (3, 2), "red")
    data = frame.encode("PNG", save_all=True, append_images=[frame.copy(), Image.new("RGBA", frame.size, "blue")], duration=duration)
    actual = Image.open(BytesIO(data))
    assert actual.n_frames == count + 1
    assert actual.info["duration"] == duration * (3 - count)


@pytest.mark.parametrize("mode", ["L", "RGB", "LA", "P"])
def test_apng_native_deltas_with_transparency_and_disposal(mode: str) -> None:
    first = Image.new(mode, (5, 4))
    if mode == "P":
        first.putpalette([20, 30, 40, 200, 100, 50] + [0] * 762)
    if mode in ("L", "P"):
        first.info["transparency"] = 1
    elif mode == "RGB":
        first.info["transparency"] = (1, 1, 1)
    second = first.copy()
    second.putpixel((4, 3), (1,) * len(second.getbands()) if mode in ("RGB", "LA") else 1)
    frames = [first, second, first.copy(), first.copy()]
    originals = [frame.tobytes() for frame in frames]
    options = {"duration": [10, 20, 30, 40], "disposal": [1, 2, 0, 0], "blend": 0}
    actual_data = image_buffer(first, "PNG", save_all=True, append_images=frames[1:], **options)
    actual, reference = Image.open(actual_data), PillowImage.open(actual_data)
    assert actual.n_frames == reference.n_frames == 3
    for position, duration in enumerate([10, 20, 70]):
        actual.seek(position)
        reference.seek(position)
        assert actual.convert("RGBA").tobytes() == reference.convert("RGBA").tobytes()
        assert actual.tobytes() == originals[position]
        assert actual.info["duration"] == duration
    assert [frame.tobytes() for frame in frames] == originals


@pytest.mark.parametrize("lazy", [False, True])
def test_tiff_lzw_large_pages_preserve_strip_order(lazy: bool) -> None:
    frames = []
    for i, mode in enumerate(("L", "RGBA", "RGB")):
        size = (513 + i * 2, 517 - i * 3)
        raw = bytes((j * 37 + j // 7 + i * 13) % 256 for j in range(size[0] * size[1] * len(mode)))
        frames.append(PillowImage.frombytes(mode, size, raw))
    stream = image_buffer(frames[0], "TIFF", save_all=True, append_images=frames[1:], compression="tiff_lzw", strip_size=8192)
    actual = Image.open(stream, lazy=lazy)
    assert actual.n_frames == len(frames)
    for i in (2, 0, 1):
        actual.seek(i)
        assert (actual.mode, actual.size, actual.tobytes()) == (frames[i].mode, frames[i].size, frames[i].tobytes())


@pytest.mark.parametrize("dpi", [72, 144, 96.123456789])
def test_multipage_pdf_and_save_positions(dpi: float) -> None:
    source = animation()
    source.seek(2)
    extra = Image.new("CMYK", (2, 3), (10, 20, 30, 40))
    stream = image_buffer(source, "PDF", save_all=True, append_images=[extra], dpi=dpi)
    assert source.tell() == 2
    assert extra.tell() == 0
    pdf = PdfParser.PdfParser(buf=stream.getvalue())
    assert len(pdf.pages) == 4
    for i, reference in enumerate(pdf.pages):
        page = pdf.read_indirect(reference)
        width, height = (9, 7) if i < 3 else extra.size
        assert page[b"MediaBox"] == pytest.approx([0, 0, width * 72 / dpi, height * 72 / dpi])
        content = pdf.read_indirect(page[b"Contents"]).decode()
        assert list(map(float, content.splitlines()[1].split()[:6])) == pytest.approx([width * 72 / dpi, 0, 0, height * 72 / dpi, 0, 0])
        raster = pdf.read_indirect(page[b"Resources"][b"XObject"][b"Im0"])
        if i < 3:
            source.seek(i)
            assert raster.decode() == source.convert("RGB").tobytes()
            assert pdf.read_indirect(raster.dictionary[b"SMask"]).decode() == source.getchannel("A").tobytes()
        else:
            assert raster.dictionary[b"ColorSpace"] == b"DeviceCMYK"
            assert raster.decode() == extra.tobytes()


def test_save_defaults_and_path(tmp_path: Path) -> None:
    source = animation()
    source.seek(1)
    path = tmp_path / "animated.apng"
    info = PngImagePlugin.PngInfo()
    info.add_text("Author", "Blanket")
    source.save(bytes(path), save_all=True, pnginfo=info)
    reopened = Image.open(path)
    assert reopened.n_frames == 3
    assert reopened.info["Author"] == "Blanket"
    assert source.tell() == 1
    assert [frame.info["duration"] for frame in ImageSequence.Iterator(reopened)] == [20, 40, 60]
    stream = image_buffer(source, "PNG", save_all=False, append_images=[Image.new("RGB", (2, 2))])
    still = Image.open(stream)
    assert_image_properties(still, n_frames=1, pixels=source.tobytes())


@pytest.mark.parametrize("format", ["GIF", "WEBP", "PNG", "PDF"])
def test_save_repeated_sources_preserves_frame_edits_and_metadata(format: str) -> None:
    source = animation()
    source.seek(1)
    source.putpixel((0, 0), (17, 29, 51, 255))
    source.info.update(duration=90, custom="edited")
    expected = ImageSequence.all_frames(source)
    stream = image_buffer(source, format, save_all=True, append_images=(frame for frame in [source]), **({"lossless": True} if format == "WEBP" else {}))
    assert source.tell() == 1
    assert source.info["custom"] == "edited"
    assert source.info["duration"] == 90
    assert source.getpixel((0, 0)) == (17, 29, 51, 255)
    if format == "PDF":
        pdf = PdfParser.PdfParser(buf=stream.getvalue())
        assert len(pdf.pages) == 6
        for reference, frame in zip(pdf.pages, expected * 2, strict=True):
            page = pdf.read_indirect(reference)
            assert pdf.read_indirect(page[b"Resources"][b"XObject"][b"Im0"]).decode() == frame.convert("RGB").tobytes()
    else:
        reopened = Image.open(stream)
        assert reopened.n_frames == 6
        for actual, frame in zip(ImageSequence.Iterator(reopened), expected * 2, strict=True):
            assert actual.convert("RGBA").tobytes() == frame.convert("RGBA").tobytes()
            assert actual.info["duration"] == frame.info["duration"]
    for actual, frame in zip(ImageSequence.Iterator(source), expected, strict=True):
        assert_image_properties(actual, pixels=frame.tobytes(), info=frame.info)


def test_pdf_save_includes_replaced_current_raster() -> None:
    source = animation()
    source.seek(1)
    source.thumbnail((4, 4))
    size, pixels = source.size, source.convert("RGB").tobytes()
    stream = image_buffer(source, "PDF", save_all=True)
    assert source.tell() == 1
    assert source.size == size
    pdf = PdfParser.PdfParser(buf=stream.getvalue())
    page = pdf.read_indirect(pdf.pages[1])
    assert page[b"MediaBox"] == [0, 0, *size]
    assert pdf.read_indirect(page[b"Resources"][b"XObject"][b"Im0"]).decode() == pixels


@pytest.mark.parametrize("format", ["GIF", "WEBP", "PNG", "PDF"])
def test_closed_appended_source_does_not_write_or_change_position(format: str) -> None:
    source, closed = animation(), animation()
    source.seek(1)
    closed.close()
    stream = BytesIO()
    assert_raises(ValueError, lambda: source.save(stream, format, save_all=True, append_images=[closed]), match="closed")
    assert source.tell() == 1
    assert not stream.getvalue()


@pytest.mark.parametrize(
    ("format", "options", "error"),
    [
        ("JPEG", {"save_all": True}, ValueError),
        ("PNG", {"save_all": 1}, TypeError),
        ("PNG", {"save_all": True, "append_images": [1]}, TypeError),
        ("PNG", {"save_all": True, "duration": [20]}, ValueError),
        ("PNG", {"save_all": True, "duration": float("nan")}, ValueError),
        ("PNG", {"save_all": True, "disposal": 3}, ValueError),
        ("PNG", {"save_all": True, "blend": 2}, ValueError),
        ("GIF", {"save_all": True, "duration": 700000}, ValueError),
        ("GIF", {"save_all": True, "loop": 65536}, ValueError),
        ("PNG", {"save_all": True, "loop": 0x80000000}, ValueError),
        ("WEBP", {"save_all": True, "disposal": 1}, TypeError),
        ("PDF", {"save_all": True, "duration": 20}, TypeError),
        ("PNG", {"save_all": True, "compressor": LosslessImageCompressor()}, ValueError),
    ],
)
def test_invalid_sequence_options_do_not_write(format: str, options: dict[str, object], error: type[Exception]) -> None:
    image = animation()
    image.seek(1)
    stream = BytesIO()
    assert_raises(error, lambda: image.save(stream, format, **options))
    assert stream.getvalue() == b""
    assert image.tell() == 1


@pytest.mark.parametrize("format", ["GIF", "WEBP"])
def test_animation_requires_matching_dimensions(format: str) -> None:
    output = BytesIO()
    assert_raises(ValueError, lambda: Image.new("RGB", (3, 2)).save(output, format, save_all=True, append_images=[Image.new("RGB", (2, 3))]), match="matching dimensions")
    assert not output.getvalue()


@pytest.mark.parametrize("size", [(3, 2), (3, 11)])
@pytest.mark.parametrize("disposal", [0, 1, 2])
@pytest.mark.parametrize("blend", [0, 1])
def test_apng_partial_frame_sizes_and_info_controls(size: tuple[int, int], disposal: int, blend: int) -> None:
    first = Image.new("RGBA", (9, 7), "red")
    first.info.update(disposal=disposal, blend=blend)
    following = Image.new("RGBA", size, (0, 255, 0, 127))
    actual = Image.decode(first.encode("PNG", save_all=True, append_images=[following], duration=30))
    assert actual.n_frames == 2
    canvas = (max(9, size[0]), max(7, size[1]))
    base = first.crop((0, 0, *canvas))
    expected = base.copy() if disposal == 0 else Image.new("RGBA", canvas)
    if blend:
        expected.alpha_composite(following)
    else:
        expected.paste(following)
    for position, frame in [(0, base), (1, expected), (0, base)]:
        actual.seek(position)
        assert actual.size == canvas
        assert actual.tobytes() == frame.tobytes()
        assert (actual.info["disposal"], actual.info["blend"]) == (disposal, blend)


@pytest.mark.parametrize("mode", ["1", "L", "LA", "P", "RGB", "RGBA"])
@pytest.mark.parametrize("blend", [0, 1])
def test_apng_modes_and_transparency_match_pillow(mode: str, blend: int) -> None:
    colors = {"1": (0, 1), "L": (37, 191), "LA": ((37, 127), (191, 201)), "P": (0, 1), "RGB": ((37, 71, 113), (191, 17, 29)), "RGBA": ((37, 71, 113, 127), (191, 17, 29, 201))}[mode]
    streams = []
    for module in (Image, PillowImage):
        frames = [module.new(mode, (13, 7), color) for color in colors]
        if mode == "P":
            for frame in frames:
                frame.putpalette(bytes(range(256)) * 3)
                frame.info["transparency"] = b"\x00\x7f"
        stream = image_buffer(frames[0], "PNG", save_all=True, append_images=frames[1:], blend=blend, duration=30)
        streams.append(stream.getvalue())
    actual = Image.open(BytesIO(streams[0]))
    expected = PillowImage.open(BytesIO(streams[1]))
    for position in (0, 1, 0):
        actual.seek(position)
        expected = PillowImage.open(BytesIO(streams[1]))
        expected.seek(position)
        if position == 1 and blend and mode in ("LA", "RGBA"):
            first = Image.decode(streams[0]).convert("RGBA")
            foreground = Image.new(mode, first.size, colors[1]).convert("RGBA")
            assert actual.mode == mode
            assert actual.convert("RGBA").tobytes() == Image.alpha_composite(first, foreground).tobytes()
        elif position == 1 and blend and mode == "P":
            assert actual.mode == mode
            assert actual.getpixel((0, 0)) == 1
            assert actual.convert("RGBA").getpixel((0, 0)) == (3, 4, 5, 127)
        else:
            assert actual.mode == expected.mode == mode
            assert actual.tobytes() == expected.tobytes()
            assert actual.convert("RGBA").tobytes() == expected.convert("RGBA").tobytes()


@pytest.mark.parametrize("format", ["GIF", "WEBP", "PNG", "TIFF"])
def test_truncated_later_frame_is_rejected_at_open(format: str) -> None:
    first = PillowImage.new("RGB", (17, 13), "red")
    data = encode_image(first, format, save_all=True, append_images=[PillowImage.new("RGB", first.size, "blue")])
    assert_raises(UnidentifiedImageError, lambda: Image.open(BytesIO(data[: len(data) * 3 // 4])))


@pytest.mark.parametrize("depth", [8, 16])
def test_apng_over_blending_retains_sample_precision(depth: int) -> None:
    maximum = (1 << depth) - 1
    samples = [(maximum, 0, 0, maximum), (0, 0, maximum, (maximum + 1) // 2)]
    frames = [Image.frombytes("RGBA", (1, 1), bytes(values) if depth == 8 else struct.pack("<4H", *values), bit_depth=depth) for values in samples]
    stream = image_buffer(frames[0], "PNG", save_all=True, append_images=frames[1:], duration=20, blend=[0, 1])
    image = Image.open(stream)
    image.seek(1)
    assert image.info["blend"] == 1
    expected = (maximum // 2, 0, (maximum + 1) // 2, maximum)
    assert image.tobytes() == (bytes(expected) if depth == 8 else struct.pack("<4H", *expected))


@pytest.mark.parametrize("depth", [8, 16])
def test_apng_over_blending_alpha_boundaries(depth: int) -> None:
    maximum = (1 << depth) - 1
    alphas = (0, 1, maximum // 2, maximum)
    background = [(maximum, maximum // 3, 0, da) for da in alphas for _ in alphas]
    foreground = [(0, maximum // 5, maximum, sa) for _ in alphas for sa in alphas]

    def pack(pixels: list[tuple[int, ...]]) -> bytes:
        samples = [value for pixel in pixels for value in pixel]
        return bytes(samples) if depth == 8 else struct.pack(f"<{len(samples)}H", *samples)

    frames = [Image.frombytes("RGBA", (16, 1), pack(samples), bit_depth=depth) for samples in (background, foreground)]
    stream = image_buffer(frames[0], "PNG", save_all=True, append_images=frames[1:], blend=[0, 1])
    reopened = Image.open(stream)
    assert reopened.tobytes() == pack(background)
    reopened.seek(1)
    expected = []
    for dst, src in zip(background, foreground, strict=True):
        alpha = src[3] * maximum + dst[3] * (maximum - src[3])
        rgb = tuple((src[c] * src[3] * maximum + dst[c] * dst[3] * (maximum - src[3]) + alpha // 2) // alpha if alpha else 0 for c in range(3))
        expected.append((*rgb, (alpha + maximum // 2) // maximum))
    assert reopened.tobytes() == pack(expected)


def test_apng_declared_frame_budget_is_checked_before_decoding() -> None:
    first = PillowImage.new("RGBA", (2, 2), "red")
    stream = image_buffer(first, "PNG", save_all=True, append_images=[PillowImage.new("RGBA", first.size, "blue")])
    data = bytearray(stream.getvalue())
    start = data.index(b"acTL")
    data[start + 4 : start + 8] = struct.pack(">I", 0x7FFFFFFF)
    data[start + 12 : start + 16] = struct.pack(">I", zlib.crc32(data[start : start + 12]))
    assert_raises(UnidentifiedImageError, lambda: Image.open(BytesIO(data)), match="limit")


def test_tiff_cyclic_page_chain_is_rejected() -> None:
    stream = image_buffer(PillowImage.new("RGB", (2, 2), "red"), "TIFF")
    data = bytearray(stream.getvalue())
    offset = struct.unpack_from("<I", data, 4)[0]
    count = struct.unpack_from("<H", data, offset)[0]
    struct.pack_into("<I", data, offset + 2 + count * 12, offset)
    assert_raises(UnidentifiedImageError, lambda: Image.open(BytesIO(data)), match="cycl")


def test_gif_frame_outside_canvas_is_rejected() -> None:
    stream = image_buffer(PillowImage.new("RGB", (2, 2), "red"), "GIF")
    data = bytearray(stream.getvalue())
    descriptor = data.index(b",")
    struct.pack_into("<H", data, descriptor + 1, 65535)
    assert_raises(UnidentifiedImageError, lambda: Image.open(BytesIO(data)))


@pytest.mark.parametrize("mode", ["1", "L", "LA", "P", "PA", "RGB", "RGBA", "I", "I;16", "I;16L", "I;16B"])
@pytest.mark.parametrize("format", ["GIF", "WEBP", "PNG", "PDF"])
def test_sequence_save_mode_adaptation(mode: str, format: str) -> None:
    frames = [Image.new(mode, (3, 2), 0), Image.new(mode, (3, 2), 1)]
    stream = image_buffer(frames[0], format, save_all=True, append_images=frames[1:], **({"duration": 20} if format != "PDF" else {}))
    if format == "PDF":
        assert len(PdfParser.PdfParser(buf=stream.getvalue()).pages) == 2
    else:
        actual, expected = Image.open(stream), PillowImage.open(stream)
        assert actual.n_frames == expected.n_frames
        for i in range(actual.n_frames):
            actual.seek(i)
            expected.seek(i)
            assert actual.convert("RGBA", bit_depth=8).tobytes() == expected.convert("RGBA").tobytes()


@pytest.mark.parametrize("mode", ["HSV", "LAB", "YCbCr", "CMYK", "F"])
def test_sequence_save_respects_mode_restrictions(mode: str) -> None:
    stream = BytesIO()
    assert_raises(OSError, lambda: Image.new(mode, (3, 2)).save(stream, "PNG", save_all=True), match="cannot write mode")
    assert not stream.getvalue()


@pytest.mark.parametrize("mode", ["I", "I;16", "I;16L", "I;16B"])
def test_integer_apng_retains_values_above_255(mode: str) -> None:
    values = [0x1234, 0xABCD]
    frames = [Image.new(mode, (1, 1), value) for value in values]
    output = image_buffer(frames[0], "PNG", save_all=True, append_images=frames[1:])
    reopened = Image.open(output)
    assert reopened.bit_depth == 16
    for i, value in enumerate(values):
        reopened.seek(i)
        assert reopened.tobytes() == struct.pack("<4H", value, value, value, 65535)
