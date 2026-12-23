from __future__ import annotations

import struct
from io import BytesIO

import pytest
from helpers import encode_image
from PIL import Image as PillowImage

from blanket import Image, ImageOps, ImageSequence, config


def test_grid_snapshots_reused_still_images():
    def sources():
        image = Image.new("L", (1, 1), 10)
        yield image
        image.putpixel((0, 0), 20)
        yield image
        image.close()

    sheet, _ = ImageOps.contact_sheet(sources(), columns=2)
    assert sheet.tobytes() == bytes([10, 20])


def test_assembly_does_not_promote_images_without_a_color_key():
    image = Image.new("L", (2, 1), 12)
    image.info["transparency"] = None
    sheet, _ = ImageOps.contact_sheet([image])
    assert sheet.mode == "L"
    assert sheet.tobytes() == image.tobytes()


def test_grid_uses_full_cells_and_returns_exact_crop_boxes():
    images = [Image.new("RGB", size, color) for size, color in [((2, 1), "red"), ((1, 3), "blue"), ((3, 2), "green")]]
    images[0].info["comment"] = "first"
    sheet, boxes = ImageOps.contact_sheet(iter(images), padding=2, background="white")
    assert sheet.mode == "RGB" and sheet.size == (8, 8)
    assert boxes == [(0, 0, 2, 1), (5, 0, 6, 3), (0, 5, 3, 7)]
    for box, image in zip(boxes, images, strict=True):
        assert sheet.crop(box).tobytes() == image.tobytes()
    for point in ((2, 1), (3, 0), (5, 4), (7, 7)):
        assert sheet.getpixel(point) == (255, 255, 255)
    assert not sheet.info
    sheet.putpixel((0, 0), (0, 0, 0))
    assert images[0].getpixel((0, 0)) == (255, 0, 0)


def test_assembly_snapshots_the_current_frame_of_each_input():
    first = Image.new("RGB", (3, 1), "red")
    second = Image.new("RGB", first.size, "blue")
    data = first.encode("PNG", save_all=True, append_images=[second])
    with Image.decode(data, lazy=True) as image:
        image.seek(1)
        sheet, boxes = ImageOps.contact_sheet([image])
        assert image.tell() == 1 and boxes == [(0, 0, 3, 1)]
        assert sheet.tobytes() == second.tobytes()
        atlas, boxes = ImageOps.sprite_atlas(ImageSequence.Iterator(image))
        assert [atlas.crop(box).tobytes() for box in boxes] == [first.tobytes(), second.tobytes()]


def test_shelf_pack_restores_input_order_and_preserves_hidden_colors():
    sizes = [(2, 1), (3, 4), (1, 4), (3, 2)]
    images = [Image.new("RGBA", size, (i, 11, 23, i * 60)) for i, size in enumerate(sizes)]
    sheet, boxes = ImageOps.sprite_atlas(images, max_width=6, padding=1, background="white")
    assert sheet.size == (6, 7)
    assert boxes == [(4, 5, 6, 6), (0, 0, 3, 4), (4, 0, 5, 4), (0, 5, 3, 7)]
    assert sheet.getpixel((3, 0)) == sheet.getpixel((4, 4)) == (255, 255, 255, 255)
    for box, image in zip(boxes, images, strict=True):
        assert sheet.crop(box).tobytes() == image.tobytes()
    assert ImageOps.sprite_atlas(images, max_width=6, padding=1)[1] == boxes


@pytest.mark.parametrize("assemble", [ImageOps.contact_sheet, ImageOps.sprite_atlas])
def test_sheet_expands_per_image_palettes_and_color_keys(assemble):
    first = Image.new("P", (2, 2), 0)
    first.putpalette([20, 30, 40])
    first.info["transparency"] = 0
    second = Image.new("P", (1, 1), 0)
    second.putpalette([50, 60, 70])
    keyed = Image.new("RGB", (3, 3), "red")
    keyed.info["transparency"] = (255, 0, 0)
    images = [first, second, keyed, Image.new("LA", (2, 1), (127, 23))]
    sheet, boxes = assemble(images, padding=1)
    assert sheet.mode == "RGBA"
    for box, image in zip(boxes, images, strict=True):
        assert sheet.crop(box).tobytes() == image.convert("RGBA").tobytes()
    assert first.mode == second.mode == "P"
    assert first.info["transparency"] == 0


@pytest.mark.parametrize("mode,depth", [("RGBA", 10), ("L", 12), ("RGB", 16), ("I;16B", 16), ("F", 32), ("RGBA;F", 32)])
def test_sheet_keeps_native_samples_across_row_bands(mode, depth):
    if mode in ("F", "RGBA;F"):
        image = Image.new(mode, (13, 67), -2.25 if mode == "F" else (0.25, -1.5, 2.25, 0.75))
    elif mode == "I;16B":
        image = Image.new(mode, (13, 67), 42321)
    else:
        image = Image.new(mode, (13, 67)).convert(mode, bit_depth=depth)
        image.putpixel((12, 66), 371 if mode == "L" else tuple(range(371, 371 + len(image.getbands()))))
    for assemble in (ImageOps.contact_sheet, ImageOps.sprite_atlas):
        sheet, boxes = assemble([image, image], padding=3)
        assert (sheet.mode, sheet.bit_depth) == (mode, depth)
        for box in boxes:
            assert sheet.crop(box).tobytes() == image.tobytes()


@pytest.mark.parametrize("columns", [1, 2, 4])
@pytest.mark.parametrize("mode", ["1", "RGB", "I;16B", "F", "RGBA;F"])
def test_packed_grid_copies_distinct_rows_and_last_band(columns, mode):
    sources = [Image.frombytes("L", (17, 67), bytes((j + i * 60) % 256 for j in range(17 * 67))) for i in range(4)]
    images = [(source.convert("RGBA") if mode == "RGBA;F" else source).convert(mode) for source in sources]
    sheet, boxes = ImageOps.contact_sheet(images, columns)
    for image, box in zip(images, boxes, strict=True):
        assert sheet.crop(box).tobytes() == image.tobytes()


def test_sheet_validation_and_limits():
    image = Image.new("L", (3, 2))
    closed = image.copy()
    closed.close()
    for assemble in (ImageOps.contact_sheet, ImageOps.sprite_atlas):
        with pytest.raises(ValueError, match="at least one"):
            assemble([])
        with pytest.raises(TypeError):
            assemble([image, None])
        with pytest.raises(ValueError, match="empty"):
            assemble([Image.new("L", (0, 1))])
        with pytest.raises(ValueError, match="closed"):
            assemble([closed])
        with pytest.raises(ValueError, match="depth"):
            assemble([image, image.convert("L", bit_depth=12)])
        with pytest.raises(ValueError, match="padding"):
            assemble([image], padding=-1)
        with pytest.raises(TypeError):
            assemble([image], True)
        with pytest.raises(ValueError, match="too large"):
            assemble([image, image], padding=2**32 - 1)
    with pytest.raises(ValueError, match="columns"):
        ImageOps.contact_sheet([image], columns=0)
    with pytest.raises(ValueError, match="max_width"):
        ImageOps.sprite_atlas([image], max_width=2)
    try:
        config.set_max_image_pixels(11)
        with pytest.raises(ValueError, match="pixel limit"):
            ImageOps.contact_sheet([image, image])
        with pytest.raises(ValueError, match="pixel limit"):
            ImageSequence.duplicate(image, 0)
    finally:
        config.reset()


@pytest.mark.parametrize("lazy", [False, True])
@pytest.mark.parametrize("format,options", [("GIF", {"disposal": [1, 3, 2]}), ("PNG", {"disposal": [0, 2, 1], "blend": [0, 1, 1]}), ("WEBP", {"lossless": True})])
def test_animation_sheet_matches_playback_and_preserves_source(format, options, lazy):
    frames = [PillowImage.new("RGBA", (15, 9)) for _ in range(3)]
    for i, color in enumerate(("red", "blue", "green")):
        frames[i].paste(color, (i * 4, 1, i * 4 + 6, 8))
    data = encode_image(frames[0], format, save_all=True, append_images=frames[1:], duration=[20, 40, 60], loop=3, **options)
    with Image.decode(data, lazy=lazy, frame_cache_size=2) as source, PillowImage.open(BytesIO(data)) as reference:
        source.seek(1)
        original = source.tobytes(), source.info.copy()
        sheet, boxes = ImageSequence.contact_sheet(source, columns=2, padding=1)
        reversed_frames = ImageSequence.reverse(source)
        assert source.tell() == 1 and (source.tobytes(), source.info) == original
        assert len(boxes) == len(reversed_frames) == reference.n_frames == 3
        assert boxes == [(0, 0, 15, 9), (16, 0, 31, 9), (0, 10, 15, 19)]
        for i, box in enumerate(boxes):
            reference.seek(i)
            if format == "PNG":
                # PREVIOUS restores red before the green rectangle blends over it.
                expected = frames[0].copy()
                if i:
                    expected.alpha_composite(frames[i])
                expected = expected.tobytes()
            else:
                expected = reference.convert("RGBA").tobytes()
            assert sheet.crop(box).convert("RGBA").tobytes() == expected
            assert reversed_frames[-1 - i].convert("RGBA").tobytes() == expected
        assert [frame.info["duration"] for frame in reversed_frames] == [60, 40, 20]
        if lazy:
            assert list(source._lazy_frames.cache) == [0, 1]


@pytest.mark.parametrize("lazy", [False, True])
def test_apng_sheet_skips_fallback_and_keeps_blended_16_bit_samples(lazy):
    def pixel(values):
        return Image.frombytes("RGBA", (1, 1), struct.pack("<4H", *values), bit_depth=16)

    fallback = pixel((0, 65535, 0, 65535))
    frames = [pixel((65535, 0, 0, 65535)), pixel((0, 0, 65535, 32768))]
    data = fallback.encode("PNG", save_all=True, append_images=frames, default_image=True, blend=[0, 1], duration=[20, 40])
    with Image.decode(data, lazy=lazy) as source:
        sheet, boxes = ImageSequence.contact_sheet(source, columns=1)
        assert source.tell() == 0 and source.info["default_image"]
        assert boxes == [(0, 0, 1, 1), (0, 1, 1, 2)]
        assert sheet.bit_depth == 16
        assert sheet.getpixel((0, 0)) == (65535, 0, 0, 65535)
        assert sheet.getpixel((0, 1)) == (32767, 0, 32768, 65535)
        assert not sheet.info
        source.seek(2)
        source.info["label"] = "edited"
        held = ImageSequence.hold(source, -1, 75.5)
        repeated = ImageSequence.duplicate(held, 1, count=2)
        assert [frame.info["duration"] for frame in repeated] == [20, 75.5, 75.5, 75.5]
        assert source.tell() == 2 and source.info["duration"] == 40
        assert all(not {"disposal", "blend", "default_image"} & frame.info.keys() for frame in repeated)
    repeated[2].putpixel((0, 0), (1, 2, 3, 4))
    repeated[2].info["label"] = "copy"
    assert repeated[1].info["label"] == repeated[3].info["label"] == "edited"
    assert repeated[1].tobytes() == repeated[3].tobytes() == held[1].tobytes()
    joined = ImageSequence.concatenate(ImageSequence.trim(repeated, 0, 2), ImageSequence.reverse(repeated[2:3]))
    result = ImageSequence.retime(joined, speed=0.5)
    encoded = result[0].encode("PNG", save_all=True, append_images=result[1:])
    decoded = ImageSequence.all_frames(Image.decode(encoded))
    assert [frame.info["duration"] for frame in decoded] == [40, 151, 151]
    assert [frame.tobytes() for frame in decoded] == [frame.tobytes() for frame in result]


@pytest.mark.parametrize("edit,args", [(ImageSequence.hold, (0, 200)), (ImageSequence.duplicate, (0,)), (ImageSequence.reverse, ())])
def test_edit_validation(edit, args):
    first = Image.new("L", (3, 2))
    for other in (Image.new("RGB", first.size), first.convert("L", bit_depth=16), Image.new("L", (3, 3))):
        with pytest.raises(ValueError, match="matching"):
            edit([first, other], *args)
    with pytest.raises(ValueError, match="at least one"):
        edit([], *args)
    with pytest.raises(TypeError):
        edit([first, None], *args)
    first.close()
    with pytest.raises(ValueError, match="closed"):
        edit(first, *args)


def test_playback_index_and_timing_validation():
    image = Image.new("L", (1, 1))
    for index in (-2, 1):
        with pytest.raises(IndexError):
            ImageSequence.hold(image, index, 5)
        with pytest.raises(IndexError):
            ImageSequence.duplicate(image, index)
    for duration in (-1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="duration"):
            ImageSequence.hold(image, 0, duration)
    with pytest.raises(TypeError):
        ImageSequence.hold(image, True, 100)
    with pytest.raises(TypeError):
        ImageSequence.hold(image, 0, False)
    with pytest.raises(TypeError):
        ImageSequence.duplicate(image, 0, count=1.5)
    with pytest.raises(ValueError, match="count"):
        ImageSequence.duplicate(image, 0, count=0)
