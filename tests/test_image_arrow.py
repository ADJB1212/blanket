import pytest

from blanket import Image, ImageArrow

pa = pytest.importorskip("pyarrow")


def snapshot(image):
    if image is None:
        return None
    return image.mode, image.size, image.bit_depth, image.tobytes(), image.getpalette(None)


def test_arrow_snapshots_each_yield_of_a_reused_image():
    def rows():
        image = Image.new("L", (1, 1), 12)
        yield image
        image.putpixel((0, 0), 34)
        yield image
        image.close()

    for tensor in (False, True):
        column = ImageArrow.to_arrow(rows(), tensor=tensor)
        assert [image.getpixel((0, 0)) for image in ImageArrow.from_arrow(column)] == [12, 34]
    assert ImageArrow.to_tensor(rows()).storage.to_pylist() == [[12], [34]]


@pytest.mark.parametrize("mode", ["P", "I;16S"])
def test_null_tensor_still_requires_a_supported_mode_and_depth(mode):
    image = Image.frombytes("L", (1, 1), bytes(2), bit_depth=16)
    column = ImageArrow.to_tensor([None, image]).slice(0, 1)
    with pytest.raises(ValueError):
        list(ImageArrow.from_tensor(column, mode))


def test_invalid_binary_row_header():
    column = ImageArrow.to_arrow([Image.new("L", (1, 1))])
    row = column[0].as_py()
    for axis in ("width", "height"):
        invalid = row | {"width": 0, "height": 0, axis: 2**32, "pixels": b""}
        with pytest.raises(ValueError, match="dimensions"):
            list(ImageArrow.from_arrow(pa.array([invalid], column.type)))
    with pytest.raises(KeyError):
        list(ImageArrow.from_arrow(pa.array([row | {"mode": "unknown"}], column.type)))


def test_arrow_iterator_uses_subclass_pixel_encoding():
    class EncodedImage(Image.Image):
        def tobytes(self, *args):
            return bytes([11])

    image = EncodedImage(Image.new("L", (1, 1))._native)
    assert ImageArrow.to_tensor(iter([image])).storage.to_pylist() == [[11]]
    assert ImageArrow.to_arrow(iter([image]))[0]["pixels"].as_py() == bytes([11])


def test_arrow_tensor_rejects_fractional_type_before_yielding_nulls():
    column = ImageArrow.to_tensor([None, Image.new("L", (1, 1))])
    with pytest.raises(TypeError):
        next(ImageArrow.from_tensor(column, "L", bit_depth=8.0))


def test_mixed_images_and_chunks():
    images = [Image.new(mode, (3, 2)) for mode in [*Image.MODES, "RGB;F", "RGBA;F"]]
    indexed = Image.new("P", (2, 1), 1)
    indexed.putpalette(bytes(range(8)), "RGBA")
    images.extend([indexed, None, Image.new("1", (9, 3), 255)])
    expected = list(map(snapshot, images))
    column = ImageArrow.to_arrow(iter(images))
    indexed.close()
    chunks = pa.chunked_array([column.slice(0, 2), column.slice(2)])
    assert list(map(snapshot, ImageArrow.from_arrow(chunks))) == expected
    assert list(ImageArrow.from_arrow(ImageArrow.to_arrow([]))) == []
    assert list(ImageArrow.from_arrow(ImageArrow.to_arrow([None]))) == [None]


@pytest.mark.parametrize(("mode", "depth", "value"), [("L", 8, 31), ("RGB", 10, 999), ("RGBA", 12, 4000), ("I;16", 16, 65535), ("I", 32, -124), ("F", 32, -1.25), ("RGB;F", 32, 2.5)])
def test_tensor_samples(mode, depth, value):
    import struct

    code = "f" if isinstance(value, float) else {8: "B", 32: "i"}.get(depth, "H")
    bands = Image.getmodebands(mode)
    image = Image.frombytes(mode, (3, 2), struct.pack("<" + code, value) * 6 * bands, bit_depth=depth)
    images = [image, None, image]
    tensor = ImageArrow.to_tensor(images)
    assert tensor.type.shape == ([2, 3] if bands == 1 else [2, 3, bands])
    assert tensor.storage[2].values[0].as_py() == value
    chunks = pa.chunked_array([tensor.slice(1, 1), tensor.slice(2)])
    assert list(map(snapshot, ImageArrow.from_tensor(chunks, mode, bit_depth=depth))) == [None, snapshot(image)]
    for as_tensor in (False, True):
        column = ImageArrow.to_arrow(images, tensor=as_tensor)
        assert list(map(snapshot, ImageArrow.from_arrow(column.slice(1)))) == [None, snapshot(image)]


@pytest.mark.parametrize("tensor", [False, True])
def test_snapshot_preserves_packed_layout(tensor):
    for image in (Image.frombuffer("L", (2, 2), bytearray(b"ab.cd."), "raw", "L", 3, -1), Image.new("LAB", (2, 2), (23, 45, 67)), Image.new("RGB", (2, 2), (1, 2, 3))):
        expected = image.tobytes()
        column = ImageArrow.to_arrow([image], tensor=tensor)
        image.putpixel((0, 0), 0 if image.mode == "L" else (0, 0, 0))
        image.close()
        assert next(ImageArrow.from_arrow(column)).tobytes() == expected


def test_index_tensor_does_not_serialize_palette(monkeypatch):
    image = Image.new("P", (1, 1), 7)
    image.putpalette(bytes(range(24)))
    monkeypatch.setattr(image.palette, "tobytes", lambda: pytest.fail("unexpected palette serialization"))
    assert ImageArrow.to_tensor([image]).storage[0].values[0].as_py() == 7


def test_reject_malformed_columns():
    image = Image.new("L", (2, 1))
    column = ImageArrow.to_arrow([image], tensor=True)
    row = column[0].as_py()
    for changes in ({"width": 1}, {"pixels": [None, 2]}, {"mode": None}, {"bit_depth": 16}):
        with pytest.raises(ValueError):
            list(ImageArrow.from_arrow(pa.array([row | changes], column.type)))
    with pytest.raises(TypeError):
        list(ImageArrow.from_arrow(pa.array([1])))
    with pytest.raises(ValueError, match="dimensions"):
        list(ImageArrow.from_tensor(ImageArrow.to_tensor([image]), "RGB"))
    for images in ([None], [image, Image.new("L", (1, 1))], [Image.new("1", (2, 1))], [Image.new("I;16B", (2, 1))]):
        with pytest.raises(ValueError):
            ImageArrow.to_tensor(images)


@pytest.mark.parametrize("tensor", [False, True])
def test_polars(tensor):
    pl = pytest.importorskip("polars")
    images = [Image.frombytes("L", (2, 1), b"\x01\x02"), None, Image.new("L", (2, 1), 5)]
    series = ImageArrow.to_polars(images, "photo", tensor=tensor)
    assert list(map(snapshot, ImageArrow.from_polars(series))) == list(map(snapshot, images))
    photo = pl.col("photo")
    frame = series.to_frame().lazy().filter(photo.struct.field("width") == 2)
    assert frame.collect().height == 2
    if tensor:
        pixels = photo.struct.field("pixels")
        assert frame.select(pixels.arr.sum().sum()).collect().item() == 13
        result = frame.select(photo.struct.with_fields(pixels=pixels.arr.reverse())).collect()
        assert next(ImageArrow.from_polars(result["photo"])).tobytes() == b"\x02\x01"


@pytest.mark.parametrize("tensor", [False, True])
def test_duckdb(tensor):
    duckdb = pytest.importorskip("duckdb")
    images = [Image.frombytes("L", (2, 1), b"\x01\x02"), None, Image.new("L", (2, 1), 5)]
    with duckdb.connect() as con:
        relation = ImageArrow.to_duckdb(images, "photo", connection=con, tensor=tensor)
        assert list(map(snapshot, ImageArrow.from_duckdb(relation, "photo"))) == list(map(snapshot, images))
        filtered = relation.filter("photo.width = 2")
        assert filtered.aggregate("sum(photo.height)").fetchall() == [(2,)]
        if tensor:
            assert filtered.aggregate("sum(list_sum(photo.pixels))").fetchall() == [(13,)]
            result = filtered.project("struct_update(photo, pixels := list_reverse(photo.pixels)::UTINYINT[2]) as image")
            assert next(ImageArrow.from_duckdb(result)).tobytes() == b"\x02\x01"
