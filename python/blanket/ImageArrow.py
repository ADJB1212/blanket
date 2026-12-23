"""
Exchange current-frame pixel snapshots with Arrow, Polars and DuckDB.

Install `pyarrow` for all adapters and `polars` or `duckdb` for the corresponding
engine. These packages are imported only when needed.

Use `to_arrow`, `to_polars` or `to_duckdb` to keep the image mode, dimensions,
significant bit depth and palette alongside the pixels. Use `to_tensor` for
a standalone numeric tensor column. Exports copy the current frame and omit
`image.info` (including transparency keys), file metadata and other frames.
Imports create independent images and preserve null rows as `None`.
"""

from __future__ import annotations

import operator
from typing import TYPE_CHECKING

from . import Image
from ._blanket import image_buffer_view

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

    import duckdb
    import polars as pl
    import pyarrow as pa


def _sample_type(mode: str, depth: int) -> pa.DataType:
    import pyarrow as pa

    if mode in ("I", "F", "RGB;F", "RGBA;F"):
        if depth != 32:
            raise ValueError(f"{mode} requires 32-bit samples")
        return pa.int32() if mode == "I" else pa.float32()
    if mode not in Image.MODES:
        raise ValueError(f"unsupported image mode {mode!r}")
    if mode.startswith("I;16"):
        valid = depth == 16
    elif mode in ("L", "RGB", "RGBA"):
        valid = depth in (8, 10, 12, 16)
    else:
        valid = depth == 8
    if not valid:
        raise ValueError(f"invalid bit depth {depth} for {mode}")
    return pa.uint16() if depth > 8 else pa.uint8()


def _rows(images: Iterable[Image.Image | None], *, indices_only: bool = False) -> list[Image.Image | None]:
    rows = []
    for image in images:
        if image is not None:
            if not isinstance(image, Image.Image):
                raise TypeError("expected Image objects or None")
            # Iterators can reuse or close a frame when advanced.
            if type(images) not in (list, tuple):
                if type(image) is Image.Image:
                    image = Image.Image(image._native.copy()) if indices_only else image.copy()
                else:
                    snapshot = Image.frombytes(image.mode, image.size, image.tobytes(), bit_depth=image.bit_depth)
                    if not indices_only and image.palette is not None:
                        snapshot.palette = image.palette.copy()
                    image = snapshot
        rows.append(image)
    return rows


def to_tensor(images: Iterable[Image.Image | None]) -> pa.FixedShapeTensorArray:
    """
    Export homogeneous samples as an Arrow fixed-shape tensor column.

    Samples retain their unscaled values. Unsigned 10-, 12- and 16-bit
    samples use uint16 storage. Mode `I` uses int32 and floating-point modes
    use float32. Indexed modes store indices without the palette.

    Args:
        images: Images of the same size, mode and bit depth, optionally
            interspersed with `None`. At least one image is required.

    Returns:
        A nullable `pyarrow.FixedShapeTensorArray` with one tensor per image.
        Shape is `(height, width)` for one band and `(height, width, channels)`
        otherwise. Use `to_arrow` to retain mode, bit depth and palette.

    Raises:
        ImportError: PyArrow is unavailable.
        TypeError: An element is neither an image nor `None`.
        ValueError: Images are missing, empty, inconsistent, bit-packed
            (mode `1`) or big-endian (mode `I;16B`).

    Examples:
        ```python
        from blanket import Image, ImageArrow

        tensor = ImageArrow.to_tensor([Image.new("RGB", (4, 2)), None])
        assert tensor.type.shape == [2, 4, 3]
        assert tensor.null_count == 1
        ```
    """
    return _tensor(_rows(images, indices_only=True))


def _packed_pixels(image: Image.Image) -> memoryview | bytes:
    # Mapped images can have padding or inverted rows. Respect subclass encoders.
    if type(image) is Image.Image and image.mode not in ("1", "LAB"):
        # Only indices are needed here. Avoid syncing a separate palette.
        return image_buffer_view(image._native)
    return image.tobytes()


def _tensor(images: list[Image.Image | None]) -> pa.FixedShapeTensorArray:
    import pyarrow as pa

    first = next((image for image in images if image is not None), None)
    if first is None:
        raise ValueError("tensor columns need at least one non-null image")
    shape, dtype = first._array_layout()
    if dtype.startswith(">") or first.mode == "1" or 0 in shape:
        raise ValueError("tensors require nonempty, byte-aligned little-endian images")
    sample = _sample_type(first.mode, first.bit_depth)
    count = first.width * first.height * len(first.getbands())
    row_bytes = count * sample.byte_width
    data = memoryview(bytearray(row_bytes * len(images)))
    for index, image in enumerate(images):
        if image is None:
            continue
        if (image.mode, image.size, image.bit_depth) != (first.mode, first.size, first.bit_depth):
            raise ValueError("tensor images must share mode, size and bit depth")
        start = index * row_bytes
        data[start : start + row_bytes] = _packed_pixels(image)
    values = pa.Array.from_buffers(sample, count * len(images), [None, pa.py_buffer(data)])
    mask = pa.array([image is None for image in images], pa.bool_())
    storage = pa.FixedSizeListArray.from_arrays(values, count, mask=mask)
    return pa.ExtensionArray.from_storage(pa.fixed_shape_tensor(sample, list(shape)), storage)


def _samples(pixels: pa.FixedSizeListScalar, sample: pa.DataType) -> memoryview:
    values = pixels.values
    if values.type != sample or values.null_count:
        raise ValueError("invalid tensor sample type or null samples")
    return memoryview(values.buffers()[1].slice(values.offset * sample.byte_width, len(values) * sample.byte_width))


def from_tensor(column: pa.FixedShapeTensorArray | pa.ChunkedArray, mode: str, *, bit_depth: int | None = None) -> Iterator[Image.Image | None]:
    """
    Reconstruct images from contiguous Arrow tensors in row order.

    Args:
        column: Fixed-shape tensor array or chunked array with positive
            dimensions in HW or HWC order. Individual samples cannot be null.
        mode: Image mode matching the channel count and sample type.
            For `P` and `PA`, attach a palette separately after import.
        bit_depth: Significant bits per sample. Defaults to the storage
            width. Specify 10 or 12 for reduced-precision uint16 samples.

    Yields:
        An independent image for each tensor and `None` for each null row.
        Validation occurs during iteration.

    Raises:
        ImportError: PyArrow is unavailable.
        TypeError: The column is not a fixed-shape tensor column.
        KeyError: The mode is unknown.
        ValueError: Axes are permuted, dimensions or samples are invalid,
            or the mode, sample type and depth are incompatible.

    Examples:
        ```python
        from blanket import Image, ImageArrow

        source = Image.frombytes("L", (1, 1), bytes([255, 3]), bit_depth=10)
        column = ImageArrow.to_tensor([source])
        image = next(ImageArrow.from_tensor(column, "L", bit_depth=10))
        assert image.getpixel((0, 0)) == 1023
        ```
    """
    import pyarrow as pa

    if not isinstance(column, (pa.Array, pa.ChunkedArray)) or not isinstance(column.type, pa.FixedShapeTensorType):
        raise TypeError("expected an Arrow fixed-shape tensor column")
    dtype = column.type
    shape = dtype.shape
    bands = Image.getmodebands(mode)
    if dtype.permutation not in (None, list(range(len(shape)))):
        raise ValueError("permuted tensor axes are unsupported")
    if len(shape) not in (2, 3) or min(shape) <= 0 or (shape[2] if len(shape) == 3 else 1) != bands:
        raise ValueError("expected positive HW or HWC dimensions matching the mode")
    depth = dtype.value_type.bit_width if bit_depth is None else operator.index(bit_depth)
    sample = _sample_type(mode, depth)
    if mode in ("1", "I;16B") or dtype.value_type != sample:
        raise ValueError(f"incompatible tensor type {dtype.value_type} for {mode}")
    chunks = column.chunks if isinstance(column, pa.ChunkedArray) else [column]
    for chunk in chunks:
        for pixels in chunk.storage:
            if not pixels.is_valid:
                yield None
                continue
            yield Image.frombytes(mode, (shape[1], shape[0]), _samples(pixels, sample), bit_depth=depth)


def to_arrow(images: Iterable[Image.Image | None], *, tensor: bool = False) -> pa.StructArray:
    """
    Snapshot images as a nullable struct column, preserving palettes and depth.

    Args:
        images: Images or `None` in output order. The default binary format
            accepts mixed sizes, modes and depths, empty inputs and all-null inputs.
        tensor: Store `pixels` as a fixed-size list of unscaled samples in
            flat row-major, channels-last order. The same image restrictions
            apply as for `to_tensor`. By default, store `Image.tobytes()` output.

    Returns:
        A `pyarrow.StructArray` with fields `mode`, `width`, `height`,
        `bit_depth`, `palette_mode`, `palette` and `pixels`. Palette fields
        are null for non-indexed images. Each `None` becomes a null struct.

    Raises:
        ImportError: PyArrow is unavailable.
        TypeError: An element is neither an image nor `None`.
        ValueError: Tensor export was requested for incompatible images.

    Examples:
        ```python
        from blanket import Image, ImageArrow

        images = [Image.new("RGB", (4, 2)), None, Image.new("L", (1, 1))]
        column = ImageArrow.to_arrow(images)
        assert column.field("width").to_pylist() == [4, None, 1]
        ```
    """
    import pyarrow as pa

    rows = _rows(images)
    if tensor:
        pixels = _tensor(rows).storage
    else:
        pixels = pa.array((None if image is None else _packed_pixels(image) for image in rows), type=pa.large_binary())
    palettes = [image.palette if image is not None and image.mode in ("P", "PA") else None for image in rows]
    fields = {
        "mode": pa.array([image.mode if image is not None else None for image in rows], pa.string()),
        "width": pa.array([image.width if image is not None else None for image in rows], pa.int64()),
        "height": pa.array([image.height if image is not None else None for image in rows], pa.int64()),
        "bit_depth": pa.array([image.bit_depth if image is not None else None for image in rows], pa.uint8()),
        "palette_mode": pa.array([p.mode if p is not None else None for p in palettes], pa.string()),
        "palette": pa.array([p.tobytes() if p is not None else None for p in palettes], pa.binary()),
        "pixels": pixels,
    }
    return pa.StructArray.from_arrays(list(fields.values()), names=list(fields), mask=pixels.is_null())


def _restore(row: pa.StructScalar) -> Image.Image:
    import pyarrow as pa

    mode = row["mode"].as_py()
    width = row["width"].as_py()
    height = row["height"].as_py()
    depth = row["bit_depth"].as_py()
    pixels = row["pixels"]
    if mode is None or width is None or height is None or depth is None or not pixels.is_valid:
        raise ValueError("missing image dimensions, mode, depth or pixels")
    if not (0 <= width < 2**32 and 0 <= height < 2**32):
        raise ValueError("invalid image dimensions")
    bands = Image.getmodebands(mode)
    sample = _sample_type(mode, depth)
    stride = (width + 7) // 8 if mode == "1" else width * bands * sample.byte_width
    if pa.types.is_fixed_size_list(pixels.type):
        if mode in ("1", "I;16B") or width == 0 or height == 0:
            raise ValueError("invalid tensor mode or dimensions")
        data = _samples(pixels, sample)
    else:
        data = pixels.as_buffer()
    if len(data) != stride * height:
        raise ValueError("pixel length does not match image dimensions")
    image = Image.frombytes(mode, (width, height), memoryview(data), bit_depth=depth)
    palette = row["palette"].as_py()
    palette_mode = row["palette_mode"].as_py()
    if palette is not None or palette_mode is not None:
        if mode not in ("P", "PA") or palette_mode not in ("RGB", "RGBA") or palette is None:
            raise ValueError("invalid image palette")
        image.putpalette(palette, palette_mode)
    return image


def from_arrow(column: pa.Array | pa.ChunkedArray) -> Iterator[Image.Image | None]:
    """
    Restore images from a nullable Arrow struct column.

    Args:
        column: Array or chunked array with the fields produced by `to_arrow`.
            The `pixels` field can contain packed bytes or fixed-size numeric
            lists. For standalone fixed-shape tensors, use `from_tensor`.

    Yields:
        Independent images or `None` in row order, with palettes and
        significant bit depths restored. Rows are validated as consumed.

    Raises:
        ImportError: PyArrow is unavailable.
        TypeError: The column lacks the required struct fields or field types.
        KeyError: A row specifies an unknown image mode.
        ValueError: A required value is null or the dimensions, depth,
            palette or pixel data are invalid.

    Examples:
        ```python
        from blanket import Image, ImageArrow

        column = ImageArrow.to_arrow([None, Image.new("L", (2, 1), 7)])
        image = next(ImageArrow.from_arrow(column.slice(1)))
        assert image.getpixel((0, 0)) == 7
        ```
    """
    import pyarrow as pa

    if not isinstance(column, (pa.Array, pa.ChunkedArray)) or not pa.types.is_struct(column.type):
        raise TypeError("expected an Arrow struct column")
    binary = (pa.binary(), pa.large_binary())
    string = (pa.string(), pa.large_string())
    fields = {"mode": string, "width": (pa.int64(),), "height": (pa.int64(),), "bit_depth": (pa.uint8(),), "palette_mode": string, "palette": binary}
    schema = column.type
    for name, types in fields.items():
        if schema.get_field_index(name) < 0 or schema.field(name).type not in types:
            raise TypeError(f"missing or invalid image field {name!r}")
    if schema.get_field_index("pixels") < 0:
        raise TypeError("missing pixels field")
    pixels = schema.field("pixels").type
    if pixels not in binary and not pa.types.is_fixed_size_list(pixels):
        raise TypeError("expected binary or fixed-size list pixels")
    for row in column:
        yield _restore(row) if row.is_valid else None


def to_polars(images: Iterable[Image.Image | None], name: str = "image", *, tensor: bool = False) -> pl.Series:
    """
    Build a Polars struct Series for use in eager or lazy frames.

    Args:
        images: Images or `None` in output order.
        name: Series name, defaulting to `"image"`.
        tensor: Use a numeric array for `pixels` under the constraints of
            `to_tensor`. The default binary field supports mixed images.

    Returns:
        A nullable `polars.Series` with the image fields described by `to_arrow`.

    Raises:
        ImportError: Polars or PyArrow is unavailable.
        TypeError: An element is neither an image nor `None`.
        ValueError: Tensor export was requested for incompatible images.

    Examples:
        ```python
        from blanket import Image, ImageArrow

        photos = ImageArrow.to_polars([Image.new("L", (2, 1), 5)], "photo", tensor=True)
        assert photos.struct.field("pixels").arr.sum().item() == 10
        ```
    """
    import polars as pl

    return pl.Series(name, to_arrow(images, tensor=tensor))


def from_polars(series: pl.Series) -> Iterator[Image.Image | None]:
    """
    Read images from a Polars struct Series.

    Args:
        series: A Series with the fields produced by `to_polars`. Keep all
            image fields when transforming pixels or filtering a frame.

    Returns:
        An iterator over independent images or `None` in Series order.
        The iterator validates the Arrow schema and rows on consumption.

    Raises:
        ImportError: PyArrow is unavailable.
        TypeError: The Series has an incompatible image schema.
        KeyError: A row specifies an unknown image mode.
        ValueError: A row contains invalid image fields or pixels.

    Examples:
        ```python
        import polars as pl
        from blanket import Image, ImageArrow

        frame = ImageArrow.to_polars([None, Image.new("RGB", (4, 2))]).to_frame()
        wide = frame.filter(pl.col("image").struct.field("width") > 2)
        assert next(ImageArrow.from_polars(wide["image"])).size == (4, 2)
        ```
    """
    return from_arrow(series.to_arrow())


def to_duckdb(images: Iterable[Image.Image | None], name: str = "image", *, tensor: bool = False, connection: duckdb.DuckDBPyConnection | None = None) -> duckdb.DuckDBPyRelation:
    """
    Build a DuckDB relation with one image column.

    Args:
        images: Images or `None` in output order.
        name: Struct column name, defaulting to `"image"`.
        tensor: Use a fixed-size numeric array for `pixels` under the constraints
            of `to_tensor`. The default binary field supports mixed images.
        connection: DuckDB connection to use. Omit to use the default
            connection. Keep the connection open while querying the relation.

    Returns:
        A `duckdb.DuckDBPyRelation` backed by an Arrow snapshot with the
        struct fields described by `to_arrow`.

    Raises:
        ImportError: DuckDB or PyArrow is unavailable.
        TypeError: An element is neither an image nor `None`.
        ValueError: Tensor export was requested for incompatible images.

    Examples:
        ```python
        from blanket import Image, ImageArrow

        images = [Image.new("L", (2, 1), 5), None]
        photos = ImageArrow.to_duckdb(images, "photo", tensor=True)
        total = photos.aggregate("sum(list_sum(photo.pixels))")
        assert total.fetchall() == [(10,)]
        ```
    """
    import duckdb
    import pyarrow as pa

    table = pa.table({name: to_arrow(images, tensor=tensor)})
    return duckdb.from_arrow(table) if connection is None else connection.from_arrow(table)


def from_duckdb(relation: duckdb.DuckDBPyRelation, name: str = "image") -> Iterator[Image.Image | None]:
    """
    Read a named image column from a DuckDB query in Arrow batches.

    Args:
        relation: DuckDB relation containing a struct column compatible
            with `to_duckdb`. Keep its connection open during iteration.
        name: Image column to read, defaulting to `"image"`.

    Yields:
        Independent images or `None` in query result order. The query runs
        when iteration starts. Other result columns are ignored.

    Raises:
        ImportError: PyArrow is unavailable.
        KeyError: The column is missing or ambiguous in a batch, or a row
            specifies an unknown image mode.
        TypeError: The selected column has an incompatible image schema.
        ValueError: A row contains invalid image fields or pixels.

    Examples:
        ```python
        import duckdb
        from blanket import Image, ImageArrow

        with duckdb.connect() as connection:
            images = [Image.new("L", (1, 1)), Image.new("RGB", (4, 2))]
            photos = ImageArrow.to_duckdb(images, "photo", connection=connection)
            wide = photos.filter("photo.width > 2")
            result = list(ImageArrow.from_duckdb(wide, "photo"))
            assert result[0].size == (4, 2)
        ```
    """
    for batch in relation.to_arrow_reader():
        yield from from_arrow(batch.column(name))
