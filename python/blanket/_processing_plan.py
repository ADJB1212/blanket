"""Prepare and reuse fused CPU lookup operations."""

from __future__ import annotations

__lazy_modules__ = {"operator"}

from dataclasses import dataclass, field
from functools import partial
from operator import index
from typing import TYPE_CHECKING

from . import Image
from ._blanket import _point_table, ops_apply_tone_table, ops_tone_lut

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence

_MODES = frozenset(("L", "LA", "La", "RGB", "RGBA", "RGBa", "RGBX", "HSV", "CMYK", "YCbCr", "LAB"))


def _point(channels: int, input_mode: str, /, lut: Sequence[float] | Callable[[int], float], mode: str | None = None) -> bytes:
    if mode is not None and mode != input_mode:
        raise ValueError("point mode conversion is not supported")
    if type(lut) is bytes or type(lut) is bytearray:
        data = bytes(lut)
        if len(data) != 256 * channels:
            raise ValueError("wrong number of lut entries")
        return data
    if callable(lut):
        values = tuple(map(lut, range(256)))
    else:
        values = tuple(lut)
        if len(values) != 256 * channels:
            raise ValueError("wrong number of lut entries")
    return _point_table(values)


def _invert() -> bytes:
    return ops_tone_lut("invert")


def _posterize(bits: int) -> bytes:
    return ops_tone_lut("posterize", index(bits))


def _solarize(threshold: int = 128) -> bytes:
    return ops_tone_lut("solarize", threshold)


@dataclass(frozen=True, slots=True, init=False)
class ProcessingPlan:
    """Reuse an ordered sequence of CPU lookups on 8-bit images of any size.

    ``point`` accepts the arguments of ``Image.Image.point``. Its callable form
    is evaluated 256 times during preparation. For ``L`` and ``RGB`` plans,
    ``invert``, ``posterize``, and ``solarize`` accept the corresponding
    ``ImageOps`` arguments. Each operation rounds and clips its own table
    before composition, so one native pixel pass produces the same samples
    and transparency key as the ordered operations.

    A plan is callable and can be shared across workers in ``Pipeline``.

    Examples:
        ```python
        from blanket import Image, ImageBatch, ImageOps

        tone = ImageBatch.ProcessingPlan("RGB", [("invert", {}), ("posterize", {"bits": 5})])
        pipeline = ImageBatch.Pipeline([ImageOps.exif_transpose, tone])
        image = Image.new("RGB", (16, 16), "orange")
        result = pipeline(image)
        ```
    """

    mode: str
    _table: bytes | None = field(repr=False)

    def __init__(self, mode: str, operations: Iterable[tuple[str, Mapping[str, object]]]) -> None:
        """Prepare the lookup tables from ordered (operation, keyword arguments) pairs.

        Args:
            mode: One of L, LA, La, RGB, RGBA, RGBa, RGBX, HSV, CMYK, YCbCr, or LAB.
            operations: Operation names and keyword arguments, excluding the image.
                An empty sequence copies its input when run.
        """
        if mode not in _MODES:
            raise ValueError(f"unsupported CPU processing plan mode: {mode!r}")
        channels = Image.getmodebands(mode)
        compile_table: dict[str, Callable[..., bytes]] = {"point": partial(_point, channels, mode)}
        if mode in ("L", "RGB"):
            compile_table.update(invert=_invert, posterize=_posterize, solarize=_solarize)
        tables: tuple[bytes, ...] | None = None
        for name, arguments in operations:
            if name not in compile_table:
                raise ValueError(f"unsupported CPU processing plan operation {name!r} for mode {mode}")
            table = compile_table[name](**arguments)
            if len(table) == 256 and (tables is None or len(tables) == 1):
                tables = (table if tables is None else tables[0].translate(table),)
                continue
            bands = (table,) * channels if len(table) == 256 else tuple(table[start : start + 256] for start in range(0, len(table), 256))
            if tables is None:
                tables = bands
            else:
                current = tables * channels if len(tables) == 1 else tables
                tables = tuple(a.translate(b) for a, b in zip(current, bands, strict=True))
        fused = None
        if tables is not None:
            fused = tables[0] if all(table == tables[0] for table in tables) else b"".join(tables)
        object.__setattr__(self, "mode", mode)
        object.__setattr__(self, "_table", fused)

    def run(self, image: Image.Image) -> Image.Image:
        """Apply the plan to the current frame of a matching 8-bit image.

        Args:
            image: Source image with the plan's mode and 8-bit samples.

        Returns:
            An independent image with the source frame's metadata.
        """
        if not isinstance(image, Image.Image):
            raise TypeError("a CPU processing plan requires a Blanket image")
        image._ensure_loaded()
        if image.mode != self.mode or image.bit_depth != 8:
            raise ValueError(f"this CPU processing plan requires an 8-bit {self.mode} image")
        if self._table is None:
            return image.copy()
        native, key = ops_apply_tone_table(image._native, self._table, image._lut_transparency())
        result = Image.Image(native)
        result._info = image._metadata_info()
        result._set_lut_transparency(key)
        return result

    __call__ = run
