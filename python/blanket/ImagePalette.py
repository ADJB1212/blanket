"""Pillow-compatible palette objects, factories, and palette file loading."""

from __future__ import annotations

__lazy_modules__ = {"collections.abc", "array", "os", "pathlib", "blanket._palette"}

import os
from array import array
from functools import lru_cache
from itertools import batched
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from collections.abc import Sequence
    from typing import IO

from ._blanket import _deterministic_seed, ops_histogram, palette_colors, palette_decode, palette_format, palette_gamma, palette_linear, palette_ramp, palette_save, palette_sepia
from ._color import _rgb
from ._palette import load_palette
from .Image import Image


class _PaletteImage(Protocol):
    """Describe image metadata and usage counts needed to allocate palette slots."""

    @property
    def info(self) -> dict[object, object]:
        """Return metadata identifying reserved background and transparency slots."""
        ...

    def histogram(self) -> list[int]:
        """Return pixel counts for each palette index."""
        ...


class ImagePalette:
    """An interleaved color palette, with RGB entries by default."""

    def __init__(self, mode: str = "RGB", palette: Sequence[int] | bytes | bytearray | None = None) -> None:
        """
        Configure ImagePalette.

        Args:
            mode: Palette channel layout, normally `RGB` or `RGBA`.
            palette: Interleaved channel values, or None for an empty palette.

        Raises:
            ValueError: ``mode`` is not RGB, RGBA, or CMYK.

        Examples:
            ```python
            from blanket import ImagePalette

            palette = ImagePalette.ImagePalette("RGB", [0, 0, 0, 255, 0, 0])
            ```

        """
        if mode not in ("RGB", "RGBA", "CMYK"):
            raise ValueError("unsupported palette mode")
        self.mode = mode
        self.rawmode: str | None = None
        self.palette = palette if palette is not None and len(palette) else bytearray()
        self.dirty: int | None = None

    @property
    def palette(self) -> Sequence[int] | bytes | bytearray:
        """
        Mutable interleaved palette entries.

        Examples:
            ```python
            from blanket import ImagePalette

            palette = ImagePalette.wedge()
            print(palette.palette)
            ```

        Returns:
            The interleaved channel values.

        """
        return self._palette

    @palette.setter
    def palette(self, palette: Sequence[int] | bytes | bytearray) -> None:
        """
        Replace palette entries and invalidate the cached color lookup.

        Args:
            palette: Replacement interleaved channel values.

        """
        self._palette = palette
        self._colors: dict[tuple[int, ...], int] | None = None
        self._color_source: tuple[str, str | None, Sequence[int]] | None = None

    def _color_snapshot(self) -> tuple[str, str | None, Sequence[int]]:
        palette = self.palette
        if not isinstance(palette, (bytes, tuple)):
            palette = bytes(palette) if isinstance(palette, bytearray) else tuple(palette)
        return self.mode, self.rawmode, palette

    @property
    def colors(self) -> dict[tuple[int, ...], int]:
        """
        Map channel tuples to their first palette index.

        Examples:
            ```python
            from blanket import ImagePalette

            palette = ImagePalette.wedge()
            print(palette.colors)
            ```

        Returns:
            A mapping from channel tuples to their first palette index.

        """
        source = self._color_snapshot()
        if self._colors is None or self._color_source != source:
            _, _, palette = source
            if self.rawmode and self.rawmode != self.mode:
                palette = palette_decode(self.mode, self.rawmode, bytes(palette))
            channels = len(self.mode)
            if type(palette) in (list, tuple) and channels:
                colors: dict[tuple[int, ...], int] = {}
                for index, entry in enumerate(batched(palette, channels)):
                    colors.setdefault(entry, index)
                self._colors = colors
            else:
                self._colors = palette_colors(palette, channels)
            self._color_source = source
        return self._colors

    @colors.setter
    def colors(self, colors: dict[tuple[int, ...], int]) -> None:
        """
        Replace the cached mapping from colors to palette indices.

        Args:
            colors: Replacement index lookup.

        """
        self._colors = colors
        self._color_source = self._color_snapshot()

    def copy(self) -> ImagePalette:
        """
        Copy the palette data and flags, rebuilding color lookup on demand.

        Examples:
            ```python
            from blanket import ImagePalette

            palette = ImagePalette.wedge()
            result = palette.copy()
            ```

        Returns:
            An independent palette with the same entries and flags.

        """
        result = ImagePalette(self.mode)
        result.rawmode = self.rawmode
        entries = self.palette
        result.palette = entries[:] if isinstance(entries, (bytes, bytearray, list, tuple, array)) else list(entries)
        result.dirty = self.dirty
        return result

    def getdata(self) -> tuple[str, Sequence[int] | bytes | bytearray]:
        """
        Return the raw mode and data, or the mode and serialized entries.

        Examples:
            ```python
            from blanket import ImagePalette

            palette = ImagePalette.wedge()
            mode, entries = palette.getdata()
            ```

        Returns:
            The raw mode and raw bytes, or the palette mode and serialized entries.

        """
        return (self.rawmode, bytes(self.palette)) if self.rawmode else (self.mode, self.tobytes())

    def tobytes(self) -> bytes:
        """
        Serialize a non-raw palette to bytes.

        Examples:
            ```python
            from blanket import ImagePalette

            palette = ImagePalette.wedge()
            entries = palette.tobytes()
            ```

        Returns:
            Serialized palette bytes.

        Raises:
            ValueError: The palette still holds raw encoded data.

        """
        self._check_raw()
        palette = self.palette
        if isinstance(palette, bytes):
            return palette
        if isinstance(palette, bytearray) or (type(palette) is array and palette.typecode == "B"):
            return bytes(palette)
        if type(palette) in (list, tuple):
            try:
                return bytes(palette)
            except ValueError as error:
                raise OverflowError(str(error)) from error
        return array("B", palette).tobytes()

    tostring = tobytes

    def _check_raw(self) -> None:
        """Reject operations that require a decoded palette when raw data is present."""
        if self.rawmode:
            raise ValueError("palette contains raw palette data")

    def _new_color_index(self, image: Image | _PaletteImage | None = None, e: Exception | None = None) -> int:
        """Find an available palette slot while avoiding reserved image indices."""
        if not isinstance(self._palette, bytearray):
            self._palette = bytearray(self._palette)
            self._color_source = self._color_snapshot()
        slot = len(self.palette) // len(self.mode)
        reserved = (image.info.get("background"), image.info.get("transparency")) if image else ()
        while slot in reserved:
            slot += 1
        if slot >= 256 and image:
            histogram = ops_histogram(image._native, None) if isinstance(image, Image) else image.histogram()
            # Only the first band counts palette indices in PA images.
            for candidate in reversed(range(min(256, len(histogram)))):
                if histogram[candidate] == 0 and candidate not in reserved:
                    slot = candidate
                    break
        if slot >= 256:
            raise ValueError("cannot allocate more than 256 colors") from e
        return slot

    def getcolor(self, color: tuple[int, ...], image: Image | _PaletteImage | None = None) -> int:
        """
        Find or allocate a color, optionally reusing an unused image index.

        Args:
            color: RGB or RGBA tuple matching the palette mode.
            image: Optional indexed image whose unused entries may be reused.

        Examples:
            ```python
            from blanket import ImagePalette

            palette = ImagePalette.wedge()
            palette = ImagePalette.ImagePalette("RGB")
            index = palette.getcolor((255, 0, 0))
            ```

        Returns:
            The existing or newly allocated palette index.

        Raises:
            TypeError: Color allocation requires a bytearray palette.
            ValueError: The palette is raw, the color does not match the mode, or all 256 slots are in use.

        """
        if self.rawmode:
            raise ValueError("palette contains raw palette data")
        if not isinstance(color, tuple):
            raise ValueError(f"unknown color specifier: {color!r}")
        if self.mode == "RGB" and len(color) == 4:
            if color[3] != 255:
                raise ValueError("cannot add non-opaque RGBA color to RGB palette")
            color = color[:3]
        elif self.mode == "RGBA" and len(color) == 3:
            color += (255,)
        if len(color) != len(self.mode):
            raise ValueError(f"expected {len(self.mode)} channels for {self.mode} palette")
        entry = bytes(color)
        colors = self.colors
        if type(colors) is dict:
            if (existing := colors.get(color)) is not None:
                return existing
            slot = self._new_color_index(image)
        else:
            try:
                return colors[color]
            except KeyError as error:
                slot = self._new_color_index(image, error)
        if not isinstance(self._palette, bytearray):
            raise TypeError("color allocation requires a bytearray palette")
        offset = slot * len(self.mode)
        if offset < len(self.palette):
            replacement = self._palette.copy()
            replacement[offset : offset + len(self.mode)] = entry
            self._palette = replacement
            self._colors = None
        else:
            self._palette += bytes(offset - len(self._palette)) + entry
            self._color_source = self._color_snapshot()
        self.colors[color] = slot
        self.dirty = 1
        return slot

    def save(self, fp: str | bytes | os.PathLike[str] | os.PathLike[bytes] | IO[str]) -> None:
        """
        Write a 256-entry text palette to a filename or text stream.

        Args:
            fp: Filename or writable text stream.

        Examples:
            ```python
            from blanket import ImagePalette

            palette = ImagePalette.wedge()
            from io import StringIO

            output = StringIO()
            palette.save(output)
            ```

        """
        self._check_raw()
        data = bytes(self.palette)
        if isinstance(fp, (str, bytes, os.PathLike)):
            palette_save(self.mode, data, os.fsdecode(fp))
        else:
            fp.write(palette_format(self.mode, data))


def raw(rawmode: str, data: Sequence[int] | bytes | bytearray) -> ImagePalette:
    """
    Wrap encoded palette data without interpreting its layout.

    Args:
        rawmode: Channel layout of the palette data, normally `RGB` or `RGBA`.
        data: Raw encoded palette entries.

    Examples:
        ```python
        from blanket import ImagePalette

        result = ImagePalette.raw("RGB", bytes([0, 0, 0, 255, 0, 0]))
        ```

    Returns:
        A palette that preserves ``data`` without decoding it.

    """
    result = ImagePalette()
    if rawmode != "RGB":
        result.rawmode = rawmode
    result.palette = data
    result.dirty = 1
    return result


@lru_cache(maxsize=64)
def _linear_table(white: int) -> tuple[int, ...]:
    return tuple(palette_linear(white))


def make_linear_lut(black: int, white: float) -> list[int]:
    """
    Return a 256-entry linear intensity lookup table.

    Args:
        black: Black endpoint; only 0 is supported.
        white: White endpoint of the linear ramp.

    Examples:
        ```python
        from blanket import ImagePalette

        result = ImagePalette.make_linear_lut(0, 255)
        ```

    Returns:
        256 integer samples from black to ``white``.

    Raises:
        NotImplementedError: ``black`` is not zero.

    """
    if black != 0:
        raise NotImplementedError("unavailable when black is non-zero")
    if isinstance(white, int) and -(1 << 45) <= white <= 1 << 45:
        if type(white) is int:
            return list(_linear_table(white))
        return palette_linear(white)
    return [int(white * value // 255) for value in range(256)]


@lru_cache(maxsize=64)
def _gamma_table(exp: float) -> tuple[int, ...]:
    return tuple(palette_gamma(exp))


def make_gamma_lut(exp: float) -> list[int]:
    """
    Return a 256-entry gamma correction lookup table.

    Args:
        exp: Gamma exponent applied to normalized intensity values.

    Examples:
        ```python
        from blanket import ImagePalette

        result = ImagePalette.make_gamma_lut(2.2)
        ```

    Returns:
        256 gamma-corrected integer samples.

    """
    if isinstance(exp, (int, float)) and 0 <= exp <= 1e300:
        if type(exp) in (int, float):
            return list(_gamma_table(exp))
        return palette_gamma(exp)
    return [int((value / 255.0) ** exp * 255.0 + 0.5) for value in range(256)]


@lru_cache(maxsize=4)
def _ramp(channels: int, reverse: bool) -> tuple[int, ...]:
    return tuple(palette_ramp(channels, reverse))


def _ramp_palette(mode: str, reverse: bool) -> ImagePalette:
    if mode not in ("RGB", "RGBA", "CMYK"):
        raise ValueError("unsupported palette mode")
    return ImagePalette(mode, list(_ramp(len(mode), reverse)))


def negative(mode: str = "RGB") -> ImagePalette:
    """
    Create a descending grayscale palette.

    Args:
        mode: Palette channel layout, normally `RGB` or `RGBA`.

    Examples:
        ```python
        from blanket import ImagePalette

        result = ImagePalette.negative()
        ```

    Returns:
        A palette running from white to black.

    """
    return _ramp_palette(mode, True)


def random(mode: str = "RGB") -> ImagePalette:
    """
    Create a palette with 256 random colors.

    With `BLANKET_DETERMINISTIC=1`, each call uses the same seed.

    Args:
        mode: Palette channel layout, normally `RGB` or `RGBA`.

    Examples:
        ```python
        from blanket import ImagePalette

        result = ImagePalette.random()
        ```

    Returns:
        A palette of 256 random colors.

    """
    from random import Random, randint

    seed = _deterministic_seed()
    sample = randint if seed is None else Random(seed).randint
    return ImagePalette(mode, [sample(0, 255) for _ in range(256 * len(mode))])


@lru_cache(maxsize=32)
def _sepia_table(white: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(palette_sepia(white))


def sepia(white: str = "#fff0c0") -> ImagePalette:
    """
    Create a black-to-sepia RGB palette.

    Args:
        white: CSS color for the lightest palette entry.

    Examples:
        ```python
        from blanket import ImagePalette

        result = ImagePalette.sepia("#fff0c0")
        ```

    Returns:
        An RGB palette from black to ``white``.

    Raises:
        ValueError: ``white`` is not a supported color.

    """
    channels = _rgb(white)
    return ImagePalette("RGB", list(_sepia_table(channels[:3])))


def wedge(mode: str = "RGB") -> ImagePalette:
    """
    Create an ascending grayscale palette.

    Args:
        mode: Palette channel layout, normally `RGB` or `RGBA`.

    Examples:
        ```python
        from blanket import ImagePalette

        result = ImagePalette.wedge()
        ```

    Returns:
        A palette running from black to white.

    """
    return _ramp_palette(mode, False)


def load(filename: str | bytes | os.PathLike[str] | os.PathLike[bytes]) -> tuple[bytes, str]:
    """
    Load a text palette, GIMP palette, or GIMP RGB gradient.

    Args:
        filename: Path to a text palette, GIMP palette, or GIMP gradient.

    Examples:
        ```python
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from blanket import ImagePalette

        with TemporaryDirectory() as directory:
            path = str(Path(directory) / "palette.txt")
            ImagePalette.wedge().save(path)
            entries, mode = ImagePalette.load(path)
        ```

    Returns:
        Raw palette bytes and the palette mode.

    Raises:
        OSError: The file cannot be read.
        SyntaxError: The file is not a supported palette or gradient.

    """
    with Path(os.fsdecode(filename)).open("rb") as stream:
        return load_palette(stream)
