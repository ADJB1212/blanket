"""
Load bitmap and TrueType/OpenType fonts without FreeType or Pillow.

Outline fonts use ab_glyph coverage masks and rustybuzz OpenType shaping.
Glyph availability depends on the selected font; system fallback is not used.
"""

from __future__ import annotations

__lazy_modules__ = {"collections.abc", "os", "pathlib", "struct", "math"}

import os
import struct
from enum import IntEnum
from math import ceil, floor, isfinite
from operator import index as integer_index
from pathlib import Path
from typing import TYPE_CHECKING, override

from . import Image
from ._blanket import NativeFont, _font_stroke
from ._draw_font import BitmapFont, BitmapMask, PublicDomainFont

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from typing import BinaryIO

__all__ = ["MAX_STRING_LENGTH", "ImageFont", "Layout", "TrueTypeFont", "load", "load_default", "truetype"]

# Bound shaping work for a single text request.
MAX_STRING_LENGTH: int | None = 1_000_000
# Bound mask allocation and stroke expansion in both font implementations.
_MAX_MASK_PIXELS = 100_000_000
_MAX_GLYPH_CACHE_PIXELS = 1024 << 10
_MAX_STROKE_WIDTH = 1024
# Match the native font scale limit before passing values to Rust.
_MAX_FONT_SIZE = 1_000_000
_BINARY_TABLE = bytes(255 if value >= 128 else 0 for value in range(256))


class Layout(IntEnum):
    """Layout engines. Both values use Blanket's native OpenType shaper."""

    BASIC = 0
    RAQM = 1


def _text(text: str | bytes) -> str:
    """Decode UTF-8 text and enforce single-line and length limits."""
    if isinstance(text, bytes):
        text = text.decode("utf-8")
    if not isinstance(text, str):
        raise TypeError("text must be a string or UTF-8 bytes")
    if MAX_STRING_LENGTH is not None and len(text) > MAX_STRING_LENGTH:
        raise ValueError("text exceeds MAX_STRING_LENGTH")
    if "\n" in text or "\r" in text:
        raise ValueError("font methods require a single line")
    return text


def _stroke_width(value: float) -> int:
    """Validate a stroke width and round it up to whole pixels."""
    if not isfinite(value) or value < 0 or value > _MAX_STROKE_WIDTH:
        raise ValueError("stroke_width must be finite and between 0 and 1024")
    return ceil(value)


class ImageFont:
    """
    Bitmap font returned by :func:`load` and :func:`load_default`.

    The built-in public-domain fallback uses fixed-width 8 by 8 glyphs for
    ImageDraw. Loaded PIL fonts contain up to 256 Latin-1 glyphs.
    """

    size: float

    def __init__(self, size: float | None = None) -> None:
        """
        Create the public-domain bitmap font, optionally scaled to a pixel size.

        Args:
            size: Pixel height, rounded to a whole multiple of eight. None uses the native 8-pixel height.

        """
        self._fallback = PublicDomainFont(size)
        self._atlas: Image.Image | None = None
        self._glyphs: list[tuple[int, ...]] = []
        self._ascent = self._fallback.height * self._fallback.scale
        self._descent = 0
        self.size = self._ascent

    def getmetrics(self) -> tuple[int, int]:
        """
        Return the ascent and positive descent in pixels.

        Returns:
            ``(ascent, descent)`` in pixels.

        Examples:
            ```python
            from blanket import ImageFont

            font = ImageFont.load_default()
            ascent, descent = font.getmetrics()
            ```

        """
        return self._ascent, self._descent

    def _layout(
        self, text: str, direction: str | None, features: Sequence[str] | None, language: str | None, render: bool, start: tuple[float, float] = (0, 0), *, foreground: tuple[int, int, int, int] | None = None
    ) -> tuple[float, tuple[int, int, int, int], bytes]:
        """Measure bitmap text and optionally render its coverage mask."""
        del start, foreground
        if direction not in (None, "ltr") or features or language:
            raise ValueError("bitmap fonts support only unshaped left-to-right text")
        if self._atlas is None:
            width = int(self._fallback.getlength(text))
            height = self._ascent if text else 0
            data = bytes(self._fallback.getmask2(text)[0]) if render else b""
            return float(width), (0, -height, width, 0), data
        encoded = text.encode("latin-1")
        width = max(0, sum(self._glyphs[char][0] for char in encoded))
        height = self._ascent + self._descent
        if width * height > _MAX_MASK_PIXELS:
            raise ValueError("font mask is too large")
        data = b""
        if render:
            mask = Image.new("L", (width, height))
            glyphs: dict[int, Image.Image] = {}
            cache_remaining = _MAX_GLYPH_CACHE_PIXELS
            x, y = 0, self._ascent
            for char in encoded:
                dx, dy, x0, y0, _, _, sx0, sy0, sx1, sy1 = self._glyphs[char]
                glyph = glyphs.get(char)
                if glyph is None:
                    glyph = self._atlas.crop((sx0, sy0, sx1, sy1))
                    pixels = (sx1 - sx0) * (sy1 - sy0)
                    if pixels <= cache_remaining:
                        glyphs[char] = glyph
                        cache_remaining -= pixels
                mask.paste(glyph, (x + x0, y + y0))
                x += dx
                y += dy
            data = mask.tobytes()
        return float(width), (0, -self._ascent, width, self._descent), data

    def _anchor(self, bounds: tuple[int, int, int, int], advance: float, anchor: str | None, direction: str | None) -> tuple[int, int]:
        """Resolve a text anchor to integer offsets from the layout origin."""
        left, top, right, bottom = bounds
        if direction == "ttb":
            anchor = "lt" if anchor is None else anchor
            if len(anchor) != 2 or anchor[0] not in "lmrs" or anchor[1] not in "tmb":
                raise ValueError("invalid vertical text anchor")
            x = {"l": -left, "m": -(left + right) / 2, "r": -right, "s": 0}[anchor[0]]
            y = {"t": -top, "m": -advance / 2, "b": -advance}[anchor[1]]
        else:
            anchor = "la" if anchor is None else anchor
            if len(anchor) != 2 or anchor[0] not in "lmr" or anchor[1] not in "atmsbd":
                raise ValueError("invalid text anchor")
            x = {"l": 0, "m": -advance / 2, "r": -advance}[anchor[0]]
            y = {"a": self._ascent, "t": -top, "m": (self._ascent - self._descent) / 2, "s": 0, "b": -bottom, "d": -self._descent}[anchor[1]]
        return floor(x + 0.5), floor(y + 0.5)

    def getlength(self, text: str | bytes, mode: str = "", direction: str | None = None, features: Sequence[str] | None = None, language: str | None = None) -> float:
        """
        Return the shaped advance in pixels, including kerning.

        `direction` accepts `ltr`, `rtl`, or `ttb` for outline fonts. OpenType
        feature strings include `kern`, `-kern`, and `liga=0`. `language` is a
        BCP 47 language tag. Bitmap fonts accept only left-to-right layout.
        The optional `mode` is accepted for Pillow compatibility.

        Args:
            text: One line of text, or UTF-8 bytes.
            mode: Accepted for compatibility and ignored.
            direction: ``ltr``, ``rtl``, or ``ttb`` for outline fonts. Bitmap fonts accept only left-to-right.
            features: OpenType feature tags such as ``kern`` or ``liga=0``.
            language: BCP 47 language tag.

        Returns:
            The advance width in pixels.

        Raises:
            TypeError: ``text`` is not a string or bytes.
            ValueError: The text has more than one line, exceeds ``MAX_STRING_LENGTH``, or the layout is unsupported.

        Examples:
            ```python
            from blanket import ImageFont

            font = ImageFont.load_default()
            advance = font.getlength("Label")
            ```

        """
        del mode
        return self._layout(_text(text), direction, features, language, False)[0]

    def getbbox(self, text: str | bytes, mode: str = "", direction: str | None = None, features: Sequence[str] | None = None, language: str | None = None, stroke_width: float = 0, anchor: str | None = None) -> tuple[int, int, int, int]:
        """
        Return anchored bounds, expanded by the rounded-up stroke width.

        Horizontal anchors combine `l`, `m`, or `r` with `a` (ascender), `t`
        (ink top), `m` (metrics middle), `s` (baseline), `b` (ink bottom), or
        `d` (descender). Vertical anchors use `l/m/r/s` and `t/m/b`.

        Args:
            text: One line of text, or UTF-8 bytes.
            mode: Use "RGBA" to measure embedded color glyphs in outline fonts.
            direction: ``ltr``, ``rtl``, or ``ttb`` for outline fonts.
            features: OpenType feature tags.
            language: BCP 47 language tag.
            stroke_width: Extra outline width in pixels, rounded up.
            anchor: Two-character alignment, or None for the default anchor.

        Returns:
            ``(left, top, right, bottom)`` relative to the anchor.

        Raises:
            TypeError: ``text`` is not a string or bytes.
            ValueError: The text, stroke width, anchor, or layout is invalid.

        Examples:
            ```python
            from blanket import ImageFont

            font = ImageFont.load_default()
            bounds = font.getbbox("Label", anchor="lt")
            ```

        """
        stroke = _stroke_width(stroke_width)
        advance, bounds, _ = self._layout(_text(text), direction, features, language, False, foreground=(0, 0, 0, 255) if mode == "RGBA" else None)
        x, y = self._anchor(bounds, advance, anchor, direction)
        return bounds[0] + x - stroke, bounds[1] + y - stroke, bounds[2] + x + stroke, bounds[3] + y + stroke

    def getmask2(
        self,
        text: str | bytes,
        mode: str = "L",
        direction: str | None = None,
        features: Sequence[str] | None = None,
        language: str | None = None,
        stroke_width: float = 0,
        anchor: str | None = None,
        ink: int = 0,
        start: tuple[float, float] | None = None,
        *,
        stroke_filled: bool = True,
    ) -> tuple[BitmapMask, tuple[int, int]]:
        """
        Return a coverage mask and its offset relative to the text anchor.

        `mode="1"` thresholds coverage; `L` preserves antialiasing. Strokes
        expand the filled mask. `start` supplies fractional pixel offsets for
        outline fonts. `ink` and `stroke_filled` are compatibility arguments.

        Args:
            text: One line of text, or UTF-8 bytes.
            mode: ``"1"`` for a thresholded mask, or ``"L"`` for coverage.
            direction: ``ltr``, ``rtl``, or ``ttb`` for outline fonts.
            features: OpenType feature tags.
            language: BCP 47 language tag.
            stroke_width: Extra outline width in pixels, rounded up.
            anchor: Two-character alignment, or None for the default anchor.
            ink: Accepted for compatibility and ignored.
            start: Fractional pixel offset used by outline fonts.
            stroke_filled: Accepted for compatibility and ignored.

        Returns:
            The coverage mask and its ``(x, y)`` offset from the anchor.

        Raises:
            TypeError: ``text`` is not a string or bytes.
            ValueError: The text, mask mode, stroke width, anchor, or layout is invalid.

        Examples:
            ```python
            from blanket import ImageFont

            font = ImageFont.load_default()
            mask, offset = font.getmask2("Label")
            ```

        """
        del ink, stroke_filled
        if mode not in ("", "1", "L"):
            raise ValueError("font mask mode must be 1 or L")
        stroke = _stroke_width(stroke_width)
        advance, bounds, data = self._layout(_text(text), direction, features, language, True, (0, 0) if start is None else start)
        x, y = self._anchor(bounds, advance, anchor, direction)
        width, height = bounds[2] - bounds[0], bounds[3] - bounds[1]
        if stroke:
            data = _font_stroke(data, (width, height), stroke)
            width += 2 * stroke
            height += 2 * stroke
        if mode == "1":
            data = data.translate(_BINARY_TABLE)
        return BitmapMask((width, height), data), (bounds[0] + x - stroke, bounds[1] + y - stroke)

    def getmask(self, text: str | bytes, mode: str = "L", direction: str | None = None, features: Sequence[str] | None = None, language: str | None = None, stroke_width: float = 0, anchor: str | None = None) -> BitmapMask:
        """
        Return the font coverage mask; see :meth:`getmask2` for options.

        Args:
            text: One line of text, or UTF-8 bytes.
            mode: ``"1"`` for a thresholded mask, or ``"L"`` for coverage.
            direction: ``ltr``, ``rtl``, or ``ttb`` for outline fonts.
            features: OpenType feature tags.
            language: BCP 47 language tag.
            stroke_width: Extra outline width in pixels, rounded up.
            anchor: Two-character alignment, or None for the default anchor.

        Returns:
            The coverage mask.

        Raises:
            TypeError: ``text`` is not a string or bytes.
            ValueError: The text, mask mode, stroke width, anchor, or layout is invalid.

        Examples:
            ```python
            from blanket import ImageFont

            font = ImageFont.load_default()
            mask = font.getmask("Label")
            ```

        """
        return self.getmask2(text, mode, direction, features, language, stroke_width, anchor)[0]


class TrueTypeFont(ImageFont):
    """
    A TrueType/OpenType face rasterized and shaped in Rust.

    Fonts can be filesystem paths or binary file objects. Font collections
    select a face with `index`. Sizes use pixels per em; rasterization and
    hinting differ from Pillow/FreeType. Missing glyphs use the font's .notdef.

    Pass the same `features` sequence to measurement and drawing. Enable a
    feature with its four-character tag (`liga`, `kern`, `calt`, `ss01`),
    disable it with a minus sign (`-liga`), or select a numbered alternate
    (`cv01=2`). Ranges such as `ss01[1:4]` use zero-based Unicode character
    positions within each line and exclude the end. Support depends on the font.
    """

    def __init__(
        self,
        font: str | bytes | os.PathLike[str] | BinaryIO,
        size: float = 10,
        index: int = 0,
        encoding: str = "",
        layout_engine: Layout | int | None = None,
        *,
        variations: Mapping[str, float] | None = None,
        fallbacks: Sequence[TrueTypeFont] | None = None,
    ) -> None:
        """
        Load a font face from a path or binary stream at the given pixels per em.

        ``index`` selects a collection face. Only Unicode encoding is supported;
        both layout engines use the native OpenType shaper.

        Args:
            font: Filesystem path or binary stream containing the font.
            size: Pixels per em. Must be finite, positive, and at most 1000000.
            index: Nonnegative collection face index.
            encoding: Empty string or ``"unic"``.
            layout_engine: ``Layout`` value. None selects the native shaper.
            variations: Axis tags mapped to design coordinates. Omit to retain the face defaults or current settings.
            fallbacks: Ordered outline fonts for missing clusters, rendered at the primary size.

        Raises:
            ValueError: The size, index, or encoding is unsupported.
            OSError: A path cannot be read, or the font bytes are invalid.

        """
        if not isfinite(size) or size <= 0 or size > _MAX_FONT_SIZE:
            raise ValueError("font size must be finite, positive, and at most 1000000")
        index = integer_index(index)
        if index < 0 or index > 0xFFFFFFFF:
            raise ValueError("font index must be a nonnegative 32-bit integer")
        if encoding not in ("", "unic"):
            raise ValueError("only Unicode font encoding is supported")
        self.layout_engine = Layout.RAQM if layout_engine is None else Layout(layout_engine)
        self.path = font
        self.size = size
        self.index = index
        self.encoding = encoding
        if isinstance(font, (str, bytes, os.PathLike)):
            self.font_bytes = Path(os.fsdecode(font)).read_bytes()
        else:
            self.font_bytes = font.read()
        self._variations = dict(variations or {})
        self._fallbacks = tuple(fallbacks or ())
        chain = []
        for fallback in self._fallbacks:
            if not isinstance(fallback, TrueTypeFont):
                raise TypeError("fallbacks must contain TrueTypeFont instances")
            chain.extend(fallback._chain)
        self._native = NativeFont(self.font_bytes, index, list(self._variations.items()), chain)
        self._chain = (self._native, *chain)
        self._justify_width = 0.0
        self._name: tuple[str, str] | None = None
        ascent, descent = self._native.metrics(size)
        self._ascent, self._descent = ceil(ascent), ceil(descent)

    def get_variation_axes(self) -> dict[str, tuple[float, float, float]]:
        """Return each axis tag mapped to its minimum, default and maximum."""
        return {tag: (low, default, high) for tag, low, default, high in self._native.axes()}

    @override
    def _layout(
        self, text: str, direction: str | None, features: Sequence[str] | None, language: str | None, render: bool, start: tuple[float, float] = (0, 0), *, foreground: tuple[int, int, int, int] | None = None
    ) -> tuple[float, tuple[int, int, int, int], bytes]:
        """Shape outline text and optionally rasterize it through the native font."""
        return self._native.layout(text, self.size, direction, [] if features is None else list(features), language, render, start, foreground=foreground, justify_width=self._justify_width)

    def _color_image(
        self, text: str, foreground: tuple[int, int, int, int], anchor: str | None, start: tuple[float, float], *, direction: str | None = None, features: Sequence[str] | None = None, language: str | None = None
    ) -> tuple[Image.Image, tuple[int, int]]:
        """Render embedded colors and fallback outlines into a straight RGBA image."""
        advance, bounds, raster = self._native.color_image(_text(text), self.size, direction, [] if features is None else list(features), language, start, foreground, self._justify_width)
        x, y = self._anchor(bounds, advance, anchor, direction)
        return Image.Image(raster), (bounds[0] + x, bounds[1] + y)

    def getname(self) -> tuple[str, str]:
        """
        Return the font family and style names when present.

        Returns:
            ``(family, style)``.

        Examples:
            ```python
            from blanket import ImageFont

            font = ImageFont.truetype("DejaVuSans.ttf", size=16)
            family, style = font.getname()
            ```

        """
        if self._name is None:
            self._name = self._native.name()
        return self._name

    @override
    def getlength(self, text: str | bytes, mode: str = "", direction: str | None = None, features: Sequence[str] | None = None, language: str | None = None) -> float:
        """
        Return the shaped advance without constructing glyph outlines.

        Args:
            text: One line of text, or UTF-8 bytes.
            mode: Accepted for compatibility and ignored.
            direction: ``ltr``, ``rtl``, or ``ttb``.
            features: OpenType feature tags.
            language: BCP 47 language tag.

        Returns:
            The advance width in pixels.

        Raises:
            TypeError: ``text`` is not a string or bytes.
            ValueError: The text has more than one line or exceeds ``MAX_STRING_LENGTH``.

        Examples:
            ```python
            from blanket import ImageFont

            font = ImageFont.truetype("DejaVuSans.ttf", size=16)
            advance = font.getlength("AV", features=["-kern"])
            ```

        """
        del mode
        return self._native.layout(_text(text), self.size, direction, [] if features is None else list(features), language, False, (0, 0), True, justify_width=self._justify_width)[0]

    def font_variant(
        self,
        font: str | bytes | os.PathLike[str] | BinaryIO | None = None,
        size: float | None = None,
        index: int | None = None,
        encoding: str | None = None,
        layout_engine: Layout | int | None = None,
        *,
        variations: Mapping[str, float] | None = None,
        fallbacks: Sequence[TrueTypeFont] | None = None,
    ) -> TrueTypeFont:
        """
        Create another face, reusing the loaded bytes unless `font` is set.

        Args:
            font: Replacement path or stream. None reuses the loaded bytes.
            size: Replacement pixels per em. None keeps the current size.
            index: Replacement collection face. None keeps the current index.
            encoding: Replacement encoding. None keeps the current encoding.
            layout_engine: Replacement layout engine. None keeps the current engine.
            variations: Axis tags mapped to design coordinates. Omit to retain the face defaults or current settings.
            fallbacks: Ordered outline fonts for missing clusters, rendered at the primary size.

        Returns:
            A new face with the requested changes.

        Raises:
            ValueError: A replacement size, index, or encoding is unsupported.
            OSError: A replacement path or font is unreadable.

        Examples:
            ```python
            from blanket import ImageFont

            font = ImageFont.truetype("DejaVuSans.ttf", size=16)
            heading_font = font.font_variant(size=24)
            ```

        """
        from io import BytesIO

        return TrueTypeFont(
            BytesIO(self.font_bytes) if font is None else font,
            self.size if size is None else size,
            self.index if index is None else index,
            self.encoding if encoding is None else encoding,
            self.layout_engine if layout_engine is None else layout_engine,
            variations=self._variations if variations is None and font is None and index is None else variations,
            fallbacks=self._fallbacks if fallbacks is None else fallbacks,
        )


def truetype(
    font: str | bytes | os.PathLike[str] | BinaryIO, size: float = 10, index: int = 0, encoding: str = "", layout_engine: Layout | int | None = None, *, variations: Mapping[str, float] | None = None, fallbacks: Sequence[TrueTypeFont] | None = None
) -> TrueTypeFont:
    """
    Load a .ttf/.otf file or a collection face from a path or binary stream.

    The path is used directly; system font discovery is not performed. Both
    `Layout` values select the native shaper and require no system RAQM library.

    Args:
        font: Filesystem path or binary stream containing the font.
        size: Pixels per em. Must be finite, positive, and at most 1000000.
        index: Nonnegative collection face index.
        encoding: Empty string or ``"unic"``.
        layout_engine: ``Layout`` value. None selects the native shaper.
        variations: Axis tags mapped to design coordinates. Omit to retain the face defaults or current settings.
        fallbacks: Ordered outline fonts for missing clusters, rendered at the primary size.

    Returns:
        The loaded outline font.

    Raises:
        ValueError: The size, index, or encoding is unsupported.
        OSError: A path cannot be read, or the font bytes are invalid.

    Examples:
        ```python
        from blanket import ImageFont

        font = ImageFont.truetype("DejaVuSans.ttf", size=16)
        ```

    """
    return TrueTypeFont(font, size, index, encoding, layout_engine, variations=variations, fallbacks=fallbacks)


def load_default(size: float | None = None) -> ImageFont:
    """
    Return the public-domain 8x8 font, scaled in whole multiples of eight.

    Args:
        size: Pixel height, rounded to a whole multiple of eight. None uses 8 pixels.

    Returns:
        The built-in bitmap font.

    Examples:
        ```python
        from blanket import ImageFont

        font = ImageFont.load_default(size=16)
        ```

    """
    return ImageFont(size)


def load(filename: str | bytes | os.PathLike[str]) -> ImageFont:
    """
    Load a legacy PIL bitmap font and its PNG, GIF, or binary PBM atlas.

    The atlas shares the font's basename. Glyphs use Latin-1 encoding. Invalid
    or truncated files raise `OSError`; the font requires no Pillow installation.

    Args:
        filename: Path to a ``PILfont`` metrics file. The atlas shares its basename.

    Returns:
        A bitmap font using the loaded atlas.

    Raises:
        OSError: The metrics or atlas file is missing, truncated, or invalid.

    Examples:
        ```python
        from blanket import ImageFont

        font = ImageFont.load("legacy.pil")
        ```

    """
    path = Path(os.fsdecode(filename))
    with path.open("rb") as stream:
        if stream.readline() != b"PILfont\n":
            raise OSError("not a PIL bitmap font")
        while True:
            line = stream.readline(65536)
            if not line:
                raise OSError("missing PIL font data")
            if line == b"DATA\n":
                break
        data = stream.read(256 * 20)
    if len(data) != 256 * 20:
        raise OSError("truncated PIL font metrics")
    atlas = None
    for suffix in (".png", ".gif", ".pbm"):
        candidate = path.with_suffix(suffix)
        try:
            stream = candidate.open("rb")
        except (FileNotFoundError, IsADirectoryError):
            continue
        with stream:
            magic = stream.read(2)
            stream.seek(0)
            if magic == b"P4":
                atlas = _load_pbm(stream)
            else:
                with Image.open(stream) as image:
                    atlas = image.convert("L")
        break
    if atlas is None:
        raise OSError("PIL font atlas not found")
    font = ImageFont()
    font._atlas = atlas
    font._glyphs = list(struct.iter_unpack(">10h", data))
    font._ascent = 0
    font._descent = 0
    for glyph in font._glyphs:
        _, _, x0, y0, x1, y1, sx0, sy0, sx1, sy1 = glyph
        if not (0 <= sx0 <= sx1 <= atlas.width and 0 <= sy0 <= sy1 <= atlas.height) or (x1 - x0, y1 - y0) != (sx1 - sx0, sy1 - sy0):
            raise OSError("invalid PIL font glyph bounds")
        font._ascent = max(font._ascent, -y0)
        font._descent = max(font._descent, y1)
    font.size = font._ascent + font._descent
    return font


def _load_pbm(stream: BinaryIO) -> Image.Image:
    """Load a binary PBM font atlas as an L coverage image."""
    if stream.readline().strip() != b"P4":
        raise OSError("font atlas must be a binary PBM")
    tokens: list[bytes] = []
    while len(tokens) < 2:
        line = stream.readline(65536)
        if not line:
            raise OSError("truncated PBM font atlas")
        tokens.extend(line.split(b"#", 1)[0].split())
    if len(tokens) != 2:
        raise OSError("invalid PBM font atlas dimensions")
    try:
        width, height = map(int, tokens)
    except ValueError as exc:
        raise OSError("invalid PBM font atlas dimensions") from exc
    if width <= 0 or height <= 0 or width * height > _MAX_MASK_PIXELS:
        raise OSError("invalid PBM font atlas size")
    length = (width + 7) // 8 * height
    data = stream.read(length)
    if len(data) != length:
        raise OSError("truncated PBM font atlas")
    return Image.frombytes("1", (width, height), data).convert("L").point([255 - value for value in range(256)])
