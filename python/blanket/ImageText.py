"""Prepare reusable text styles and layouts for `blanket.ImageDraw`."""

from __future__ import annotations

__lazy_modules__ = {"collections.abc", "copy", "math", "re"}

import re
from copy import copy
from math import ceil, floor, isfinite
from typing import TYPE_CHECKING, cast

from . import ImageFont
from ._blanket import draw_text_positions

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .ImageDraw import Color

__all__ = ["Text"]


class Text[T: (str, bytes)]:
    """
    Reuse a font and text style across measurement and drawing calls.

    Wrapping replaces the stored text and can also change its font size.
    Stroke settings apply to subsequent measurements and draws.
    """

    def __init__(self, text: T, font: ImageFont.ImageFont | None = None, mode: str = "RGB", spacing: float = 4, direction: str | None = None, features: Sequence[str] | None = None, language: str | None = None) -> None:
        """
        Initialize text with the font and options used to lay it out.

        Args:
            text: Content to lay out. Byte input is decoded as UTF-8.
            font: Font to use. Defaults to `ImageFont.load_default()`.
            mode: Intended image mode, used for font measurements and
                embedded-color validation.
            spacing: Extra pixels between lines or vertical columns.
            direction: Layout direction. Use `"ltr"`, `"rtl"`, or `"ttb"`
                when the font supports it. The font chooses the default.
            features: OpenType feature settings such as `"-kern"`.
            language: BCP 47 language tag for font shaping.

        """
        self.text = text
        self.font = ImageFont.load_default() if font is None else font
        self.mode = mode
        self.spacing = spacing
        self.direction = direction
        self.features = features
        self.language = language
        self.embedded_color = False
        self.stroke_width: float = 0
        self.stroke_fill: Color = None

    def embed_color(self) -> None:
        """
        Enable the Pillow-compatible embedded-color setting.

        Unsupported glyph representations fall back to outlines in the drawing fill.

        Raises:
            ValueError: The text mode is outside RGB and RGBA.

        Examples:
            ```python
            from blanket.ImageText import Text

            label = Text("A caption for the image")
            label.embed_color()
            ```

        """
        if self.mode not in ("RGB", "RGBA"):
            raise ValueError("Embedded color supported only in RGB and RGBA modes")
        self.embedded_color = True

    def stroke(self, width: float = 0, fill: Color = None) -> None:
        """
        Set the outline for subsequent measurement and drawing.

        Args:
            width: Outline thickness in pixels. Zero clears the outline.
            fill: Outline ink. Defaults to the text fill supplied when drawing.

        Examples:
            ```python
            from blanket.ImageText import Text

            label = Text("A caption for the image")
            label.stroke(width=1, fill="black")
            ```

        """
        self.stroke_width = width
        self.stroke_fill = fill

    def get_length(self) -> float:
        """
        Measure where the next text run would start.

        Returns:
            The advance in pixels along the writing direction. Kerning may
            affect the advance, and the stroke is excluded.

        Raises:
            ValueError: The text spans multiple lines or the font cannot
                measure it with the selected layout options.

        Examples:
            ```python
            from blanket.ImageText import Text

            label = Text("A caption for the image")
            advance = label.get_length()
            ```

        """
        multiline = "\n" in self.text if isinstance(self.text, str) else b"\n" in self.text
        if multiline:
            raise ValueError("can't measure length of multiline text")
        return self._length(self.text)

    def get_bbox(self, xy: tuple[float, float] = (0, 0), anchor: str | None = None, align: str = "left", *, embedded_color: bool = False) -> tuple[float, float, float, float]:
        """
        Measure the bounds of the laid-out text, including its stroke.

        Args:
            xy: Position of the anchor in pixels.
            anchor: Two-character font anchor. Defaults to `"la"` for
                horizontal layout and `"lt"` for vertical layout.
            align: Alignment of horizontal lines within the widest line.
                Use `"left"`, `"center"`, `"right"`, or `"justify"`.
                Justification leaves the last line at its natural width.
            embedded_color: Include embedded color glyphs in the bounds.

        Returns:
            The `(left, top, right, bottom)` bounds in image coordinates,
            including font margins and without clipping.

        Raises:
            ValueError: An anchor, alignment, spacing, stroke, or shaping
                option is invalid for this layout.

        Examples:
            ```python
            from blanket.ImageText import Text

            label = Text("A caption for the image")
            bounds = label.get_bbox((8, 8), anchor="lt")
            ```

        """
        boxes = []
        for (x, y), line, line_anchor in self._layout(xy, anchor, align, embedded_color=embedded_color):
            left, top, right, bottom = self._bbox(line, self.font, line_anchor, embedded_color=embedded_color)
            boxes.append((x + left, y + top, x + right, y + bottom))
        return min(box[0] for box in boxes), min(box[1] for box in boxes), max(box[2] for box in boxes), max(box[3] for box in boxes)

    @property
    def _fontmode(self) -> str:
        if self.mode in ("1", "P", "I", "F"):
            return "1"
        return "RGBA" if self.embedded_color else "L"

    def _length(self, text: str | bytes) -> float:
        return float(self.font.getlength(text, self._fontmode, self.direction, self.features, self.language))

    def _bbox(self, text: str | bytes, font: ImageFont.ImageFont, anchor: str | None = None, *, embedded_color: bool = False) -> tuple[int, int, int, int]:
        return font.getbbox(text, "RGBA" if embedded_color else self._fontmode, self.direction, self.features, self.language, self.stroke_width, anchor)

    def _line_height(self, font: ImageFont.ImageFont, *, embedded_color: bool = False) -> float:
        if not isfinite(self.spacing):
            raise ValueError("spacing must be finite")
        return font.getbbox("A", "RGBA" if embedded_color else self._fontmode, None, self.features, self.language, self.stroke_width)[3]

    def _layout(self, xy: tuple[float, float], anchor: str | None, align: str, *, embedded_color: bool = False) -> list[tuple[tuple[float, float], str | bytes, str]]:
        vertical = self.direction == "ttb"
        if anchor is None:
            anchor = "lt" if vertical else "la"
        if len(anchor) != 2:
            raise ValueError("anchor must be a 2 character string")
        lines = self.text.split("\n") if isinstance(self.text, str) else self.text.split(b"\n")
        if len(lines) == 1:
            return [(xy, lines[0], anchor)]

        height = self._line_height(self.font, embedded_color=embedded_color)
        if vertical:
            step = height + self.stroke_width + self.spacing
            return [((xy[0] + i * step, xy[1]), line, anchor) for i, line in enumerate(lines)]
        if anchor[1] in "tb":
            raise ValueError("anchor not supported for multiline text")
        if align not in ("left", "center", "right", "justify"):
            raise ValueError("align must be left, center, right, or justify")
        widths = [self._length(line) for line in lines]
        positions = draw_text_positions(xy, widths, height, self.stroke_width, self.spacing, anchor, "left" if align == "justify" else align)
        if align != "justify":
            return [(position, line, anchor) for position, line in zip(positions, lines, strict=True)]

        max_width = max(widths)
        parts = []
        for i, ((x, y), line, width) in enumerate(zip(positions, lines, widths, strict=True)):
            words = line.split(" ") if isinstance(line, str) else line.split(b" ")
            if i == len(lines) - 1 or width == max_width or len(words) == 1:
                parts.append(((x, y), line, anchor))
                continue
            x -= {"l": 0, "m": width / 2, "r": width}[anchor[0]]
            advances = [self._length(word) for word in words]
            gap = (max_width - sum(advances)) / (len(words) - 1)
            for word, advance in zip(words, advances, strict=True):
                parts.append(((x, y), word, "l" + anchor[1]))
                x += advance + gap
        return parts

    def wrap(self, width: int, height: int | None = None, scaling: str | tuple[str, int] | None = None) -> Text[T] | None:
        """
        Reflow left-to-right text at word boundaries.

        Replace the stored text with the lines that fit. Successful scaling
        also updates the stored font.

        Args:
            width: Maximum line width in pixels, including the stroke.
            height: Maximum height in pixels, including line spacing and the
                stroke. Defaults to unlimited height.
            scaling: Use `"shrink"` to fit all the text or `"grow"` to find the
                largest size that fits. A `(direction, limit)` pair sets a font
                size limit in pixels. Scaling requires a TrueType font and a
                height.

        Returns:
            Overflow text with the same styling, or `None` if all text fits.

        Raises:
            ValueError: The writing direction is unsupported, a word is too
                wide without scaling, or the requested scaling cannot fit the
                text within the supplied dimensions and size limit.

        Examples:
            ```python
            from blanket.ImageText import Text

            label = Text("A caption for the image")
            label.wrap(96)
            ```

        """
        if self.direction not in (None, "ltr"):
            raise ValueError("Only ltr direction supported")
        if scaling is None:
            lines, consumed = self._wrap(width, height, self.font, scaling=False)
        else:
            lines, consumed, font = self._scale(width, height, scaling)
            self.font = font

        remainder = None
        if consumed < len(self.text):
            remainder = copy(self)
            remainder.text = self.text[consumed:]
        if isinstance(self.text, str):
            self.text = cast("T", "\n".join(cast("list[str]", lines)))
        else:
            self.text = cast("T", b"\n".join(cast("list[bytes]", lines)))
        return remainder

    def _wrap(self, width: int, height: int | None, font: ImageFont.ImageFont, *, scaling: bool) -> tuple[list[T], int]:
        lines: list[T] = []
        consumed = 0
        line_start = 0
        line_end = 0
        step = self._line_height(font) + self.stroke_width + self.spacing if height is not None else 0

        def add_line() -> bool:
            line = self.text[line_start:line_end]
            if height is not None and len(lines) * step + self._bbox(line, font)[3] > height:
                return False
            lines.append(line)
            return True

        pattern = r"[^\S\n]*\n|[^\S\n]*\S+"
        source = self.text.rstrip()
        tokens = re.finditer(pattern, source) if isinstance(source, str) else re.finditer(pattern.encode("ascii"), source)
        for token in tokens:
            word = token[0]
            if word[-1:] in ("\n", b"\n"):
                if not add_line():
                    return lines, consumed
                consumed = token.end()
                line_start = consumed
            elif self._bbox(self.text[line_start : token.end()], font)[2] > width:
                if line_start < line_end:
                    if not add_line():
                        return lines, consumed
                    consumed = line_end
                line_start = token.end() - len(word.lstrip())
                if self._bbox(self.text[line_start : token.end()], font)[2] > width:
                    if scaling:
                        return lines, consumed
                    raise ValueError("Word does not fit within line")
            line_end = token.end()
        if line_start < line_end and add_line():
            consumed = line_end
        return lines, consumed

    def _scale(self, width: int, height: int | None, scaling: str | tuple[str, int]) -> tuple[list[T], int, ImageFont.TrueTypeFont]:
        font = self.font
        if not isinstance(font, ImageFont.TrueTypeFont):
            raise ValueError("'scaling' only supports TrueTypeFont")
        if height is None:
            raise ValueError("'scaling' requires 'height'")
        direction, limit = (scaling, None) if isinstance(scaling, str) else scaling
        if direction not in ("grow", "shrink"):
            raise ValueError("scaling must be grow or shrink")

        lines, consumed = self._wrap(width, height, font, scaling=True)
        if not self.text:
            return lines, consumed, font
        if direction == "shrink":
            minimum = max(1, 1 if limit is None else limit)
            while consumed < len(self.text):
                size = ceil(font.size) - 1
                if size < minimum:
                    raise ValueError("Text could not be scaled")
                font = font.font_variant(size=size)
                lines, consumed = self._wrap(width, height, font, scaling=True)
            return lines, consumed, font

        while consumed == len(self.text):
            size = floor(font.size) + 1
            if limit is not None and size > limit:
                break
            larger_font = font.font_variant(size=size)
            larger_lines, larger_consumed = self._wrap(width, height, larger_font, scaling=True)
            if larger_consumed < len(self.text):
                return lines, consumed, font
            font, lines, consumed = larger_font, larger_lines, larger_consumed
        raise ValueError("Text could not be scaled")
