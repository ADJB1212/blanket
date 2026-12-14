"""Prepare reusable text styles and layouts for `blanket.ImageDraw`."""

from __future__ import annotations

__lazy_modules__ = {"collections.abc", "copy", "math", "re"}

import re
from copy import copy
from math import ceil, floor, isfinite
from typing import TYPE_CHECKING, cast

from . import ImageFont
from ._blanket import _line_breaks, _paragraph_rtl, draw_text_positions

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .ImageDraw import Color

__all__ = ["Text"]

type _Line = tuple[str, str | None, bool]  # content, base direction, paragraph end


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
        self._wrapped: tuple[T, int, list[_Line]] | None = None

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
                After wrapping, justification expands spaces to the requested
                width and leaves the last line of each paragraph unchanged.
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
        for (x, y), line, line_anchor, style in self._layout(xy, anchor, align, embedded_color=embedded_color):
            left, top, right, bottom = style._bbox(line, style.font, line_anchor, embedded_color=embedded_color)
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

    def _layout(self, xy: tuple[float, float], anchor: str | None, align: str, *, embedded_color: bool = False) -> list[tuple[tuple[float, float], str, str, Text[T]]]:
        vertical = self.direction == "ttb"
        if anchor is None:
            anchor = "lt" if vertical else "la"
        if len(anchor) != 2:
            raise ValueError("anchor must be a 2 character string")
        source = self.text if isinstance(self.text, str) else self.text.decode()
        wrapped = self._wrapped if self._wrapped and self._wrapped[0] == self.text else None
        if wrapped:
            lines = wrapped[2]
        else:
            content = source.split("\n")
            lines = [(s, self.direction, i == len(content) - 1) for i, s in enumerate(content)]
        if not lines:
            return [(xy, "", anchor, self)]
        if len(lines) == 1 and lines[0][2]:
            return [(xy, lines[0][0], anchor, self)]

        height = self._line_height(self.font, embedded_color=embedded_color)
        if vertical:
            step = height + self.stroke_width + self.spacing
            return [((xy[0] + i * step, xy[1]), line, anchor, self) for i, (line, _, _) in enumerate(lines)]
        if anchor[1] in "tb":
            raise ValueError("anchor not supported for multiline text")
        if align not in ("left", "center", "right", "justify"):
            raise ValueError("align must be left, center, right, or justify")
        styles = []
        widths = []
        for line, direction, _ in lines:
            style = copy(self)
            style.direction = self.direction or direction
            styles.append(style)
            widths.append(style._length(line))
        target = wrapped[1] - 2 * ceil(self.stroke_width) if wrapped else max(widths)
        justified = [align == "justify" and not final and " " in line and width < target for (line, _, final), width in zip(lines, widths, strict=True)]
        advances = [target if stretch else width for stretch, width in zip(justified, widths, strict=True)]
        positions = draw_text_positions(xy, advances, height, self.stroke_width, self.spacing, anchor, "left" if align == "justify" else align)
        parts = []
        for i, ((x, y), (line, _, _), style) in enumerate(zip(positions, lines, styles, strict=True)):
            if not justified[i]:
                parts.append(((x, y), line, anchor, style))
                continue
            x -= {"l": 0, "m": target / 2, "r": target}[anchor[0]]
            if isinstance(style.font, ImageFont.TrueTypeFont):
                font = copy(style.font)
                font._justify_width = target
                if wrapped:
                    left, _, right, _ = style._bbox(line, font, embedded_color=embedded_color)
                    font._justify_width -= max(0, right - left - wrapped[1])
                style.font = font
                parts.append(((x, y), line, "l" + anchor[1], style))
                continue
            words = line.split(" ")
            lengths = [style._length(word) for word in words]
            gap = (target - sum(lengths)) / (len(words) - 1)
            for word, advance in zip(words, lengths, strict=True):
                parts.append(((x, y), word, "l" + anchor[1], style))
                x += advance + gap
        return parts

    def wrap(self, width: int, height: int | None = None, scaling: str | tuple[str, int] | None = None) -> Text[T] | None:
        """
        Reflow horizontal paragraphs at Unicode line breaks.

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
        if self.direction not in (None, "ltr", "rtl"):
            raise ValueError("wrapping requires horizontal text")
        if not isfinite(width) or width <= 0:
            raise ValueError("width must be finite and positive")
        if scaling is None:
            lines, consumed = self._wrap(width, height, self.font, scaling=False)
        else:
            lines, consumed, font = self._scale(width, height, scaling)
            self.font = font

        remainder = None
        if consumed < len(self.text):
            remainder = copy(self)
            remainder.text = self.text[consumed:]
        result = "\n".join(line for line, _, _ in lines)
        self.text = cast("T", result if isinstance(self.text, str) else result.encode())
        self._wrapped = self.text, width, lines
        return remainder

    def _wrap(self, width: int, height: int | None, font: ImageFont.ImageFont, *, scaling: bool) -> tuple[list[_Line], int]:
        source = self.text if isinstance(self.text, str) else self.text.decode()
        if ImageFont.MAX_STRING_LENGTH is not None and len(source) > ImageFont.MAX_STRING_LENGTH:
            raise ValueError("text exceeds MAX_STRING_LENGTH")
        lines: list[_Line] = []
        step = self._line_height(font) + self.stroke_width + self.spacing if height is not None else 0
        consumed = 0

        def overflow() -> tuple[list[_Line], int]:
            return lines, consumed if isinstance(self.text, str) else len(source[:consumed].encode())

        start = 0
        for separator in re.finditer(r"\r\n|[\r\n\v\f\x85\u2028\u2029]|\Z", source):
            paragraph = source[start : separator.start()]
            style = copy(self)
            if self.direction is None and isinstance(font, ImageFont.TrueTypeFont):
                style.direction = "rtl" if _paragraph_rtl(paragraph) else "ltr"
            data = paragraph.encode()
            breaks = _line_breaks(paragraph) or [0]
            first = 0
            left = 0
            while first < len(breaks):
                # Probe exponentially, then bisect the last interval.
                best = first - 1
                stop = len(breaks)
                probe = first
                while best + 1 < stop:
                    line = data[left : breaks[probe]].decode().rstrip(" \t")
                    box = style._bbox(line, font)
                    if box[2] - box[0] <= width:
                        best = probe
                        if stop == len(breaks):
                            probe = min(stop - 1, first + 2 * (probe - first) + 1)
                            continue
                    else:
                        stop = probe
                    probe = (best + stop) // 2
                if best < first:
                    if scaling:
                        return overflow()
                    raise ValueError("Word does not fit within line")
                chunk = data[left : breaks[best]].decode()
                line = chunk.rstrip(" \t")
                if height is not None and len(lines) * step + style._bbox(line, font)[3] > height:
                    return overflow()
                first = best + 1
                lines.append((line, style.direction, first == len(breaks)))
                consumed = start + len(line)
                start += len(chunk)
                left = breaks[best]
            start = consumed = separator.end()
        return lines, len(self.text)

    def _scale(self, width: int, height: int | None, scaling: str | tuple[str, int]) -> tuple[list[_Line], int, ImageFont.TrueTypeFont]:
        font = self.font
        if not isinstance(font, ImageFont.TrueTypeFont):
            raise ValueError("'scaling' only supports TrueTypeFont")
        if height is None:
            raise ValueError("'scaling' requires 'height'")
        direction, limit = (scaling, None) if isinstance(scaling, str) else scaling
        if direction not in ("grow", "shrink"):
            raise ValueError("scaling must be grow or shrink")

        lines, consumed = self._wrap(width, height, font, scaling=True)
        if not self.text.strip():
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
