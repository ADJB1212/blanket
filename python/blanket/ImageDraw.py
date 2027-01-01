"""
Draw geometry, text, and connected fills directly on Blanket images.

Use :func:`Draw` to create a context. Geometric operations support clipping,
mode-specific inks, and optional supersampled coverage. Text uses a small
bitmap fallback or an explicitly supplied font object; Pillow is not required.
"""

from __future__ import annotations

__lazy_modules__ = {"collections.abc", "blanket.ImagePath", "blanket._draw_font", "math", "operator"}

import sys
from contextlib import contextmanager
from dataclasses import dataclass
from math import ceil, isfinite
from operator import index, truth
from typing import TYPE_CHECKING, cast

from . import Image
from ._blanket import (
    BezierPath,
    Outline,
    _font_stroke_image,
    draw_arc_points,
    draw_bezier,
    draw_bezier_path,
    draw_curve,
    draw_ellipse,
    draw_floodfill,
    draw_gradient,
    draw_image_mask,
    draw_line_joints,
    draw_mask,
    draw_outline,
    draw_path,
    draw_pattern,
    draw_points,
    draw_polygon,
    draw_rectangle,
    draw_regular_vertices,
    draw_rounded_points,
    draw_rounded_rectangle,
    draw_text_on_path,
    draw_text_positions,
)
from ._color import color_pixel
from ._draw_font import BitmapFont, PublicDomainFont
from .ImageFont import TrueTypeFont, _text, load_default
from .ImageText import Text

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Sequence
    from typing import Protocol

    from typing_extensions import TypedDict

    from .ImagePath import Path

    Coords = Sequence[float] | Sequence[tuple[float, float]] | Path
    Color = int | float | str | tuple[float, ...] | None

    class _FontOptions(TypedDict, total=False, closed=True):
        direction: str
        features: Sequence[str]
        language: str

    class _Mask(Protocol):
        size: tuple[int, int]

        def __bytes__(self) -> bytes: ...

    class _FontMetrics(Protocol):
        def getlength(self, text: str, *, direction: str | None = None, features: Sequence[str] | None = None, language: str | None = None) -> float: ...

        def getbbox(self, text: str, *, anchor: str | None = None, stroke_width: float = 0, direction: str | None = None, features: Sequence[str] | None = None, language: str | None = None) -> tuple[float, float, float, float]: ...

    class _MaskFont(_FontMetrics, Protocol):
        def getmask(self, text: str, mode: str, /, *, stroke_width: float = 0, direction: str | None = None, features: Sequence[str] | None = None, language: str | None = None) -> _Mask: ...

    class _OffsetFont(_FontMetrics, Protocol):
        def getmask2(
            self,
            text: str,
            mode: str,
            /,
            *,
            anchor: str | None = None,
            stroke_width: float = 0,
            start: tuple[float, float] | None = None,
            stroke_filled: bool = True,
            direction: str | None = None,
            features: Sequence[str] | None = None,
            language: str | None = None,
        ) -> tuple[_Mask, tuple[float, float]]: ...

    _Font = _MaskFont | _OffsetFont
    type _Text = str | bytes | Text[str] | Text[bytes]

__all__ = ["BezierPath", "Draw", "ImageDraw", "ImagePattern", "LinearGradient", "Outline", "RadialGradient", "floodfill"]


_BINARY_TABLE = bytes([0] + [255] * 255)


@dataclass(frozen=True)
class LinearGradient:
    """
    Paint along the axis from start to end, in image coordinates.

    Stops are (position, color) pairs with strictly increasing positions in
    [0, 1]. Colors interpolate channel by channel at pixel centers and extend
    beyond the first and last stops. Use as the fill of a closed shape.
    """

    start: tuple[float, float]
    end: tuple[float, float]
    stops: Sequence[tuple[float, str | int | tuple[int, ...]]]


@dataclass(frozen=True)
class RadialGradient:
    """
    Paint by distance from center, with position 1 at the given radius.

    Center and radius use image coordinates. Stops follow LinearGradient's rules.
    """

    center: tuple[float, float]
    radius: float
    stops: Sequence[tuple[float, str | int | tuple[int, ...]]]


@dataclass(frozen=True)
class ImagePattern:
    """
    Tile an image in both directions from an integer image-space origin.

    The tile is converted to the drawing mode when used as a shape fill.
    """

    tile: Image.Image
    origin: tuple[int, int] = (0, 0)


if TYPE_CHECKING:
    Fill = Color | LinearGradient | RadialGradient | ImagePattern


def _mask_bytes(mask: _Mask) -> bytes:
    """Return row-major mask samples without indexing Pillow cores per pixel."""
    pillow = sys.modules.get("PIL.Image")
    if pillow is not None and type(mask).__name__ == "ImagingCore" and getattr(mask, "mode", None) == "L":
        return pillow.Image()._new(mask).tobytes()
    return bytes(mask)


def _compute_regular_polygon_vertices(bounding_circle: Sequence[Sequence[float] | float], n_sides: int, rotation: float) -> list[tuple[float, float]]:
    """Generate a list of vertices for a 2D regular polygon."""
    if not isinstance(n_sides, int) or isinstance(n_sides, bool):
        raise TypeError(f"n_sides should be an int, got {n_sides!r}")
    if n_sides < 3:
        raise ValueError(f"n_sides should be an int > 2, got {n_sides!r}")
    if not isinstance(bounding_circle, (list, tuple)):
        raise TypeError(f"bounding_circle should be a sequence, got {bounding_circle!r}")
    if len(bounding_circle) == 3:
        if not all(isinstance(i, (int, float)) and not isinstance(i, bool) for i in bounding_circle):
            raise ValueError(f"bounding_circle should only contain numeric data, got {bounding_circle!r}")
        centroid_x, centroid_y, polygon_radius = (float(v) for v in cast("Sequence[float]", bounding_circle))
    elif len(bounding_circle) == 2 and isinstance(bounding_circle[0], (list, tuple)):
        if len(bounding_circle[0]) != 2:
            raise ValueError("bounding_circle centre should contain 2D coordinates (e.g. (x, y))")
        if not all(isinstance(i, (int, float)) and not isinstance(i, bool) for i in bounding_circle[0]) or not isinstance(bounding_circle[1], (int, float)) or isinstance(bounding_circle[1], bool):
            raise ValueError(f"bounding_circle should only contain numeric data, got {bounding_circle!r}")
        centroid_x, centroid_y = (float(v) for v in bounding_circle[0])
        polygon_radius = float(bounding_circle[1])
    else:
        raise ValueError("bounding_circle should contain 2D coordinates and a radius (e.g. (x, y, r) or ((x, y), r) )")

    if polygon_radius <= 0:
        raise ValueError(f"bounding_circle radius should be > 0, got {polygon_radius!r}")
    if not isinstance(rotation, (int, float)) or isinstance(rotation, bool):
        raise ValueError(f"rotation should be an int or float, got {rotation!r}")

    return draw_regular_vertices((centroid_x, centroid_y), polygon_radius, n_sides, rotation)


class ImageDraw:
    """
    In-place drawing context for a Blanket image.

    Drawing changes the supplied image directly. Coordinates use an origin
    at the top-left corner; fractional values are truncated toward zero.
    Pixels outside the image are ignored, including negative coordinates.

    Inks accept color names, packed integers, or channel tuples in the drawing
    mode. Indexed images require numeric indices rather than palette color
    allocation. Integer and float images accept numeric sample values.
    Multichannel 16-bit images must be converted to 8-bit before drawing.

    An RGBA context on an RGB image blends ink alpha into existing pixels.
    Geometric drawing on an RGBA image replaces all channels, including alpha.
    Text masks apply coverage to existing pixels. Set `antialias=True` for
    supersampled geometric edges on 8-bit non-indexed images. Curved edges
    and wide strokes can differ from Pillow's rasterization.

    Attributes:
        im: Image modified by this context.
        mode: Mode used to interpret ink values.
        blend: Whether RGBA inks blend onto an RGB image.
        antialias: Whether geometric edges use supersampled coverage.
        font: Default font object for text, or `None` for the bitmap fallback.
        fontmode: Font mask mode, initially `1` for bilevel and indexed images
            and `L` otherwise. Set to `1` to request binary font masks.

    """

    font: _Font | None = None

    def __init__(self, im: Image.Image, mode: str | None = None, *, antialias: bool = False) -> None:
        """
        Configure a drawing context for `im`.

        Args:
            im: Image to draw on. Pixels are modified in place.
            mode: Color mode for ink values. Defaults to the image mode. Use `RGBA` on an `RGB` image for alpha blending.
            antialias: Use supersampled coverage for geometric edges.

        Raises:
            TypeError: If `im` is not a Blanket image.
            ValueError: If the image is closed or the drawing mode does not
                match the image mode, except for `RGBA` on `RGB`.

        Examples:
            ```python
            from blanket import Image, ImageDraw

            image = Image.new("RGB", (8, 8), (40, 100, 180))
            draw = ImageDraw.Draw(image)
            print(draw.mode)
            ```

        """
        if not isinstance(im, Image.Image):
            raise TypeError("image must be a Blanket Image")
        im._ensure_loaded()
        im._ensure_mutable()
        if mode is None:
            mode = im.mode
        blend = 0
        if mode != im.mode:
            if im.mode != "RGB" or mode != "RGBA":
                raise ValueError(f"mode mismatch: drawing mode {mode!r}, image mode {im.mode!r}")
            blend = 1
        self.im = im
        self.mode = mode
        self.blend = blend
        self.fontmode = "1" if mode in ("1", "P") else "L"
        self.antialias = antialias

    def getfont(self) -> _Font:
        """
        Return the active default font, initializing it on first access.

        Returns:
            The font set on this context, or the built-in bitmap font.

        Examples:
            ```python
            from blanket import Image, ImageDraw

            image = Image.new("RGB", (64, 64), "white")
            draw = ImageDraw.Draw(image)
            font = draw.getfont()
            ```

        """
        if self.font is None:
            self.font = load_default()
        return self.font

    @contextmanager
    def clip(self, mask: Image.Image) -> Generator[ImageDraw]:
        """
        Apply a full-image clipping mask to a group of drawing operations.

        Draw through the yielded context. On successful exit, the mask's
        bilevel values, L coverage, or LA/RGBA alpha interpolate the group's
        pixels against the destination. The mask can be reused across groups.
        The destination must be an 8-bit L, LA, RGB, or RGBA image.

        Examples:
            ```python
            from blanket import Image, ImageDraw

            image = Image.new("RGB", (64, 64), "white")
            draw = ImageDraw.Draw(image)
            mask = Image.new("L", image.size)
            ImageDraw.Draw(mask).ellipse((8, 8, 55, 55), fill=255)
            with draw.clip(mask) as clipped:
                clipped.rectangle((0, 0, 63, 63), fill="navy")
            ```

        """
        if not isinstance(mask, Image.Image):
            raise TypeError("clip mask must be a Blanket Image")
        if self.im.mode not in ("L", "LA", "RGB", "RGBA") or self.im.bit_depth != 8:
            raise ValueError("clipped drawing requires an 8-bit L, LA, RGB, or RGBA image")
        if mask.size != self.im.size or mask.mode not in ("1", "L", "LA", "RGBA") or mask.bit_depth != 8:
            raise ValueError("clip mask must be an 8-bit 1, L, LA, or RGBA image of the destination size")
        coverage = mask.getchannel("A") if mask.mode in ("LA", "RGBA") else mask.convert("L")
        staged = self.im.copy()
        draw = ImageDraw(staged, self.mode, antialias=self.antialias)
        draw.font, draw.fontmode = self.font, self.fontmode
        yield draw
        self.im.paste(staged, (0, 0), coverage)

    def _solid_fill(self, fill: Fill, rasterize: Callable[[ImageDraw], None]) -> Color:
        """Rasterize a paint fill through the same geometry's coverage mask."""
        if not isinstance(fill, (LinearGradient, RadialGradient, ImagePattern)):
            return fill
        if self.im.mode not in ("L", "LA", "RGB", "RGBA") or self.im.bit_depth != 8:
            raise ValueError("paint fills require an 8-bit L, LA, RGB, or RGBA image")
        mask = Image.new("L", self.im.size)
        rasterize(ImageDraw(mask, antialias=self.antialias))
        if isinstance(fill, ImagePattern):
            tile = fill.tile.convert(self.mode)
            draw_pattern(self.im._native, mask._native, tile._native, fill.origin, bool(self.blend))
        else:
            stops = [(position, bytes(color_pixel(color, self.mode))) for position, color in fill.stops]
            center, end, radius = (fill.start, fill.end, 0.0) if isinstance(fill, LinearGradient) else (fill.center, None, fill.radius)
            draw_gradient(self.im._native, mask._native, center, end, radius, stops, bool(self.blend))
        return None

    def shape(self, shape: Outline, fill: Fill = None, outline: Color = None) -> None:
        """
        Close and rasterize an Outline using the scanline polygon filler.

        Args:
            shape: Closed outline to fill and stroke.
            fill: Interior ink, or None to skip the fill.
            outline: Border ink, or None to skip the outline.

        Examples:
            ```python
            from blanket import Image, ImageDraw

            image = Image.new("RGB", (64, 64), "white")
            draw = ImageDraw.Draw(image)
            outline = ImageDraw.Outline()
            outline.move(8, 48)
            outline.line(32, 8)
            outline.line(56, 48)
            draw.shape(outline, fill="navy")
            ```

        """
        shape.close()
        if fill is None and outline is None:
            outline = 1 if self.mode in ("I", "F") else -1
        fill = self._solid_fill(fill, lambda draw: draw.shape(shape, fill=255))
        fill_ink = None if fill is None else self._ink(fill)
        outline_ink = None if outline is None else self._ink(outline)
        for ink in (fill_ink, None if outline_ink == fill_ink else outline_ink):
            if ink is not None:
                draw_outline(self.im._native, shape, ink, bool(self.blend))

    def _ink(self, fill: Color) -> int | float | tuple[float, ...]:
        """Normalize an ink to native pixel values in the drawing mode."""
        if self.mode in ("RGB;F", "RGBA;F"):
            if fill is None:
                return (1.0,) * (3 if self.mode == "RGB;F" else 4)
            if isinstance(fill, str):
                raise ValueError(f"drawing in mode {self.mode!r} requires a numeric ink, got {fill!r}")
            return fill
        if fill is None:
            fill = 1 if self.mode in ("I", "F") else -1
        if self.mode == "P" and not isinstance(fill, int):
            palette = self.im.palette
            if palette is None:
                raise ValueError("image has no palette")
            if isinstance(fill, str):
                fill = tuple(color_pixel(fill, palette.mode))
            ink = palette.getcolor(cast("tuple[int, ...]", fill), self.im)
            self.im._sync_palette()
            return ink
        if self.mode in ("I", "F", "I;16", "I;16L", "I;16B", "I;16N", "P"):
            if isinstance(fill, str):
                raise ValueError(f"drawing in mode {self.mode!r} requires a numeric ink, got {fill!r}")
            return fill
        pixel = color_pixel(cast("str | int | tuple[int, ...]", fill), self.mode)
        return pixel[0] if len(pixel) == 1 else tuple(pixel)

    @staticmethod
    def _coords(xy: Coords) -> list[tuple[int, int]]:
        """Normalize flat or paired coordinates, truncating toward zero."""
        if type(xy) is tuple and len(xy) == 4 and not isinstance(xy[0], (tuple, list)):
            x0, y0, x1, y1 = cast("tuple[float, float, float, float]", xy)
            return [(int(x0), int(y0)), (int(x1), int(y1))]
        values = xy if type(xy) is tuple else list(xy)
        if not values:
            return []
        if isinstance(values[0], (tuple, list)):
            return [(int(x), int(y)) for x, y in cast("Sequence[tuple[float, float]]", values)]
        if len(values) % 2:
            raise ValueError(f"wrong number of coordinates: {len(values)}")
        flat = cast("Sequence[float]", values)
        return [(int(flat[i]), int(flat[i + 1])) for i in range(0, len(flat), 2)]

    def arc(self, xy: Coords, start: float, end: float, fill: Color = None, width: int = 1) -> None:
        """
        Draw the curved edge of an ellipse between two angles.

        Angles run clockwise from the positive x-axis. A sweep of at least
        360 degrees draws a full arc; equal angles draw nothing. Negative
        sweeps wrap clockwise through zero. The arc has no radial edges.

        Args:
            xy: Ellipse bounds as `(x0, y0, x1, y1)` or two coordinate pairs,
                ordered from top-left to bottom-right.
            start: Starting angle in degrees; must be finite.
            end: Ending angle in degrees; must be finite.
            fill: Stroke ink. `None` uses the context's default ink.
            width: Stroke thickness in pixels. Nonpositive values draw nothing.

        Raises:
            TypeError: If coordinates, ink, or width have incompatible types.
            ValueError: If bounds or angles are invalid, the image is closed,
                or the ink, sample depth, or anti-aliasing mode is unsupported.

        Examples:
            ```python
            from blanket import Image, ImageDraw

            image = Image.new("RGB", (64, 64), "white")
            draw = ImageDraw.Draw(image)
            draw.arc((8, 8, 55, 55), start=0, end=180, fill="navy", width=3)
            ```

        """
        if not self.antialias:
            draw_curve(self.im._native, self._bounds(xy), start, end, index(width), "arc", False, self._ink(fill), bool(self.blend))
            return
        points = self._curve(xy, start, end)
        width = index(width)
        self._path(points, self._ink(fill), width=width)

    def chord(self, xy: Coords, start: float, end: float, fill: Fill = None, outline: Color = None, width: int = 1) -> None:
        """
        Draw an elliptical segment closed by a straight chord.

        The fill is drawn before the outline. The outline includes both the
        curved edge and the straight line joining its endpoints.

        Args:
            xy: Ordered ellipse bounds as four values or two coordinate pairs.
            start: Starting angle in degrees, clockwise from the positive
                x-axis. Must be finite.
            end: Ending angle in degrees. Negative sweeps wrap clockwise;
                sweeps of at least 360 degrees cover the full ellipse.
            fill: Interior ink, or `None` to skip the fill.
            outline: Border ink, or `None` to skip the outline. An outline
                equal to the fill is skipped.
            width: Border thickness in pixels. Nonpositive values skip it.

        Raises:
            TypeError: If coordinates, inks, or width have incompatible types.
            ValueError: If bounds or angles are invalid, the image is closed,
                or the ink, sample depth, or anti-aliasing mode is unsupported.

        Examples:
            ```python
            from blanket import Image, ImageDraw

            image = Image.new("RGB", (64, 64), "white")
            draw = ImageDraw.Draw(image)
            draw.chord((8, 8, 55, 55), start=0, end=120, fill="navy")
            ```

        """
        if not self.antialias:
            self._native_curve(xy, start, end, "chord", fill, outline, width)
            return
        self._shape(self._curve(xy, start, end), fill, outline, width)

    def bitmap(self, xy: Sequence[float], bitmap: Image.Image, fill: Color = None) -> None:
        """
        Draw ink through a bilevel, grayscale, or RGBA alpha mask.

        In an RGBA context on an RGB image, mask coverage scales the ink alpha.

        Args:
            xy: Top-left position. Fractional coordinates are truncated toward zero.
            bitmap: Mode 1, L, or RGBA mask.
            fill: Ink drawn through the mask.

        Raises:
            ValueError: The mask is not mode 1, L, or RGBA.

        Examples:
            ```python
            from blanket import Image, ImageDraw

            image = Image.new("RGB", (64, 64), "white")
            draw = ImageDraw.Draw(image)
            mask = Image.new("1", (12, 12), 1)
            draw.bitmap((8, 8), mask, fill="navy")
            ```

        """
        x, y = xy
        mask = bitmap.getchannel("A") if bitmap.mode == "RGBA" else bitmap
        if mask.mode not in ("1", "L"):
            raise ValueError("bad transparency mask")
        if bitmap.mode != "RGBA" or self.blend:
            mask._ensure_loaded()
            pixels = mask._native
            destination = self.im._native
            if pixels is destination:
                pixels = pixels.copy()
            draw_image_mask(destination, (int(x), int(y)), pixels, self._ink(fill), bool(self.blend))
            return
        position = (int(x), int(y), int(x) + mask.width, int(y) + mask.height)
        ink = Image.new(self.im.mode, mask.size, self._ink(fill))
        self.im.paste(ink, position, mask)

    def circle(self, xy: Sequence[float], radius: float, fill: Fill = None, outline: Color = None, width: int = 1) -> None:
        """
        Draw a circle centered at xy using the ellipse rasterizer.

        Args:
            xy: Center point.
            radius: Radius in pixels.
            fill: Interior ink, or None to skip the fill.
            outline: Border ink, or None to skip the outline.
            width: Border thickness in pixels. Nonpositive values skip it.

        Examples:
            ```python
            from blanket import Image, ImageDraw

            image = Image.new("RGB", (64, 64), "white")
            draw = ImageDraw.Draw(image)
            draw.circle((32, 32), radius=20, outline="navy", width=2)
            ```

        """
        x, y = xy
        self.ellipse((x - radius, y - radius, x + radius, y + radius), fill, outline, width)

    def ellipse(self, xy: Coords, fill: Fill = None, outline: Color = None, width: int = 1) -> None:
        """
        Draw an ellipse inside an inclusive bounding box.

        The fill is drawn first. The outline extends inward and is skipped
        when it equals the fill. If both inks are `None`, nothing is drawn.

        Args:
            xy: Ordered bounds as `(x0, y0, x1, y1)` or two coordinate pairs.
                Fractional coordinates are truncated toward zero.
            fill: Interior ink, or `None` to skip the fill.
            outline: Border ink, or `None` to skip the outline.
            width: Border thickness in pixels. Nonpositive values skip it.

        Raises:
            TypeError: If coordinates, inks, or width have incompatible types.
            ValueError: If bounds are malformed or reversed, the image is
                closed, or the ink, sample depth, or anti-aliasing mode is
                unsupported.

        Examples:
            ```python
            from blanket import Image, ImageDraw

            image = Image.new("RGB", (32, 24), "white")
            ImageDraw.Draw(image).ellipse((2, 2, 29, 21), fill="blue", outline="black", width=2)
            ```

        """
        bounds = self._bounds(xy)
        width = index(width)
        fill = self._solid_fill(fill, lambda draw: draw.ellipse(bounds, fill=255))
        fill_ink = None if fill is None else self._ink(fill)
        outline_ink = None if outline is None else self._ink(outline)
        if fill_ink is not None:
            draw_ellipse(self.im._native, bounds, fill_ink, 0, bool(self.blend), truth(self.antialias))
        if outline_ink is not None and outline_ink != fill_ink and width > 0:
            draw_ellipse(self.im._native, bounds, outline_ink, width, bool(self.blend), truth(self.antialias))

    def line(self, xy: Coords, fill: Color = None, width: int = 0, joint: str | None = None) -> None:
        """
        Draw connected line segments through a sequence of coordinates.

        Pixels outside the image are ignored. Fewer than two coordinates draw
        nothing. Wide strokes use rounded
        caps and joins for both supported `joint` values.

        Args:
            xy: Flat coordinate values or a sequence of `(x, y)` pairs.
                Fractional values are truncated toward zero.
            fill: Stroke ink. `None` uses the context's default ink.
            width: Stroke thickness in pixels. Values at or below one use
                a one-pixel stroke.
            joint: `None` or `"curve"`. Both currently use the same joins.

        Raises:
            TypeError: If coordinates, ink, or width have incompatible types.
            ValueError: If coordinates are malformed, `joint` is unsupported,
                the image is closed, or the ink, sample depth, or anti-aliasing
                mode is unsupported.

        Examples:
            ```python
            from blanket import Image, ImageDraw

            image = Image.new("RGB", (64, 64), "white")
            draw = ImageDraw.Draw(image)
            draw.line([(8, 48), (32, 8), (56, 48)], fill="navy", width=4, joint="curve")
            ```

        """
        if joint not in (None, "curve"):
            raise ValueError(f"joint must be None or 'curve', got {joint!r}")
        width = index(width)
        if width == 0:
            width = 1
        if not self.antialias:
            points = self._coords(xy)
            ink = self._ink(fill)
            if len(points) < 2:
                self.im._native.load()
                return
            draw_polygon(self.im._native, points, max(1, width), False, False, ink, bool(self.blend))
            if joint == "curve" and width > 4:
                for bounds, start, end, gap in draw_line_joints(points, width):
                    self.pieslice(bounds, start, end, fill=fill)
                    if gap:
                        self.line(gap, fill, 3)
            return
        points = self._coords(xy)
        if len(points) < 2:
            self._ink(fill)
            self.im._native.load()
            return
        self._path(points, self._ink(fill), width=max(1, width))

    def bezier(self, xy: Coords, fill: Color = None, width: int = 1) -> None:
        """
        Stroke a quadratic or cubic Bézier curve with round caps.

        Args:
            xy: Start point, one or two control points, and end point.
                Accepts coordinate pairs or flat coordinates and preserves
                fractional positions.
            fill: Stroke ink. `None` uses the context's default ink.
            width: Stroke thickness in pixels, with a minimum of one.

        Examples:
            ```python
            from blanket import Image, ImageDraw

            image = Image.new("RGB", (64, 64), "white")
            draw = ImageDraw.Draw(image)
            draw.bezier([(8, 48), (32, 4), (56, 48)], fill="navy", width=3)
            ```

        """
        draw_bezier(self.im._native, xy, self._ink(fill), max(1, index(width)), bool(self.blend), truth(self.antialias))

    def path(
        self, path: BezierPath, fill: Fill = None, outline: Color = None, width: float = 1, *, join: str = "round", cap: str = "round", dash: Sequence[float] | None = None, dash_offset: float = 0, miter_limit: float = 4, fill_rule: str = "nonzero"
    ) -> None:
        """
        Fill or stroke a reusable path of lines and Bézier curves.

        Args:
            path: Geometry built with :class:`BezierPath`. Open contours
                close implicitly for fills. Call `close()` to close a stroke.
            fill: Interior ink, or `None` to skip the fill.
            outline: Stroke ink, or `None` to skip the stroke.
            width: Centered stroke thickness in pixels. Zero skips the stroke.
            join: Corner style, either `"round"`, `"bevel"`, or `"miter"`.
            cap: Style for open ends and dash ends, either `"round"`, `"butt"`,
                or `"square"`.
            dash: Alternating painted and unpainted lengths in pixels.
                An odd-length pattern repeats twice. An empty pattern is solid.
            dash_offset: Position in the dash cycle at the start of each contour.
            miter_limit: Maximum ratio of miter length to stroke width before
                a miter join switches to bevel.
            fill_rule: `"nonzero"` uses signed winding. `"evenodd"` uses crossing parity.

        Examples:
            ```python
            from blanket import Image, ImageDraw

            image = Image.new("RGB", (64, 48), "white")
            path = ImageDraw.BezierPath()
            path.move_to(4, 32)
            path.quadratic_to(16, 4, 32, 20)
            path.cubic_to(40, 28, 48, 4, 60, 20)
            ImageDraw.Draw(image, antialias=True).path(path, outline="blue", width=3, dash=(6, 3))
            ```

        """
        fill = self._solid_fill(fill, lambda draw: draw.path(path, fill=255, width=width, join=join, cap=cap, dash=dash, dash_offset=dash_offset, miter_limit=miter_limit, fill_rule=fill_rule))
        fill_ink = None if fill is None else self._ink(fill)
        outline_ink = None if outline is None or width == 0 else self._ink(outline)
        draw_bezier_path(self.im._native, path, (fill_ink, outline_ink), (width, join, cap, miter_limit), (() if dash is None else dash, dash_offset), fill_rule, (bool(self.blend), truth(self.antialias)))

    def pieslice(self, xy: Coords, start: float, end: float, fill: Fill = None, outline: Color = None, width: int = 1) -> None:
        """
        Draw an elliptical sector bounded by an arc and two radii.

        The fill is drawn before the outline, which includes the radial
        edges. Equal angles draw nothing.

        Args:
            xy: Ordered ellipse bounds as four values or two coordinate pairs.
            start: Starting angle in degrees, clockwise from the positive
                x-axis. Must be finite.
            end: Ending angle in degrees. Negative sweeps wrap clockwise;
                sweeps of at least 360 degrees cover the full ellipse.
            fill: Interior ink, or `None` to skip the fill.
            outline: Border ink, or `None` to skip the outline. An outline
                equal to the fill is skipped.
            width: Border thickness in pixels. Nonpositive values skip it.

        Raises:
            TypeError: If coordinates, inks, or width have incompatible types.
            ValueError: If bounds or angles are invalid, the image is closed,
                or the ink, sample depth, or anti-aliasing mode is unsupported.

        Examples:
            ```python
            from blanket import Image, ImageDraw

            image = Image.new("RGB", (64, 64), "white")
            draw = ImageDraw.Draw(image)
            draw.pieslice((8, 8, 55, 55), start=0, end=90, fill="navy")
            ```

        """
        if not self.antialias:
            self._native_curve(xy, start, end, "pie", fill, outline, width)
            return
        points = draw_arc_points(self._bounds(xy), start, end, "pie")
        if not points:
            return
        self._shape(points, fill, outline, width)

    def _native_curve(self, xy: Coords, start: float, end: float, style: str, fill: Fill, outline: Color, width: int) -> None:
        """Render a filled or outlined arc, chord, or pie slice natively."""
        bounds = self._bounds(xy)
        fill = self._solid_fill(fill, lambda draw: draw._native_curve(bounds, start, end, style, 255, None, 0))
        fill_ink = None if fill is None else self._ink(fill)
        outline_ink = None if outline is None else self._ink(outline)
        if fill_ink is not None:
            draw_curve(self.im._native, bounds, start, end, 0, style, True, fill_ink, bool(self.blend))
        if outline_ink is not None and outline_ink != fill_ink and width > 0:
            draw_curve(self.im._native, bounds, start, end, index(width), style, False, outline_ink, bool(self.blend))

    def _bounds(self, xy: Coords) -> tuple[int, int, int, int]:
        """Return two truncated, ordered bounding endpoints as four integers."""
        points = self._coords(xy)
        if len(points) != 2:
            raise ValueError(f"bounding box requires exactly two coordinates, got {points!r}")
        (x0, y0), (x1, y1) = points
        if x1 < x0 or y1 < y0:
            raise ValueError(f"bounding coordinates must be ordered, got {points!r}")
        return x0, y0, x1, y1

    def _curve(self, xy: Coords, start: float, end: float) -> list[tuple[float, float]]:
        """Sample a clockwise elliptical arc, returning no points for zero sweep."""
        return draw_arc_points(self._bounds(xy), start, end)

    def _path(self, points: Sequence[tuple[float, float]], ink: float | tuple[float, ...], *, width: int = 1, closed: bool = False, filled: bool = False) -> None:
        """Rasterize a path using the context's ink, blend, and coverage settings."""
        style = "fill" if filled else ("outline" if closed else "line")
        draw_path(self.im._native, points, ink, width, style, bool(self.blend), truth(self.antialias))

    def _shape(self, points: Sequence[tuple[float, float]], fill: Fill, outline: Color, width: int) -> None:
        """Fill a closed path, then draw its distinct positive-width outline."""
        width = index(width)
        fill = self._solid_fill(fill, lambda draw: draw._path(points, 255, closed=True, filled=True))
        fill_ink = None if fill is None else self._ink(fill)
        outline_ink = None if outline is None else self._ink(outline)
        if fill_ink is not None:
            self._path(points, fill_ink, closed=True, filled=True)
        if outline_ink is not None and outline_ink != fill_ink and width > 0:
            self._path(points, outline_ink, width=width, closed=True)

    def point(self, xy: Coords, fill: Color = None) -> None:
        """
        Draw one or more points in place.

        Coordinates outside the image are ignored. Repeated coordinates draw
        repeatedly, including repeated alpha blending in an RGBA context on
        an RGB image. An empty coordinate sequence draws nothing.

        Args:
            xy: A single `(x, y)` pair, a flat sequence of coordinate values,
                or a sequence of `(x, y)` pairs. Fractional values are
                truncated toward zero.
            fill: Ink color or sample value. `None` uses the default ink:
                zero for `1`, `L`, and `P`; one for `I` and `F`; maximum
                channel values for the remaining modes.

        Raises:
            TypeError: If coordinates or the ink have an incompatible type.
            ValueError: If coordinates are malformed, the image is closed,
                the ink is invalid, or the sample depth is unsupported.

        Examples:
            ```python
            from blanket import Image, ImageDraw

            image = Image.new("RGB", (8, 8), "white")
            draw = ImageDraw.Draw(image)
            draw.point((2, 3), fill="red")
            draw.point([(1, 1), (6, 6)], fill=(0, 0, 255))
            ```

        Notes:
            For Pillow compatibility, points on 16-bit integer images write
            samples in native byte order, even in explicit-endian modes.

        """
        draw_points(self.im._native, xy, self._ink(fill), bool(self.blend))

    def polygon(self, xy: Coords, fill: Fill = None, outline: Color = None, width: int = 1) -> None:
        """
        Draw a closed polygon using the even-odd fill rule.

        The last vertex connects to the first automatically. The fill is
        drawn before the outline; path outlines are centered on the edges.

        Args:
            xy: Flat coordinate values or at least two `(x, y)` pairs.
                Fractional values are truncated toward zero.
            fill: Interior ink, or `None` to skip the fill.
            outline: Border ink, or `None` to skip the outline. An outline
                equal to the fill is skipped.
            width: Border thickness in pixels. Nonpositive values skip it.

        Raises:
            TypeError: If coordinates, inks, or width have incompatible types.
            ValueError: If fewer than two vertices are supplied, coordinates
                are malformed, the image is closed, or the ink, sample depth,
                or anti-aliasing mode is unsupported.

        Examples:
            ```python
            from blanket import Image, ImageDraw

            image = Image.new("RGB", (64, 64), "white")
            draw = ImageDraw.Draw(image)
            draw.polygon([(8, 48), (32, 8), (56, 48)], fill="navy")
            ```

        """
        points = self._coords(xy)
        if len(points) < 2:
            raise ValueError("polygon requires at least two coordinates")
        if not self.antialias:
            fill = self._solid_fill(fill, lambda draw: draw.polygon(points, fill=255))
            fill_ink = None if fill is None else self._ink(fill)
            outline_ink = None if outline is None else self._ink(outline)
            if fill_ink is not None:
                draw_polygon(self.im._native, points, 1, True, True, fill_ink, bool(self.blend))
            if outline_ink is not None and outline_ink != fill_ink and width > 0:
                draw_polygon(self.im._native, points, index(width), False, True, outline_ink, bool(self.blend))
            return
        self._shape(points, fill, outline, width)

    def regular_polygon(self, bounding_circle: tuple[float, float, float] | tuple[tuple[float, float], float], n_sides: int, rotation: float = 0, fill: Fill = None, outline: Color = None, width: int = 1) -> None:
        """
        Draw a regular polygon inscribed in a bounding circle.

        Vertices are rounded to two decimal places before their coordinates
        are truncated for polygon drawing. Rotation increases counterclockwise.

        Args:
            bounding_circle: Center and radius as `(x, y, radius)` or
                `((x, y), radius)`. Values must be finite; radius must be positive.
            n_sides: Integer number of sides, at least three.
            rotation: Counterclockwise rotation in degrees. Zero places the
                first vertex at the bottom-left of the polygon.
            fill: Interior ink, or `None` to skip the fill.
            outline: Border ink, or `None` to skip the outline. An outline
                equal to the fill is skipped.
            width: Border thickness in pixels. Nonpositive values skip it.

        Raises:
            TypeError: If the circle, side count, inks, or width have
                incompatible types.
            ValueError: If the circle, rotation, or side count is invalid,
                the image is closed, or drawing in the image mode is unsupported.

        Examples:
            ```python
            from blanket import Image, ImageDraw

            image = Image.new("RGB", (64, 64), "white")
            draw = ImageDraw.Draw(image)
            draw.regular_polygon(((32, 32), 24), n_sides=6, fill="navy")
            ```

        """
        points = _compute_regular_polygon_vertices(bounding_circle, n_sides, rotation)
        self.polygon(points, fill, outline, width)

    def rectangle(self, xy: Coords, fill: Fill = None, outline: Color = None, width: int = 1) -> None:
        """
        Draw a rectangle with optional fill and outline in place.

        Both bounding endpoints are included. The fill is drawn first and
        the outline afterward. Pixels outside the image are ignored. If both
        colors are `None`, nothing is drawn.

        Args:
            xy: Bounds as `(x0, y0, x1, y1)` or `[(x0, y0), (x1, y1)]`,
                ordered from top-left to bottom-right. Fractional values are
                truncated toward zero before checking the order.
            fill: Interior ink color or sample value. `None` skips the fill.
            outline: Border ink color or sample value. `None` skips the
                outline. An outline equal to the fill is skipped.
            width: Outline thickness in pixels. Values at or below zero
                skip the outline.

        Raises:
            TypeError: If coordinates, inks, or `width` have incompatible
                types.
            ValueError: If bounds are malformed or reversed, the image is
                closed, an ink is invalid, or the sample depth is unsupported.

        Examples:
            ```python
            from blanket import Image, ImageDraw

            image = Image.new("RGB", (16, 16), "white")
            draw = ImageDraw.Draw(image)
            draw.rectangle((2, 2, 13, 13), fill="blue", outline="black", width=2)
            ImageDraw.Draw(image, "RGBA").rectangle((4, 4, 11, 11), fill=(255, 0, 0, 128))
            ```

        Notes:
            Outlines normally extend inward. Wide outlines and degenerate
            bounds follow Pillow's overlapping edge behavior and may extend
            beyond the bounds. Rectangles on 16-bit integer images respect
            the mode's byte order.

        """
        points = self._coords(xy)
        if len(points) != 2:
            raise ValueError("rectangle requires exactly two coordinates")
        (x0, y0), (x1, y1) = points
        if x1 < x0 or y1 < y0:
            raise ValueError("rectangle coordinates must be ordered")
        width = index(width)
        bounds = (x0, y0, x1, y1)
        if self.antialias:
            self._shape([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], fill, outline, width)
            return
        fill = self._solid_fill(fill, lambda draw: draw.rectangle(bounds, fill=255))
        fill_ink = None if fill is None else self._ink(fill)
        outline_ink = None if outline is None else self._ink(outline)
        if fill_ink is not None:
            draw_rectangle(self.im._native, bounds, fill_ink, 0, bool(self.blend))
        if outline_ink is not None and outline_ink != fill_ink and width > 0:
            draw_rectangle(self.im._native, bounds, outline_ink, width, bool(self.blend))

    def rounded_rectangle(self, xy: Coords, radius: float = 0, fill: Fill = None, outline: Color = None, width: int = 1, corners: tuple[bool, bool, bool, bool] | None = None) -> None:
        """
        Draw a rectangle with individually selectable rounded corners.

        The radius is clamped to half the smaller bounding dimension. The
        fill is drawn before the centered path outline.

        Args:
            xy: Ordered bounds as four values or two coordinate pairs.
                Fractional coordinates are truncated toward zero.
            radius: Corner radius in pixels; must be finite and nonnegative.
            fill: Interior ink, or `None` to skip the fill.
            outline: Border ink, or `None` to skip the outline. An outline
                equal to the fill is skipped.
            width: Border thickness in pixels. Nonpositive values skip it.
            corners: Four flags in top-left, top-right, bottom-right,
                bottom-left order. `None` rounds all corners.

        Raises:
            TypeError: If coordinates, radius, inks, or width have incompatible
                types.
            ValueError: If bounds, radius, or corner flags are invalid, the
                image is closed, or drawing in the image mode is unsupported.

        Examples:
            ```python
            from blanket import Image, ImageDraw

            image = Image.new("RGB", (64, 64), "white")
            draw = ImageDraw.Draw(image)
            draw.rounded_rectangle((8, 8, 55, 55), radius=8, fill="navy")
            ```

        """
        x0, y0, x1, y1 = self._bounds(xy)
        if not isfinite(radius) or radius < 0:
            raise ValueError(f"radius must be finite and nonnegative, got {radius!r}")
        corners = (True, True, True, True) if corners is None else corners
        if len(corners) != 4:
            raise ValueError("corners must contain four flags")
        if not self.antialias:
            self._rounded_rectangle(xy, radius, fill, outline, index(width), corners)
            return
        points = draw_rounded_points((x0, y0, x1, y1), radius, corners)
        self._shape(points, fill, outline, width)

    def _rounded_rectangle(self, xy: Coords, radius: float, fill: Fill, outline: Color, width: int, corners: tuple[bool, bool, bool, bool]) -> None:
        """Render a rounded rectangle with specified corner radii."""
        coordinates = list(xy)
        if len(coordinates) == 2:
            (x0, y0), (x1, y1) = cast("Sequence[tuple[float, float]]", coordinates)
        else:
            x0, y0, x1, y1 = cast("Sequence[float]", coordinates)
        fill = self._solid_fill(fill, lambda draw: draw._rounded_rectangle((x0, y0, x1, y1), radius, 255, None, width, corners))
        fill_ink = None if fill is None else self._ink(fill)
        outline_ink = None if outline is None else self._ink(outline)
        for ink, filled in ((fill_ink, True), (outline_ink, False)):
            if ink is None or (not filled and (ink == fill_ink or width <= 0)):
                continue
            draw_rounded_rectangle(self.im._native, (x0, y0, x1, y1), radius, width, corners, filled, ink, bool(self.blend))

    def text(
        self,
        xy: tuple[float, float],
        text: _Text,
        fill: Color = None,
        font: _Font | None = None,
        anchor: str | None = None,
        spacing: float = 4,
        align: str = "left",
        direction: str | None = None,
        features: Sequence[str] | None = None,
        language: str | None = None,
        stroke_width: float = 0,
        stroke_fill: Color = None,
        embedded_color: bool = False,
        font_size: float | None = None,
    ) -> None:
        """
        Draw text using the bitmap fallback or a supplied font object.

        Strings containing newlines are passed to :meth:`multiline_text`.
        Use `ImageFont.truetype` to load TrueType and OpenType fonts.
        Font objects must provide `getlength`, `getbbox`, and `getmask2` or
        `getmask`. Coverage masks require 8-bit non-indexed images; use
        `fontmode="1"` for binary masks on other supported drawing modes.
        An `ImageText.Text` object supplies its own font and styling.

        Args:
            xy: Text anchor position in image coordinates.
            text: String, UTF-8 bytes, or styled `ImageText.Text` object.
            fill: Text ink. `None` uses the context's default ink.
            font: Explicit font object. Otherwise use `self.font`, then the
                built-in fixed-width bitmap fallback.
            anchor: Two-character font anchor, such as `"la"` or `"mm"`.
                `None` uses the font's default. Supported anchors depend on
                the supplied font.
            spacing: Additional pixels between lines when text contains newlines.
            align: Multiline alignment. Use `"left"`, `"center"`, or
                `"right"`. Styled text also supports `"justify"`.
            direction: Text direction passed to the font when specified.
            features: OpenType feature names passed to the font when specified.
            language: Language tag passed to the font when specified.
            stroke_width: Finite, nonnegative stroke thickness, rounded up to
                a whole pixel for rendering.
            stroke_fill: Stroke ink. `None` uses the text ink.
            embedded_color: Use COLR v0 or color bitmap glyphs on 8-bit RGB and
                RGBA images. Unsupported representations use the glyph outline
                with the text fill when available.
            font_size: Requested bitmap fallback height. Defaults to eight
                pixels and scales in whole multiples of eight. Ignored when
                an explicit or context font is used.

        Raises:
            TypeError: If coordinates, inks, or the font interface are incompatible.
            ValueError: If stroke width, font size, or anchor is invalid,
                the image is closed, or mask coverage is unsupported for its mode.

        Notes:
            The public-domain bitmap font includes Basic Latin lowercase letters
            and uses `?` for unsupported characters. It ignores font shaping options.
            Its appearance and metrics differ from Pillow's default font.

        Examples:
            ```python
            from blanket import Image, ImageDraw

            image = Image.new("RGB", (120, 40), "white")
            draw = ImageDraw.Draw(image)
            draw.text((8, 8), "Blanket", fill="blue", font_size=14)
            ```

        """
        if isinstance(text, Text):
            color = text.embedded_color or embedded_color
            self._check_embedded_color(color)
            mode = "1" if self.mode in ("I", "F") else self.fontmode
            for position, line, line_anchor, style in text._layout(xy, anchor, align, embedded_color=color):
                options = self._font_options(style.direction, style.features, style.language)
                self._draw_text_line(position, line, fill, style.font, line_anchor, text.stroke_width, text.stroke_fill, options, mode, embedded_color=color)
            return
        if isinstance(text, bytes):
            text = text.decode("utf-8")
        if "\n" in text:
            self.multiline_text(xy, text, fill, font, anchor, spacing, align, direction, features, language, stroke_width, stroke_fill, embedded_color, font_size)
            return
        font = self._font(font, font_size)
        self._check_embedded_color(embedded_color)
        options = self._font_options(direction, features, language)
        self._draw_text_line(xy, text, fill, font, anchor, stroke_width, stroke_fill, options, self.fontmode, embedded_color=embedded_color)

    def text_on_path(
        self, path: BezierPath, text: str | bytes, fill: Color = None, font: TrueTypeFont | None = None, *, start_offset: float = 0, side: str = "left", direction: str | None = None, features: Sequence[str] | None = None, language: str | None = None
    ) -> None:
        """
        Draw a single shaped line with its baseline along a Bézier path.

        Each glyph cluster rotates to the path tangent at the midpoint of its
        advance. Clusters whose midpoints fall outside the path are skipped.
        The path's contours contribute to its length without connecting gaps.
        Set `fontmode` to `"1"` to use binary coverage.

        Args:
            path: Baseline geometry built with :class:`BezierPath`.
            text: Single-line string or UTF-8 bytes.
            fill: Text ink. `None` uses the context's default ink.
            font: Font from :func:`ImageFont.truetype`. Defaults to the context font.
            start_offset: Signed distance in pixels along the selected direction.
            side: `"left"` follows the path from its start. `"right"` follows it
                in reverse from its end and turns the text to face the other side.
            direction: Horizontal shaping direction, `"ltr"` or `"rtl"`.
                The default infers direction from the text.
            features: OpenType features passed to the shaper.
            language: Language tag passed to the shaper.

        Raises:
            TypeError: If the font is missing or is incompatible.
            ValueError: If the text is multiline or the offset, side, direction,
                shaping options, or drawing mode is invalid.

        Examples:
            ```python
            from blanket import Image, ImageDraw, ImageFont

            image = Image.new("RGB", (240, 120), "white")
            font = ImageFont.truetype("font.ttf", 24)
            path = ImageDraw.BezierPath()
            path.move_to(20, 90)
            path.quadratic_to(120, 10, 220, 90)
            ImageDraw.Draw(image).text_on_path(path, "Blanket", fill="navy", font=font, start_offset=30)
            ```

        """
        selected_font = self.font if font is None else font
        if not isinstance(selected_font, TrueTypeFont):
            raise TypeError("text_on_path requires a font loaded by ImageFont.truetype")
        draw_text_on_path(self.im._native, path, selected_font._native, _text(text), selected_font.size, self._ink(fill), start_offset, side, direction, [] if features is None else list(features), language, bool(self.blend), self.fontmode != "1")

    def _draw_text_line(self, xy: tuple[float, float], text: str, fill: Color, font: _Font, anchor: str | None, stroke_width: float, stroke_fill: Color, options: _FontOptions, mode: str, *, embedded_color: bool = False) -> None:
        if not isfinite(stroke_width) or stroke_width < 0:
            raise ValueError("stroke_width must be finite and nonnegative")
        stroke = ceil(stroke_width)
        if embedded_color and isinstance(font, TrueTypeFont):
            ink = cast("tuple[int, ...]", self._ink(fill))
            foreground = (ink[0], ink[1], ink[2], 255 if self.mode == "RGB" else ink[3])
            start = xy[0] - int(xy[0]), xy[1] - int(xy[1])
            layer, offset = font._color_image(text, (foreground[0], foreground[1], foreground[2], foreground[3]), anchor, start, **options)
            position = int(xy[0]) + offset[0], int(xy[1]) + offset[1]
            if not layer.width or not layer.height:
                return
            rgba = self.im.mode == "RGBA"
            if stroke or not rgba:
                alpha = layer.getchannel("A")
                if stroke:
                    outline = _font_stroke_image(alpha._native, stroke)
                    draw_image_mask(self.im._native, (position[0] - stroke, position[1] - stroke), outline, self._ink(fill if stroke_fill is None else stroke_fill), bool(self.blend))
                if not rgba:
                    self.im.paste(layer, position, alpha)
                    return
            self.im.alpha_composite(layer, dest=position)
            return

        def render(ink: Color, outline: int) -> None:
            """Render one text or stroke mask at the requested anchor position."""
            native_stroke = outline if isinstance(font, BitmapFont) else 0
            if hasattr(font, "getmask2"):
                mask, offset = cast("_OffsetFont", font).getmask2(text, mode, anchor=anchor, stroke_width=outline - native_stroke, start=(xy[0] - int(xy[0]), xy[1] - int(xy[1])), stroke_filled=True, **options)
            else:
                mask = cast("_MaskFont", font).getmask(text, mode, stroke_width=outline, **options)
                offset = font.getbbox(text, anchor=anchor, stroke_width=outline, **options)[:2]
            data = _mask_bytes(mask)
            if mode == "1" and not isinstance(font, BitmapFont):
                data = data.translate(_BINARY_TABLE)
            position = (int(xy[0]) + int(offset[0]), int(xy[1]) + int(offset[1]))
            draw_mask(self.im._native, position, mask.size, data, self._ink(ink), bool(self.blend), native_stroke)

        stroke_fill = fill if stroke_fill is None else stroke_fill
        if stroke:
            render(stroke_fill, stroke)
        if not stroke or self._ink(fill) != self._ink(stroke_fill):
            render(fill, 0)

    def multiline_text(
        self,
        xy: tuple[float, float],
        text: _Text,
        fill: Color = None,
        font: _Font | None = None,
        anchor: str | None = None,
        spacing: float = 4,
        align: str = "left",
        direction: str | None = None,
        features: Sequence[str] | None = None,
        language: str | None = None,
        stroke_width: float = 0,
        stroke_fill: Color = None,
        embedded_color: bool = False,
        font_size: float | None = None,
    ) -> None:
        r"""
        Draw newline-separated text with spacing and alignment.

        Each line uses the selected font's advance length for alignment.
        Line spacing includes the font's `A` bounding height and stroke width.
        An `ImageText.Text` object supplies its own font and styling.

        Args:
            xy: Position of the multiline text anchor.
            text: Newline-separated string, UTF-8 bytes, or styled
                `ImageText.Text` object.
            fill: Text ink. `None` uses the context's default ink.
            font: Explicit font object; otherwise use `self.font` or the
                built-in bitmap fallback.
            anchor: Two-character anchor. Horizontal codes are `l`, `m`, and
                `r`; vertical codes are `a`, `m`, `s`, and `d`. Defaults to `"la"`.
            spacing: Finite additional spacing between lines in pixels.
            align: Line alignment. Use `"left"`, `"center"`, or `"right"`.
                Styled text also supports `"justify"`.
            direction: Direction passed to the font for plain text. For
                multiline vertical layout, set `direction="ttb"` on a styled object.
            features: OpenType feature names passed to the font when specified.
            language: Language tag passed to the font when specified.
            stroke_width: Finite, nonnegative stroke thickness, rounded up
                to a whole pixel for rendering.
            stroke_fill: Stroke ink. `None` uses the text ink.
            embedded_color: Render supported embedded colors. See :meth:`text`.
            font_size: Bitmap fallback height, scaled in multiples of eight
                pixels. Ignored when an explicit or context font is used.

        Raises:
            TypeError: If arguments or the font interface are incompatible.
            ValueError: If alignment, anchor, spacing, stroke width, or direction
                is invalid, or drawing in the image mode is unsupported.

        Examples:
            ```python
            from blanket import Image, ImageDraw

            image = Image.new("RGB", (64, 64), "white")
            draw = ImageDraw.Draw(image)
            draw.multiline_text((4, 4), "North\\nSouth", fill="navy", spacing=6)
            ```

        """
        if isinstance(text, Text):
            self.text(xy, text, fill, anchor=anchor, align=align, embedded_color=embedded_color)
            return
        if isinstance(text, bytes):
            text = text.decode("utf-8")
        font = self._font(font, font_size)
        self._check_embedded_color(embedded_color)
        lines = self._text_layout(xy, text, font, anchor, spacing, align, direction, features, language, stroke_width, embedded_color=embedded_color)
        for position, line in lines:
            self.text(position, line, fill, font, anchor, direction=direction, features=features, language=language, stroke_width=stroke_width, stroke_fill=stroke_fill, embedded_color=embedded_color)

    def _font(self, font: _Font | None, font_size: float | None) -> _Font:
        """Resolve an explicit font, the context font, or the bitmap fallback."""
        if font is not None:
            return font
        if self.font is not None:
            return self.font
        return PublicDomainFont(font_size)

    @staticmethod
    def _font_options(direction: str | None, features: Sequence[str] | None, language: str | None) -> _FontOptions:
        """Collect only the explicitly supplied font shaping options."""
        options: _FontOptions = {}
        if direction is not None:
            options["direction"] = direction
        if features is not None:
            options["features"] = features
        if language is not None:
            options["language"] = language
        return options

    def _check_embedded_color(self, embedded_color: bool) -> None:
        """Validate the destination for embedded-color text."""
        if embedded_color and (self.im.mode not in ("RGB", "RGBA") or self.im.bit_depth != 8):
            raise ValueError("embedded color requires an 8-bit RGB or RGBA image")

    def _text_layout(
        self, xy: tuple[float, float], text: str, font: _Font, anchor: str | None, spacing: float, align: str, direction: str | None, features: Sequence[str] | None, language: str | None, stroke_width: float, *, embedded_color: bool
    ) -> list[tuple[tuple[float, float], str]]:
        """Return anchored line positions using font advances and line spacing."""
        if align not in ("left", "center", "right"):
            raise ValueError("align must be left, center, or right")
        if direction == "ttb":
            raise ValueError("multiline text does not support vertical direction")
        anchor = "la" if anchor is None else anchor
        if len(anchor) != 2 or anchor[0] not in "lmr" or anchor[1] not in "amsd":
            raise ValueError("invalid multiline text anchor")
        if not isfinite(spacing) or not isfinite(stroke_width) or stroke_width < 0:
            raise ValueError("spacing and stroke_width must be finite; stroke_width must be nonnegative")
        options = self._font_options(direction, features, language)
        lines = text.split("\n")
        widths = [float(font.getlength(line, **options)) for line in lines]
        if embedded_color and isinstance(font, TrueTypeFont):
            height = font.getbbox("A", "RGBA", stroke_width=stroke_width, **options)[3]
        else:
            height = font.getbbox("A", stroke_width=stroke_width, **options)[3]
        positions = draw_text_positions(xy, widths, height, stroke_width, spacing, anchor, align)
        return list(zip(positions, lines, strict=True))

    def textlength(self, text: _Text, font: _Font | None = None, direction: str | None = None, features: Sequence[str] | None = None, language: str | None = None, embedded_color: bool = False, font_size: float | None = None) -> float:
        """
        Return the single-line advance length in pixels.

        Font kerning is included when provided by the font. The advance
        describes the next text position; glyph bounds may extend beyond it.
        An `ImageText.Text` object supplies its own font and shaping options.

        Args:
            text: Single-line string, UTF-8 bytes, or styled `ImageText.Text` object.
            font: Explicit font object; otherwise use `self.font` or the
                built-in bitmap fallback.
            direction: Direction passed to the font when specified.
            features: OpenType feature names passed to the font when specified.
            language: Language tag passed to the font when specified.
            embedded_color: Request embedded colors. Glyph advances are unchanged.
            font_size: Bitmap fallback height, scaled in multiples of eight
                pixels. Ignored when an explicit or context font is used.

        Returns:
            The font's advance length as a float, without stroke expansion.

        Raises:
            TypeError: If the text or font interface is incompatible.
            ValueError: If text contains newlines or the fallback size is invalid.

        Examples:
            ```python
            from blanket import Image, ImageDraw

            image = Image.new("RGB", (64, 64), "white")
            draw = ImageDraw.Draw(image)
            advance = draw.textlength("Label")
            ```

        """
        if isinstance(text, Text):
            self._check_embedded_color(text.embedded_color or embedded_color)
            return text.get_length()
        if isinstance(text, bytes):
            text = text.decode("utf-8")
        if "\n" in text:
            raise ValueError("textlength does not support multiline text")
        self._check_embedded_color(embedded_color)
        return float(self._font(font, font_size).getlength(text, **self._font_options(direction, features, language)))

    def textbbox(
        self,
        xy: tuple[float, float],
        text: _Text,
        font: _Font | None = None,
        anchor: str | None = None,
        spacing: float = 4,
        align: str = "left",
        direction: str | None = None,
        features: Sequence[str] | None = None,
        language: str | None = None,
        stroke_width: float = 0,
        embedded_color: bool = False,
        font_size: float | None = None,
    ) -> tuple[float, float, float, float]:
        """
        Return text bounds at `xy`, including the anchor and stroke.

        Strings containing newlines are measured with
        :meth:`multiline_textbbox`. Measurement does not modify the image.
        An `ImageText.Text` object supplies its own font and styling.

        Args:
            xy: Text anchor position in image coordinates.
            text: String, UTF-8 bytes, or styled `ImageText.Text` object.
            font: Explicit font object; otherwise use `self.font` or the
                built-in bitmap fallback.
            anchor: Font anchor, such as `"la"` or `"mm"`. `None` uses the
                font's default. Supported anchors depend on the font.
            spacing: Additional spacing in pixels for newline-separated text.
            align: Multiline alignment. Use `"left"`, `"center"`, or
                `"right"`. Styled text also supports `"justify"`.
            direction: Direction passed to the font when specified.
            features: OpenType feature names passed to the font when specified.
            language: Language tag passed to the font when specified.
            stroke_width: Finite, nonnegative expansion passed to the font's
                bounding-box calculation.
            embedded_color: Include bounds of supported embedded color glyphs.
            font_size: Bitmap fallback height, scaled in multiples of eight
                pixels. Ignored when an explicit or context font is used.

        Returns:
            `(left, top, right, bottom)` in image coordinates. These bounds
            include font margins and are not clipped to the image.

        Raises:
            TypeError: If arguments or the font interface are incompatible.
            ValueError: If stroke width, font size, anchor, or multiline
                layout options are invalid.

        Examples:
            ```python
            from blanket import Image, ImageDraw

            image = Image.new("RGB", (64, 64), "white")
            draw = ImageDraw.Draw(image)
            bounds = draw.textbbox((8, 8), "Label", anchor="lt")
            ```

        """
        if isinstance(text, Text):
            self._check_embedded_color(text.embedded_color or embedded_color)
            return text.get_bbox(xy, anchor, align, embedded_color=embedded_color)
        if isinstance(text, bytes):
            text = text.decode("utf-8")
        if "\n" in text:
            return self.multiline_textbbox(xy, text, font, anchor, spacing, align, direction, features, language, stroke_width, embedded_color, font_size)
        self._check_embedded_color(embedded_color)
        if not isfinite(stroke_width) or stroke_width < 0:
            raise ValueError("stroke_width must be finite and nonnegative")
        font = self._font(font, font_size)
        options = self._font_options(direction, features, language)
        if embedded_color and isinstance(font, TrueTypeFont):
            box = font.getbbox(text, "RGBA", anchor=anchor, stroke_width=stroke_width, **options)
        else:
            box = font.getbbox(text, anchor=anchor, stroke_width=stroke_width, **options)
        return box[0] + xy[0], box[1] + xy[1], box[2] + xy[0], box[3] + xy[1]

    def multiline_textbbox(
        self,
        xy: tuple[float, float],
        text: _Text,
        font: _Font | None = None,
        anchor: str | None = None,
        spacing: float = 4,
        align: str = "left",
        direction: str | None = None,
        features: Sequence[str] | None = None,
        language: str | None = None,
        stroke_width: float = 0,
        embedded_color: bool = False,
        font_size: float | None = None,
    ) -> tuple[float, float, float, float]:
        r"""
        Return the union of the bounds of newline-separated text.

        Uses the same line positions as :meth:`multiline_text` and does not
        modify the image. Font margins and stroke expansion are included.
        An `ImageText.Text` object supplies its own font and styling.

        Args:
            xy: Position of the multiline text anchor.
            text: Newline-separated string, UTF-8 bytes, or styled
                `ImageText.Text` object.
            font: Explicit font object; otherwise use `self.font` or the
                built-in bitmap fallback.
            anchor: Two-character anchor using horizontal `l`, `m`, or `r`
                and vertical `a`, `m`, `s`, or `d`. Defaults to `"la"`.
            spacing: Finite additional spacing between lines in pixels.
            align: Line alignment. Use `"left"`, `"center"`, or `"right"`.
                Styled text also supports `"justify"`.
            direction: Direction passed to the font for plain text. For
                multiline vertical layout, set `direction="ttb"` on a styled object.
            features: OpenType feature names passed to the font when specified.
            language: Language tag passed to the font when specified.
            stroke_width: Finite, nonnegative expansion passed to the font's
                bounding-box calculation.
            embedded_color: Include bounds of supported embedded color glyphs.
            font_size: Bitmap fallback height, scaled in multiples of eight
                pixels. Ignored when an explicit or context font is used.

        Returns:
            `(left, top, right, bottom)` in image coordinates, without
            clipping to the image.

        Raises:
            TypeError: If arguments or the font interface are incompatible.
            ValueError: If alignment, anchor, spacing, stroke width, direction,
                or fallback size is invalid.

        Examples:
            ```python
            from blanket import Image, ImageDraw

            image = Image.new("RGB", (64, 64), "white")
            draw = ImageDraw.Draw(image)
            bounds = draw.multiline_textbbox((4, 4), "North\\nSouth", spacing=6)
            ```

        """
        if isinstance(text, Text):
            self._check_embedded_color(text.embedded_color or embedded_color)
            return text.get_bbox(xy, anchor, align, embedded_color=embedded_color)
        if isinstance(text, bytes):
            text = text.decode("utf-8")
        font = self._font(font, font_size)
        self._check_embedded_color(embedded_color)
        boxes = [
            self.textbbox(position, line, font, anchor, direction=direction, features=features, language=language, stroke_width=stroke_width, embedded_color=embedded_color)
            for position, line in self._text_layout(xy, text, font, anchor, spacing, align, direction, features, language, stroke_width, embedded_color=embedded_color)
        ]
        return min(box[0] for box in boxes), min(box[1] for box in boxes), max(box[2] for box in boxes), max(box[3] for box in boxes)


def Draw(im: Image.Image, mode: str | None = None, *, antialias: bool = False) -> ImageDraw:
    """
    Create a drawing context for `im`.

    Args:
        im: Image to draw on.
        mode: Optional ink mode. Defaults to the image mode.
        antialias: Use supersampled coverage for geometric edges on 8-bit images.

    Returns:
        A context that modifies `im` in place.

    Raises:
        TypeError: If `im` is not a Blanket image.
        ValueError: If `im` is closed or the drawing mode is incompatible.

    Examples:
        ```python
        from blanket import Image, ImageDraw

        image = Image.new("RGB", (8, 8), (40, 100, 180))
        draw = ImageDraw.Draw(image)
        ```

    """
    return ImageDraw(im, mode, antialias=antialias)


def floodfill(image: Image.Image, xy: tuple[float, float], value: Color, border: Color = None, thresh: float = 0) -> None:
    """
    Fill four-connected pixels starting at `xy`.

    The fill is applied in place. Seeds outside the image are ignored.
    Without a border, pixels are compared to the seed using the sum of
    absolute channel differences, or the absolute scalar sample difference.
    With a border, filling stops at pixels equal to the border or fill ink,
    but a seed on the border is still painted and filled outward.

    Args:
        image: Image to fill.
        xy: Seed coordinate. Fractional values are truncated toward zero.
        value: Fill ink in the image mode, following the drawing context's
            color and numeric sample rules.
        border: Optional ink that bounds the fill. `None` uses seed similarity.
        thresh: Finite, nonnegative maximum difference from the seed. With a
            border, neighbor selection uses exact ink equality instead.

    Raises:
        TypeError: If the image, coordinates, or inks have incompatible types.
        ValueError: If the threshold is invalid, the image is closed, or the
            ink or sample depth is unsupported.

    Examples:
        ```python
        from blanket import Image, ImageDraw

        image = Image.new("RGB", (8, 8), (40, 100, 180))
        ImageDraw.floodfill(image, (0, 0), (255, 0, 0))
        ```

    """
    if not isfinite(thresh) or thresh < 0:
        raise ValueError("thresh must be finite and nonnegative")
    draw = Draw(image)
    draw_floodfill(image._native, (int(xy[0]), int(xy[1])), draw._ink(value), None if border is None else draw._ink(border), thresh)
