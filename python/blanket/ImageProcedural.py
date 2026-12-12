"""Generate deterministic textures, diagrams, turtle graphics and signed distance fields."""

from __future__ import annotations

from dataclasses import dataclass
from math import cos, isfinite, radians, sin
from operator import index
from typing import TYPE_CHECKING

from . import Image, ImageDraw
from ._blanket import _noise, _reaction_diffusion, _sdf, _voronoi

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from typing import Literal

__all__ = ["SDF", "circle", "lsystem", "noise", "reaction_diffusion", "rectangle", "voronoi"]

type Size = tuple[int, int]
type Point = tuple[float, float]


def _size(size: Size) -> Size:
    width, height = size
    if isinstance(width, bool) or isinstance(height, bool):
        raise TypeError("dimensions must be integers")
    result = index(width), index(height)
    if min(result) <= 0 or max(result) > 0xFFFFFFFF:
        raise ValueError("expected positive 32-bit dimensions")
    Image._decompression_bomb_check(result)
    return result


def _point(point: Point) -> Point:
    x, y = point
    if not (abs(x) <= 1e37 and abs(y) <= 1e37):
        raise ValueError("coordinates must be finite and within float32 range")
    return float(x), float(y)


def _seed(seed: int) -> int:
    return index(seed) & ((1 << 64) - 1)


def noise(size: Size, kind: Literal["perlin", "simplex", "worley", "fbm"] = "perlin", *, scale: float = 32, seed: int = 0, octaves: int | None = None, persistence: float = 0.5) -> Image.Image:
    """
    Generate an L texture with a lattice spacing of scale pixels.

    Each octave doubles frequency and multiplies amplitude by persistence.
    FBM defaults to six Perlin octaves. Other kinds default to one octave.
    """
    if not 0 <= persistence <= 1:
        raise ValueError("persistence must be between 0 and 1")
    if octaves is None:
        octaves = 6 if kind == "fbm" else 1
    if not 1 <= index(octaves) <= 16:
        raise ValueError("octaves must be between 1 and 16")
    base = "perlin" if kind == "fbm" else kind
    return Image.Image(_noise(_size(size), base, scale, _seed(seed), octaves, persistence))


def reaction_diffusion(size: Size, *, steps: int = 500, seed: int = 0, feed: float = 0.035, kill: float = 0.062) -> Image.Image:
    """Simulate periodic Gray-Scott diffusion and return the second concentration scaled to L."""
    if not 0 <= index(steps) <= 0xFFFFFFFF:
        raise ValueError("steps must be a nonnegative 32-bit integer")
    if not (0 <= feed <= 1 and 0 <= kill <= 1):
        raise ValueError("feed and kill must be between 0 and 1")
    return Image.Image(_reaction_diffusion(_size(size), _seed(seed), steps, feed, kill))


def voronoi(size: Size, sites: Sequence[Point]) -> Image.Image:
    """Label each L pixel with the zero-based index of its nearest site, breaking ties by input order."""
    if not 1 <= len(sites) <= 256:
        raise ValueError("expected 1 to 256 Voronoi sites")
    return Image.Image(_voronoi(_size(size), [_point(site) for site in sites]))


@dataclass(frozen=True, slots=True)
class SDF:
    """A resolution-independent signed distance expression with negative interiors."""

    _ops: tuple[tuple[str, tuple[float, ...]], ...]

    def __or__(self, other: SDF) -> SDF:
        """Return the union."""
        return SDF(self._ops + other._ops + (("union", ()),))

    def __and__(self, other: SDF) -> SDF:
        """Return the intersection."""
        return SDF(self._ops + other._ops + (("intersection", ()),))

    def __sub__(self, other: SDF) -> SDF:
        """Subtract the other shape."""
        return SDF(self._ops + other._ops + (("difference", ()),))

    def render(self, size: Size, *, mask: bool = False) -> Image.Image:
        """Sample at integer coordinates as F distances or an L mask including the boundary."""
        return Image.Image(_sdf(_size(size), self._ops, mask))


def circle(center: Point, radius: float) -> SDF:
    """Create a circle with a positive radius in pixels."""
    if not 0 < radius <= 1e37:
        raise ValueError("expected a positive finite radius within float32 range")
    return SDF((("circle", (*_point(center), radius)),))


def rectangle(box: tuple[float, float, float, float]) -> SDF:
    """Create an axis-aligned rectangle from left, top, right, bottom."""
    left, top, right, bottom = box
    if left >= right or top >= bottom:
        raise ValueError("rectangle must have positive width and height")
    return SDF((("rectangle", (*_point((left, top)), *_point((right, bottom)))),))


def _expand(axiom: str, rules: Mapping[str, str], iterations: int) -> str:
    if not isinstance(axiom, str) or any(not isinstance(k, str) or len(k) != 1 or not isinstance(v, str) for k, v in rules.items()):
        raise ValueError("expected a string axiom and single-character rules with string replacements")
    if iterations < 0:
        raise ValueError("iterations must be nonnegative")
    budget = 1_000_000
    if len(axiom) > budget:
        raise ValueError("L-system expansion too large")
    for _ in range(iterations):
        if not axiom:
            break
        budget -= len(axiom)
        if budget < 0 or sum(len(rules.get(c, c)) for c in axiom) > 1_000_000:
            raise ValueError("L-system expansion too large")
        axiom = "".join(rules.get(c, c) for c in axiom)
    return axiom


def lsystem(size: Size, axiom: str, rules: Mapping[str, str], *, iterations: int = 3, angle: float = 25, step: float = 5, start: Point | None = None, heading: float = -90) -> Image.Image:
    """
    Render an L-system as white strokes on black, starting at bottom center.

    F draws, f moves, + turns clockwise and - counterclockwise in degrees.
    Brackets save and restore turtle state. Other symbols are ignored.
    """
    width, height = _size(size)
    if not (isfinite(step) and step > 0 and isfinite(angle) and isfinite(heading)):
        raise ValueError("expected finite angles and a positive finite step")
    program = _expand(axiom, rules, index(iterations))
    image = Image.new("L", (width, height))
    draw = ImageDraw.Draw(image)
    x, y = _point(start) if start is not None else (width // 2, height - 1)
    stack: list[tuple[float, float, float]] = []
    heading %= 360
    angle %= 360
    for symbol in program:
        if symbol in "Ff":
            theta = radians(heading)
            nx, ny = x + step * cos(theta), y + step * sin(theta)
            if symbol == "F":
                draw.line([(round(x), round(y)), (round(nx), round(ny))], fill=255)
            x, y = nx, ny
        elif symbol == "+":
            heading = (heading + angle) % 360
        elif symbol == "-":
            heading = (heading - angle) % 360
        elif symbol == "[":
            stack.append((x, y, heading))
        elif symbol == "]":
            if not stack:
                raise ValueError("unmatched closing bracket")
            x, y, heading = stack.pop()
    if stack:
        raise ValueError("unmatched opening bracket")
    return image
