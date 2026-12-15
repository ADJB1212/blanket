"""Image expressions with Rust pixel arithmetic for modes 1, L, I, and F."""

from __future__ import annotations

__lazy_modules__ = {"operator", "builtins", "collections.abc", "types"}

import builtins
from functools import lru_cache
from operator import index
from types import CodeType
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from collections.abc import Callable

from . import Image
from ._blanket import math_apply

__all__ = ["eval", "lambda_eval", "unsafe_eval"]

_INTEGER_MODES = frozenset(("1", "L", "I"))


class _Operand:
    """Wrapper around an Image providing arithmetic and logical operator overloads."""

    __slots__ = ("im",)

    def __init__(self, image: Image.Image) -> None:
        """Wrap an image for pixel arithmetic expressions."""
        self.im = image

    def _coerce(self, value: _Operand | float) -> Image.Image:
        """Coerce an operand or scalar into an image matching the target mode."""
        if isinstance(value, _Operand):
            if value.im.mode in ("1", "L", "I", "F"):
                return value.im
            raise ValueError(f"unsupported mode: {value.im.mode}")
        mode = "I" if isinstance(value, int) and self.im.mode in ("1", "L", "I") else "F"
        return Image.new(mode, self.im.size, value)

    def _apply(self, operation: str, left: _Operand | float, right: _Operand | float | None = None, *, integer_output: bool = False) -> _Operand:
        """Apply a native math operation to operands or scalars."""
        operand, value, reverse = (left, right, False) if isinstance(left, _Operand) else (right, left, True)
        if isinstance(operand, _Operand) and isinstance(value, (int, float)):
            image = operand.im
            mode = image.mode
            if mode == "F" or isinstance(value, float):
                image._ensure_loaded()
                return _Operand(Image.Image(math_apply(operation, image._native, integer_output=integer_output, scalar=float(value), reverse=reverse)))
            if mode in _INTEGER_MODES:
                image._ensure_loaded()
                scalar = index(value)
                if not -0x80000000 <= scalar < 0x80000000:
                    scalar = ((scalar + 0x80000000) & 0xFFFFFFFF) - 0x80000000
                return _Operand(Image.Image(math_apply(operation, image._native, integer_output=integer_output, integer_scalar=scalar, reverse=reverse)))
        first = self._coerce(left)
        second = None if right is None else self._coerce(right)
        first._ensure_loaded()
        if second is not None:
            if second is not first:
                second._ensure_loaded()
            lhs, rhs = Image._native_pair(first, second)
        else:
            lhs, rhs = first._native, None
        return _Operand(Image.Image(math_apply(operation, lhs, rhs, integer_output)))

    def __bool__(self) -> bool:
        """Return True if any pixel in the operand is nonzero."""
        return self.im.getbbox() is not None

    def __pos__(self) -> _Operand:
        """Return the positive operand unchanged."""
        return self

    def __neg__(self) -> _Operand:
        """Return the negated operand."""
        return self._apply("neg", self)

    def __abs__(self) -> _Operand:
        """Return the absolute value of the operand."""
        return self._apply("abs", self)

    def __invert__(self) -> _Operand:
        """Return the bitwise inverted operand."""
        return self._apply("invert", self)

    def __add__(self, other: _Operand | float) -> _Operand:
        """Add another operand or scalar."""
        return self._apply("add", self, other)

    def __radd__(self, other: float) -> _Operand:
        """Add to a scalar."""
        return self._apply("add", other, self)

    def __sub__(self, other: _Operand | float) -> _Operand:
        """Subtract another operand or scalar."""
        return self._apply("sub", self, other)

    def __rsub__(self, other: float) -> _Operand:
        """Subtract from a scalar."""
        return self._apply("sub", other, self)

    def __mul__(self, other: _Operand | float) -> _Operand:
        """Multiply by another operand or scalar."""
        return self._apply("mul", self, other)

    def __rmul__(self, other: float) -> _Operand:
        """Multiply a scalar."""
        return self._apply("mul", other, self)

    def __truediv__(self, other: _Operand | float) -> _Operand:
        """Divide by another operand or scalar."""
        return self._apply("div", self, other)

    def __rtruediv__(self, other: float) -> _Operand:
        """Divide a scalar by this operand."""
        return self._apply("div", other, self)

    def __mod__(self, other: _Operand | float) -> _Operand:
        """Compute modulo with another operand or scalar."""
        return self._apply("mod", self, other)

    def __rmod__(self, other: float) -> _Operand:
        """Compute modulo of a scalar by this operand."""
        return self._apply("mod", other, self)

    def __pow__(self, other: _Operand | float) -> _Operand:
        """Raise to the power of another operand or scalar."""
        return self._apply("pow", self, other)

    def __rpow__(self, other: float) -> _Operand:
        """Raise a scalar to the power of this operand."""
        return self._apply("pow", other, self)

    def __and__(self, other: _Operand | float) -> _Operand:
        """Compute bitwise AND with another operand or scalar."""
        return self._apply("and", self, other)

    def __rand__(self, other: float) -> _Operand:
        """Compute bitwise AND with a scalar."""
        return self._apply("and", other, self)

    def __or__(self, other: _Operand | float) -> _Operand:
        """Compute bitwise OR with another operand or scalar."""
        return self._apply("or", self, other)

    def __ror__(self, other: float) -> _Operand:
        """Compute bitwise OR with a scalar."""
        return self._apply("or", other, self)

    def __xor__(self, other: _Operand | float) -> _Operand:
        """Compute bitwise XOR with another operand or scalar."""
        return self._apply("xor", self, other)

    def __rxor__(self, other: float) -> _Operand:
        """Compute bitwise XOR with a scalar."""
        return self._apply("xor", other, self)

    def __lshift__(self, other: _Operand | float) -> _Operand:
        """Shift bits left by another operand or scalar."""
        return self._apply("lshift", self, other)

    def __rshift__(self, other: _Operand | float) -> _Operand:
        """Shift bits right by another operand or scalar."""
        return self._apply("rshift", self, other)

    # Comparisons produce pixel masks for image expressions.
    def __eq__(self, other: object) -> _Operand:  # ty: ignore[incompatible-method-override]  # pyrefly: ignore[bad-override]
        """Test equality with another operand or value."""
        return self._apply("eq", self, cast("_Operand | float", other))

    def __ne__(self, other: object) -> _Operand:  # ty: ignore[incompatible-method-override]  # pyrefly: ignore[bad-override]
        """Test inequality with another operand or value."""
        return self._apply("ne", self, cast("_Operand | float", other))

    def __lt__(self, other: _Operand | float) -> _Operand:
        """Test less-than comparison."""
        return self._apply("lt", self, other)

    def __le__(self, other: _Operand | float) -> _Operand:
        """Test less-than-or-equal comparison."""
        return self._apply("le", self, other)

    def __gt__(self, other: _Operand | float) -> _Operand:
        """Test greater-than comparison."""
        return self._apply("gt", self, other)

    def __ge__(self, other: _Operand | float) -> _Operand:
        """Test greater-than-or-equal comparison."""
        return self._apply("ge", self, other)


def _convert(value: _Operand, mode: str) -> _Operand:
    """Convert an operand image to another mode."""
    return _Operand(value.im.convert(mode))


def _context(operands: dict[str, object]) -> dict[str, object]:
    """Build the evaluation environment with operand wrappers and math helpers."""

    def as_int(value: _Operand) -> _Operand:
        return _convert(value, "I")

    def as_float(value: _Operand) -> _Operand:
        return _convert(value, "F")

    def minimum(a: _Operand, b: _Operand | float) -> _Operand:
        return a._apply("min", a, b)

    def maximum(a: _Operand, b: _Operand | float) -> _Operand:
        return a._apply("max", a, b)

    def equal(a: _Operand, b: _Operand | float) -> _Operand:
        return a._apply("eq", a, b, integer_output=True)

    def notequal(a: _Operand, b: _Operand | float) -> _Operand:
        return a._apply("ne", a, b, integer_output=True)

    context: dict[str, object] = {"int": as_int, "float": as_float, "convert": _convert, "min": minimum, "max": maximum, "equal": equal, "notequal": notequal}
    context.update(operands)
    return {name: _Operand(value) if isinstance(value, Image.Image) else value for name, value in context.items()}


def _unwrap(value: object) -> object:
    """Unwrap an operand to its underlying image or return the raw value."""
    return value.im if isinstance(value, _Operand) else value


@lru_cache(maxsize=128)
def _compile_expression(expression: str) -> CodeType:
    """Compile a Python expression string into bytecode."""
    return compile(expression, "<ImageMath>", "eval")


def lambda_eval(expression: Callable[[dict[str, object]], object], **operands: object) -> object:
    """
    Evaluate a callable receiving a dictionary of images, values, and helpers.

    Helpers are int, float, convert, min, max, equal, and notequal. Image
    arithmetic runs in Rust and returns I or F images. Use split and merge
    to process multiband images.

    Args:
        expression: Callable that receives the evaluation environment.
        operands: Images and other values added to that environment.

    Returns:
        The unwrapped image or scalar produced by ``expression``.

    Examples:
        ```python
        from blanket import Image, ImageMath

        gray = Image.linear_gradient("L")
        brightened = ImageMath.lambda_eval(lambda args: args["image"] + 10, image=gray)
        ```

    """
    return _unwrap(expression(_context(operands)))


def unsafe_eval(expression: str, **operands: object) -> object:
    """
    Evaluate a trusted Python expression using native image arithmetic.

    This calls Python eval and is not a sandbox for untrusted expressions
    or operands. Prefer lambda_eval for callable expressions.

    Args:
        expression: Trusted Python expression compiled in ``"eval"`` mode.
        operands: Images and other values available to the expression.

    Returns:
        The unwrapped image or scalar produced by the expression.

    Raises:
        ValueError: An operand or referenced name is not allowed.

    Examples:
        ```python
        from blanket import Image, ImageMath

        gray = Image.linear_gradient("L")
        brightened = ImageMath.unsafe_eval("image + 10", image=gray)
        ```

    """
    for name in operands:
        if "__" in name or hasattr(builtins, name):
            raise ValueError(f"'{name}' not allowed")
    context = _context(operands)
    code = _compile_expression(expression)

    def validate(compiled: CodeType) -> None:
        """Ensure compiled bytecode references only allowed names and constants."""
        for name in compiled.co_names:
            if name not in context and name != "abs":
                raise ValueError(f"'{name}' not allowed")
        for constant in compiled.co_consts:
            if isinstance(constant, CodeType):
                validate(constant)

    validate(code)
    return _unwrap(builtins.eval(code, {"__builtins__": {"abs": abs}}, context))


def eval(expression: str, **operands: object) -> object:
    """
    Compatibility alias for unsafe_eval; evaluate only trusted expressions.

    Args:
        expression: Trusted Python expression compiled in ``"eval"`` mode.
        operands: Images and other values available to the expression.

    Returns:
        The unwrapped image or scalar produced by the expression.

    Raises:
        ValueError: An operand or referenced name is not allowed.

    Examples:
        ```python
        from blanket import Image, ImageMath

        gray = Image.linear_gradient("L")
        brightened = ImageMath.eval("image + 10", image=gray)
        ```

    """
    return unsafe_eval(expression, **operands)
