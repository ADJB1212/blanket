"""Model tensor preprocessing and spatial tiling for ImageBatch."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Real
from operator import index
from typing import TYPE_CHECKING

from . import Image
from ._blanket import _letterbox_tensor, _normalize_image, _tile_export, _tile_stitch

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    import numpy as np
    from torch import Tensor

type _Size = tuple[int, int]
type _Box = tuple[int, int, int, int]


def _pair(name: str, value: _Size, *, minimum: int = 1) -> _Size:
    x, y = (index(v) for v in value)
    if not (minimum <= x < 2**32 and minimum <= y < 2**32):
        raise ValueError(f"{name} must contain two dimensions in [{minimum}, 2**32), got {(x, y)}")
    return x, y


@dataclass(frozen=True, slots=True)
class Resize:
    """Resize to (width, height) using the selected resampling filter."""

    size: _Size
    resample: int = Image.Resampling.BICUBIC

    def __post_init__(self) -> None:
        object.__setattr__(self, "size", _pair("size", self.size))
        object.__setattr__(self, "resample", Image.Resampling(index(self.resample)))

    def __call__(self, image: Image.Image) -> Image.Image:
        """Resize the current frame."""
        return image.resize(self.size, self.resample)


@dataclass(frozen=True, slots=True)
class Crop:
    """Crop an integer (left, top, right, bottom) box with exclusive endpoints."""

    box: _Box

    def __post_init__(self) -> None:
        left, top, right, bottom = box = tuple(map(index, self.box))
        if right <= left or bottom <= top or any(not -(2**31) <= v < 2**31 for v in box):
            raise ValueError(f"expected a positive crop with signed 32-bit bounds, got {box}")
        object.__setattr__(self, "box", box)

    def __call__(self, image: Image.Image) -> Image.Image:
        """Crop the current frame, padding outside pixels with zero."""
        return image.crop(self.box)


@dataclass(frozen=True, slots=True)
class Normalize:
    """Scale unsigned samples to 0..1 and apply (sample - mean) / std per band.

    Float inputs retain their units. Output is F, RGB;F or RGBA;F, with
    alpha treated like every other channel.
    """

    mean: Sequence[float] | None = None
    std: Sequence[float] | None = None

    def __post_init__(self) -> None:
        for name, values in (("mean", self.mean), ("std", self.std)):
            if values is not None:
                controls = tuple(map(float, values))
                minimum = 2**-126 if name == "std" else -3.4028234663852886e38
                if any(not minimum <= value <= 3.4028234663852886e38 for value in controls):
                    raise ValueError(f"invalid float32 {name} values: {controls}")
                object.__setattr__(self, name, controls)

    def _mode(self, mode: str) -> str:
        output = {"L": "F", "RGB": "RGB;F", "RGBA": "RGBA;F", "F": "F", "RGB;F": "RGB;F", "RGBA;F": "RGBA;F"}.get(mode)
        if output is None:
            raise ValueError(f"unsupported normalization mode: {mode!r}")
        return output

    def __call__(self, image: Image.Image) -> Image.Image:
        """Return an independent normalized float image."""
        self._mode(image.mode)
        image._ensure_loaded()
        result = Image.Image(_normalize_image(image._native, self.mean, self.std))
        result._info = image._metadata_info()
        return result


@dataclass(frozen=True, slots=True)
class LetterboxGeometry:
    """
    Describe the source image's placement in a letterboxed tensor.

    Coordinates refer to pixel edges. To map a source point into the tensor,
    multiply x and y by their respective ``scale`` values and add the left
    and top edges of ``content_box``. To recover source coordinates, subtract
    those offsets and divide by the respective scales.

    Attributes:
        source_size: Original image dimensions in ``(width, height)`` order.
        content_box: ``(left, top, right, bottom)`` bounds of the resized
            content within the tensor. Right and bottom are exclusive.

    """

    source_size: _Size
    content_box: _Box

    @property
    def scale(self) -> tuple[float, float]:
        """
        Return the content-to-source size ratios as ``(scale_x, scale_y)``.

        Rounding the content dimensions to whole pixels can give the two axes
        slightly different ratios.
        """
        left, top, right, bottom = self.content_box
        return (right - left) / self.source_size[0], (bottom - top) / self.source_size[1]


@dataclass(frozen=True, slots=True)
class Letterbox:
    """
    Fit an image inside a centered canvas and export a CHW float32 model input.

    The image can be enlarged or reduced to fit. Odd padding puts the extra
    pixel on the right or bottom. Supported sources include grayscale,
    straight RGB(A), RGBX, and indexed images. Alpha is discarded. RGB to L
    uses BT.601 luma. Unsigned samples are divided by their depth's maximum,
    while signed and floating-point samples retain their units. Resampling
    preserves fractional values through standardization.

    Args:
        size: Positive output dimensions in ``(width, height)`` order.
        mode: Output band layout, ``"RGB"`` for three bands or ``"L"`` for one.
        resample: Filter from ``Image.Resampling``. Defaults to bilinear.
        fill: Finite padding value, either a scalar or one value per band, in
            the sample units used before standardization.
        mean: One finite value per output band. Defaults to zero per band.
        std: One positive finite value per output band. Defaults to one per
            band. Content and padding both use ``(x - mean) / std``.

    Raises:
        ValueError: The canvas size, output mode, or resampling filter is invalid.

    Examples:
        ```python
        from blanket import Image, ImageBatch

        image = Image.new("RGB", (640, 360), "white")
        inputs, geometry = ImageBatch.Letterbox((640, 640), fill=114 / 255).to_numpy(image)
        left, top, right, bottom = geometry.content_box
        content = inputs[:, top:bottom, left:right]
        ```

    """

    size: _Size
    mode: str = "RGB"
    resample: int = Image.Resampling.BILINEAR
    fill: float | Sequence[float] = 0.0
    mean: Sequence[float] | None = None
    std: Sequence[float] | None = None

    def __post_init__(self) -> None:
        if self.mode not in ("RGB", "L"):
            raise ValueError(f"letterbox output mode must be RGB or L, got {self.mode!r}")
        object.__setattr__(self, "size", _pair("size", self.size))
        object.__setattr__(self, "resample", Image.Resampling(index(self.resample)))
        fill = float(self.fill) if isinstance(self.fill, (int, float, Real)) else tuple(float(v) for v in self.fill)
        object.__setattr__(self, "fill", fill)
        for name, values in (("mean", self.mean), ("std", self.std)):
            if values is not None:
                object.__setattr__(self, name, tuple(float(v) for v in values))

    def _export(self, image: Image.Image) -> tuple[bytearray, tuple[int, int, int], LetterboxGeometry]:
        width, height = self.size
        channels = len(self.mode)
        fill = (self.fill,) * channels if isinstance(self.fill, (int, float)) else self.fill
        mean = (0.0,) * channels if self.mean is None else self.mean
        std = (1.0,) * channels if self.std is None else self.std
        image._ensure_loaded()
        native = image._native
        data, box = _letterbox_tensor(native, self.size, self.resample, self.mode, (fill, mean, std))
        return data, (channels, height, width), LetterboxGeometry(native.size, box)

    def to_numpy(self, image: Image.Image) -> tuple[np.ndarray, LetterboxGeometry]:
        """
        Letterbox the current frame for use with NumPy.

        Args:
            image: Source image whose current frame supplies the pixels.

        Returns:
            A pair containing an independent, writable, contiguous float32
            array of shape ``(channels, height, width)`` and its placement geometry.

        Raises:
            ValueError: The source is empty, its mode is unsupported, the
                tensor dimensions are too large, or fill, mean, or std is invalid.
            ImportError: NumPy is unavailable.

        """
        import numpy as np

        data, shape, geometry = self._export(image)
        return np.frombuffer(data, dtype=np.float32).reshape(shape), geometry

    def to_torch(self, image: Image.Image) -> tuple[Tensor, LetterboxGeometry]:
        """
        Letterbox the current frame for use with PyTorch.

        Args:
            image: Source image whose current frame supplies the pixels.

        Returns:
            A pair containing an independent, writable, contiguous CPU
            float32 tensor of shape ``(channels, height, width)`` and its
            placement geometry.

        Raises:
            ValueError: The source is empty, its mode is unsupported, the
                tensor dimensions are too large, or fill, mean, or std is invalid.
            ImportError: PyTorch is unavailable.

        """
        import torch

        data, shape, geometry = self._export(image)
        return torch.frombuffer(data, dtype=torch.float32).reshape(shape), geometry


@dataclass(frozen=True, slots=True)
class TilePlan:
    """
    Extract a row-major grid of image patches and stitch predictions back together.

    All dimensions use ``(width, height)`` order. Core origins start at
    ``(0, 0)`` and advance by the stride until they cover the image. A final
    core may extend past the image edge. Exports fill out-of-image pixels in
    both cores and halos, and stitching uses the in-image core predictions.

    Args:
        size: Positive dimensions of the image to tile and the final stitched image.
        tile_size: Positive dimensions of each core, excluding any halo.
        stride: Step between core origins on each axis. Defaults to
            ``tile_size``, which produces non-overlapping cores. A smaller
            stride creates overlap. Both strides must be positive.
        halo: Nonnegative context width and height to add on each side of the
            corresponding axis. Defaults to zero on both axes.

    Raises:
        ValueError: A dimension is out of range or a stride exceeds the
            corresponding core dimension.

    Examples:
        ```python
        from blanket import Image, ImageBatch

        image = Image.new("RGB", (400, 300), "white")
        plan = ImageBatch.TilePlan(image.size, (128, 128), stride=(96, 96), halo=(8, 8))
        tiles = plan.to_numpy(image)
        reconstructed = plan.stitch_numpy(tiles, blend="hann")
        ```

    """

    size: _Size
    tile_size: _Size
    stride: _Size | None = None
    halo: _Size = (0, 0)

    def __post_init__(self) -> None:
        size = _pair("size", self.size)
        tile = _pair("tile_size", self.tile_size)
        stride = tile if self.stride is None else _pair("stride", self.stride)
        halo = _pair("halo", self.halo, minimum=0)
        if stride[0] > tile[0] or stride[1] > tile[1]:
            raise ValueError(f"stride {stride} cannot exceed tile size {tile}")
        _pair("padded tile size", (tile[0] + 2 * halo[0], tile[1] + 2 * halo[1]))
        object.__setattr__(self, "size", size)
        object.__setattr__(self, "tile_size", tile)
        object.__setattr__(self, "stride", stride)
        object.__setattr__(self, "halo", halo)

    def _geometry(self) -> tuple[_Size, _Size, _Size, _Size]:
        return self.size, self.tile_size, self.tile_size if self.stride is None else self.stride, self.halo

    @property
    def grid_size(self) -> _Size:
        """Return ``(columns, rows)``, whose product is the tile batch length."""
        (w, h), (tw, th), (sx, sy), _ = self._geometry()
        return 1 + (max(0, w - tw) + sx - 1) // sx, 1 + (max(0, h - th) + sy - 1) // sy

    @property
    def padded_size(self) -> _Size:
        """Return ``(width, height)`` of one tile, including halo on both sides."""
        return self.tile_size[0] + 2 * self.halo[0], self.tile_size[1] + 2 * self.halo[1]

    def origins(self) -> Iterator[_Size]:
        """
        Yield the ``(x, y)`` origin of each core in row-major batch order.

        The first core starts at the top-left corner of the image. Subtract
        ``halo`` from each origin to locate the top-left of its padded tile.
        """
        columns, rows = self.grid_size
        _, _, (sx, sy), _ = self._geometry()
        for y in range(rows):
            for x in range(columns):
                yield x * sx, y * sy

    def _export(self, image: Image.Image, normalize: bool, mean: Sequence[float] | None, std: Sequence[float] | None, fill: float) -> tuple[bytearray, tuple[int, int, int, int]]:
        image._ensure_loaded()
        columns, rows = self.grid_size
        width, height = self.padded_size
        native = image._native
        channels = Image.getmodebands(native.mode)
        data = _tile_export(native, self._geometry(), normalize, mean, std, fill)
        return data, (columns * rows, channels, height, width)

    def to_numpy(self, image: Image.Image, *, normalize: bool = True, mean: Sequence[float] | None = None, std: Sequence[float] | None = None, fill: float = 0.0) -> np.ndarray:
        """
        Export the current frame as a batch of NumPy tiles.

        Samples use the same units and band order as ``Image.Image.to_numpy``.
        Indexed images export palette indices.

        Args:
            image: Source image with the size used to construct this plan.
            normalize: Divide unsigned samples by their depth's maximum.
                Signed and floating-point samples retain their units.
            mean: One finite value per source band. Defaults to zero per band.
            std: One positive finite value per source band. Defaults to one
                per band. The export applies ``(x - mean) / std``.
            fill: Finite constant for pixels outside the image. Use the units
                after optional normalization and before standardization.

        Returns:
            An independent, writable, contiguous float32 array of shape
            ``(tiles, channels, padded_height, padded_width)``.

        Raises:
            ValueError: The source size differs from the plan, the tensor
                dimensions are too large, or fill, mean, or std is invalid.
            ImportError: NumPy is unavailable.

        """
        import numpy as np

        data, shape = self._export(image, normalize, mean, std, fill)
        return np.frombuffer(data, dtype=np.float32).reshape(shape)

    def to_torch(self, image: Image.Image, *, normalize: bool = True, mean: Sequence[float] | None = None, std: Sequence[float] | None = None, fill: float = 0.0) -> Tensor:
        """
        Export the current frame as a batch of PyTorch tiles.

        Uses the sample units and band order of ``to_numpy``.

        Args:
            image: Source image with the size used to construct this plan.
            normalize: Divide unsigned samples by their depth's maximum.
            mean: One finite value per source band. Defaults to zero per band.
            std: One positive finite value per source band. Defaults to one
                per band. The export applies ``(x - mean) / std``.
            fill: Finite constant for pixels outside the image, in the units
                after optional normalization and before standardization.

        Returns:
            An independent, writable, contiguous CPU float32 tensor of shape
            ``(tiles, channels, padded_height, padded_width)``.

        Raises:
            ValueError: The source size differs from the plan, the tensor
                dimensions are too large, or fill, mean, or std is invalid.
            ImportError: PyTorch is unavailable.

        """
        import torch

        data, shape = self._export(image, normalize, mean, std, fill)
        return torch.frombuffer(data, dtype=torch.float32).reshape(shape)

    def _prediction_shapes(self, shape: Sequence[int]) -> tuple[tuple[int, int, int, int], tuple[int, ...]]:
        single = len(shape) == 3
        if single:
            count, height, width = shape
            channels = 1
        elif len(shape) == 4:
            count, channels, height, width = shape
        else:
            raise ValueError(f"predictions must have NHW or NCHW shape, got {shape}")
        columns, rows = self.grid_size
        if count != columns * rows or channels < 1 or (width, height) not in (self.padded_size, self.tile_size):
            raise ValueError(f"prediction shape must match the tile count and full tile or core size, got {shape}")
        w, h = self.size
        return (count, channels, height, width), (h, w) if single else (channels, h, w)

    def stitch_numpy(self, predictions: np.ndarray, *, blend: str = "hann") -> np.ndarray:
        """
        Blend NHW or NCHW predictions into one float32 array.

        Full-tile predictions have their halo discarded. The blend normalizes
        the weights at each output pixel, including at the image edges.

        Args:
            predictions: Real numeric values in ``origins()`` order. Use
                ``(tiles, height, width)`` for one plane or
                ``(tiles, channels, height, width)`` for multiple planes.
                Spatial dimensions must match the padded tile or the core.
            blend: ``"hann"`` for a Hann window or ``"feather"`` for linear
                edge ramps. Both have positive weights at core edges.

        Returns:
            A contiguous float32 array over the original image in HW or CHW
            order, matching the presence of a channel axis in ``predictions``.

        Raises:
            ValueError: The prediction shape or blend name is invalid.
            TypeError: The predictions have a non-real or non-numeric dtype.
            ImportError: NumPy is unavailable.

        """
        import numpy as np

        shape, output_shape = self._prediction_shapes(predictions.shape)
        if predictions.dtype.kind not in "buif":
            raise TypeError(f"predictions must have a real numeric dtype, got {predictions.dtype}")
        data = np.ascontiguousarray(predictions, dtype=np.float32).tobytes()
        result = _tile_stitch(data, self._geometry(), shape, blend)
        return np.frombuffer(result, dtype=np.float32).reshape(output_shape)

    def stitch_torch(self, predictions: Tensor, *, blend: str = "hann") -> Tensor:
        """
        Blend predictions as in ``stitch_numpy`` and return a CPU float32 tensor.

        Args:
            predictions: Real, dense CPU predictions in ``origins()`` order.
                Use NHW or NCHW with the padded tile or core spatial shape.
                Noncontiguous views are accepted. Halos are discarded.
            blend: ``"hann"`` for a Hann window or ``"feather"`` for linear
                edge ramps. Both normalize overlapping weights per pixel.

        Returns:
            A contiguous CPU float32 tensor over the original image in HW or
            CHW order, independent of the input and its gradient history.

        Raises:
            ValueError: The prediction shape, device, layout, dtype, or blend
                name is invalid. Complex and quantized tensors are unsupported.
            ImportError: PyTorch is unavailable.

        """
        import torch

        shape, output_shape = self._prediction_shapes(predictions.shape)
        if predictions.device.type != "cpu" or predictions.layout != torch.strided or predictions.is_complex() or predictions.is_quantized:
            raise ValueError("predictions must be a real, dense CPU tensor")
        data = bytearray(shape[0] * shape[1] * shape[2] * shape[3] * 4)
        torch.frombuffer(data, dtype=torch.float32).reshape(shape).copy_(predictions.detach().reshape(shape))
        result = _tile_stitch(data, self._geometry(), shape, blend)
        return torch.frombuffer(result, dtype=torch.float32).reshape(output_shape)
