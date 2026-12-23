"""Bounded frame storage for opt-in sequence decoding."""

from __future__ import annotations

__lazy_modules__ = {"copy", "itertools", "blanket.Image"}

from collections import OrderedDict
from copy import deepcopy
from itertools import islice
from threading import RLock
from typing import TYPE_CHECKING

from ._blanket import _open_sequence
from ._exif import read_metadata, read_tiff_metadata

if TYPE_CHECKING:
    from collections.abc import Iterator

    from ._typing import ProgressCallback
    from .Image import Image


class LazyFrames:
    """Bounded cache and on-demand decoder for sequence frames."""

    def __init__(self, data: bytes, count: int, capacity: int, loop: int | None, default_image: bool, tiff_offsets: list[int] | None) -> None:
        """Store encoded sequence bytes, frame count, cache capacity, and animation controls."""
        self.data = data
        self.count = count
        self.capacity = capacity
        self.loop = loop
        self.default_image = default_image
        self.lock = RLock()
        self.revision = 0
        self.cache: OrderedDict[int, Image] = OrderedDict()
        self._tiff_offsets = tiff_offsets
        self._tiff_metadata: Iterator[dict[object, object]] | None = None
        self._tiff_frame = 0
        self._metadata: dict[object, object] | None = None

    def get(self, frame: int, progress: ProgressCallback | None = None) -> Image:
        """Retrieve a frame without changing the cache until the seek succeeds."""
        from .Image import Image

        with self.lock:
            if not self.data:
                raise ValueError("operation on closed image")
            if frame in self.cache:
                return self.cache[frame]
            data, offsets = self.data, self._tiff_offsets
        # Native decoding can release the GIL and call user progress handlers.
        if offsets is None:
            frames, controls, _, _ = _open_sequence(data, None, frame if self.count > 1 else None, progress)
        else:
            frames, controls, _, _ = _open_sequence(data, None, frame, progress, tiff_offset=offsets[frame])
        selected = Image(frames[0])
        with self.lock:
            if not self.data:
                raise ValueError("operation on closed image")
            if selected.format == "TIFF":
                if self._tiff_metadata is None or frame < self._tiff_frame:
                    self._tiff_metadata = read_tiff_metadata(data, self.count, decoded=True)
                    self._tiff_frame = 0
                selected.info.update(next(islice(self._tiff_metadata, frame - self._tiff_frame, None)))
                self._tiff_frame = frame + 1
            else:
                if self._metadata is None:
                    self._metadata = read_metadata(data, selected.format)
                selected.info.update(deepcopy(self._metadata))
        duration, disposal, blend = controls[0]
        if duration is not None:
            selected.info["duration"] = duration
        if self.loop is not None:
            selected.info["loop"] = self.loop
        if self.default_image:
            selected.info["default_image"] = True
        if selected.format == "GIF":
            selected.info["disposal"] = disposal
            if selected.mode != "P":
                selected.info.pop("transparency", None)
        elif selected.format == "PNG" and (self.count > 1 or self.loop is not None):
            selected.info.update(disposal=disposal, blend=blend)
            if selected.mode in ("LA", "RGBA"):
                selected.info.pop("transparency", None)
        return selected

    def retain(self, frame: int, selected: Image) -> None:
        """Update the LRU under the same lock as the image position."""
        self.cache[frame] = selected
        self.cache.move_to_end(frame)
        self.revision += 1
        while len(self.cache) > self.capacity:
            self.cache.popitem(last=False)

    def close(self) -> None:
        """Close all cached frame images and release the encoded sequence data."""
        for frame in self.cache.values():
            frame.close()
        self.cache.clear()
        self._tiff_offsets = None
        self._tiff_metadata = None
        self._metadata = None
        self.data = b""
