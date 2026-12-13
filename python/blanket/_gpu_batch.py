"""Run ImageBatch steps on one resident image per active worker."""

from __future__ import annotations

from typing import TYPE_CHECKING

from . import ImageGpu
from ._augmentation import ColorJitter, CropReplay, JitterReplay, RandomResizedCrop, _random
from ._model_inputs import Crop, Normalize, Resize

if TYPE_CHECKING:
    from . import Image
    from .ImageBatch import Step


def _target(device: str) -> tuple[str, int]:
    if device in ("metal", "cuda"):
        return device, 0
    if isinstance(device, str) and device.startswith("cuda:") and device[5:].isascii() and device[5:].isdecimal():
        return "cuda", int(device[5:])
    raise ValueError(f"invalid GPU batch device: {device!r}")


def validate(steps: tuple[Step, ...], device: str) -> None:
    """Reject unsupported configurations before consuming input."""
    backend, ordinal = _target(device)
    for position, step in enumerate(steps):
        if type(step) not in (Resize, Crop, RandomResizedCrop, ColorJitter, Normalize):
            raise TypeError(f"pipeline step {position} does not support GPU execution")
        if isinstance(step, ColorJitter) and step.hue != (0, 0):
            raise ValueError(f"GPU pipeline step {position} does not support hue")
    ImageGpu._require(backend, ordinal)


def run(image: Image.Image, steps: tuple[Step, ...], seed: int | None, device: str, records: list[CropReplay | JitterReplay] | None = None) -> Image.Image:
    """Keep transfers and kernels ordered within each independent CUDA stream."""
    backend, ordinal = _target(device)
    rng = _random(seed) if seed is not None else None
    with ImageGpu.Stream(backend, device=ordinal):
        resident = ImageGpu.from_image(image, backend=backend, device=ordinal)
        for step in steps:
            if isinstance(step, Resize):
                resident = resident.resize(step.size, step.resample)
            elif isinstance(step, Crop):
                resident = resident.crop(step.box)
            elif isinstance(step, Normalize):
                mode = step._mode(resident.mode)
                working = resident if isinstance(resident, ImageGpu.GpuImage) else resident._image
                resident = working._normalize(mode, step.mean, step.std)
            elif isinstance(step, (RandomResizedCrop, ColorJitter)) and rng is not None:
                record = step._sample(resident.size, rng)
                if records is not None:
                    records.append(record)
                if isinstance(record, CropReplay):
                    resident = resident.crop(record.box).resize(record.size, record.resample)
                else:
                    for name, factor in record.adjustments:
                        if factor == 1 or name == "hue":
                            continue
                        if name == "brightness":
                            resident = resident.brightness(factor)
                        elif name == "contrast":
                            resident = resident.contrast(factor)
                        else:
                            resident = resident.color(factor)
            else:
                raise TypeError("unsupported GPU batch step")
        return resident.to_image()
