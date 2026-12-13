"""Apply reusable pipelines to independent images in parallel."""

from __future__ import annotations

__lazy_modules__ = {"os", "collections", "collections.abc", "concurrent.futures", "contextlib", "copy", "operator"}

import os
from collections import deque
from collections.abc import Callable, Generator, Iterable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import closing
from copy import deepcopy
from dataclasses import dataclass
from operator import index

from . import Image
from ._augmentation import AffineReplay, AugmentationReplay, ColorJitter, CropReplay, EraseReplay, JitterReplay, RandomAffine, RandomErase, RandomResizedCrop, _Augmentation, _random
from ._blanket import _deterministic_seed
from ._model_inputs import Crop, Letterbox, LetterboxGeometry, Normalize, Resize, TilePlan
from ._processing_plan import ProcessingPlan

type Source = Image.Image | str | os.PathLike[str]
type Step = Callable[[Image.Image], Image.Image]
type _ReplayResult = tuple[Image.Image, AugmentationReplay]


def _prepare(source: Source) -> Source:
    if isinstance(source, Image.Image):
        return deepcopy(source)
    if not isinstance(source, (str, os.PathLike)):
        raise TypeError(f"expected an image or filesystem path, got {type(source).__name__}")
    return source


def _load(source: Source) -> Image.Image:
    if isinstance(source, Image.Image):
        return source
    with closing(Image.open(source)) as opened:
        return deepcopy(opened)


def _workers(max_workers: int | None) -> int:
    workers = min(32, os.cpu_count() or 1) if max_workers is None else index(max_workers)
    if workers < 1:
        raise ValueError(f"max_workers must be positive, got {workers}")
    return workers


@dataclass(frozen=True, init=False)
class Pipeline:
    """
    Reuse an ordered sequence of image transforms across a batch.

    Each step receives an independent current-frame image and must return an
    image. Steps may mutate that working image. Configuration is captured as a
    tuple; callable state must be safe for concurrent use. Native Blanket pixel
    operations release the GIL; pure Python steps remain subject to the GIL
    on GIL-enabled interpreters.

    An explicit seed makes built-in augmentations repeatable by input position,
    regardless of worker count. Each call starts a fresh batch, and a single
    source call uses the same random stream as the first item of a batch.
    Use the replay methods with a pipeline of built-in augmentations to apply
    their sampled geometry to annotations.
    """

    steps: tuple[Step, ...]
    seed: int | None
    device: str | None

    def __init__(self, steps: Iterable[Step] = (), *, seed: int | None = None, device: str | None = None) -> None:
        """
        Capture the transforms, rejecting non-callable steps.

        Args:
            steps: Callables that each accept an image and return an image.
            seed: Optional integer seed for built-in augmentations.
            device: None for CPU, "metal", "cuda" or "cuda:N". GPU steps
                support Resize, Crop, RandomResizedCrop, ColorJitter without
                hue, and Normalize. Results return to CPU after the last step.

        Raises:
            TypeError: A step is not callable.

        """
        configured = tuple(steps)
        for position, step in enumerate(configured):
            if not callable(step):
                raise TypeError(f"pipeline step {position} must be callable")
        object.__setattr__(self, "steps", configured)
        object.__setattr__(self, "seed", None if seed is None else index(seed))
        object.__setattr__(self, "device", device)
        if device is not None:
            from ._gpu_batch import validate

            validate(configured, device)

    def __call__(self, source: Source) -> Image.Image:
        """
        Process one source synchronously with the first input's random stream.

        Args:
            source: Image or filesystem path. Only the current frame is processed.

        Returns:
            The processed image. Source images are copied before any step runs.

        Raises:
            TypeError: The source is invalid or a step returns a non-image value.

        """
        return self._run(_prepare(source), next(self._seeds()))

    def _seeds(self) -> Iterator[int | None]:
        if any(isinstance(step, _Augmentation) for step in self.steps):
            generator = _random(self.seed)
            while True:
                yield generator.getrandbits(128)
        while True:
            yield None

    def _run(self, source: Source, seed: int | None) -> Image.Image:
        image = _load(source)
        if self.device is not None:
            from ._gpu_batch import run

            return run(image, self.steps, seed, self.device)
        rng = None if seed is None else _random(seed)
        for position, step in enumerate(self.steps):
            image = step._apply(image, rng) if isinstance(step, _Augmentation) and rng is not None else step(image)
            if not isinstance(image, Image.Image):
                raise TypeError(f"pipeline step {position} must return an image, got {type(image).__name__}")
        return image

    def _replay_runner(self) -> Callable[[Source, int | None], _ReplayResult]:
        steps = []
        for position, step in enumerate(self.steps):
            if not isinstance(step, _Augmentation):
                raise TypeError(f"pipeline step {position} does not support augmentation replay")
            steps.append(step)

        def run(source: Source, seed: int | None) -> _ReplayResult:
            image = _load(source)
            source_size = image.size
            if self.device is not None:
                from ._gpu_batch import run as gpu_run

                sampled: list[CropReplay | JitterReplay] = []
                image = gpu_run(image, self.steps, seed, self.device, sampled)
                return image, AugmentationReplay(source_size, image.size, tuple(sampled))
            rng = _random(seed) if steps else None
            records = []
            if rng is not None:
                for step in steps:
                    record = step._sample(image.size, rng)
                    records.append(record)
                    image = record._apply(image)
            return image, AugmentationReplay(source_size, image.size, tuple(records))

        return run

    def apply_with_replay(self, source: Source) -> _ReplayResult:
        """
        Process one source and capture its sampled augmentations.

        This method uses the same seed stream as calling the pipeline on one
        source. Replay requires built-in augmentation steps so it can record
        every operation that affects the image or its geometry.

        Args:
            source: Image or filesystem path. Only the current frame is processed.

        Returns:
            A pair containing the processed image and an ``AugmentationReplay``
            for reproducing the augmentation or transforming annotations.

        Raises:
            TypeError: The source is invalid or a step is a custom callable.

        Examples:
            ```python
            from blanket import Image, ImageBatch

            image = Image.new("RGB", (320, 240))
            mask = Image.new("L", image.size)
            steps = [ImageBatch.RandomResizedCrop((224, 224)), ImageBatch.RandomAffine(10)]
            output, replay = ImageBatch.Pipeline(steps, seed=42).apply_with_replay(image)
            labels = replay.transform_mask(mask)
            boxes = replay.transform_boxes([(40, 30, 180, 150)])
            ```

        """
        run = self._replay_runner()
        return run(_prepare(source), next(self._seeds()))

    def iter_with_replay(self, sources: Iterable[Source], *, max_workers: int | None = None) -> Generator[_ReplayResult, None, None]:
        """
        Stream processed images and their sampled augmentations in input order.

        Uses the same per-input random streams, bounded submission, and
        cleanup semantics as ``iter``. Close the generator if stopping early.

        Args:
            sources: Images or filesystem paths. Only current frames are processed.
            max_workers: Maximum concurrent workers and pending items. Defaults
                to the CPU count, capped at 32.

        Yields:
            Pairs of processed images and their ``AugmentationReplay`` records.

        Raises:
            ValueError: ``max_workers`` is less than 1.
            TypeError: A source is invalid or a step is a custom callable.

        """
        return self._iterate(sources, _workers(max_workers), self._replay_runner())

    def map_with_replay(self, sources: Iterable[Source], *, max_workers: int | None = None) -> list[_ReplayResult]:
        """
        Collect processed images and their sampled augmentations in input order.

        Uses the same replay and worker behavior as ``iter_with_replay`` and
        retains all results in memory.

        Args:
            sources: Images or filesystem paths. Only current frames are processed.
            max_workers: Maximum concurrent workers. Defaults to the CPU count,
                capped at 32.

        Returns:
            A list of pairs containing each processed image and its
            ``AugmentationReplay`` record.

        Raises:
            ValueError: ``max_workers`` is less than 1.
            TypeError: A source is invalid or a step is a custom callable.

        """
        return list(self.iter_with_replay(sources, max_workers=max_workers))

    def map(self, sources: Iterable[Source], *, max_workers: int | None = None) -> list[Image.Image]:
        """
        Return processed images in input order, propagating worker exceptions.

        See :meth:`iter` for concurrency, ownership, and failure semantics. This
        method retains all output images; use the iterator for large batches.

        Args:
            sources: Images or filesystem paths, processed in order.
            max_workers: Maximum concurrent workers. Defaults to the CPU count, capped at 32.

        Returns:
            Processed images in input order.

        Raises:
            ValueError: ``max_workers`` is less than 1.
            TypeError: A source or step result is not an image.

        Examples:
            ```python
            from blanket import ImageBatch, ImageOps

            pipeline = ImageBatch.Pipeline([ImageOps.grayscale])
            results = pipeline.map(["first.png", "second.png"], max_workers=2)
            ```

        """
        return list(self.iter(sources, max_workers=max_workers))

    def iter(self, sources: Iterable[Source], *, max_workers: int | None = None) -> Generator[Image.Image, None, None]:
        """
        Yield processed images once, in input order, with bounded pending work.

        At most ``max_workers`` items are submitted at a time. The default is
        the CPU count, capped at 32. Source images are copied on the consuming
        thread before submission, including nested metadata; paths are opened
        and closed by workers. Custom metadata must support deep copying.
        With `BLANKET_DETERMINISTIC=1`, each item is processed on the consuming
        thread before the next source is read.
        Only the current frame is processed. Callers must not mutate source
        images during iteration, and own each yielded result.

        Exceptions propagate unchanged at the corresponding input position.
        Input iteration and copying errors propagate immediately.
        On failure or iterator close, queued work is cancelled and running
        calls finish before the worker pool closes. Side effects in steps
        are not rolled back. Close the iterator when stopping early (for
        example, using ``contextlib.closing``).

        Args:
            sources: Images or filesystem paths, processed in order.
            max_workers: Maximum concurrent workers. Defaults to the CPU count, capped at 32.

        Returns:
            A generator of processed images. It can be consumed only once.

        Raises:
            ValueError: ``max_workers`` is less than 1.
            TypeError: A source or step result is not an image.

        Examples:
            ```python
            from blanket import ImageBatch, ImageOps

            pipeline = ImageBatch.Pipeline([ImageOps.grayscale])
            for image in pipeline.iter(["first.png", "second.png"], max_workers=2):
                print(image.size)
            ```

        """
        return self._iterate(sources, _workers(max_workers), self._run)

    def _iterate[T](self, sources: Iterable[Source], workers: int, run: Callable[[Source, int | None], T]) -> Generator[T, None, None]:
        inputs = zip(sources, self._seeds(), strict=False)
        if _deterministic_seed() is not None:
            for source, seed in inputs:
                yield run(_prepare(source), seed)
            return
        pending: deque[Future[T]] = deque()
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="blanket-batch") as executor:
            try:
                for _ in range(workers):
                    try:
                        source, seed = next(inputs)
                    except StopIteration:
                        break
                    pending.append(executor.submit(run, _prepare(source), seed))
                while pending:
                    yield pending.popleft().result()
                    try:
                        source, seed = next(inputs)
                    except StopIteration:
                        continue
                    pending.append(executor.submit(run, _prepare(source), seed))
            finally:
                for future in pending:
                    future.cancel()


__all__ = [
    "AffineReplay",
    "AugmentationReplay",
    "ColorJitter",
    "Crop",
    "CropReplay",
    "EraseReplay",
    "JitterReplay",
    "Letterbox",
    "LetterboxGeometry",
    "Normalize",
    "Pipeline",
    "ProcessingPlan",
    "RandomAffine",
    "RandomErase",
    "RandomResizedCrop",
    "Resize",
    "TilePlan",
]
