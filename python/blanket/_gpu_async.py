"""Completion events, stream ordering, and transfer worker ownership."""

from __future__ import annotations

__lazy_modules__ = {"types", "collections.abc"}

from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack
from functools import lru_cache
from threading import local
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from collections.abc import Callable, Generator
    from types import TracebackType
    from typing import Self

    from cupy import cuda
    from torch import Tensor
    from torch.mps.event import Event as MpsEvent

    from ._blanket import MetalImage
    from ._gpu_cuda import CudaImage


class TransferFuture[T](Future[T]):
    """A transfer result that can be awaited in an asyncio event loop."""

    def __await__(self) -> Generator[object, None, T]:
        """Wait for the transfer without blocking the event loop."""
        from asyncio import get_running_loop, wrap_future

        return wrap_future(self, loop=get_running_loop()).__await__()


@lru_cache(maxsize=1)
def _executor() -> ThreadPoolExecutor:
    """Return the shared two-worker pool used for CPU/GPU transfers."""
    return ThreadPoolExecutor(max_workers=2, thread_name_prefix="blanket-transfer")


def submit[T](operation: Callable[[], T], *, device: str) -> TransferFuture[T]:
    """
    Schedule an operation while retaining the caller's CUDA stream context.

    Args:
        operation: Callable executed on a transfer worker.
        device: "metal", "mps", or "cuda:<index>"; CUDA captures its current
            device stream before submission.

    Returns:
        An awaitable Future propagating the callable's result or exception.

    """
    stream = None
    if device.startswith("cuda:"):
        from ._gpu_cuda import cupy

        cp = cupy()
        index = int(device.split(":")[1])
        with cp.cuda.Device(index):
            stream = cp.cuda.get_current_stream()

    def run() -> T:
        """Execute the operation under the captured CUDA device and stream, if any."""
        if stream is None:
            return operation()
        with cp.cuda.Device(index), stream:
            return operation()

    transfer = TransferFuture[T]()

    def complete() -> None:
        if not transfer.set_running_or_notify_cancel():
            return
        try:
            result = run()
        except BaseException as error:
            transfer.set_exception(error)
        else:
            transfer.set_result(result)

    def cancel_queued_transfer(worker: Future[None]) -> None:
        if worker.cancelled():
            transfer.cancel()
            transfer.set_running_or_notify_cancel()

    _executor().submit(complete).add_done_callback(cancel_queued_transfer)
    return transfer


class Event:
    """
    A retained GPU completion point independent of an image handle.

    Use an image or reduction's record_event method to create events. done
    polls without waiting; wait blocks the CPU; Stream.wait_event orders later
    work in a compatible execution context.
    """

    def __init__(self, resource: MetalImage | Tensor | CudaImage, runtime: str, device: str) -> None:
        """
        Retain a backend resource and capture its completion point.

        Args:
            resource: Native Metal image, MPS tensor, or CUDA image resource.
            runtime: "native", "torch", or "cuda".
            device: Identifier of the resource's execution device.

        PyTorch MPS records an event on the current stream; other runtimes use
        the retained resource's existing completion point.

        """
        self._resource = resource
        self.runtime = runtime
        self.device = device
        self._event: MpsEvent | None = None
        if runtime == "torch":
            from .ImageGpu import _torch

            self._event = _torch().mps.Event()
            self._event.record()

    def done(self) -> bool:
        """
        Check completion without blocking the CPU.

        Returns:
            True once the retained GPU work has completed, otherwise False.

        Examples:
            ```python
            event = gpu.record_event()
            if event.done():
                print("GPU work is complete")
            ```

        """
        if self.runtime == "native":
            return cast("MetalImage", self._resource).done()
        if self.runtime == "torch":
            return cast("MpsEvent", self._event).query()
        from ._gpu_cuda import cupy

        resource = cast("CudaImage", self._resource)
        with cupy().cuda.Device(resource.device):
            return resource.event.done

    def wait(self) -> None:
        """
        Block the CPU until this completion point finishes.

        Returns:
            None. Pixels remain resident; backend execution errors propagate.

        Examples:
            ```python
            event = gpu.record_event()
            event.wait()
            ```

        """
        if self.runtime == "torch":
            cast("MpsEvent", self._event).synchronize()
        else:
            cast("MetalImage | CudaImage", self._resource).synchronize()


class Stream:
    """
    A CUDA stream context or the shared native Metal ordered queue.

    CUDA contexts select a nonblocking stream on the requested device and
    restore the caller's context on exit. Metal contexts use the existing
    ordered native queue. Exiting a context does not synchronize it.
    """

    def __init__(self, backend: str = "metal", *, device: int = 0) -> None:
        """
        Create an execution context for resident work.

        Args:
            backend: "metal" or "cuda".
            device: Nonnegative CUDA device index; Metal supports only 0.

        Raises:
            ValueError: The backend or device is invalid.
            RuntimeError: The requested backend is unavailable.

        """
        from .ImageGpu import _require

        if backend not in ("metal", "cuda") or type(device) is not int or device < 0 or (backend == "metal" and device != 0):
            raise ValueError("invalid GPU stream backend or device")
        _require(backend, device)
        self.backend = backend
        self.device = device
        self._stream: cuda.Stream | None = None
        self._local = local()
        if backend == "cuda":
            from ._gpu_cuda import cupy

            with cupy().cuda.Device(device):
                self._stream = cupy().cuda.Stream(non_blocking=True)

    def __enter__(self) -> Self:
        """Select this CUDA stream/device, or retain the native Metal queue context."""
        if self._stream is not None:
            from ._gpu_cuda import cupy

            with ExitStack() as stack:
                stack.enter_context(cupy().cuda.Device(self.device))
                stack.enter_context(self._stream)
                if not hasattr(self._local, "stacks"):
                    self._local.stacks = []
                self._local.stacks.append(stack.pop_all())
        return self

    def __exit__(self, exc_type: type[BaseException] | None, exc: BaseException | None, traceback: TracebackType | None) -> None:
        """Restore the previous CUDA stream/device without waiting for completion."""
        if self._stream is not None:
            self._local.stacks.pop().__exit__(exc_type, exc, traceback)

    def wait_event(self, event: Event) -> None:
        """
        Order subsequent stream work after a completion event.

        Args:
            event: Event from the same device and compatible runtime. Native
                Metal requires a native event on its shared ordered queue.

        Returns:
            None. CUDA enqueues a GPU-side wait without blocking the CPU; native
            Metal already guarantees the required queue order.

        Raises:
            ValueError: Stream and event execution contexts differ.

        Examples:
            ```python
            from blanket import ImageGpu

            event = gpu.record_event()
            with ImageGpu.Stream("cuda", device=0) as stream:
                stream.wait_event(event)
                result = gpu.invert()
            ```

        """
        expected = f"cuda:{self.device}" if self.backend == "cuda" else "metal"
        if event.device != expected or (self.backend == "metal" and event.runtime != "native"):
            raise ValueError("stream and event must use the same execution context")
        if self._stream is not None:
            from ._gpu_cuda import cupy

            with cupy().cuda.Device(self.device):
                self._stream.wait_event(cast("CudaImage", event._resource).event)
        # Native images are already committed to the same ordered Metal queue.

    def synchronize(self) -> None:
        """
        Block the CPU until the stream's previously submitted work completes.

        Returns:
            None. Metal waits for its shared native queue; CUDA waits for this
            stream. Backend execution errors propagate.

        Examples:
            ```python
            from blanket import ImageGpu

            with ImageGpu.Stream("cuda", device=0) as stream:
                result = gpu.invert()
                stream.synchronize()
            ```

        """
        if self._stream is not None:
            from ._gpu_cuda import cupy

            with cupy().cuda.Device(self.device):
                self._stream.synchronize()
        else:
            from . import _blanket

            _blanket._gpu_synchronize()
