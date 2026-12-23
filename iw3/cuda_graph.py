import contextlib
import gc
import sys
from types import SimpleNamespace

import torch


def _map_tensors(out, fn):
    if torch.is_tensor(out):
        return fn(out)
    return {k: fn(v) for k, v in out.items() if torch.is_tensor(v)}


@contextlib.contextmanager
def _no_garbage_collection():
    # An old graph in a reference cycle, destroyed by the garbage collector during a capture, ruins the capture
    enabled = gc.isenabled()
    gc.collect()
    gc.disable()
    try:
        yield
    finally:
        if enabled:
            gc.enable()


class CudaGraphForward:
    """Replays a model's forward(x) as a CUDA graph once the input shape has settled.

    A ViT launches hundreds of small kernels per call. At batch size 1 the CPU cannot launch them as fast as
    the GPU runs them. A graph is recorded once and then launched with a single call. The output is identical.
    Intended for fixed-size realtime input. forward must not copy data between CPU and GPU.
    """

    STABLE_FRAMES = 10  # frames of the same shape before capturing; also warms up cuDNN
    MAX_GRAPHS = 2

    def __init__(self, forward):
        self.eager_forward = forward
        self.graphs = {}
        self.failed = False
        self.last_key = None
        self.stable_count = 0

    def _capture(self, x):
        static_x = x.clone()
        graph = torch.cuda.CUDAGraph()
        # thread_local: the screenshot thread may allocate CUDA memory during the capture.
        # cache_enabled=False: the graph must not reference weights cast by an outer autocast context.
        with (
            _no_garbage_collection(),
            torch.autocast(
                "cuda",
                enabled=torch.is_autocast_enabled("cuda"),
                dtype=torch.get_autocast_dtype("cuda"),
                cache_enabled=False,
            ),
            torch.cuda.graph(graph, capture_error_mode="thread_local"),
        ):
            out = self.eager_forward(static_x)
        return SimpleNamespace(graph=graph, x=static_x, out=out)

    def __call__(self, x):
        if self.failed or x.device.type != "cuda":
            return self.eager_forward(x)

        key = (tuple(x.shape), x.dtype, torch.is_autocast_enabled("cuda"), torch.get_autocast_dtype("cuda"))
        self.stable_count = self.stable_count + 1 if key == self.last_key else 1
        self.last_key = key
        entry = self.graphs.get(key)
        if entry is None:
            if self.stable_count <= self.STABLE_FRAMES:
                return self.eager_forward(x)
            if len(self.graphs) >= self.MAX_GRAPHS:
                torch.cuda.synchronize(x.device)
                self.graphs.pop(next(iter(self.graphs)))
            stream = torch.cuda.current_stream(x.device)
            try:
                entry = self._capture(x)
            except Exception as e:  # noqa: BLE001
                print(f"CUDA graph capture failed, using eager mode: {e!r}", file=sys.stderr)
                # If ending the capture failed, torch is still on the capture stream, and the CUDA error
                # is reported once more by the next kernel launch
                torch.cuda.set_stream(stream)
                with contextlib.suppress(Exception):
                    torch.zeros(1, device=x.device).add_(1)
                self.failed = True
                self.graphs.clear()
                return self.eager_forward(x)
            self.graphs[key] = entry

        entry.x.copy_(x)
        entry.graph.replay()
        # The next replay overwrites the graph's output buffers
        return _map_tensors(entry.out, torch.clone)
