"""Run independent trajectory cells concurrently on one GPU, in one process.

Workers are threads sharing one TorchOscillator (one host and device copy of
the operators), each issuing work on its own CUDA stream so that host-side
work of one cell (decoders, host random numbers, logging) overlaps device
work of another. Every cell builds its own random streams and decoders from
its arguments, so results do not depend on the number of workers; this is
checked by tests/test_gpu_pool.py.
"""
from concurrent.futures import ThreadPoolExecutor
import os
import threading

import torch

# Deterministic cuBLAS reductions regardless of stream interleaving.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def run_parallel(fn, items, workers, on_result=None):
    """Return [fn(item) for item in items], computed by `workers` threads.

    on_result(index, item, result_or_exception) is called as each finishes
    (from a worker thread, under a lock). Exceptions are returned, not raised,
    so one failed cell cannot abort the others.
    """
    if workers < 1:
        raise ValueError("workers must be >= 1")
    if torch.cuda.is_available():
        torch.cuda.synchronize()     # operators allocated on the default stream are ready
    lock, local = threading.Lock(), threading.local()

    def run(indexed):
        i, item = indexed
        if torch.cuda.is_available():
            if not hasattr(local, "stream"):
                local.stream = torch.cuda.Stream()
            ctx = torch.cuda.stream(local.stream)
        else:
            ctx = _Null()
        try:
            with ctx:
                out = fn(item)
            if torch.cuda.is_available():
                local.stream.synchronize()
        except Exception as e:      # noqa: BLE001 - reported per cell
            out = e
        if on_result is not None:
            with lock:
                on_result(i, item, out)
        return out

    if workers == 1:
        return [run(x) for x in enumerate(items)]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(run, enumerate(items)))


class _Null:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False
