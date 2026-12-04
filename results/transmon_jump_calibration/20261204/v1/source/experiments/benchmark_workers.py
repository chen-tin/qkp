"""Measure cell throughput on one GPU versus worker count (infrastructure only).

Usage: python -m experiments.benchmark_workers OUT.json [--cutoff 5120] [--workers 1 2 4 8]
Runs the same 8 cells (Sivak anchor, nearest/Bayes alternately, 4 cycles,
64 per state) at each worker count, with and without the zero-displacement
fast path, and records wall time. Not evidence about decoders.
"""
import argparse
import json
import time

import torch

from experiments import hardware_grid as hg
from experiments.gpu_pool import run_parallel
from quantum import torch_reference as tr
from quantum.qutip_reference import Oscillator


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--cutoff", type=int, default=5120)
    ap.add_argument("--workers", type=int, nargs="+", default=[1, 2, 4, 8])
    args = ap.parse_args()
    torch.set_num_threads(16)
    tick = time.monotonic()
    tosc = tr.TorchOscillator(Oscillator(args.cutoff, .30, logical_bins=192), "cuda")
    rows = [{"setup_seconds": time.monotonic() - tick, "cutoff": args.cutoff}]
    cond = hg.conditions()["sivak"]
    tasks = ["nearest", "bayes_matched"] * 4
    for fast in (False, True):
        config = {"delta": .30, "per_state": 64, "rounds": 4, "seed": 1, "skip_zero_displacement": fast}
        for k in args.workers:
            torch.cuda.synchronize();tick = time.monotonic()
            out = run_parallel(lambda d: hg.run_cell(tosc, cond, d, config), tasks, k)
            wall = time.monotonic() - tick
            errors = [repr(o) for o in out if isinstance(o, Exception)]
            row = {"workers": k, "fast": fast, "cells": len(tasks), "wall_seconds": wall,
                   "cells_per_hour": 3600 * len(tasks) / wall, "errors": errors,
                   "gpu_peak_bytes": torch.cuda.max_memory_allocated()}
            rows.append(row);print(json.dumps(row), flush=True)
            torch.cuda.reset_peak_memory_stats()
    json.dump(rows, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
