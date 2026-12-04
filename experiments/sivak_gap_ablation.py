"""Diagnose the model-vs-hardware decay gap at the Sivak anchor by ablation.

Exploratory (not registered). Each cell is the `sivak` anchor of
experiments/hardware_grid.py with one ingredient removed or changed,
decoded by nearest lattice, at the grid's cutoff, seed and budget.
gamma is read at cycles 1, 2, 4 and 8.

    python -m experiments.sivak_gap_ablation OUT_DIR [--rounds 8] [--per-state 64]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from experiments.cutoff_convergence_replay import finite, save
from experiments.hardware_grid import SIVAK, SIVAK_GAMMA, gammas, per_state_means
from experiments.open_system_decoders import decoder_factory
from quantum import torch_reference as tr
from quantum.continuous_ancilla import ContinuousAncilla
from quantum.quality import Physics
from quantum.qutip_reference import L, Oscillator

NOJUMP = dict(ancilla_flip_probability=0., misassign_probability=0., misassign_angle=0.)
NOCAV = dict(loss_rate=0., dephasing_rate=0.)
NOTIME = dict(gate_duration=0., feedback_delay=0.)
SMALL_M = .01


def _num(x):
    return x if isinstance(x, float) else float("nan")


def cells():
    base = SIVAK["physics"]
    out = {}

    def add(name, delta=.30, sigma_m=SIVAK["noise"]["sigma_m"], **ph):
        out[name] = dict(delta=delta, sigma_m=sigma_m, physics={**base, **ph})

    add("sivak")
    add("no_loss", loss_rate=0.)
    add("no_dephasing", dephasing_rate=0.)
    add("no_cavity", **NOCAV)
    add("no_jumps", **NOJUMP)
    add("no_timing", **NOTIME)
    add("sigma_m_small", sigma_m=SMALL_M)
    add("only_sigma_m", **NOCAV, **NOJUMP, **NOTIME)
    add("only_cavity", sigma_m=SMALL_M, **NOJUMP)
    add("floor", sigma_m=SMALL_M, **NOCAV, **NOJUMP, **NOTIME)
    add("sivak_delta_0.34", delta=.34)
    add("floor_delta_0.34", delta=.34, sigma_m=SMALL_M, **NOCAV, **NOJUMP, **NOTIME)
    add("sivak_delta_0.25", delta=.25)
    add("floor_delta_0.25", delta=.25, sigma_m=SMALL_M, **NOCAV, **NOJUMP, **NOTIME)
    # Energy control: the lumped model has no envelope stabilization; the only
    # bound available is the passive-cooling stage (a pure-loss channel of
    # transmissivity eta applied once per cycle).
    for eta in (.98, .95, .90, .80):
        add(f"cooling_{eta:g}", cooling_transmissivity=eta)
    add("cooling_0.9_no_dephasing", cooling_transmissivity=.90, dephasing_rate=0.)
    return out


def run(out, rounds, per_state, cutoff, seed, only=None):
    oscs, rows = {}, {}
    todo = cells()
    if only:
        todo = {k: v for k, v in todo.items() if k in only}
    for name, c in todo.items():
        tick = time.monotonic()
        if c["delta"] not in oscs:
            oscs[c["delta"]] = tr.TorchOscillator(Oscillator(cutoff, c["delta"], logical_bins=192), "cuda")
        sm = c["sigma_m"] * L
        params = (0., c["sigma_m"], 0.)
        factory, _ = decoder_factory("nearest", params, None)
        raw = tr.simulate(oscs[c["delta"]], ContinuousAncilla(sm), params, factory, per_state, rounds, seed,
                          physics=Physics(**c["physics"]), skip_zero_displacement=True)
        f = raw["fidelity"]
        signal = {}
        for t in (1, 2, 4, 8):
            if t > rounds:
                continue
            f0, f1 = per_state_means(f, per_state, t)
            g = gammas(f0, f1, t)
            signal[t] = {a: finite(float(x)) for a, x in zip(("X", "Y", "Z", "mean"), g)}
        f0, _ = per_state_means(f, per_state, 1)
        rows[name] = {**c, "gamma": signal, "initial_signal": float(2 * f0.mean() - 1),
                      "over_hardware_c4": finite(_num(signal.get(4, {}).get("mean")) / SIVAK_GAMMA),
                      "max_edge": float(raw["max_edge_weight"]),
                      "mean_photons": [float(x) for x in raw["energy"].mean(0)], "seconds": time.monotonic() - tick}
        print(json.dumps({"cell": name, "gamma_c4": signal.get(4, {}).get("mean"),
                          "gamma_c1": signal[1]["mean"], "x_hw": rows[name]["over_hardware_c4"],
                          "edge": rows[name]["max_edge"], "s": round(rows[name]["seconds"], 1)}), flush=True)
        save(out / "ablation.json", {"config": dict(rounds=rounds, per_state=per_state, cutoff=cutoff, seed=seed,
                                                     decoder="nearest", hardware_gamma=SIVAK_GAMMA),
                                     "rows": rows})
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--per-state", type=int, default=64)
    ap.add_argument("--cutoff", type=int, default=5120)
    ap.add_argument("--seed", type=int, default=261205001)
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    if not torch.cuda.is_available():
        ap.error("CUDA is required")
    a.out.mkdir(parents=True, exist_ok=True)
    run(a.out, a.rounds, a.per_state, a.cutoff, a.seed, a.only)


if __name__ == "__main__":
    main()
