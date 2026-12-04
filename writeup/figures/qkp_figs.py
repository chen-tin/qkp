"""Data loading and shared matplotlib style for the results-overview figure notebooks.

Every number comes from files already saved in the repository. Nothing is
re-simulated. The datasets match the ones behind the claude.ai dashboard
"QKP research results overview": most are produced by the dashboard builder
(writeup/artifact/build_results_dashboard.py); `memory()` and `cost()` are
computed here from the same inputs the dashboard used.

Run from the repository root with the project venv, e.g.
    .venv/bin/python writeup/figures/make_notebooks.py
"""
from __future__ import annotations

import contextlib
import csv
import importlib.util
import io
import json
import sys
import tempfile
from functools import lru_cache
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "results"
PNG = Path(__file__).resolve().parent / "png"
HEATMAP_RUN = R / "noise_heatmaps/e940f6fb63229b90/summary.json"
SWEEP_CSV = R / "lstm_size_sweep/full/9aab4963bc37dcea/size_comparison.csv"
NOMINAL = {"sigma_q": 0.2, "sigma_m": 0.05, "rho": 0.9}

# Validated reference palette (dataviz skill, references/palette.md), light mode.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
BLUE_RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
STATUS = {"good": "#0aac23", "warning": "#fbb315", "serious": "#f18a59", "critical": "#dc3c3d"}
MUTED = "#9c9c9c"
TEXT, TEXT2, GRID, AXIS, SURFACE = "#191919", "#666666", "#e6e6e6", "#bdbdbd", "#ffffff"
STATE_COLOR = {"Complete": STATUS["good"], "Partial": STATUS["warning"], "Inconclusive": STATUS["serious"],
               "Target not met": STATUS["critical"], "Design only": MUTED, "Unclassified": MUTED}


def style():
    """Recessive axes and grid, thin marks, text in text inks."""
    mpl.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight",
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "font.size": 9.5, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.labelcolor": TEXT2, "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7, "axes.axisbelow": True,
        "xtick.color": TEXT2, "ytick.color": TEXT2, "xtick.major.size": 3, "ytick.major.size": 3,
        "text.color": TEXT, "legend.frameon": False, "legend.fontsize": 8.5,
        "lines.linewidth": 2, "lines.markersize": 6,
        "axes.prop_cycle": mpl.cycler(color=SERIES),
    })


def save(fig, name):
    PNG.mkdir(parents=True, exist_ok=True)
    path = PNG / f"{name}.png"
    fig.savefig(path)
    print("saved", path.relative_to(ROOT))
    return path


def heat_cmap():
    """Single-hue sequential ramp (blue), light = low failure."""
    return mpl.colors.LinearSegmentedColormap.from_list("qkp_blue", BLUE_RAMP)


# ---------------------------------------------------------------- dashboard datasets
def _builder():
    p = ROOT / "writeup/artifact/build_results_dashboard.py"
    spec = importlib.util.spec_from_file_location("build_results_dashboard", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@lru_cache(maxsize=1)
def datasets():
    """Run the dashboard builder's dataset functions into a temp dir and load the rows."""
    b = _builder()
    out = {}
    with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
        t = Path(tmp)
        for fn in ("workstreams", "e_series", "heatmaps", "lstm", "statistical", "reproductions", "validation"):
            getattr(b, fn)(t)
        for f in t.glob("*.json"):
            out[f.stem] = json.loads(f.read_text())["rows"]
    return out


def load(name):
    if name == "memory":
        return memory()
    if name == "cost_pareto":
        return cost()
    return datasets()[name]


@lru_cache(maxsize=1)
def memory():
    """Numbers carried between rounds vs 50-round accuracy on the paired 61-cell grid.

    Bayes: grid-filter belief entries n_reg*n_e*n_x at the nominal cell, built by
    experiments.noise_heatmaps.make_decoder (an implementation discretisation,
    n_x=96, not a minimum). LSTM: 2*hidden*layers (h and c), read from the
    training spec in the heatmap config. Nearest lattice: 0.
    """
    sys.path.insert(0, str(ROOT))
    use, mpl.use = mpl.use, (lambda *a, **k: None)  # experiments.common forces Agg on import
    try:
        from experiments import noise_heatmaps as nh
    finally:
        mpl.use = use

    d = json.load(open(HEATMAP_RUN))
    cfg = d["config"]
    rounds, trials = cfg["rounds"], cfg["trials"]
    nom_key = next(k for k, c in d["cells"].items() if c["parameters"] == NOMINAL)
    rows = []
    for spec in cfg["decoders"]:
        k = spec["id"]
        if k == "no_correction":
            continue
        if spec["kind"] == "simple":
            state, family = 0, "Memoryless"
        elif spec["kind"] == "bayes":
            dec = nh.make_decoder(spec, NOMINAL, cfg["n_x"], "cpu")
            fs = dec.filters if hasattr(dec, "filters") else [dec.filter]
            state, family = sum(f.n_reg * f.n_e * f.n_x for f in fs), "Bayes filter"
        else:
            tr = spec["training"]
            state, family = 2 * tr["hidden"] * tr["layers"], "LSTM (main models)"
        ps = [c["models"][k]["counts"][rounds - 1] / trials for c in d["cells"].values()]
        nom = d["cells"][nom_key]["models"][k]["counts"][rounds - 1]
        rows.append({"id": k, "decoder": spec["name"], "family": family, "state_numbers": state,
                     "nominal_errors": nom, "trials": trials, "nominal_accuracy": 1 - nom / trials,
                     "grid_accuracy": 1 - sum(ps) / len(ps), "worst_accuracy": 1 - max(ps), "cells": len(ps)})
    for r in csv.DictReader(open(SWEEP_CSV)):
        h, l = int(r["hidden"]), int(r["layers"])
        rows.append({"id": f"sweep_{h}x{l}_s{r['seed']}", "decoder": f"LSTM sweep {h}x{l} seed {r['seed']}",
                     "family": "LSTM (size sweep)", "state_numbers": 2 * h * l,
                     "nominal_errors": int(r["nominal_errors"]), "trials": int(r["trials_per_cell"]),
                     "nominal_accuracy": 1 - float(r["nominal_probability"]),
                     "grid_accuracy": 1 - float(r["mean_probability_over_grid"]), "worst_accuracy": None, "cells": 61})
    return rows


@lru_cache(maxsize=1)
def cost():
    """GPU cost vs time-averaged error at the nominal point (results/benchmarks/cost_pareto.csv)."""
    f = lambda x: float(x) if x not in ("", None) else None
    return [{"decoder": r["decoder"], "mean_ler": f(r["mean_ler"]), "us_per_trial_round": f(r["us_per_trial_round"]),
             "peak_gpu_gb": f(r["peak_gpu_gb"]), "trials": int(r["trials"]), "rounds": int(r["rounds"])}
            for r in csv.DictReader(open(R / "benchmarks/cost_pareto.csv"))]


def cost_env():
    return json.load(open(R / "benchmarks/cost.json"))["env"]


def heatmap_cells():
    """Per-cell shot failure at round 50 for every decoder: {decoder_id: {cell_key: p}}, plus names and params."""
    d = json.load(open(HEATMAP_RUN))
    cfg = d["config"]
    rounds, trials = cfg["rounds"], cfg["trials"]
    names = {s["id"]: s["name"] for s in cfg["decoders"]}
    p = {i: {k: c["models"][i]["counts"][rounds - 1] / trials for k, c in d["cells"].items()} for i in names}
    params = {k: c["parameters"] for k, c in d["cells"].items()}
    return p, names, params, trials


def pareto(points, x, y, higher_better=True):
    """Points that no other point beats on both lower x and better y, ordered by x."""
    s = sorted(points, key=lambda d: (x(d), -y(d) if higher_better else y(d)))
    out, best = [], None
    for d in s:
        v = y(d)
        if best is None or (v > best if higher_better else v < best):
            best = v
            out.append(d)
    return out
