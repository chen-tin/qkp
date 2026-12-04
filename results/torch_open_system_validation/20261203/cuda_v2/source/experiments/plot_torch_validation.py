"""Matplotlib figures from immutable Torch validation evidence; no simulations.

python -m experiments.plot_torch_validation --root \
  results/torch_open_system_validation/20261130 --out \
  results/torch_open_system_validation/20261130/figures_v1
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
import numpy as np


BLUE = "#285F94"
TEAL = "#087F76"
ORANGE = "#B86115"
RED = "#B54044"
INK = "#223248"
LABELS = {"off": "No added noise", "loss": "Loss", "dephasing": "Dephasing",
          "combined": "Combined · NL", "bayes": "Combined · Bayes", "lstm": "Combined · LSTM",
          "all_switches": "All switches", "binned": "Binned resource", "width_schedule": "Width ramp"}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def emit(fig, out, name):
    fig.savefig(out / (name + ".png"), dpi=190, facecolor="white")
    fig.savefig(out / (name + ".svg"), facecolor="white")
    plt.close(fig)


def implementation(channels, ports, out):
    fig = plt.figure(figsize=(15, 5.7), layout="constrained")
    ax, bx = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1, 1.3]})
    etas, strengths = [.2, .79, .99, 1.], [0., .001, .17, .7]
    data = np.array([[next(r["trace_distance_mesolve"] for r in channels
                           if r.get("eta") == eta and r.get("dephasing_rate") == strength)
                      for strength in strengths] for eta in etas])
    # Color floors are display-only; every annotation retains the actual error.
    shown = np.maximum(data, 1e-17)
    im = ax.imshow(shown, cmap="Blues", norm=LogNorm(1e-17, 1e-13), aspect="auto")
    for i in range(4):
        for j in range(4):
            value = data[i, j]
            ax.text(j, i, "0" if value == 0 else f"{value:.1e}", ha="center", va="center",
                    color="white" if value > 2e-15 else INK, fontsize=10)
    ax.set_xticks(range(4), ["0", ".001", ".17", ".7"])
    ax.set_yticks(range(4), [".20", ".79", ".99", "1.00"])
    ax.set_xlabel(r"Integrated number dephasing $\gamma_\phi t$")
    ax.set_ylabel(r"Loss transmissivity $\eta$")
    ax.set_title("A   Torch channel density vs QuTiP", loc="left", fontweight="bold", pad=14)
    cb = fig.colorbar(im, ax=ax, shrink=.8, pad=.025)
    cb.set_label("Trace distance (lower is better)")
    ax.text(0, -.23, "16 density comparisons + 2 exact endpoint checks pass.\n"
            "Acceptance limit: 1e−9. No Monte Carlo intervals.\n"
            "Color floor: 1e−17; cell text shows actual values.", transform=ax.transAxes,
            va="top", fontsize=9, color=INK)
    names = [r["case"]["name"] for r in ports if r["cutoff"] == 48]
    x = np.arange(len(names))
    for n, color, offset in [(48, BLUE, -.10), (96, TEAL, .10)]:
        selected = [next(r for r in ports if r["cutoff"] == n and r["case"]["name"] == name)
                    for name in names]
        bx.scatter(x + offset, [max(r["errors"].values()) for r in selected], color=color,
                   marker="o", s=32, label=f"N={n}: recorded arrays", zorder=3)
        bx.scatter(x + offset, [r["max_aligned_ket_error"] for r in selected], edgecolors=color,
                   facecolors="white", marker="D", s=28, label=f"N={n}: conditional kets", zorder=3)
    bx.axhline(1e-8, color=RED, linestyle="--", linewidth=1.2)
    bx.text(.98, 1e-8, " acceptance limit 1e−8", transform=bx.get_yaxis_transform(),
            ha="right", va="bottom", color=RED, fontsize=9)
    bx.set_yscale("log")
    bx.set_ylim(5e-16, 4e-8)
    bx.set_xticks(x, [LABELS[name] for name in names], rotation=35, ha="right", fontsize=9)
    bx.set_ylabel("Absolute numerical discrepancy\n(arrays: native units; phase-aligned kets: L2 norm)")
    bx.set_title("B   Complete CPU–Torch trajectory agreement", loc="left", fontweight="bold", pad=14)
    bx.grid(axis="y", alpha=.18)
    bx.legend(loc="upper left", bbox_to_anchor=(0, .78), fontsize=8, frameon=False)
    bx.text(0, -.42, "18/18 cases pass · 24 trajectories/case · 3 cycles\n"
            "Every recorded shared array and cycle-boundary ket compared.\n"
            "Small-cutoff population gates fail: this panel tests the port.",
            transform=bx.transAxes, va="top", fontsize=9, color=INK)
    fig.suptitle("CPU component checks pass at the registered tolerances", fontsize=16, fontweight="bold")
    emit(fig, out, "01_implementation_checks")
    return {"channel_eta": etas, "channel_strength": strengths, "channel_trace_distance": data.tolist(),
            "port_cases": names, "port_comparisons": ports}


def cutoff(comparisons, out):
    fig, ax = plt.subplots(figsize=(11.8, 6.5), layout="constrained")
    y = np.arange(len(comparisons))
    ax.axvspan(-.01, .01, color="#E1EEE9", zorder=0)
    ax.axvline(0, color="#84918C", linewidth=.8)
    for cycle, offset, marker in [(1, -.14, "o"), (2, .14, "s")]:
        for j, row in enumerate(comparisons):
            mu = row["mean_high_minus_low"][cycle]
            lo, hi = row["simultaneous_interval"][cycle]
            color = TEAL if row["status"] == "equivalent" else ORANGE
            ax.errorbar(mu, y[j] + offset, xerr=np.array([[mu-lo], [hi-mu]]),
                        fmt=marker, color=color, alpha=.55 if cycle == 1 else 1., capsize=3,
                        markersize=5.5, linewidth=1.3 if cycle == 1 else 1.7, zorder=3)
    ax.set_yticks(y, [LABELS[r["case"]] for r in comparisons])
    ax.set_ylim(len(comparisons) - .45, -.6)
    ax.set_xlim(-.165, .255)
    for j, row in enumerate(comparisons):
        label = "Equivalent" if row["status"] == "equivalent" else "Inconclusive"
        ax.text(.251, j, label, ha="right", va="center", fontsize=9,
                color=TEAL if label == "Equivalent" else ORANGE,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5})
    ax.set_xlabel("Equal-cardinal mean logical fidelity: 5120 minus 4096 Fock levels")
    ax.set_title("Noisy cutoff convergence remains unresolved", loc="left", fontsize=17, fontweight="bold", pad=38)
    ax.text(0, 1.035, "Intervals must lie entirely within the shaded ±0.01 band to establish equivalence.",
            transform=ax.transAxes, fontsize=10.5, color=INK)
    ax.grid(axis="x", alpha=.15)
    ax.legend(handles=[Line2D([], [], color=INK, marker="o", alpha=.55, linestyle="", label="Cycle 1"),
                       Line2D([], [], color=INK, marker="s", linestyle="", label="Cycle 2")],
              loc="lower right", bbox_to_anchor=(1, -.22), ncol=2, frameon=False)
    fig.text(.02, -.055, "48 paired trajectories/case (8 per cardinal state) · Nominal 95% simultaneous Student-t intervals\n"
             "df=7; Bonferroni over 6 cases × 3 cycle samples. Initialization differences are at machine precision.\n"
             "Small-sample coverage is approximate. A wide interval containing zero does not establish agreement.",
             fontsize=9, color=INK)
    emit(fig, out, "02_cutoff_convergence")


def gates(observations, ports, out):
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.9), layout="constrained")
    ax, bx = axes
    gate_names = ["Mean boundary population", "Individual boundary population", "Ket normalization",
                  "Logical extraction trace", "Inverse-CDF residual"]
    observed = [max(r["stage_gates"]["max_mean_edge"] for r in observations),
                max(r["stage_gates"]["max_edge"] for r in observations),
                max(r["stage_gates"]["max_norm_error"] for r in observations),
                max(r["extraction_trace_error"] for r in observations),
                max(r["inverse_cdf_residual"] for r in observations)]
    limits = [1e-4, .01, 1e-7, 1e-7, 1e-10]
    ratios = np.array(observed) / limits
    ax.axvspan(1e-23, 1, color="#F2F8F4")
    ax.axvline(1, color=RED, linestyle="--", linewidth=1.2)
    ax.scatter(ratios, np.arange(5), color=TEAL, s=50, zorder=3)
    for i, (ratio, value, limit) in enumerate(zip(ratios, observed, limits)):
        ax.annotate(f" {value:.2g} / {limit:g}", (ratio, i), xytext=(5, 0),
                    textcoords="offset points", va="center", fontsize=8.5, color=INK)
    ax.set_xscale("log")
    ax.set_xlim(1e-23, 1e4)
    ax.set_ylim(4.6, -.65)
    ax.set_yticks(range(5), gate_names, fontsize=9)
    ax.set_xticks([1e-20, 1e-15, 1e-10, 1e-5, 1])
    ax.set_xlabel("Largest observed value / acceptance limit\n(below 1 passes; logarithmic scale)")
    ax.set_title("A   Large-cutoff numerical gates: 12/12 pass", loc="left", fontweight="bold", pad=14)
    ax.grid(axis="x", alpha=.15)
    groups = []
    for n in (48, 96):
        groups.append((f"{n}\n128-bit", BLUE,
                       [r["torch_stage_gates"]["max_norm_error"] for r in ports if r["cutoff"] == n]))
    for n in (4096, 5120):
        groups.append((f"{n}\n128-bit", TEAL,
                       [r["stage_gates"]["max_norm_error"] for r in observations if r["cutoff"] == n]))
    for n in (48, 96):
        groups.append((f"{n}\n64-bit", RED,
                       [r["complex64"]["stage_gates"]["max_norm_error"]
                        for r in ports if r["cutoff"] == n and "complex64" in r]))
    for i, (_, color, values) in enumerate(groups):
        # Deterministic horizontal offsets separate overlapping configuration markers.
        bx.scatter(i + np.linspace(-.17, .17, len(values)), values, s=28, color=color, alpha=.8, zorder=3)
    bx.axhline(1e-7, color=RED, linestyle="--", linewidth=1.2)
    bx.text(.015, 1e-7, " norm limit 1e−7", transform=bx.get_yaxis_transform(), va="bottom", fontsize=9, color=RED)
    bx.set_yscale("log")
    bx.set_ylim(3e-16, 4e-6)
    bx.set_xticks(range(len(groups)), [g[0] for g in groups], fontsize=9)
    bx.set_xlabel("Fock cutoff / complex storage precision")
    bx.set_ylabel(r"Maximum recorded $|\langle\psi|\psi\rangle - 1|$")
    bx.set_title("B   complex64 fails the default norm gate", loc="left", fontweight="bold", pad=14)
    bx.grid(axis="y", alpha=.15)
    fig.suptitle("Passing numerical safety gates does not prove noisy cutoff convergence", fontsize=15, fontweight="bold")
    fig.text(.015, -.055, "Panel A: maximum across all 12 large-cutoff cases and recorded primitive stages; labels show observed / limit.\n"
             "Panel B: one point per configuration. complex64 passes loose deviation diagnostics but fails the 1e−7 norm gate.\n"
             "The 48/96-level cases also fail population gates, so their backend agreement is not a physical-accuracy pass.",
             fontsize=9, color=INK)
    emit(fig, out, "03_numerical_gates")
    return {"gate_names": gate_names, "worst_observed": observed, "limits": limits,
            "observed_over_limit": ratios.tolist(),
            "norm_groups": [{"label": label, "values": values} for label, _, values in groups]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root, out = args.root.resolve(), args.out.resolve()
    inputs = {}
    datasets = {}
    for relative in ("core_v1/channel_checks.json", "core_v1/port_checks.json",
                     "cutoff_v1/cutoff_observations.json", "cutoff_v1/cutoff_comparisons.json"):
        folder, filename = relative.split("/")
        expected = json.loads((root / folder / "evidence_manifest.json").read_text())["sha256"][filename]
        assert sha(root / relative) == expected, relative
        inputs[relative] = expected
        datasets[filename] = json.loads((root / relative).read_text())
    channels, ports = datasets["channel_checks.json"], datasets["port_checks.json"]
    observations, comparisons = datasets["cutoff_observations.json"], datasets["cutoff_comparisons.json"]
    assert len(channels) == 18 and all(r["pass"] for r in channels)
    assert len(ports) == 18 and all(r["pass"] for r in ports)
    assert len(observations) == 12 and all(r["numerical_gates_pass"] for r in observations)
    assert [r["status"] for r in comparisons].count("equivalent") == 1
    assert [r["status"] for r in comparisons].count("inconclusive") == 5
    out.mkdir(parents=True, exist_ok=False)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.labelcolor": INK, "text.color": INK,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.bbox": "tight", "savefig.pad_inches": .16,
                         "svg.hashsalt": "qkp-torch-validation-20261130"})
    data = implementation(channels, ports, out)
    cutoff(comparisons, out)
    data.update(gates(observations, ports, out))
    data["cutoff_comparisons"] = comparisons
    write_json(out / "plot_data.json", data)
    (out / "README.md").write_text("""# Open-system validation figures

Generated with Matplotlib from the existing immutable `core_v1` and `cutoff_v1`
JSON results. No simulations, decoder training, or new statistical tests ran.
PNG files are for viewing; SVG files provide vector exports.

- [Implementation checks](01_implementation_checks.png): deterministic channel
  density errors against QuTiP and complete CPU–Torch array/ket discrepancies.
  These plots have no Monte Carlo confidence intervals.
- [Cutoff convergence](02_cutoff_convergence.png): cycles 1 and 2, high-minus-low
  cutoff mean fidelity with the original nominal simultaneous Student-t intervals.
  The ±.01 band, df=7 and Bonferroni over 18 samples are unchanged. Only the
  no-added-noise control establishes equivalence; five noisy cases remain
  inconclusive. Coverage is approximate at eight trajectories per cardinal state.
- [Numerical gates](03_numerical_gates.png): worst values relative to registered
  limits across 12 large-cutoff cases, plus normalization error by cutoff/dtype.
  Passing gates does not establish noisy cutoff convergence. complex64 violates
  the existing norm gate; small 48/96 bases fail population gates independently.

Methods, full configurations, seeds, units and caveats remain in the
[original report](../review_v1/report.md), [core manifest](../core_v1/manifest.json)
and [cutoff manifest](../cutoff_v1/manifest.json). The figures introduce no new
physical/hardware/decoder-superiority claims. `plot_data.json` contains plotted
values; `plot_manifest.json` records exact source/output hashes and software.

Reproduce in a fresh output directory:

```sh
.venv/bin/python -m experiments.plot_torch_validation --root results/torch_open_system_validation/20261130 --out results/torch_open_system_validation/20261130/figures_fresh
```
""")
    shutil.copy2(__file__, out / "plot_torch_validation.py")
    write_json(out / "plot_manifest.json", {"status": "complete", "matplotlib": matplotlib.__version__,
               "numpy": np.__version__, "input_sha256": inputs,
               "output_sha256": {str(p.relative_to(out)): sha(p) for p in sorted(out.iterdir()) if p.is_file()},
               "new_simulations": 0, "source_json_hash_checks": 4,
               "scope": "Visual rendering of existing observations and registered decisions; no new inference."})
    print(json.dumps({"out": str(out), "figures": 3, "formats": ["png", "svg"], "new_simulations": 0}))


if __name__ == "__main__":
    main()
