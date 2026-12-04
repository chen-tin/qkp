"""Figures for the 4 December 2026 results report.

Reads only committed results (and the per-cell npz arrays where present) and writes PNGs:
    python -m experiments.report_figures overview/figures   (normally run via experiments.build_overview)
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import experiments.transmon_jump_calibration as cal  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CUTOFF = ROOT / "results/cutoff_convergence_replay/20261203"
CALIB = ROOT / "results/transmon_jump_calibration/20261204/v1"
GRID = ROOT / "results/hardware_grid/20261204/v1"
BENCH = ROOT / "results/benchmark_workers/20261204/workers.json"

# Categorical slots (validated: lightness, chroma, CVD and normal-vision separation pass on white).
C = ["#257de0", "#f47230", "#00b894", "#f2a600"]
MUTED, CRIT, REF, INK, INK2, GRIDC = "#a3a3a3", "#ec4647", "#7a7a7a", "#191919", "#666666", "#e6e6e6"
DECODERS = ["nearest", "bayes_matched", "bayes_mismatched", "lstm_256x3_s0"]
DEC_NAME = {"nearest": "nearest lattice", "bayes_matched": "Bayes matched",
            "bayes_mismatched": "Bayes mismatched", "lstm_256x3_s0": "LSTM 256×3"}
SIVAK_GAMMA = 5.41e-3

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRIDC,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "axes.titlesize": 10, "axes.titleweight": "medium",
    "axes.titlecolor": INK, "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight",
})


def ref(ax, **kw):
    kw.setdefault("color", REF)
    kw.setdefault("lw", 1.2)
    kw.setdefault("ls", (0, (4, 3)))
    return kw


def fig_cutoff(out):
    reg = {r["cell"]: r for r in json.loads((CUTOFF / "study_v2/decisions.json").read_text())["cells"]}
    amd = json.loads((CUTOFF / "study_v2_amended/decisions.json").read_text())["cells"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.8))
    dev = np.array([r["N6144"]["mean_weight_deviation"] for r in amd])
    z = np.array([r["N6144"]["mean_weight_z"] for r in amd])
    flagged = np.array([reg[r["cell"]]["N6144"]["status"] == "support_violation" for r in amd])
    crit = amd[0]["critical"]
    a.scatter(dev[~flagged], z[~flagged], s=28, color=MUTED, edgecolor="white", lw=1, label="passed as registered", zorder=3)
    a.scatter(dev[flagged], z[flagged], s=28, color=CRIT, edgecolor="white", lw=1, label="flagged as registered", zorder=3)
    a.axhline(crit, **ref(a))
    a.axvline(1e-6, **ref(a))
    a.text(1e-6, 40, " amended tolerance 1e-6", color=INK2, va="center", fontsize=8)
    a.text(2e-13, crit * 1.12, f"registered critical z = {crit:.2f}", color=INK2, fontsize=8)
    a.set(xscale="log", yscale="log", xlim=(1e-13, 1e-4), ylim=(0.5, 60),
          xlabel="|mean replay weight − 1|  (6144 vs 5120 levels)", ylabel="|z|",
          title="Flags come from rounding-level weight offsets")
    a.legend(loc="lower right", fontsize=8)
    d = np.array([r["N6144"]["max_abs_mean_diff"] for r in amd])
    loss = [r["cell"].split("_deph-")[0].removeprefix("loss-") for r in amd]
    order = {"off": 0, "hw_sivak": 1, "stress": 2}
    y = np.array([order[l] for l in loss]) + np.random.default_rng(0).uniform(-0.18, 0.18, len(d))
    b.scatter(d, y, s=24, color=C[0], edgecolor="white", lw=1, zorder=3)
    b.axvline(0.01, **ref(b))
    b.text(0.01, 2.45, "equivalence band 0.01 ", color=INK2, ha="right", fontsize=8)
    b.set(xscale="log", xlim=(1e-13, 0.05), yticks=[0, 1, 2], yticklabels=["no loss", "Sivak loss", "stress loss"],
          ylim=(-0.5, 2.6), xlabel="largest |ΔF| over cycles 1–8", title="Fidelity differences are far inside the band")
    b.grid(axis="y", visible=False)
    fig.savefig(out / "cutoff_study.png")
    plt.close(fig)
    return {"max_dF": float(d.max()), "max_dev": float(dev.max()), "n_flagged": int(flagged.sum())}


def fig_calibration(out):
    axes_lab = cal.axis_labels(64)
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
    hw = {"X": 4.48e-3, "Y": 7.24e-3, "Z": 4.48e-3}
    t = np.arange(25)
    for ax, dec in zip(axs, cal.DECODERS):
        f = np.load(CALIB / f"{dec}_base.npz")["fidelity"]
        for k, a in enumerate("XYZ"):
            m = 2 * f[axes_lab == k].mean(0) - 1
            ax.plot(t, m, color=C[k], lw=2, label=a)
            ax.annotate(a, (24, m[-1]), xytext=(4, 0), textcoords="offset points", color=C[k], fontsize=8, va="center")
        ax.plot(t, np.exp(-hw["Z"] * t), **ref(ax), label="hardware (Sivak), X/Z")
        for c, lab in ((4, "cycle 4\n(amended)"), (24, "cycle 24\n(registered)")):
            ax.axvline(c, color=MUTED, lw=0.8)
            ax.text(c + (0.4 if c == 4 else -0.4), 0.72, lab, fontsize=7, color=INK2, ha="left" if c == 4 else "right")
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.set(title=DEC_NAME[dec], xlabel="cycle", xlim=(0, 26), ylim=(-0.2, 1.05), xticks=[0, 4, 8, 12, 16, 20, 24])
    axs[0].set_ylabel("logical signal 2F − 1")
    axs[0].legend(loc="lower left", fontsize=8)
    fig.suptitle("Sivak anchor, no added flips: the model loses its logical signal long before cycle 24", fontsize=10, color=INK, y=1.02)
    fig.savefig(out / "calibration_decay.png")
    plt.close(fig)


def fig_flips(out):
    s = json.loads((CALIB / "amended_gamma_cycle_4/summary.json").read_text())["nearest"]
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.4))
    p = np.linspace(0, 0.021, 2)
    res = {}
    for ax, a in zip(axs, "YZ"):
        rows = [r for n, r in s["rows"].items() if n == "base" or n.startswith("flip")]
        x = np.array([r["p"] for r in rows])
        y = np.array([float(r["delta_gamma"][a]) for r in rows])
        e = 1.96 * np.array([float(r["delta_gamma_se"][a]) for r in rows])
        fit = s["flip_fit"][a]
        ax.errorbar(x, y, yerr=e, fmt="o", color=C[0], ms=6, mec="white", mew=1, elinewidth=1.8, capsize=0, zorder=3, label="measured ±95%")
        ax.plot(p, fit["slope_per_round_probability"] * p, color=C[0], lw=2, label="fitted slope")
        ax.plot(p, fit["sivak"] / cal.CONVERSION * p, **ref(ax), label="Sivak's sensitivity")
        ax.plot(p, fit["predicted"] / cal.CONVERSION * p, color=MUTED, lw=2, label="registered prediction")
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.set(title=f"{a} axis: ratio to Sivak {fit['ratio_to_sivak']:.2f} [{fit['ratio_ci95'][0]:.2f}, {fit['ratio_ci95'][1]:.2f}]",
               xlabel="ancilla flip probability per round", ylabel="Δγ per cycle (cycle-4 estimator)")
        res[a] = fit
    axs[0].legend(fontsize=8, loc="upper left")
    fig.suptitle("Nearest lattice: flip response is about half of Sivak's (a shortfall)", fontsize=10, color=INK, y=1.02)
    fig.savefig(out / "calibration_flips.png")
    plt.close(fig)
    return res


def fig_grid(out):
    s = json.loads((GRID / "summary.json").read_text())
    conds = list(s["rows"])
    fig, ax = plt.subplots(figsize=(8, 0.32 * len(conds) + 1.2))
    off = np.linspace(-0.27, 0.27, 4)
    for j, dec in enumerate(DECODERS):
        g = [s["rows"][c][dec]["gamma"]["mean"] for c in conds]
        ax.scatter(g, np.arange(len(conds)) + off[j], s=22, color=C[j], edgecolor="white", lw=0.8, label=DEC_NAME[dec], zorder=3)
    ax.axvline(SIVAK_GAMMA, **ref(ax), label="Sivak hardware Γ")
    ax.set(xscale="log", yticks=np.arange(len(conds)), yticklabels=conds, ylim=(len(conds) - 0.5, -0.5),
           xlabel="mean decay per cycle γ̄ (cycle-4 estimator, log scale)",
           title="Hardware-anchored grid: γ̄ per condition and decoder")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", fontsize=8)
    fig.savefig(out / "grid_gamma.png")
    plt.close(fig)

    fig, axs = plt.subplots(1, 3, figsize=(11, 0.32 * len(conds) + 1.2), sharey=True)
    for ax, dec, col in zip(axs, DECODERS[1:], C[1:]):
        for i, c in enumerate(conds):
            r = s["comparisons"][f"{c}|{dec}"]
            lo, hi = r["ci95"]
            worse = r["verdict"] == "worse"
            ax.plot([lo, hi], [i, i], color=col, lw=1.8, alpha=1 if worse else 0.55)
            ax.scatter([r["delta_gamma_mean"]], [i], s=26, color=col if worse else "white", edgecolor=col, lw=1.5, zorder=3)
        ax.axvline(0, color=INK2, lw=0.9)
        n = sum(s["comparisons"][f"{c}|{dec}"]["verdict"] == "worse" for c in conds)
        ax.set(title=f"{DEC_NAME[dec]} − nearest  ({n}/{len(conds)} worse)", xlabel="Δγ̄ per cycle, 95% bootstrap CI")
        ax.grid(axis="y", visible=False)
    axs[0].set(yticks=np.arange(len(conds)), yticklabels=conds, ylim=(len(conds) - 0.5, -0.5))
    fig.suptitle("No decoder beats nearest lattice anywhere; filled = worse after Holm over 69 comparisons, hollow = no detected difference",
                 fontsize=10, color=INK, y=1.0)
    fig.savefig(out / "grid_vs_nearest.png")
    plt.close(fig)
    return s


def fig_bench(out):
    rows = json.loads(BENCH.read_text())[1:]
    ws = sorted({r["workers"] for r in rows})
    fig, ax = plt.subplots(figsize=(6, 3))
    w = 0.38
    for k, (fast, col, lab) in enumerate(((False, C[0], "fast path off"), (True, C[1], "fast path on"))):
        v = [next(r["cells_per_hour"] for r in rows if r["workers"] == n and r["fast"] == fast) for n in ws]
        xs = np.arange(len(ws)) + (k - 0.5) * w
        ax.bar(xs, v, width=w - 0.04, color=col, label=lab, zorder=3)
        for x, y in zip(xs, v):
            ax.text(x, y + 6, f"{y:.0f}", ha="center", fontsize=8, color=INK2)
    ax.set(xticks=np.arange(len(ws)), xticklabels=[f"{n} worker{'s' if n > 1 else ''}" for n in ws], ylim=(0, 620),
           ylabel="cells per hour (4-cycle cells)", title="One GPU is FP64-bound: threads add nothing, the fast path adds ~23%")
    ax.grid(axis="x", visible=False)
    ax.legend(fontsize=8, loc="lower right")
    fig.savefig(out / "throughput.png")
    plt.close(fig)


def main(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    print(json.dumps(fig_cutoff(out)))
    fig_calibration(out)
    fig_flips(out)
    fig_grid(out)
    fig_bench(out)
    print("written", sorted(p.name for p in out.glob("*.png")))


if __name__ == "__main__":
    main(sys.argv[1])
