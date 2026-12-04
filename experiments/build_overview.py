"""Build overview/: consolidated tables, figures and a catalog of every visualization.

Reads committed results only. Original run directories are not touched (they
are immutable evidence); overview/ is a regenerable view of them.

    python -m experiments.build_overview
"""
import csv
import json
import subprocess
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from experiments import report_figures as rf  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "overview"
ABLATION = ROOT / "results/sivak_gap_ablation/20261204/v1/ablation.json"
VIS = (".png", ".svg", ".pdf", ".html", ".jpg")


def write_csv(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    return len(rows)


def tables(data):
    n = {}
    g = json.loads((rf.GRID / "summary.json").read_text())
    n["hardware_grid_gamma.csv"] = write_csv(
        data / "hardware_grid_gamma.csv", ["condition", "decoder", "gamma_X", "gamma_Y", "gamma_Z", "gamma_mean", "valid"],
        [[c, d, *(r["gamma"][a] for a in ("X", "Y", "Z", "mean")), r["valid"]]
         for c, decs in g["rows"].items() for d, r in decs.items()])
    n["hardware_grid_vs_nearest.csv"] = write_csv(
        data / "hardware_grid_vs_nearest.csv",
        ["condition", "decoder", "delta_gamma", "ci95_low", "ci95_high", "p_bootstrap", "holm_reject", "verdict"],
        [[r["condition"], r["decoder"], r["delta_gamma_mean"], *r["ci95"], r["p_bootstrap"], r["holm_reject"], r["verdict"]]
         for r in g["comparisons"].values()])
    reg = {r["cell"]: r for r in json.loads((rf.CUTOFF / "study_v2/decisions.json").read_text())["cells"]}
    amd = json.loads((rf.CUTOFF / "study_v2_amended/decisions.json").read_text())["cells"]
    n["cutoff_cells.csv"] = write_csv(
        data / "cutoff_cells.csv",
        ["cell", "target", "registered_status", "amended_status", "max_abs_mean_diff", "mean_weight_deviation", "mean_weight_z"],
        [[r["cell"], t, reg[r["cell"]][t]["status"], r[t]["status"], r[t]["max_abs_mean_diff"],
          r[t]["mean_weight_deviation"], r[t]["mean_weight_z"]] for r in amd for t in ("N4096", "N6144")])
    cal = json.loads((rf.CALIB / "amended_gamma_cycle_4/summary.json").read_text())
    rows = []
    for dec, s in cal.items():
        if isinstance(s, dict) and "flip_fit" in s:
            for a, f in s["flip_fit"].items():
                rows.append([dec, a, f["slope_per_round_probability"], *f["slope_ci95"], f["sensitivity_dgamma_dgamma1"],
                             *f["sensitivity_ci95"], f.get("ratio_to_sivak"), *f.get("ratio_ci95", (None, None))])
    n["calibration_flip_fit.csv"] = write_csv(
        data / "calibration_flip_fit.csv", ["decoder", "axis", "slope_per_round_probability", "slope_ci95_low",
                                            "slope_ci95_high", "sensitivity", "sensitivity_ci95_low", "sensitivity_ci95_high",
                                            "ratio_to_sivak", "ratio_ci95_low", "ratio_ci95_high"], rows)
    ab = json.loads(ABLATION.read_text())
    hw = ab["config"]["hardware_gamma"]
    n["sivak_gap_ablation.csv"] = write_csv(
        data / "sivak_gap_ablation.csv",
        ["cell", "delta", "sigma_m", "gamma_c1", "gamma_c4", "gamma_c8", "over_hardware_c4", "photons_c0", "photons_c4",
         "photons_c8", "max_edge", "numerically_valid"],
        [[k, v["delta"], v["sigma_m"], *(v["gamma"].get(str(t), {}).get("mean") for t in (1, 4, 8)),
          (v["gamma"]["4"]["mean"] / hw if isinstance(v["gamma"]["4"]["mean"], float) else None),
          v["mean_photons"][0], v["mean_photons"][4], v["mean_photons"][8], v["max_edge"], v["max_edge"] < .01]
         for k, v in ab["rows"].items()])
    b = json.loads(rf.BENCH.read_text())[1:]
    n["benchmark_workers.csv"] = write_csv(
        data / "benchmark_workers.csv", ["workers", "fast_path", "cells_per_hour"],
        [[r["workers"], r["fast"], r["cells_per_hour"]] for r in b])
    return n


def fig_ablation(out):
    ab = json.loads(ABLATION.read_text())
    hw = ab["config"]["hardware_gamma"]
    rows = {k: v for k, v in ab["rows"].items() if v["max_edge"] < .01}
    order = ["sivak", "no_loss", "no_jumps", "no_timing", "sivak_delta_0.34", "sivak_delta_0.25",
             "no_dephasing", "no_cavity", "only_sigma_m",
             "cooling_0.98", "cooling_0.95", "cooling_0.9", "cooling_0.8", "cooling_0.9_no_dephasing"]
    order = [k for k in order if k in rows]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1.1, 1]})
    ratio = [rows[k]["gamma"]["4"]["mean"] / hw for k in order]
    group = ["base" if k in ("sivak",) else "cool" if k.startswith("cooling") else
             "drop" if k in ("no_dephasing", "no_cavity", "only_sigma_m") else "same" for k in order]
    col = {"base": rf.C[0], "same": rf.MUTED, "drop": rf.C[2], "cool": rf.C[1]}
    y = np.arange(len(order))
    a.barh(y, ratio, color=[col[g] for g in group], height=.7, zorder=3)
    for yi, r in zip(y, ratio):
        a.text(r * 1.06, yi, f"{r:.1f}×", va="center", fontsize=8, color=rf.INK2)
    a.axvline(1, **rf.ref(a))
    a.set(xscale="log", xlim=(.8, 250), yticks=y, yticklabels=[k.replace("_", " ") for k in order],
          ylim=(len(order) - .5, -.5), xlabel="γ at cycle 4 ÷ hardware Γ (log scale; dashed = hardware)",
          title="Only removing dephasing closes most of the gap")
    a.grid(axis="y", visible=False)
    t = np.arange(len(rows["sivak"]["mean_photons"]))
    for k, c, lab, dy in (("sivak", rf.C[0], "Sivak anchor", 5), ("no_dephasing", rf.C[2], "no dephasing", -5),
                          ("cooling_0.9", rf.C[1], "passive cooling η=0.9", 0), ("cooling_0.8", rf.C[3], "passive cooling η=0.8", 0)):
        if k in rows:
            ph = rows[k]["mean_photons"]
            b.plot(t, ph, color=c, lw=2)
            b.annotate(lab, (t[-1], ph[-1]), xytext=(5, dy), textcoords="offset points", color=rf.INK2, fontsize=8, va="center")
    b.axhline(1 / (2 * .3 ** 2), **rf.ref(b))
    b.text(.1, 1 / (2 * .3 ** 2) + 2, "1/(2Δ²) ≈ 5.6, held fixed by hardware sBs", color=rf.INK2, fontsize=8)
    b.set(xlabel="cycle", ylabel="mean photon number", xlim=(0, t[-1] + 3.2), ylim=(0, 75),
          title="Photon number runs away in every valid cell")
    fig.suptitle("Sivak-anchor ablation (nearest lattice, 64 per state, exploratory)", fontsize=10, color=rf.INK, y=1.01)
    fig.savefig(out / "sivak_gap_ablation.png")
    plt.close(fig)


def catalog():
    files = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split("\n")
    groups = defaultdict(list)
    for f in files:
        if f.lower().endswith(VIS) and not f.startswith(("misc methods/", "overview/")):
            parts = f.split("/")
            deep = f.startswith(("results/", "writeup/", "reproductions/", "docs/")) and len(parts) > 2
            top = "/".join(parts[:2]) if deep else parts[0]
            groups[top].append(f)
    lines = ["# Catalog of visualizations", "",
             "Generated by `python -m experiments.build_overview`: every committed figure, report or HTML page outside "
             "`misc methods/` (paper workspaces) and `overview/` itself, grouped by location. Files stay where their study "
             "wrote them; this is the single list.", ""]
    total = 0
    for top in sorted(groups):
        fs = sorted(groups[top])
        total += len(fs)
        lines += [f"## `{top}` ({len(fs)})", ""]
        for f in fs:
            rel = "../" + f
            lines.append(f"- [{f[len(top) + 1:] or f}]({rel.replace(' ', '%20')})")
        lines.append("")
    lines.insert(4, f"{total} files in {len(groups)} locations.\n")
    (OUT / "catalog.md").write_text("\n".join(lines))
    return total


def main():
    figs, data = OUT / "figures", OUT / "tables"
    figs.mkdir(parents=True, exist_ok=True)
    data.mkdir(parents=True, exist_ok=True)
    rf.main(figs)
    fig_ablation(figs)
    print(json.dumps({"tables": tables(data), "catalog_files": catalog(),
                      "figures": sorted(p.name for p in figs.glob("*.png"))}, indent=1))


if __name__ == "__main__":
    main()
