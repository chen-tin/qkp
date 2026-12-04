"""Calibration of the transmon jump channels against Sivak et al. 2023 Fig. S22.

Protocol (registered before the run): docs/transmon_jumps_2026-12-04.md,
section "Calibration".

Usage:
    python -m experiments.transmon_jump_calibration --out RUN_DIR [--smoke]
"""
import argparse
import json
import math
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time

import numpy as np
import torch

from experiments.cutoff_convergence_replay import save, sha, finite
from experiments.gpu_pool import run_parallel
from experiments.open_system_decoders import bayes_parameters, decoder_factory
from experiments.qutip_reference import CHECKPOINT
from quantum import torch_reference as tr
from quantum.continuous_ancilla import ContinuousAncilla
from quantum.quality import Gates, Physics, stage_gates
from quantum.qutip_reference import CARDINAL, L, Oscillator

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = "docs/transmon_jumps_2026-12-04.md"
T_BIG_US, T_CYCLE_US = .708, 9.848            # Sivak 2023 Table S3
CONVERSION = T_BIG_US / (2 * T_CYCLE_US)      # d gamma / d gamma_1 per unit slope
SIVAK_SENSITIVITY = {"Z": .17, "Y": .25}      # Sivak 2023 Fig. S22
SIVAK_RATE = {"X": T_CYCLE_US / 2200, "Y": T_CYCLE_US / 1360, "Z": T_CYCLE_US / 2200}  # main text
PREDICTED = {"X": CONVERSION, "Y": 2 * CONVERSION, "Z": CONVERSION}
ANCHOR = dict(loss_rate=.0163, dephasing_rate=.0039, gate_duration=.162, feedback_delay=.287)
SETTINGS = {
    "base": {},
    "flip_1.26e-3": {"ancilla_flip_probability": 1.26e-3},
    "flip_5e-3": {"ancilla_flip_probability": 5e-3},
    "flip_2e-2": {"ancilla_flip_probability": 2e-2},
    "misassign_1.1e-3": {"misassign_probability": 1.1e-3, "misassign_angle": .68},
    "misassign_1e-2": {"misassign_probability": 1e-2, "misassign_angle": .68},
}
DECODERS = ("nearest", "bayes_matched", "lstm_256x3_s0")


def clean(x):
    """Recursively make floats JSON-safe (non-finite values become strings)."""
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return finite(x)
    return x


def axis_labels(per_state):
    return np.repeat([a for _, _, a, _ in CARDINAL], per_state)


def decay_rates(fidelity, axes, rounds, index=None):
    """gamma_A per cycle from the axis-mean fidelity at cycle `rounds`."""
    out = {}
    for k, name in enumerate("XYZ"):
        sel = np.flatnonzero(axes == k)
        if index is not None:
            sel = sel[index[k]]
        f = fidelity[sel].mean(0)
        ratio = (2 * f[rounds] - 1) / (2 * f[0] - 1)
        out[name] = -math.log(ratio) / rounds if ratio > 0 else math.nan
    return out


def analyse(raws, config):
    rounds, per_state = config.get("gamma_cycle") or config["rounds"], config["per_state"]
    axes = axis_labels(per_state)
    rng = np.random.default_rng(config["seed"] + 1)
    n_axis = 2 * per_state
    boots = [[rng.integers(0, n_axis, n_axis) for _ in range(3)] for _ in range(config["bootstrap"])]
    summary = {}
    for dec in config["decoders"]:
        base = raws[(dec, "base")]["fidelity"]
        g0 = decay_rates(base, axes, rounds)
        g0_boot = [decay_rates(base, axes, rounds, b) for b in boots]
        rows = {}
        for name, setting in config["settings"].items():
            f = raws[(dec, name)]["fidelity"]
            g = decay_rates(f, axes, rounds)
            delta = {a: g[a] - g0[a] for a in "XYZ"}
            boot = [{a: decay_rates(f, axes, rounds, b)[a] - gb[a] for a in "XYZ"} for b, gb in zip(boots, g0_boot)]
            se = {a: float(np.nanstd([x[a] for x in boot], ddof=1)) for a in "XYZ"}
            p = setting.get("ancilla_flip_probability") or setting.get("misassign_probability") or 0.
            rows[name] = {"p": p, "gamma": {a: finite(v) for a, v in g.items()}, "_delta": delta,
                          "delta_gamma": {a: finite(v) for a, v in delta.items()}, "delta_gamma_se": se,
                          "cost_per_event": {a: finite(delta[a] / p) for a in "XYZ"} if p else None,
                          "_boot": boot}
        flips = [n for n in config["settings"] if n.startswith("flip")]
        ps = np.array([rows[n]["p"] for n in flips])
        def slope(values):
            return float(ps @ np.asarray(values) / (ps @ ps))
        fit = {}
        for a in "XYZ":
            s = slope([rows[n]["_delta"][a] for n in flips])
            sb = np.array([slope([rows[n]["_boot"][i][a] for n in flips]) for i in range(config["bootstrap"])])
            lo, hi = np.nanpercentile(sb, [2.5, 97.5])
            fit[a] = {"slope_per_round_probability": s, "slope_se": float(np.nanstd(sb, ddof=1)), "nonfinite_bootstrap": int(np.isnan(sb).sum()),
                      "slope_ci95": [float(lo), float(hi)],
                      "sensitivity_dgamma_dgamma1": s * CONVERSION,
                      "sensitivity_ci95": [float(lo) * CONVERSION, float(hi) * CONVERSION],
                      "predicted": PREDICTED[a]}
            if a in SIVAK_SENSITIVITY:
                ratio = s * CONVERSION / SIVAK_SENSITIVITY[a]
                fit[a].update(sivak=SIVAK_SENSITIVITY[a], ratio_to_sivak=ratio,
                              ratio_ci95=[float(lo) * CONVERSION / SIVAK_SENSITIVITY[a],
                                          float(hi) * CONVERSION / SIVAK_SENSITIVITY[a]])
        ratios = [fit[a]["ratio_to_sivak"] for a in SIVAK_SENSITIVITY]
        if not all(math.isfinite(r) for r in ratios):
            # The registered estimator is undefined (2F-1 <= 0 at the final cycle for some axis/setting).
            verdict = "undefined"
        else:
            verdict = "explains" if all(.5 <= r <= 2 for r in ratios) else "shortfall"
        for r in rows.values():
            r.pop("_boot"); r.pop("_delta")
        summary[dec] = {"rows": rows, "flip_fit": fit, "decision": verdict,
                        "base_vs_sivak": {a: {"model": rows["base"]["gamma"][a], "sivak": SIVAK_RATE[a]} for a in "XYZ"}}
    return summary


def _f(x, spec):
    try:
        return format(float(x), spec)
    except (TypeError, ValueError):
        return str(x)


def report(summary, config):
    lines = ["# Transmon jump calibration", "",
             f"Protocol: `{PROTOCOL}`. Smoke: {config['smoke']}. Cutoff {config['cutoff']}, "
             f"{config['per_state']} per state, {config['rounds']} cycles, seed {config['seed']}. "
             f"Decay estimator at cycle {config.get('gamma_cycle') or config['rounds']}.", ""]
    for dec, s in summary.items():
        lines += [f"## {dec}: {s['decision']}", "",
                  "| axis | slope g (per round prob.) | dγ/dγ1 model [95% CI] | predicted | Sivak | ratio [95% CI] |",
                  "|---|---|---|---|---|---|"]
        for a, f in s["flip_fit"].items():
            lo, hi = f["sensitivity_ci95"]
            sv = f.get("sivak", "")
            rr = (f"{_f(f['ratio_to_sivak'], '.2f')} [{_f(f['ratio_ci95'][0], '.2f')}, {_f(f['ratio_ci95'][1], '.2f')}]"
                  if sv != "" else "")
            lines.append(f"| {a} | {_f(f['slope_per_round_probability'], '.3f')} | {_f(f['sensitivity_dgamma_dgamma1'], '.4f')} "
                         f"[{_f(lo, '.4f')}, {_f(hi, '.4f')}] | {_f(f['predicted'], '.4f')} | {sv} | {rr} |")
        lines += ["", "| setting | p | Δγ_X | Δγ_Y | Δγ_Z (per cycle ± SE) |", "|---|---|---|---|---|"]
        for name, r in s["rows"].items():
            cells = [f"{_f(r['delta_gamma'][a], '.2e')} ± {_f(r['delta_gamma_se'][a], '.1e')}" for a in "XYZ"]
            lines.append(f"| {name} | {r['p']:g} | " + " | ".join(cells) + " |")
        b = s["base_vs_sivak"]
        lines += ["", "Base γ per cycle (model vs Sivak): " +
                  ", ".join(f"{a} {_f(b[a]['model'], '.2e')} vs {b[a]['sivak']:.2e}" for a in "XYZ"), ""]
    return "\n".join(lines) + "\n"


def freeze(out, config):
    paths = subprocess.check_output(["git", "ls-files", "-z", "--", "*.py"], cwd=ROOT).decode().split("\0")
    paths = sorted({p for p in paths if p and not p.startswith("results/")} |
                   {"experiments/transmon_jump_calibration.py", "quantum/transmon_jumps.py", PROTOCOL})
    hashes = {}
    for name in paths:
        dest = out / "source" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, dest)
        hashes[name] = sha(dest)
    dev = torch.cuda.get_device_properties(0) if torch.cuda.is_available() else None
    save(out / "manifest.json", {
        "config": config, "protocol": PROTOCOL, "protocol_sha256": hashes[PROTOCOL], "source_hashes": hashes,
        "checkpoint": {"path": str(CHECKPOINT.relative_to(ROOT)), "sha256": sha(CHECKPOINT)},
        "head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT).decode().strip(),
        "git_status": subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT).decode(),
        "command": [sys.executable, "-m", "experiments.transmon_jump_calibration", *sys.argv[1:]],
        "environment": {"python": sys.version, "platform": platform.platform(), "numpy": np.__version__,
                        "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
                        "device": dev.name if dev else "cpu", "dtype": "complex128"}})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--workers", type=int, default=1, help="concurrent cells on the one GPU (threads, shared operators)")
    ap.add_argument("--fast", action="store_true", help="skip basis changes for exactly-zero displacements")
    ap.add_argument("--analyse-only", action="store_true",
                    help="re-run only the registered analysis on an existing run's saved arrays and manifest")
    ap.add_argument("--gamma-cycle", type=int, help="with --analyse-only: estimator cycle (amendment); default the last")
    ap.add_argument("--analysis-out", help="with --analyse-only: write summary/report here instead of --out")
    args = ap.parse_args()
    out = Path(args.out)
    if args.analyse_only:
        config = json.loads((out / "manifest.json").read_text())["config"]
        if args.gamma_cycle:
            config["gamma_cycle"] = args.gamma_cycle
        dest = Path(args.analysis_out) if args.analysis_out else out
        dest.mkdir(parents=True, exist_ok=True)
        raws = {(d, n): {"fidelity": np.load(out / f"{d}_{n}.npz")["fidelity"]}
                for d in config["decoders"] for n in config["settings"]}
        summary = analyse(raws, config)
        runs = json.loads((out / "runs.json").read_text()) if (out / "runs.json").exists() else []
        for dec in summary:
            summary[dec]["all_gates_pass"] = all(r["gates_pass"] for r in runs if r["decoder"] == dec) if runs else None
        save(dest / "summary.json", clean(summary))
        (dest / "report.md").write_text(report(summary, config))
        print((dest / "report.md").read_text())
        return
    if out.exists():
        sys.exit(f"refusing to overwrite {out}")
    out.mkdir(parents=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    config = {"protocol": PROTOCOL, "smoke": args.smoke, "device": device, "delta": .30, "logical_bins": 192,
              "cutoff": 96 if args.smoke else 5120, "sigma_m_over_L": .10, "sigma_q_over_L": 0., "rho": 0.,
              "physics_anchor": ANCHOR, "settings": SETTINGS, "decoders": list(DECODERS),
              "seed": 261204001, "rounds": 3 if args.smoke else 24, "per_state": 4 if args.smoke else 64,
              "bootstrap": 200 if args.smoke else 2000, "workers": args.workers,
              "skip_zero_displacement": args.fast}
    freeze(out, config)
    torch.set_num_threads(min(16, 2 * args.workers))
    tick = time.monotonic()
    osc = Oscillator(config["cutoff"], config["delta"], logical_bins=config["logical_bins"])
    tosc = tr.TorchOscillator(osc, device)
    print(json.dumps({"setup_seconds": time.monotonic() - tick}), flush=True)
    sm = config["sigma_m_over_L"] * L
    params = (config["sigma_q_over_L"], config["sigma_m_over_L"], config["rho"])
    matched = bayes_parameters(ANCHOR["loss_rate"], ANCHOR["dephasing_rate"], 0., 0., sm, config["delta"])
    raws, runs, started = {}, [], {}
    factories = {dec: decoder_factory(dec, params, matched)[0] for dec in config["decoders"]}
    tasks = [(dec, name) for dec in config["decoders"] for name in config["settings"]]

    def work(task):
        started[task] = time.monotonic()
        dec, name = task
        return tr.simulate(tosc, ContinuousAncilla(sm), params, factories[dec], config["per_state"], config["rounds"],
                           config["seed"], physics=Physics(**ANCHOR, **config["settings"][name]),
                           skip_zero_displacement=config["skip_zero_displacement"])

    def done(i, task, raw):
        if isinstance(raw, Exception):
            raise raw
        dec, name = task
        gates = stage_gates(raw, Gates())
        keep = {k: raw[k] for k in ("fidelity", "edge", "energy", "corrections", "syndromes")}
        for k in ("ancilla_flip_kicks", "misassign_angles"):
            if k in raw:
                keep[k] = raw[k]
        np.savez_compressed(out / f"{dec}_{name}.npz", **keep)
        raws[task] = raw
        row = {"index": i, "decoder": dec, "setting": name, "seconds": time.monotonic() - started[task],
               "gates_pass": bool(gates["pass"]), "valid_through_cycle": gates.get("valid_through_cycle"),
               "max_edge": float(raw["max_edge_weight"]), "max_norm_error": float(raw["max_norm_error"]),
               "final_mean_fidelity": float(raw["fidelity"][:, -1].mean())}
        runs.append(row)
        print(json.dumps(row), flush=True)

    tick = time.monotonic()
    run_parallel(work, tasks, config["workers"], on_result=done)
    print(json.dumps({"cells_wall_seconds": time.monotonic() - tick, "workers": config["workers"]}), flush=True)
    runs.sort(key=lambda r: r["index"])
    summary = analyse(raws, config)
    for dec in summary:
        summary[dec]["all_gates_pass"] = all(r["gates_pass"] for r in runs if r["decoder"] == dec)
    save(out / "runs.json", runs)
    save(out / "summary.json", clean(summary))
    (out / "report.md").write_text(report(summary, config))
    print((out / "report.md").read_text())


if __name__ == "__main__":
    main()
