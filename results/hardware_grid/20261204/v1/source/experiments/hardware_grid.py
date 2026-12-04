"""Hardware-anchored open-system decoder grid.

Protocol (registered before this runner): docs/hardware_anchored_grid_2026-12-04.md.

Usage:
    python -m experiments.hardware_grid --out RUN_DIR --smoke
    python -m experiments.hardware_grid --out RUN_DIR --preconditions PRECONDITIONS.json

A full run requires a preconditions file, written after reviewing P1 (cutoff
study) and P2 (jump calibration):
    {"cutoff_study": "<path to study result.json>", "cutoff_decision": "<text>",
     "calibration": "<path to calibration summary.json>", "calibration_decision": "explains|shortfall",
     "stark_factor": null | k, "amendment": null | "<path to the registered amendment>",
     "cutoff_amendment": null | "<path to a registered P1 amendment>",
     "gamma_cycle": null | t (decay estimator cycle; null = the last cycle, as registered)}
Every referenced file must exist; its sha256 is frozen in the manifest. The
condition `sivak_stark` is added only with both stark_factor and amendment.
"""
import argparse
import json
import math
import os
from pathlib import Path
import platform
import resource as rlimit
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback

import numpy as np
import torch

from experiments.cutoff_convergence_replay import finite, save, sha
from experiments.gpu_pool import run_parallel
from experiments.open_system_decoders import bayes_parameters, decoder_factory
from experiments.qutip_reference import CHECKPOINT
from quantum import torch_reference as tr
from quantum.continuous_ancilla import ContinuousAncilla
from quantum.quality import Gates, Physics, stage_gates
from quantum.qutip_reference import CARDINAL, L, Oscillator

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = "docs/hardware_anchored_grid_2026-12-04.md"
DECODERS = ("nearest", "bayes_matched", "bayes_mismatched", "lstm_256x3_s0")
SIVAK_GAMMA = 9.848 / 1820          # Sivak 2023 main text, Gamma_GKP = (1.82 ms)^-1, per 9.848 us cycle

# Each condition: physics (Physics fields) + noise (sigma_q/L, sigma_m/L, rho).
SIVAK = dict(physics=dict(loss_rate=.0163, dephasing_rate=.0039, gate_duration=.162, feedback_delay=.287,
                          ancilla_flip_probability=1.26e-3, misassign_probability=1.1e-3, misassign_angle=.68),
             noise=dict(sigma_q=0., sigma_m=.10, rho=0.))
ANCHORS = {
    "sivak": SIVAK,
    "sivak_nojump": dict(physics={**SIVAK["physics"], "ancilla_flip_probability": 0., "misassign_probability": 0.,
                                  "misassign_angle": 0.}, noise=SIVAK["noise"]),
    "brock": dict(physics=dict(loss_rate=.0222, dephasing_rate=.0050, gate_duration=.114, feedback_delay=.202,
                               ancilla_flip_probability=1.20e-3, misassign_probability=1.1e-3, misassign_angle=.68),
                  noise=SIVAK["noise"]),
    "campagne_ibarcq": dict(physics=dict(loss_rate=.020, dephasing_rate=.0019, gate_duration=.224, feedback_delay=.276,
                                         ancilla_flip_probability=1.1e-2, misassign_probability=0.,
                                         misassign_angle=0.),
                            noise=SIVAK["noise"]),
    "future": dict(physics={**SIVAK["physics"], "loss_rate": .0020, "dephasing_rate": .00026},
                   noise=SIVAK["noise"]),
}
SWEEPS = {
    "loss": ("physics", "loss_rate", (.001, .005, .03, .05)),
    "dephasing": ("physics", "dephasing_rate", (1e-4, .001, .01, .03)),
    "sigma_m": ("noise", "sigma_m", (.08, .136)),
    "flip": ("physics", "ancilla_flip_probability", (0., 5e-3, 1e-2)),
    "misassign": ("physics", "misassign_probability", (0., 5e-3)),
}
DISPLACEMENT_SWEEP = {"disp_white": dict(sigma_q=.02, rho=0.), "disp_drift": dict(sigma_q=.02, rho=.99)}


def conditions(stark_factor=None):
    out = {name: {"physics": dict(c["physics"]), "noise": dict(c["noise"])} for name, c in ANCHORS.items()}
    for axis, (block, key, levels) in SWEEPS.items():
        for v in levels:
            c = {"physics": dict(SIVAK["physics"]), "noise": dict(SIVAK["noise"])}
            c[block][key] = v
            if key == "misassign_probability" and not v:
                c["physics"]["misassign_angle"] = 0.
            out[f"sweep_{axis}_{v:g}"] = c
    for name, d in DISPLACEMENT_SWEEP.items():
        out[f"sweep_{name}"] = {"physics": dict(SIVAK["physics"]), "noise": {**SIVAK["noise"], **d}}
    if stark_factor is not None:
        c = {"physics": dict(SIVAK["physics"]), "noise": dict(SIVAK["noise"])}
        c["physics"]["ancilla_flip_probability"] = SIVAK["physics"]["ancilla_flip_probability"] * stark_factor
        out["sivak_stark"] = c
    return out


# ------------------------------------------------------------------ analysis

def state_groups(per_state):
    return [np.arange(k * per_state, (k + 1) * per_state) for k in range(6)]


def gammas(f0, f1, rounds):
    """f0, f1: (6,) per-state mean fidelity at cycle 0 and `rounds`. Returns gamma_X, gamma_Y, gamma_Z, mean."""
    out = []
    for k in range(3):
        sel = [i for i, c in enumerate(CARDINAL) if c[2] == k]
        a0, a1 = f0[..., sel].mean(-1), f1[..., sel].mean(-1)
        ratio = (2 * a1 - 1) / (2 * a0 - 1)
        with np.errstate(invalid="ignore", divide="ignore"):
            out.append(np.where(ratio > 0, -np.log(np.where(ratio > 0, ratio, 1.)) / rounds, np.nan))
    out = np.array(out)
    return np.concatenate([out, out.mean(0, keepdims=True)])


def per_state_means(fidelity, per_state, rounds, index=None):
    groups = state_groups(per_state)
    f0, f1 = [], []
    for k, g in enumerate(groups):
        sel = g if index is None else g[index[k]]
        f0.append(fidelity[sel, 0].mean(-1))
        f1.append(fidelity[sel, rounds].mean(-1))
    return np.stack(f0, -1), np.stack(f1, -1)


def bootstrap_index(per_state, n, seed):
    rng = np.random.default_rng(seed)
    return [rng.integers(0, per_state, (n, per_state)) for _ in range(6)]


def boot_gammas(fidelity, per_state, rounds, index):
    groups = state_groups(per_state)
    f0 = np.stack([fidelity[g, 0][index[k]].mean(-1) for k, g in enumerate(groups)], -1)        # (B, 6)
    f1 = np.stack([fidelity[g, rounds][index[k]].mean(-1) for k, g in enumerate(groups)], -1)
    return gammas(f0, f1, rounds)                                                                 # (4, B)


def holm(pvalues, m, alpha=.05):
    """Holm step-down over a fixed family size m; untested members count as non-rejections."""
    order = sorted(pvalues, key=lambda k: pvalues[k])
    reject, stopped = {}, False
    for i, key in enumerate(order):
        threshold = alpha / (m - i)
        if not stopped and pvalues[key] <= threshold:
            reject[key] = True
        else:
            stopped = True
            reject[key] = False
    return reject


def analyse(fids, valid, config):
    per_state, B = config["per_state"], config["bootstrap"]
    rounds = config.get("gamma_cycle") or config["rounds"]  # estimator cycle; registered default is the last
    index = bootstrap_index(per_state, B, config["seed"] + 17)
    rows, pvalues, comparisons = {}, {}, {}
    for cond in config["conditions"]:
        rows[cond] = {}
        boots = {}
        for dec in config["decoders"]:
            key = (cond, dec)
            if key not in fids:
                continue
            g = gammas(*per_state_means(fids[key], per_state, rounds), rounds)
            boots[dec] = boot_gammas(fids[key], per_state, rounds, index)
            rows[cond][dec] = {"gamma": dict(zip(("X", "Y", "Z", "mean"), map(finite, g))), "valid": valid[key]}
        if "nearest" not in boots:
            continue
        g_near = rows[cond]["nearest"]["gamma"]["mean"]
        for dec in config["decoders"]:
            if dec == "nearest" or dec not in boots:
                continue
            delta = rows[cond][dec]["gamma"]["mean"] - g_near if isinstance(g_near, float) else math.nan
            d = boots[dec][3] - boots["nearest"][3]
            d = d[np.isfinite(d)]
            lo, hi = (np.percentile(d, [2.5, 97.5]) if d.size else (math.nan, math.nan))
            p = min(1., 2 * min((d <= 0).mean(), (d >= 0).mean())) if d.size else 1.
            p = max(p, 1 / B)
            tested = valid[(cond, dec)] and valid[(cond, "nearest")] and d.size > 0
            comparisons[f"{cond}|{dec}"] = {"condition": cond, "decoder": dec, "delta_gamma_mean": finite(delta),
                                            "ci95": [finite(lo), finite(hi)], "p_bootstrap": p, "tested": tested,
                                            "nonfinite_bootstrap": int(B - d.size)}
            if tested:
                pvalues[f"{cond}|{dec}"] = p
    m = len(config["conditions"]) * (len(config["decoders"]) - 1)
    reject = holm(pvalues, m)
    for key, c in comparisons.items():
        r = reject.get(key, False)
        c["holm_reject"] = r
        c["verdict"] = ("excluded (gate failure)" if not c["tested"] else
                        ("better" if c["delta_gamma_mean"] < 0 else "worse") if r else "no detected difference")
    descriptive = {}
    if "sivak" in rows and "sivak_nojump" in rows:
        descriptive["jump_share_mean_gamma"] = {
            dec: finite(rows["sivak"][dec]["gamma"]["mean"] - rows["sivak_nojump"][dec]["gamma"]["mean"])
            for dec in config["decoders"] if dec in rows["sivak"] and dec in rows["sivak_nojump"]}
    if "sivak" in rows:
        descriptive["sivak_model_over_hardware"] = {
            dec: finite(rows["sivak"][dec]["gamma"]["mean"] / SIVAK_GAMMA) for dec in rows["sivak"]}
    return {"rows": rows, "comparisons": comparisons, "family_size": m, "descriptive": descriptive}


def report(summary, config):
    lines = ["# Hardware-anchored decoder grid", "",
             f"Protocol `{PROTOCOL}`. Smoke: {config['smoke']}. Cutoff {config['cutoff']}, {config['per_state']} per "
             f"state, {config['rounds']} cycles, seed {config['seed']}. Holm family size {summary['family_size']}.", "",
             "## Mean decay per cycle γ̄ (Bloch, axis mean)", "",
             "| condition | " + " | ".join(config["decoders"]) + " |", "|---|" + "---|" * len(config["decoders"])]
    for cond, row in summary["rows"].items():
        cells = []
        for dec in config["decoders"]:
            r = row.get(dec)
            cells.append("—" if r is None else (f"{r['gamma']['mean']:.3e}" if isinstance(r["gamma"]["mean"], float)
                                                else str(r["gamma"]["mean"])) + ("" if r["valid"] else " (gate fail)"))
        lines.append(f"| {cond} | " + " | ".join(cells) + " |")
    lines += ["", "## Decoder vs nearest (Δγ̄, paired bootstrap 95% CI, Holm)", "",
              "| condition | decoder | Δγ̄ | CI | p | verdict |", "|---|---|---|---|---|---|"]
    for c in summary["comparisons"].values():
        lines.append(f"| {c['condition']} | {c['decoder']} | {c['delta_gamma_mean']} | {c['ci95']} | "
                     f"{c['p_bootstrap']:.4g} | {c['verdict']} |")
    lines += ["", "## Descriptive (no decision)", "", "```", json.dumps(summary["descriptive"], indent=1), "```"]
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------ run

def freeze(out, config, preconditions):
    paths = subprocess.check_output(["git", "ls-files", "-z", "--", "*.py"], cwd=ROOT).decode().split("\0")
    paths = sorted({p for p in paths if p and not p.startswith("results/")} |
                   {"experiments/hardware_grid.py", PROTOCOL})
    hashes = {}
    for name in paths:
        dest = out / "source" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, dest)
        hashes[name] = sha(dest)
    dev = torch.cuda.get_device_properties(0)
    save(out / "manifest.json", {
        "config": config, "protocol": PROTOCOL, "protocol_sha256": hashes[PROTOCOL], "source_hashes": hashes,
        "preconditions": preconditions,
        "checkpoint": {"path": str(CHECKPOINT.relative_to(ROOT)), "sha256": sha(CHECKPOINT)},
        "head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT).decode().strip(),
        "git_status": subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT).decode(),
        "command": [sys.executable, "-m", "experiments.hardware_grid", *sys.argv[1:]],
        "environment": {"python": sys.version, "platform": platform.platform(), "numpy": np.__version__,
                        "torch": torch.__version__, "cuda_runtime": torch.version.cuda, "device": dev.name,
                        "device_memory_bytes": dev.total_memory, "dtype": "complex128"}})


def load_preconditions(path):
    pre = json.loads(Path(path).read_text())
    required = ("cutoff_study", "cutoff_decision", "calibration", "calibration_decision")
    missing = [k for k in required if not pre.get(k)]
    if missing:
        raise SystemExit(f"preconditions file lacks {missing}")
    files = {k: pre[k] for k in ("cutoff_study", "cutoff_amendment", "calibration", "amendment") if pre.get(k)}
    for k, p in files.items():
        if not Path(p).is_file():
            raise SystemExit(f"precondition file {k} not found: {p}")
    if (pre.get("stark_factor") is None) != (pre.get("amendment") is None):
        raise SystemExit("stark_factor and amendment must be given together")
    if pre.get("stark_factor") is not None and pre["calibration_decision"] != "shortfall":
        raise SystemExit("sivak_stark is allowed only after a 'shortfall' calibration decision")
    return {**pre, "sha256": {k: sha(p) for k, p in files.items()}}


def make_config(smoke, stark_factor, workers=1, fast=False, gamma_cycle=None):
    conds = conditions(stark_factor)
    if smoke:
        conds = {k: conds[k] for k in ("sivak", "campagne_ibarcq", "sweep_disp_drift", "sweep_misassign_0")}
    return {"protocol": PROTOCOL, "smoke": smoke, "delta": .30, "logical_bins": 192,
            "cutoff": 96 if smoke else 5120, "per_state": 3 if smoke else 64, "rounds": 3 if smoke else 24,
            "seed": 261205001, "bootstrap": 200 if smoke else 5000, "decoders": list(DECODERS),
            "conditions": conds, "workers": workers, "threads": min(16, 2 * workers),
            "skip_zero_displacement": fast, "gamma_cycle": gamma_cycle, "max_seconds": 4 * 3600, "max_sampled_rss_bytes": 9 * 1024 ** 3}


def run_cell(tosc, cond, dec, config):
    noise = cond["noise"]
    params = (noise["sigma_q"], noise["sigma_m"], noise["rho"])
    sm = noise["sigma_m"] * L
    ph = cond["physics"]
    matched = bayes_parameters(ph["loss_rate"], ph["dephasing_rate"], noise["sigma_q"] * L, noise["rho"], sm,
                               config["delta"])
    factory, _ = decoder_factory(dec, params, matched)
    return tr.simulate(tosc, ContinuousAncilla(sm), params, factory, config["per_state"], config["rounds"],
                       config["seed"], physics=Physics(**ph),
                       skip_zero_displacement=config.get("skip_zero_displacement", False))


def grid(out, config):
    tick = time.monotonic()
    osc = Oscillator(config["cutoff"], config["delta"], logical_bins=config["logical_bins"])
    tosc = tr.TorchOscillator(osc, "cuda")
    print(json.dumps({"setup_seconds": time.monotonic() - tick}), flush=True)
    fids, valid, runs = {}, {}, []
    tasks = [(name, dec) for name in config["conditions"] for dec in config["decoders"]]
    started = {}

    def work(task):
        started[task] = time.monotonic()
        return run_cell(tosc, config["conditions"][task[0]], task[1], config)

    def done(i, task, raw):
        name, dec = task
        row = {"index": i, "condition": name, "decoder": dec}
        if isinstance(raw, Exception):
            valid[task] = False
            row.update(ok=False, error="".join(traceback.format_exception(raw)))
        else:
            gates = stage_gates(raw, Gates())
            keep = {k: raw[k] for k in ("fidelity", "edge", "energy", "corrections", "syndromes")}
            for k in ("ancilla_flip_kicks", "misassign_angles"):
                if k in raw:
                    keep[k] = raw[k]
            np.savez_compressed(out / f"{name}__{dec}.npz", **keep)
            fids[task] = raw["fidelity"]
            valid[task] = bool(gates["pass"])
            row.update(ok=True, gates_pass=bool(gates["pass"]), max_edge=float(raw["max_edge_weight"]),
                       max_norm_error=float(raw["max_norm_error"]),
                       final_mean_fidelity=float(raw["fidelity"][:, -1].mean()))
        row["seconds"] = time.monotonic() - started[task]
        runs.append(row)
        print(json.dumps({k: v for k, v in row.items() if k != "error"}), flush=True)
        save(out / "runs.json", sorted(runs, key=lambda r: r["index"]))

    tick = time.monotonic()
    run_parallel(work, tasks, config["workers"], on_result=done)
    print(json.dumps({"cells_wall_seconds": time.monotonic() - tick, "workers": config["workers"]}), flush=True)
    runs.sort(key=lambda r: r["index"])
    summary = analyse(fids, valid, config)
    save(out / "summary.json", summary)
    (out / "report.md").write_text(report(summary, config))
    return {"cells": len(runs), "failed_runs": sum(not r["ok"] for r in runs),
            "gate_failures": sum(r.get("ok") and not r["gates_pass"] for r in runs),
            "holm_rejections": sum(c["holm_reject"] for c in summary["comparisons"].values())}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true", help="tiny code-path check; never evidence")
    ap.add_argument("--preconditions", type=Path, help="required for a full run (see module docstring)")
    ap.add_argument("--workers", type=int, default=1, help="concurrent cells on the one GPU (threads, shared operators)")
    ap.add_argument("--fast", action="store_true", help="skip basis changes for exactly-zero displacements (rounding-level change)")
    args = ap.parse_args()
    if not torch.cuda.is_available():
        ap.error("CUDA is required")
    if not args.smoke and args.preconditions is None:
        ap.error("a full run requires --preconditions (protocol P1-P3)")
    pre = load_preconditions(args.preconditions) if args.preconditions else None
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    config = make_config(args.smoke, pre.get("stark_factor") if pre else None, args.workers, args.fast,
                         pre.get("gamma_cycle") if pre else None)
    freeze(out, config, pre)
    save(out / "status.json", {"status": "running", "pid": os.getpid()})
    print("RUN " + str(out), flush=True)
    start, stop = time.monotonic(), threading.Event()
    memory = {"max_sampled_rss_bytes": 0, "interruption_reason": None}

    def watchdog():
        while not stop.wait(.5):
            try:
                rss = int(subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())])) * 1024
            except (ValueError, subprocess.CalledProcessError):
                continue
            memory["max_sampled_rss_bytes"] = max(memory["max_sampled_rss_bytes"], rss)
            reason = ("sampled RSS limit" if rss > config["max_sampled_rss_bytes"] else
                      "deadline" if time.monotonic() - start > config["max_seconds"] else None)
            if reason:
                memory["interruption_reason"] = reason
                os.kill(os.getpid(), signal.SIGINT)
                return
    threading.Thread(target=watchdog, daemon=True).start()
    status, summary = "complete", {}
    try:
        torch.set_num_threads(config["threads"])
        summary = grid(out, config)
    except BaseException:
        status = "interrupted" if isinstance(sys.exception(), KeyboardInterrupt) else "failed"
        summary["error"] = traceback.format_exc()
        print(summary["error"], file=sys.stderr, flush=True)
    finally:
        stop.set()
    result = {"status": status, "smoke": args.smoke, "seconds": time.monotonic() - start,
              "process_peak_rss_bytes": rlimit.getrusage(rlimit.RUSAGE_SELF).ru_maxrss * 1024, **memory,
              "summary": summary,
              "scope": "SMOKE: code-path check only, not evidence" if args.smoke else
                       "effective lumped model (Steane/homodyne + sBs-derived jumps); not a hardware prediction"}
    save(out / "result.json", result)
    save(out / "status.json", {"status": status, "pid": os.getpid()})
    save(out / "evidence_manifest.json", {"sha256": {str(p.relative_to(out)): sha(p) for p in sorted(out.rglob("*"))
                                                     if p.is_file() and p.name != "evidence_manifest.json"}})
    print(json.dumps({k: result[k] for k in ("status", "seconds", "summary")}), flush=True)
    if status != "complete":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
