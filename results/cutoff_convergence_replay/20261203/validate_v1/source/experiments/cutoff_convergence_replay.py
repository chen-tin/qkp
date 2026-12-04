"""Noisy Fock-cutoff convergence by record replay and likelihood reweighting.

Registered protocol: docs/cutoff_convergence_replay_2026-12-03.md.

Independent sampling at two cutoffs decorrelates trajectories under noise, so
paired differences are O(1) per trajectory. Here each trajectory is sampled
once at the reference cutoff; its latent measurement outcomes and loss counts
are then replayed at the other cutoffs. With w the likelihood ratio of the
record (target over reference), E_target[F] = E_reference[w F_target], and
w F_target - F_reference has small variance when truncation error is small.

Phases:
  validate  replay exactness (self-replay) and the reweighting identity
  study     the 14-condition x 4-decoder grid, reference 5120, targets 4096/6144
Outputs are immutable; completion never implies convergence.

  python -m experiments.cutoff_convergence_replay --phase validate --out DIR
  python -m experiments.cutoff_convergence_replay --phase study --out DIR [--smoke]
"""
import argparse
import gc
import hashlib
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

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_key, "2")

import numpy as np
from scipy.stats import t as student_t
import torch

from experiments.open_system_decoders import (CONDITIONS, DECODERS, DEPHASING, DISPLACEMENT, LOSS,
                                              bayes_parameters, condition_name, decoder_factory)
from experiments.qutip_reference import CHECKPOINT
from quantum import torch_reference as tr
from quantum.continuous_ancilla import ContinuousAncilla
from quantum.quality import Gates, Physics, stage_gates
from quantum.qutip_reference import L, Oscillator

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = "docs/cutoff_convergence_replay_2026-12-03.md"
SHARED = ("fidelity", "energy", "edge", "syndromes", "corrections", "outcomes", "reported_outcomes",
          "log_outcome_density", "loss_log_probability", "environment_loss_counts",
          "stage_energy", "stage_edge", "stage_norm_error")
BAND = .01


def save(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def finite(x):
    """JSON-safe float (inf/nan become strings)."""
    x = float(x)
    return x if math.isfinite(x) else str(x)


# ---------------------------------------------------------------- weights

def cycle_log_weights(target, reference, rounds):
    """log w(t) for t=0..rounds: log-likelihood ratio of events in cycles < t."""
    meas = (target["log_outcome_density"] - reference["log_outcome_density"]).sum(0)  # (b, rounds)
    lt, lr = np.asarray(target["loss_log_probability"]), np.asarray(reference["loss_log_probability"])
    stages = lt.shape[0]
    if stages % rounds:
        raise ValueError("Loss stages are not a whole number per cycle")
    loss = (lt - lr).reshape(rounds, stages // rounds, -1).sum(1).T  # (b, rounds)
    per_cycle = meas + loss
    return np.concatenate([np.zeros((per_cycle.shape[0], 1)), np.cumsum(per_cycle, 1)], 1)


def stratified(values, per_state):
    """Mean and stratified SE per column over six equal cardinal-state strata."""
    strata = values.reshape(6, per_state, *values.shape[1:])
    return strata.mean((0, 1)), np.sqrt(strata.var(axis=1, ddof=1).sum(0) / per_state) / 6


# ---------------------------------------------------------------- validate

def validate(out, config):
    rows = []
    # V1: self-replay reproduces the sampled run exactly.
    ph_all = dict(loss_rate=.1, dephasing_rate=.01, gate_duration=.1, feedback_delay=.05,
                  detector_efficiency=.9, detector_std=.03, coupling=.8, feedback_gain=.95,
                  control_rotation=.02, cooling_transmissivity=.97)
    v1 = [("combined_nearest", dict(loss_rate=.1, dephasing_rate=.01), "nearest", 96),
          ("combined_bayes_matched", dict(loss_rate=.1, dephasing_rate=.01), "bayes_matched", 96),
          ("combined_lstm", dict(loss_rate=.1, dephasing_rate=.01), "lstm_256x3_s0", 96),
          ("all_switches_nearest", ph_all, "nearest", 96)]
    for device in ("cpu", "cuda"):
        cases = v1 + ([("combined_nearest_N5120", dict(loss_rate=.1, dephasing_rate=.01), "nearest", 5120)]
                      if device == "cuda" and not config["smoke"] else [])
        for name, physics, dec, n in cases:
            tick = time.monotonic()
            try:
                tosc = tr.TorchOscillator(Oscillator(n, .30, logical_bins=192 if n > 1000 else 96), device)
                params, sm = (.05, .05, .9), .05 * L
                matched = bayes_parameters(physics["loss_rate"], physics["dephasing_rate"], .05 * L, .9, sm)
                factory, _ = decoder_factory(dec, params, matched)
                ph = Physics(**physics)
                ps = config["v1_per_state"]
                a = tr.simulate(tosc, ContinuousAncilla(sm), params, factory, ps, 3, 261203100, physics=ph)
                r = tr.simulate(tosc, ContinuousAncilla(sm), params, factory, ps, 3, 261203100, physics=ph, replay=a)
                errors = {k: float(np.abs(np.asarray(a[k]) - np.asarray(r[k])).max()) for k in SHARED}
                logw = float(np.abs(cycle_log_weights(r, a, 3)).max())
                row = {"name": f"V1_{device}_{name}", "check": "self_replay", "device": device, "cutoff": n,
                       "errors": errors, "max_array_error": max(errors.values()), "max_abs_log_weight": logw,
                       "pass": bool(max(errors.values()) <= 1e-12 and logw <= 1e-10)}
                del tosc
            except Exception:
                row = {"name": f"V1_{device}_{name}", "check": "self_replay", "pass": False,
                       "error": traceback.format_exc()}
            row["seconds"] = time.monotonic() - tick
            rows.append(row)
            save(out / "validate_checks.json", rows)
            print(json.dumps({k: row.get(k) for k in ("name", "pass", "max_array_error", "max_abs_log_weight", "error")}),
                  flush=True)
            gc.collect(); torch.cuda.empty_cache()

    # V2: reweighting identity at a fixed cutoff, changed physics.
    tosc = tr.TorchOscillator(Oscillator(96, .30, logical_bins=96), "cuda")
    params, ps, rounds = (.05, .05, .9), config["v2_per_state"], 3
    v2 = [("loss_0.10_to_0.13", (dict(loss_rate=.10), .05), (dict(loss_rate=.13), .05)),
          ("sigma_m_0.05_to_0.06", (dict(loss_rate=.10), .05), (dict(loss_rate=.10), .06)),
          ("loss_sigma_dephasing", (dict(loss_rate=.10, dephasing_rate=.01), .05),
           (dict(loss_rate=.12, dephasing_rate=.01), .058))]
    multiplicity = len(v2) * (rounds + 1)  # rounds cycles plus the mean-weight test
    critical = float(student_t.ppf(1 - .05 / (2 * multiplicity), 6 * ps - 6))
    for name, (ph0, sm0), (ph1, sm1) in v2:
        tick = time.monotonic()
        try:
            a = tr.simulate(tosc, ContinuousAncilla(sm0 * L), params, "nearest", ps, rounds, 261203200,
                            physics=Physics(**ph0))
            r = tr.simulate(tosc, ContinuousAncilla(sm1 * L), params, "nearest", ps, rounds, 261203200,
                            physics=Physics(**ph1), replay=a)
            d = tr.simulate(tosc, ContinuousAncilla(sm1 * L), params, "nearest", ps, rounds, 261203300,
                            physics=Physics(**ph1))
            w = np.exp(cycle_log_weights(r, a, rounds))
            est, se = stratified(w * r["fidelity"], ps)
            direct, dse = stratified(d["fidelity"], ps)
            naive, nse = stratified(r["fidelity"], ps)
            z = (est - direct) / np.hypot(se, dse)
            zn = (naive - direct) / np.hypot(nse, dse)
            wm, wse = stratified(w[:, -1:], ps)
            zw = float((wm[0] - 1) / wse[0])
            ess = float(w[:, -1].sum() ** 2 / (w[:, -1] ** 2).sum())
            row = {"name": f"V2_{name}", "check": "reweighting_identity", "cutoff": 96, "per_state": ps,
                   "rounds": rounds, "reference": {"physics": ph0, "sigma_m_over_L": sm0},
                   "target": {"physics": ph1, "sigma_m_over_L": sm1},
                   "reweighted": est.tolist(), "reweighted_se": se.tolist(), "direct": direct.tolist(),
                   "direct_se": dse.tolist(), "z": z[1:].tolist(), "unweighted_z_power_check": zn[1:].tolist(),
                   "mean_weight": float(wm[0]), "mean_weight_se": float(wse[0]), "mean_weight_z": zw,
                   "ess_final": ess, "critical": critical, "multiplicity": multiplicity,
                   "pass": bool(np.all(np.abs(z[1:]) <= critical) and abs(zw) <= critical)}
        except Exception:
            row = {"name": f"V2_{name}", "check": "reweighting_identity", "pass": False, "error": traceback.format_exc()}
        row["seconds"] = time.monotonic() - tick
        rows.append(row)
        save(out / "validate_checks.json", rows)
        print(json.dumps({k: row.get(k) for k in ("name", "pass", "z", "mean_weight_z", "unweighted_z_power_check",
                                                  "error")}), flush=True)
    return rows


# ---------------------------------------------------------------- study

def cells(config):
    out = []
    for loss, deph in config["conditions"]:
        for disp in config["displacement"]:
            for dec in config["decoders"]:
                out.append((loss, deph, disp, dec))
    return out


def run_cell(tosc, cell, config, replay=None):
    loss, deph, disp, dec = cell
    sq, rho = DISPLACEMENT[disp]
    sm = config["sigma_m_over_L"] * L
    params = (sq, config["sigma_m_over_L"], rho)
    physics = Physics(loss_rate=LOSS[loss], dephasing_rate=DEPHASING[deph])
    matched = bayes_parameters(LOSS[loss], DEPHASING[deph], sq * L, rho, sm, config["delta"])
    factory, _ = decoder_factory(dec, params, matched)
    return tr.simulate(tosc, ContinuousAncilla(sm), params, factory, config["per_state"], config["rounds"],
                       config["seed"], physics=physics, replay=replay)


KEEP = ("fidelity", "edge", "energy", "outcomes", "corrections", "log_outcome_density",
        "loss_log_probability", "environment_loss_counts", "stage_edge", "stage_norm_error")


def study(out, config):
    ref_n, targets = config["reference_cutoff"], config["target_cutoffs"]
    refs, observations = {}, []
    for n in [ref_n] + targets:
        tick = time.monotonic()
        osc = Oscillator(n, config["delta"], logical_bins=config["logical_bins"])
        tosc = tr.TorchOscillator(osc, "cuda")
        setup = time.monotonic() - tick
        print(json.dumps({"cutoff": n, "setup_seconds": setup}), flush=True)
        for cell in cells(config):
            name = condition_name(*cell[:3]) + "_" + cell[3]
            tick = time.monotonic()
            obs = {"cell": name, "cutoff": n, "role": "reference" if n == ref_n else "replay",
                   "setup_seconds": setup, "extraction_trace_error": osc.extraction_trace_error}
            try:
                if n != ref_n and name not in refs:
                    raise RuntimeError("reference run missing")
                raw = run_cell(tosc, cell, config, None if n == ref_n else refs[name])
                gates = stage_gates(raw, Gates())
                obs.update({"stage_gates_pass": bool(gates["pass"]), "valid_through_cycle": gates["valid_through_cycle"],
                            "max_edge": float(np.max(raw["stage_edge"])),
                            "max_norm_error": float(np.max(raw["stage_norm_error"])),
                            "inverse_cdf_residual": float(raw["max_inverse_cdf_residual"]), "ok": True})
                keep = {k: np.asarray(raw[k]) for k in KEEP}
                np.savez_compressed(out / f"N{n}_{name}.npz", **keep)
                if n == ref_n:
                    refs[name] = keep
                else:
                    obs["comparison"] = compare(keep, refs[name], config)
            except Exception:
                obs.update({"ok": False, "error": traceback.format_exc()})
            obs["seconds"] = time.monotonic() - tick
            observations.append(obs)
            save(out / "observations.json", observations)
            c = obs.get("comparison", {})
            print(json.dumps({"cell": name, "N": n, "ok": obs["ok"], "gates": obs.get("stage_gates_pass"),
                              "final_diff": c.get("mean_diff", [None])[-1], "mean_w": c.get("mean_weight_final"),
                              "s": round(obs["seconds"], 1), "error": obs.get("error")}), flush=True)
        del tosc, osc
        gc.collect(); torch.cuda.empty_cache()
    return decide(observations, config)


def compare(target, reference, config):
    """Paired reweighted difference E_target[F] - E_reference[F] per cycle."""
    ps, rounds = config["per_state"], config["rounds"]
    logw = cycle_log_weights(target, reference, rounds)
    w = np.exp(logw)
    diff, se = stratified(w * target["fidelity"] - reference["fidelity"], ps)
    wm, wse = stratified(w, ps)
    final = w[:, -1]
    return {"mean_diff": diff.tolist(), "se": se.tolist(),
            "unweighted_mean_diff": stratified(target["fidelity"] - reference["fidelity"], ps)[0].tolist(),
            "mean_weight": wm.tolist(), "mean_weight_se": wse.tolist(),
            "mean_weight_final": float(wm[-1]), "mean_weight_se_final": float(wse[-1]),
            "ess_final": float(final.sum() ** 2 / (final ** 2).sum()),
            "max_abs_log_weight": finite(np.abs(logw).max())}


def decide(observations, config):
    ps, rounds = config["per_state"], config["rounds"]
    ref_n, upper = config["reference_cutoff"], max(config["target_cutoffs"])
    names = list(dict.fromkeys(o["cell"] for o in observations))
    multiplicity = len(names) * rounds
    critical = float(student_t.ppf(1 - .05 / (2 * multiplicity), ps - 1))
    decisions = []
    for name in names:
        by = {o["cutoff"]: o for o in observations if o["cell"] == name}
        row = {"cell": name, "critical": critical, "df": ps - 1, "multiplicity": multiplicity}
        for n in config["target_cutoffs"]:
            o, ref = by.get(n, {}), by.get(ref_n, {})
            entry = {"comparison": f"N{n}-N{ref_n}"}
            if not (o.get("ok") and ref.get("ok")):
                entry["status"] = "failed_run"
            else:
                c = o["comparison"]
                mean, se = np.asarray(c["mean_diff"][1:]), np.asarray(c["se"][1:])
                lo, hi = mean - critical * se, mean + critical * se
                wz = abs(c["mean_weight_final"] - 1) / max(c["mean_weight_se_final"], 1e-300)
                gates = o["stage_gates_pass"] and ref["stage_gates_pass"]
                support = bool(wz <= critical)
                if not gates:
                    status = "gate_failure"
                elif not support:
                    status = "support_violation"
                elif np.all(lo >= -BAND) and np.all(hi <= BAND):
                    status = "equivalent"
                elif np.any((lo > BAND) | (hi < -BAND)):
                    status = "outside_band"
                else:
                    status = "inconclusive"
                entry.update({"interval": np.stack([lo, hi], 1).tolist(), "max_abs_mean_diff": float(np.abs(mean).max()),
                              "mean_weight_z": float(wz), "gates_pass": bool(gates), "status": status})
            entry["decision"] = n == upper
            row[f"N{n}"] = entry
        decisions.append(row)
    primary = [r[f"N{upper}"]["status"] for r in decisions]
    counts = {s: primary.count(s) for s in sorted(set(primary))}
    summary = {"primary_comparison": f"N{upper}-N{ref_n}", "primary_counts": counts,
               "all_equivalent": all(s == "equivalent" for s in primary), "cells": len(decisions)}
    save(Path(config["out"]) / "decisions.json", {"summary": summary, "cells": decisions})
    return summary


# ---------------------------------------------------------------- harness

def freeze(out, config):
    paths = subprocess.check_output(["git", "ls-files", "-z", "--", "*.py"], cwd=ROOT).decode().split("\0")
    paths = sorted({p for p in paths if p and not p.startswith("results/")} |
                   {"experiments/cutoff_convergence_replay.py", PROTOCOL})
    hashes = {}
    for name in paths:
        dest = out / "source" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, dest)
        hashes[name] = sha(dest)
    p = torch.cuda.get_device_properties(0)
    save(out / "manifest.json", {
        "config": config, "protocol": PROTOCOL, "protocol_sha256": hashes[PROTOCOL], "source_hashes": hashes,
        "checkpoint": {"path": str(CHECKPOINT.relative_to(ROOT)), "sha256": sha(CHECKPOINT)},
        "head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT).decode().strip(),
        "git_status": subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT).decode(),
        "command": [sys.executable, "-m", "experiments.cutoff_convergence_replay", *sys.argv[1:]],
        "environment": {"python": sys.version, "platform": platform.platform(), "numpy": np.__version__,
                        "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
                        "device": p.name, "device_memory_bytes": p.total_memory, "dtype": "complex128"}})


def make_config(phase, smoke, out):
    base = {"phase": phase, "smoke": smoke, "out": str(out), "protocol": PROTOCOL, "threads": 2,
            "max_seconds": (900 if phase == "validate" else 3 * 3600), "max_sampled_rss_bytes": 9 * 1024 ** 3}
    if phase == "validate":
        return {**base, "v1_per_state": 2 if smoke else 4, "v2_per_state": 100 if smoke else 1000}
    return {**base, "delta": .30, "logical_bins": 192, "sigma_m_over_L": .05, "seed": 261203001,
            "rounds": 2 if smoke else 8, "per_state": 4 if smoke else 64,
            "reference_cutoff": 512 if smoke else 5120, "target_cutoffs": [384, 640] if smoke else [4096, 6144],
            "conditions": [("stress", "stress")] if smoke else CONDITIONS,
            "displacement": ["off"] if smoke else list(DISPLACEMENT),
            "decoders": ["nearest", "lstm_256x3_s0"] if smoke else DECODERS,
            "time_unit": "one QEC cycle", "loss_values": LOSS, "dephasing_values": DEPHASING,
            "displacement_values": DISPLACEMENT}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase", choices=("validate", "study"), required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true", help="tiny code-path check; never evidence")
    args = ap.parse_args()
    if not torch.cuda.is_available():
        ap.error("CUDA is required")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    config = make_config(args.phase, args.smoke, out)
    freeze(out, config)
    save(out / "status.json", {"status": "running", "phase": args.phase, "pid": os.getpid()})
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
        torch.set_num_threads(2)
        if args.phase == "validate":
            rows = validate(out, config)
            summary = {"checks": len(rows), "all_pass": all(r["pass"] for r in rows),
                       "failures": [r["name"] for r in rows if not r["pass"]]}
        else:
            summary = study(out, config)
    except BaseException:
        status = "interrupted" if isinstance(sys.exception(), KeyboardInterrupt) else "failed"
        summary["error"] = traceback.format_exc()
        print(summary["error"], file=sys.stderr, flush=True)
    finally:
        stop.set()
    result = {"status": status, "phase": args.phase, "smoke": args.smoke, "seconds": time.monotonic() - start,
              "process_peak_rss_bytes": rlimit.getrusage(rlimit.RUSAGE_SELF).ru_maxrss * 1024, **memory,
              "summary": summary,
              "scope": "SMOKE: code-path check only, not evidence" if args.smoke else
                       "lumped complex128 model; cutoff convergence only; not hardware or decoder-superiority evidence"}
    save(out / "result.json", result)
    save(out / "status.json", {"status": status, "phase": args.phase, "pid": os.getpid()})
    save(out / "evidence_manifest.json", {"sha256": {str(p.relative_to(out)): sha(p) for p in sorted(out.rglob("*"))
                                                     if p.is_file() and p.name != "evidence_manifest.json"}})
    print(json.dumps({k: result[k] for k in ("status", "seconds", "summary")}), flush=True)
    if status != "complete":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
