"""Bounded numerical validation; see docs/torch_open_system_validation_2026-11-30.md.

Outputs are immutable. A completed validation phase can contain failed or
inconclusive checks; completion never implies that the physics is validated.
"""
import argparse
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import resource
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
import qutip as qt
import scipy
from scipy.special import roots_hermitenorm
from scipy.stats import t as student_t
import torch
from threadpoolctl import threadpool_limits

from quantum import channels, reference_runner as cpu, torch_reference as tr
from quantum.continuous_ancilla import ContinuousAncilla
from quantum.qutip_reference import Ancilla, L, Oscillator
from quantum.quality import Gates, Physics, stage_gates
from experiments.qutip_reference import CHECKPOINT

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = "docs/torch_open_system_validation_2026-11-30.md"
SHARED = ("fidelity", "energy", "edge", "syndromes", "corrections", "outcomes",
          "reported_outcomes", "log_outcome_density", "dq", "dp", "state_ids",
          "stage_energy", "stage_edge", "stage_norm_error", "environment_loss_counts")


def save(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def cases(cutoff=False):
    off = (0., .05, 0.)
    drift = (.05, .05, .9)
    rows = [
        dict(name="off", params=off, physics={}, decoder="nearest"),
        dict(name="loss", params=off, physics={"loss_rate": .1}, decoder="nearest"),
        dict(name="dephasing", params=off, physics={"dephasing_rate": .01}, decoder="nearest"),
        dict(name="combined", params=drift,
             physics={"loss_rate": .1, "dephasing_rate": .01}, decoder="nearest"),
        dict(name="bayes", params=drift,
             physics={"loss_rate": .1, "dephasing_rate": .01}, decoder="bayes_gaussian"),
        dict(name="lstm", params=drift,
             physics={"loss_rate": .1, "dephasing_rate": .01}, decoder="lstm_256x3_s0"),
    ]
    if not cutoff:
        rows += [
            dict(name="all_switches", params=drift, decoder="nearest",
                 physics=dict(loss_rate=.1, dephasing_rate=.01, gate_duration=.1,
                              feedback_delay=.05, detector_efficiency=.9, detector_std=.03,
                              coupling=.8, feedback_gain=.95, control_rotation=.02,
                              cooling_transmissivity=.97)),
            dict(name="binned", params=drift, physics={"loss_rate": .1},
                 decoder="nearest", resource="binned"),
            dict(name="width_schedule", params=drift, physics={"dephasing_rate": .01},
                 decoder="nearest", extension={"schedule": {"family": "ramp",
                                                           "target": "sigma_m", "start": .04, "end": .08}}),
        ]
    for i, row in enumerate(rows):
        row.update(seed=(261130200 if cutoff else 261130100) + i,
                   resource=row.get("resource", "smooth"), extension=row.get("extension"))
        row["physics"] = Physics(**row["physics"]).record()
    return rows


def physical(row):
    return {k: row["physics"][k] for k in asdict(Physics())}


class RecordingOscillator(tr.TorchOscillator):
    """Capture cycle-boundary kets without changing production operations."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.states = []

    def observables(self, psi):
        self.states.append(psi.detach().cpu().numpy().copy())
        return super().observables(psi)


def aligned_distance(a, b):
    overlap = (a.conj() * b).sum(0)
    phase = np.divide(overlap, np.abs(overlap), out=np.ones_like(overlap), where=np.abs(overlap) > 0)
    return float(np.linalg.norm(b - a * phase[None, :], axis=0).max())


def density_distance(a, b):
    d = a - b
    return float(np.abs(np.linalg.eigvalsh((d + d.conj().T) / 2)).sum() / 2)


def density_checks(rho):
    return {"trace_error": float(abs(np.trace(rho) - 1)),
            "hermiticity_error": float(np.linalg.norm(rho - rho.conj().T)),
            "min_eigenvalue": float(np.linalg.eigvalsh((rho + rho.conj().T) / 2).min())}


def mesolve(ket, loss, dephasing, tolerance):
    n = len(ket)
    ops = []
    if loss:
        ops.append(math.sqrt(loss) * qt.destroy(n))
    if dephasing:
        ops.append(math.sqrt(dephasing) * qt.num(n))
    return qt.mesolve(0 * qt.num(n), qt.ket2dm(qt.Qobj(ket[:, None])), [0, 1], c_ops=ops,
                      options={"method": "vern9", "atol": tolerance, "rtol": tolerance,
                               "nsteps": 100000, "normalize_output": False}).states[-1].full()


def loss_density(ket, eta):
    support = np.flatnonzero(ket)
    if eta == 1:
        return np.outer(ket, ket.conj()), ket[:, None], np.ones(1)
    if eta == 0:
        vacuum = np.zeros_like(ket); vacuum[0] = 1
        return np.outer(vacuum, vacuum.conj()), vacuum[:, None], np.ones(1)
    k = np.arange(int(support[-1]) + 1)
    weights = np.array([sum(abs(ket[m]) ** 2 * math.comb(int(m), int(j)) *
                            (1 - eta) ** int(j) * eta ** int(m - j)
                            for m in support if m >= j) for j in k])
    repeated = torch.tensor(np.repeat(ket[:, None], len(k), axis=1), dtype=torch.complex128)
    out, lost = tr.pure_loss(repeated, eta, np.full(len(k), .5), lambda aux: k.copy())
    assert np.array_equal(lost, k)
    array = out.numpy()
    return (array * weights[None, :]) @ array.conj().T, array, weights


def phase_density(kets, weights, strength, nodes):
    x, w = roots_hermitenorm(nodes)
    w = w / math.sqrt(2 * math.pi)
    repeated = np.repeat(kets, nodes, axis=1)
    angles = np.tile(math.sqrt(strength) * x, kets.shape[1])
    out = tr.dephasing(torch.tensor(repeated), angles,
                       torch.arange(len(kets), dtype=torch.float64)).numpy()
    total_weights = np.repeat(weights, nodes) * np.tile(w, len(weights))
    return (out * total_weights[None, :]) @ out.conj().T


def channel_checks(out):
    ket = np.zeros(12, complex)
    ket[[0, 1, 3, 6]] = [1, .4j, -.6, .3 + .2j]
    ket /= np.linalg.norm(ket)
    rows, raw = [], {"input": ket}
    for eta in (.2, .79, .99, 1.):
        loss, kets, weights = loss_density(ket, eta)
        for strength in (0., .001, .17, .7):
            name = f"eta{eta}_phase{strength}"
            rho = phase_density(kets, weights, strength, 128) if strength else loss
            coarse = phase_density(kets, weights, strength, 64) if strength else loss
            indices = np.arange(len(ket))
            analytic = loss * np.exp(-.5 * strength * (indices[:, None] - indices[None, :]) ** 2)
            ref = mesolve(ket, -math.log(eta), strength, 1e-12)
            finer = mesolve(ket, -math.log(eta), strength, 1e-13)
            row = {"name": name, "eta": eta, "loss_rate": -math.log(eta),
                   "dephasing_rate": strength, "duration": 1.,
                   "trace_distance_mesolve": density_distance(rho, finer),
                   "trace_distance_analytic_phase": density_distance(rho, analytic),
                   "quadrature_refinement": density_distance(rho, coarse),
                   "ode_refinement": density_distance(ref, finer), **density_checks(rho)}
            row["pass"] = bool(row["trace_distance_mesolve"] <= 1e-9 and
                               row["trace_distance_analytic_phase"] <= 1e-10 and
                               max(row["quadrature_refinement"], row["ode_refinement"],
                                   row["trace_error"], row["hermiticity_error"]) <= 1e-10 and
                               row["min_eigenvalue"] >= -1e-10)
            rows.append(row)
            raw.update({name + "_torch": rho, name + "_qutip": finer,
                        name + "_qutip_coarse": ref, name + "_quadrature_coarse": coarse})
    for eta in (0., 1.):
        tensor = torch.tensor(np.repeat(ket[:, None], 4, axis=1))
        state, lost = tr.pure_loss(tensor, eta, np.array([.1, .3, .6, .9]),
                                   lambda aux: np.asarray(aux) if eta == 0 else np.zeros_like(aux))
        expected = np.repeat(ket[:, None], 4, axis=1) if eta else np.zeros((len(ket), 4), complex)
        if eta == 0:
            expected[0] = 1
        error = float(np.abs(state.numpy() - expected).max())
        rows.append({"name": f"endpoint_eta{eta}", "max_ket_error": error, "pass": error <= 1e-15})
    np.savez_compressed(out / "channel_raw.npz", **raw)
    save(out / "channel_checks.json", rows)
    print(json.dumps({"channel_checks": len(rows), "pass": all(x["pass"] for x in rows)}), flush=True)
    return rows


def make_resource(row):
    width = row["params"][1] * L
    return Ancilla(width) if row["resource"] == "binned" else ContinuousAncilla(width)


def array_errors(a, b):
    result = {}
    for key in SHARED:
        av, bv = np.asarray(a[key]), np.asarray(b[key])
        assert av.shape == bv.shape, (key, av.shape, bv.shape)
        result[key] = float(np.abs(av - bv).max())
    assert np.array_equal(a["stage_names"], b["stage_names"])
    return result


def persist_raw(path, raw, states=None):
    arrays = {k: np.asarray(v) for k, v in raw.items() if isinstance(v, (np.ndarray, float, int))}
    if states is not None:
        arrays["cycle_kets"] = np.stack(states)
    np.savez_compressed(path, **arrays)


def port_checks(out, config):
    rows = []
    for n in config["cutoffs"]:
        osc = Oscillator(n, .30, logical_bins=96)
        for case in config["cases"]:
            tick = time.monotonic()
            name = f'N{n}_{case["name"]}'
            try:
                baseline = cpu.simulate(osc, make_resource(case), case["params"], case["decoder"],
                                        config["per_state"], config["rounds"], case["seed"], "finite_ancilla",
                                        physics=physical(case), noise_extension=case["extension"],
                                        snapshots_per_state=config["per_state"], hot_per_state=0)
                tosc = RecordingOscillator(osc, "cpu", torch.complex128)
                raw = tr.simulate(tosc, make_resource(case), case["params"], case["decoder"],
                                  config["per_state"], config["rounds"], case["seed"],
                                  physics=physical(case), noise_extension=case["extension"])
                errors = array_errors(baseline, raw)
                state_error = max(aligned_distance(baseline[f"snapshot_cycle_{t}"], state)
                                  for t, state in enumerate(tosc.states))
                persist_raw(out / (name + "_cpu.npz"), baseline)
                persist_raw(out / (name + "_torch128.npz"), raw, tosc.states)
                row = {"name": name, "cutoff": n, "case": case, "errors": errors,
                       "max_aligned_ket_error": state_error,
                       "loss_counts_identical": bool(np.array_equal(baseline["environment_loss_counts"],
                                                                    raw["environment_loss_counts"])),
                       "cpu_stage_gates": stage_gates(baseline), "torch_stage_gates": stage_gates(raw),
                       "inverse_cdf_residual": float(raw["max_inverse_cdf_residual"])}
                row["pass"] = bool(max(errors.values()) <= 1e-8 and state_error <= 1e-8 and
                                   row["loss_counts_identical"])
                if case["resource"] == "smooth" and case["name"] != "width_schedule":
                    try:
                        low = RecordingOscillator(osc, "cpu", torch.complex64)
                        f32 = tr.simulate(low, make_resource(case), case["params"], case["decoder"],
                                          config["per_state"], config["rounds"], case["seed"],
                                          physics=physical(case))
                        state32 = max(aligned_distance(a, b) for a, b in zip(tosc.states, low.states))
                        fe = float(np.abs(raw["fidelity"] - f32["fidelity"]).max())
                        re = float(np.abs(raw["reported_outcomes"] - f32["reported_outcomes"]).max())
                        row["complex64"] = {"max_fidelity_error": fe, "max_report_error": re,
                                            "max_aligned_ket_error": state32,
                                            "stage_gates": stage_gates(f32),
                                            "deviation_pass": bool(max(fe, re) <= 1e-4 and state32 <= 2e-3)}
                        persist_raw(out / (name + "_torch64.npz"), f32, low.states)
                    except Exception:
                        row["complex64"] = {"deviation_pass": False, "error": traceback.format_exc()}
            except Exception:
                row = {"name": name, "cutoff": n, "case": case, "pass": False,
                       "error": traceback.format_exc()}
            row["seconds"] = time.monotonic() - tick
            rows.append(row)
            save(out / "port_checks.json", rows)
            print(json.dumps({"case": name, "pass": row["pass"],
                              "max_array_error": max(row.get("errors", {"error": -1}).values()),
                              "ket_error": row.get("max_aligned_ket_error"),
                              "complex64": row.get("complex64", {}).get("deviation_pass"),
                              "error": row.get("error"), "seconds": row["seconds"]}), flush=True)
    return rows


def cutoff_checks(out, config):
    rows = []
    for n in config["cutoffs"]:
        tick = time.monotonic()
        osc = Oscillator(n, .30, logical_bins=192)
        setup = time.monotonic() - tick
        tosc = RecordingOscillator(osc, "cpu", torch.complex128)
        print(json.dumps({"cutoff": n, "setup_seconds": setup}), flush=True)
        for case in config["cases"]:
            tick = time.monotonic()
            tosc.states.clear()
            raw = tr.simulate(tosc, make_resource(case), case["params"], case["decoder"],
                              config["per_state"], config["rounds"], case["seed"], physics=physical(case))
            gates = stage_gates(raw)
            row = {"name": f'N{n}_{case["name"]}', "cutoff": n, "case": case,
                   "stage_gates": gates, "extraction_trace_error": osc.extraction_trace_error,
                   "inverse_cdf_residual": float(raw["max_inverse_cdf_residual"]),
                   "fidelity": raw["fidelity"].tolist(), "seconds": time.monotonic() - tick,
                   "setup_seconds": setup}
            row["numerical_gates_pass"] = bool(gates["pass"] and
                                               row["extraction_trace_error"] <= 1e-7 and
                                               row["inverse_cdf_residual"] <= 1e-10)
            persist_raw(out / (row["name"] + ".npz"), raw, tosc.states)
            rows.append(row)
            save(out / "cutoff_observations.json", rows)
            print(json.dumps({k: row[k] for k in ("name", "numerical_gates_pass", "stage_gates", "seconds")}), flush=True)
        del tosc, osc
        import gc
        gc.collect()
    comparisons = []
    ps = config["per_state"]
    multiplicity = len(config["cases"]) * (config["rounds"] + 1)
    critical = float(student_t.ppf(1 - .05 / (2 * multiplicity), ps - 1))
    for case in config["cases"]:
        pair = [next(r for r in rows if r["case"]["name"] == case["name"] and r["cutoff"] == n)
                for n in config["cutoffs"]]
        d = (np.asarray(pair[1]["fidelity"]) - np.asarray(pair[0]["fidelity"])).reshape(6, ps, -1)
        mean = d.mean((0, 1))
        se = np.sqrt(d.var(axis=1, ddof=1).sum(axis=0) / (36 * ps))
        lo, hi = mean - critical * se, mean + critical * se
        equivalent = bool(np.all(lo >= -.01) and np.all(hi <= .01))
        different = bool(np.any((lo > .01) | (hi < -.01)))
        status = "equivalent" if equivalent else "outside_band" if different else "inconclusive"
        comparisons.append({"case": case["name"], "mean_high_minus_low": mean.tolist(),
                            "paired_stratified_se": se.tolist(), "simultaneous_interval": np.stack([lo, hi], 1).tolist(),
                            "status": status, "numerical_gates_pass": all(r["numerical_gates_pass"] for r in pair),
                            "df": ps - 1, "multiplicity": multiplicity, "critical": critical})
    save(out / "cutoff_comparisons.json", comparisons)
    return rows, comparisons


def freeze(out, config):
    paths = subprocess.check_output(["git", "ls-files", "-z", "--", "*.py"], cwd=ROOT).decode().split("\0")
    paths = sorted(set(filter(None, paths)) | {"experiments/validate_torch_reference.py", PROTOCOL})
    hashes = {}
    for name in paths:
        dest = out / "source" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, dest)
        hashes[name] = sha(dest)
    save(out / "manifest.json", {"config": config, "source_hashes": hashes,
                                  "protocol_sha256": hashes[PROTOCOL],
                                  "checkpoint": {"path": str(CHECKPOINT.relative_to(ROOT)), "sha256": sha(CHECKPOINT)},
                                  "head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT).decode().strip(),
                                  "git_status": subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT).decode(),
                                  "command": [sys.executable, "-m", "experiments.validate_torch_reference", *sys.argv[1:]],
                                  "environment": {"python": sys.version, "platform": platform.platform(),
                                                  "numpy": np.__version__, "scipy": scipy.__version__,
                                                  "qutip": qt.__version__, "torch": torch.__version__,
                                                  "cuda_available": torch.cuda.is_available(), "device": "cpu",
                                                  "dtype": "complex128; core complex64 diagnostic only", "threads": 2}})


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--phase", choices=("core", "cutoff"), required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    config = {"phase": args.phase, "cutoffs": [48, 96] if args.phase == "core" else [4096, 5120],
              "per_state": 4 if args.phase == "core" else 8, "rounds": 3 if args.phase == "core" else 2,
              "cases": cases(args.phase == "cutoff"), "delta": .30,
              "time_unit": "one QEC cycle", "sigma_units": "params sigma_q and sigma_m in L=sqrt(pi)",
              "threads": 2, "max_seconds": 900, "max_sampled_rss_bytes": 12 * 1024 ** 3}
    freeze(out, config)
    start = time.monotonic()
    save(out / "status.json", {"status": "running", "phase": args.phase, "pid": os.getpid(), "config": config})
    print("RUN " + str(out), flush=True)
    stop = threading.Event()
    memory = {"max_sampled_rss_bytes": 0, "interruption_reason": None}

    def watchdog():
        while not stop.wait(.5):
            try:
                rss = int(subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())])) * 1024
                memory["max_sampled_rss_bytes"] = max(memory["max_sampled_rss_bytes"], rss)
                reason = "sampled RSS exceeds 12 GiB" if rss > config["max_sampled_rss_bytes"] else (
                    "900-second deadline" if time.monotonic() - start > config["max_seconds"] else None)
                if reason:
                    memory["interruption_reason"] = reason
                    os.kill(os.getpid(), signal.SIGINT)
                    return
            except (ValueError, subprocess.CalledProcessError):
                pass
    thread = threading.Thread(target=watchdog, daemon=True)
    thread.start()
    status = "complete"
    summary = {}
    try:
        torch.set_num_threads(2)
        with threadpool_limits(limits=2):
            if args.phase == "core":
                channels_result = channel_checks(out)
                ports = port_checks(out, config)
                summary = {"channel_checks": len(channels_result), "channel_pass": all(r["pass"] for r in channels_result),
                           "port_checks": len(ports), "port_pass": all(r["pass"] for r in ports),
                           "complex64_diagnostics": [r.get("complex64") for r in ports if "complex64" in r]}
            else:
                observations, comparisons = cutoff_checks(out, config)
                summary = {"observations": len(observations), "comparisons": comparisons,
                           "all_numerical_gates_pass": all(r["numerical_gates_pass"] for r in observations),
                           "all_cutoff_intervals_equivalent": all(r["status"] == "equivalent" for r in comparisons)}
    except BaseException:
        status = "interrupted" if isinstance(sys.exception(), KeyboardInterrupt) else "failed"
        summary["error"] = traceback.format_exc()
        print(summary["error"], file=sys.stderr, flush=True)
    finally:
        stop.set()
        thread.join(timeout=2)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform != "darwin":
        peak *= 1024
    result = {"status": status, "phase": args.phase, "seconds": time.monotonic() - start,
              "process_peak_rss_bytes": peak, **memory, "summary": summary,
              "scope": "CPU lumped-backend validation only; no CUDA or hardware certificate"}
    save(out / "result.json", result)
    save(out / "status.json", {"status": status, "phase": args.phase, "pid": os.getpid()})
    hashes = {str(p.relative_to(out)): sha(p) for p in sorted(out.rglob("*")) if p.is_file()}
    save(out / "evidence_manifest.json", {"sha256": hashes})
    print(json.dumps(result), flush=True)
    if status != "complete":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
