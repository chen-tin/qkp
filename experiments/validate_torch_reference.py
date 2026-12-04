"""Bounded numerical validation; see docs/torch_open_system_validation_2026-11-30.md
and, for --phase cuda, docs/torch_cuda_equivalence_2026-12-03.md.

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
CUDA_PROTOCOL = "docs/torch_cuda_equivalence_2026-12-03.md"
MAC_CUTOFF = ROOT / "results/torch_open_system_validation/20261130/cutoff_v1/cutoff_observations.json"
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


def cuda_sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def first_divergence(a, b):
    """Locate the first discrete disagreement: correction cycle and loss-stage index."""
    corr = np.abs(np.asarray(a["corrections"]) - np.asarray(b["corrections"])) > 1e-8
    cycles = np.flatnonzero(corr.any(axis=(0, 1)))
    lost = np.asarray(a["environment_loss_counts"]) != np.asarray(b["environment_loss_counts"])
    stages = np.flatnonzero(lost.any(axis=1))
    return {"correction_cycle": int(cycles[0]) if len(cycles) else None,
            "loss_stage_index": int(stages[0]) if len(stages) else None}


def agreement(a, b, states_a, states_b):
    errors = array_errors(a, b)
    ket = max(aligned_distance(x, y) for x, y in zip(states_a, states_b))
    same_loss = bool(np.array_equal(a["environment_loss_counts"], b["environment_loss_counts"]))
    ok = bool(max(errors.values()) <= 1e-8 and ket <= 1e-8 and same_loss)
    return {"errors": errors, "max_array_error": max(errors.values()), "max_aligned_ket_error": ket,
            "loss_counts_identical": same_loss, "pass": ok,
            "first_divergence": None if ok else first_divergence(a, b)}


def timed_torch(osc, case, config, device, extension=True):
    tosc = RecordingOscillator(osc, device, torch.complex128)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    cuda_sync()
    tick = time.monotonic()
    raw = tr.simulate(tosc, make_resource(case), case["params"], case["decoder"],
                      config["per_state"], config["rounds"], case["seed"], physics=physical(case),
                      noise_extension=case["extension"] if extension else None)
    cuda_sync()
    info = {"seconds": time.monotonic() - tick}
    if device == "cuda":
        info["peak_cuda_bytes"] = int(torch.cuda.max_memory_allocated())
    states = list(tosc.states)
    del tosc
    return raw, states, info


def cuda_port_checks(out, config):
    """Part A: CUDA Torch vs CPU reference runner at small cutoffs."""
    rows = []
    for n in config["port_cutoffs"]:
        osc = Oscillator(n, .30, logical_bins=96)
        for case in config["port_cases"]:
            tick = time.monotonic()
            name = f'A_N{n}_{case["name"]}'
            try:
                baseline = cpu.simulate(osc, make_resource(case), case["params"], case["decoder"],
                                        config["port_per_state"], config["port_rounds"], case["seed"],
                                        "finite_ancilla", physics=physical(case),
                                        noise_extension=case["extension"],
                                        snapshots_per_state=config["port_per_state"], hot_per_state=0)
                sizes = {"per_state": config["port_per_state"], "rounds": config["port_rounds"]}
                gpu, gpu_states, gpu_info = timed_torch(osc, case, sizes, "cuda")
                host, host_states, host_info = timed_torch(osc, case, sizes, "cpu")
                snaps = [baseline[f"snapshot_cycle_{t}"] for t in range(len(gpu_states))]
                row = {"name": name, "part": "A", "cutoff": n, "case": case,
                       **agreement(baseline, gpu, snaps, gpu_states),
                       "diagnostic_cuda_vs_torch_cpu": agreement(host, gpu, host_states, gpu_states),
                       "cuda_backend": gpu["backend"], "cuda_stage_gates": stage_gates(gpu),
                       "cuda": gpu_info, "torch_cpu": host_info}
                persist_raw(out / (name + "_cpu.npz"), baseline)
                persist_raw(out / (name + "_cuda128.npz"), gpu, gpu_states)
            except Exception:
                row = {"name": name, "part": "A", "cutoff": n, "case": case, "pass": False,
                       "error": traceback.format_exc()}
            row["seconds"] = time.monotonic() - tick
            rows.append(row)
            save(out / "cuda_port_checks.json", rows)
            print(json.dumps({"case": name, "pass": row["pass"], "max_array_error": row.get("max_array_error"),
                              "ket_error": row.get("max_aligned_ket_error"), "error": row.get("error"),
                              "seconds": row["seconds"]}), flush=True)
    return rows


def cuda_cutoff_checks(out, config):
    """Part B: CUDA Torch vs CPU Torch at production cutoffs, plus diagnostics."""
    mac = {r["name"]: np.asarray(r["fidelity"]) for r in json.loads(MAC_CUTOFF.read_text())} \
        if MAC_CUTOFF.exists() else {}
    sizes = {"per_state": config["cutoff_per_state"], "rounds": config["cutoff_rounds"]}
    rows = []
    for n in config["cutoff_cutoffs"]:
        tick = time.monotonic()
        osc = Oscillator(n, .30, logical_bins=192)
        setup = time.monotonic() - tick
        print(json.dumps({"cutoff": n, "setup_seconds": setup}), flush=True)
        for case in config["cutoff_cases"]:
            tick = time.monotonic()
            name = f'B_N{n}_{case["name"]}'
            try:
                host, host_states, host_info = timed_torch(osc, case, sizes, "cpu", False)
                gpu, gpu_states, gpu_info = timed_torch(osc, case, sizes, "cuda", False)
                again, again_states, again_info = timed_torch(osc, case, sizes, "cuda", False)
                gates = stage_gates(gpu)
                row = {"name": name, "part": "B", "cutoff": n, "case": case,
                       **agreement(host, gpu, host_states, gpu_states),
                       "cuda_stage_gates": gates, "extraction_trace_error": osc.extraction_trace_error,
                       "cuda_inverse_cdf_residual": float(gpu["max_inverse_cdf_residual"]),
                       "diagnostic_cuda_repeat": agreement(gpu, again, gpu_states, again_states),
                       "cuda_backend": gpu["backend"], "setup_seconds": setup,
                       "torch_cpu": host_info, "cuda": gpu_info, "cuda_repeat": again_info,
                       "cuda_fidelity": gpu["fidelity"].tolist()}
                row["cuda_numerical_gates_pass"] = bool(gates["pass"] and
                                                        row["extraction_trace_error"] <= 1e-7 and
                                                        row["cuda_inverse_cdf_residual"] <= 1e-10)
                row["agreement_pass"] = row["pass"]
                row["pass"] = bool(row["agreement_pass"] and row["cuda_numerical_gates_pass"])
                mac_name = f'N{n}_{case["name"]}'
                if mac_name in mac and mac[mac_name].shape == gpu["fidelity"].shape:
                    row["diagnostic_max_fidelity_diff_vs_macos_cpu"] = float(
                        np.abs(mac[mac_name] - gpu["fidelity"]).max())
                persist_raw(out / (name + "_torch_cpu.npz"), host, host_states)
                persist_raw(out / (name + "_cuda128.npz"), gpu, gpu_states)
            except Exception:
                row = {"name": name, "part": "B", "cutoff": n, "case": case, "pass": False,
                       "error": traceback.format_exc()}
            row["seconds"] = time.monotonic() - tick
            rows.append(row)
            save(out / "cuda_cutoff_checks.json", rows)
            print(json.dumps({"case": name, "pass": row["pass"], "max_array_error": row.get("max_array_error"),
                              "ket_error": row.get("max_aligned_ket_error"),
                              "macos_fidelity_diff": row.get("diagnostic_max_fidelity_diff_vs_macos_cpu"),
                              "cuda_s": row.get("cuda", {}).get("seconds"),
                              "cpu_s": row.get("torch_cpu", {}).get("seconds"),
                              "error": row.get("error")}), flush=True)
        del osc
        import gc
        gc.collect()
        torch.cuda.empty_cache()
    return rows


def device_info():
    if not torch.cuda.is_available():
        return {"cuda_available": False}
    p = torch.cuda.get_device_properties(0)
    try:
        driver = subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                         text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        driver = None
    return {"cuda_available": True, "name": p.name, "total_memory_bytes": p.total_memory,
            "capability": f"{p.major}.{p.minor}", "torch_cuda_runtime": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(), "driver": driver}


def cuda_config(smoke):
    port, cut = cases(False), cases(True)
    if smoke:
        keep = ("combined", "lstm")
        port, cut = [c for c in port if c["name"] in keep], [c for c in cut if c["name"] in keep]
    return {"phase": "cuda", "smoke": smoke, "protocol": CUDA_PROTOCOL,
            "port_cutoffs": [48] if smoke else [48, 96], "port_per_state": 2 if smoke else 4,
            "port_rounds": 2 if smoke else 3, "port_cases": port,
            "cutoff_cutoffs": [512] if smoke else [4096, 5120], "cutoff_per_state": 2 if smoke else 8,
            "cutoff_rounds": 2, "cutoff_cases": cut, "delta": .30, "dtype": "complex128",
            "time_unit": "one QEC cycle", "sigma_units": "params sigma_q and sigma_m in L=sqrt(pi)",
            "threads": 2, "max_seconds": 900, "max_sampled_rss_bytes": 9 * 1024 ** 3}


def freeze(out, config):
    paths = subprocess.check_output(["git", "ls-files", "-z", "--", "*.py"], cwd=ROOT).decode().split("\0")
    if config["phase"] == "cuda":
        # Earlier runs' frozen snapshots live under results/; re-copying them nests copies of copies.
        paths = [x for x in paths if not x.startswith("results/")]
    protocol = CUDA_PROTOCOL if config["phase"] == "cuda" else PROTOCOL
    paths = sorted(set(filter(None, paths)) | {"experiments/validate_torch_reference.py", PROTOCOL, protocol})
    hashes = {}
    for name in paths:
        dest = out / "source" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, dest)
        hashes[name] = sha(dest)
    save(out / "manifest.json", {"config": config, "source_hashes": hashes,
                                  "protocol": protocol, "protocol_sha256": hashes[protocol],
                                  "checkpoint": {"path": str(CHECKPOINT.relative_to(ROOT)), "sha256": sha(CHECKPOINT)},
                                  "head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT).decode().strip(),
                                  "git_status": subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT).decode(),
                                  "command": [sys.executable, "-m", "experiments.validate_torch_reference", *sys.argv[1:]],
                                  "environment": {"python": sys.version, "platform": platform.platform(),
                                                  "numpy": np.__version__, "scipy": scipy.__version__,
                                                  "qutip": qt.__version__, "torch": torch.__version__,
                                                  "cuda_available": torch.cuda.is_available(),
                                                  "device": "cuda+cpu" if config["phase"] == "cuda" else "cpu",
                                                  "cuda_device": device_info() if config["phase"] == "cuda" else None,
                                                  "dtype": "complex128" if config["phase"] == "cuda" else
                                                  "complex128; core complex64 diagnostic only", "threads": 2}})


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--phase", choices=("core", "cutoff", "cuda"), required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true", help="cuda phase only: tiny code-path check, never evidence")
    args = ap.parse_args()
    if args.smoke and args.phase != "cuda":
        ap.error("--smoke applies to --phase cuda only")
    if args.phase == "cuda" and not torch.cuda.is_available():
        ap.error("--phase cuda requires torch.cuda.is_available()")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    config = cuda_config(args.smoke) if args.phase == "cuda" else {"phase": args.phase, "cutoffs": [48, 96] if args.phase == "core" else [4096, 5120],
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
                reason = f"sampled RSS exceeds {config['max_sampled_rss_bytes'] / 1024 ** 3:g} GiB" if rss > config["max_sampled_rss_bytes"] else (
                    f"{config['max_seconds']}-second deadline" if time.monotonic() - start > config["max_seconds"] else None)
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
            elif args.phase == "cuda":
                ports = cuda_port_checks(out, config)
                large = cuda_cutoff_checks(out, config)
                summary = {"smoke": args.smoke,
                           "part_a_checks": len(ports), "part_a_pass": all(r["pass"] for r in ports),
                           "part_b_checks": len(large), "part_b_pass": all(r["pass"] for r in large),
                           "max_array_error": max([r["max_array_error"] for r in ports + large
                                                   if "max_array_error" in r], default=None),
                           "max_aligned_ket_error": max([r["max_aligned_ket_error"] for r in ports + large
                                                         if "max_aligned_ket_error" in r], default=None),
                           "failures": [r["name"] for r in ports + large if not r["pass"]]}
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
              "scope": ("SMOKE: code-path check only, not evidence" if args.smoke else
                        "CUDA complex128 equivalence of the lumped backend; no convergence, eight-cycle, "
                        "production-grid or hardware certificate") if args.phase == "cuda" else
                       "CPU lumped-backend validation only; no CUDA or hardware certificate"}
    save(out / "result.json", result)
    save(out / "status.json", {"status": status, "phase": args.phase, "pid": os.getpid()})
    hashes = {str(p.relative_to(out)): sha(p) for p in sorted(out.rglob("*")) if p.is_file()}
    save(out / "evidence_manifest.json", {"sha256": hashes})
    print(json.dumps(result), flush=True)
    if status != "complete":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
