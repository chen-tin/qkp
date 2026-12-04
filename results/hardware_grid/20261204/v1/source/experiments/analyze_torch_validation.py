"""Replay and seal the bounded Torch validation results without new trajectories."""
import argparse
import ast
import hashlib
import json
import math
import os
from pathlib import Path
import shutil

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_key, "2")

import numpy as np
from scipy.stats import t

from experiments.validate_torch_reference import SHARED, save, sha


def strip_docstrings(tree):
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.body and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant):
                if isinstance(node.body[0].value.value, str):
                    node.body.pop(0)
    return ast.dump(tree, include_attributes=False)


def run(root, out):
    out.mkdir(parents=True, exist_ok=False)
    checks = {"sealed_files_verified": 0, "port_raw_pairs_replayed": 0,
              "channel_densities_replayed": 0, "cutoff_raw_cases_replayed": 0,
              "cutoff_intervals_replayed": 0, "mismatches": []}
    for name in ("core_v1", "cutoff_v1"):
        folder = root / name
        seal = json.loads((folder / "evidence_manifest.json").read_text())["sha256"]
        for path, expected in seal.items():
            assert sha(folder / path) == expected, (name, path)
            checks["sealed_files_verified"] += 1
        assert json.loads((folder / "result.json").read_text())["status"] == "complete"
    core = root / "core_v1"
    ports = json.loads((core / "port_checks.json").read_text())
    channels = json.loads((core / "channel_checks.json").read_text())
    densities = np.load(core / "channel_raw.npz")
    for row in channels:
        if "trace_distance_mesolve" not in row:
            continue
        a, b = densities[row["name"] + "_torch"], densities[row["name"] + "_qutip"]
        distance = float(np.linalg.svd(a - b, compute_uv=False).sum() / 2)
        assert abs(distance - row["trace_distance_mesolve"]) < 1e-13
        checks["channel_densities_replayed"] += 1
    for row in ports:
        a = np.load(core / (row["name"] + "_cpu.npz"))
        b = np.load(core / (row["name"] + "_torch128.npz"))
        for key in SHARED:
            error = float(np.max(np.abs(a[key] - b[key])))
            assert error == row["errors"][key], (row["name"], key)
        errors = []
        for cycle, state in enumerate(b["cycle_kets"]):
            original = a[f"snapshot_cycle_{cycle}"]
            overlap = np.sum(original.conj() * state, axis=0)
            phase = np.exp(1j * np.angle(overlap))
            errors.append(float(np.max(np.sqrt(np.sum(np.abs(state - original * phase[None, :]) ** 2, axis=0)))))
        assert abs(max(errors) - row["max_aligned_ket_error"]) < 1e-13
        assert max(row["errors"].values()) <= 1e-8 and max(errors) <= 1e-8
        checks["port_raw_pairs_replayed"] += 1
    cutoff = root / "cutoff_v1"
    observations = json.loads((cutoff / "cutoff_observations.json").read_text())
    comparisons = json.loads((cutoff / "cutoff_comparisons.json").read_text())
    for row in observations:
        raw = np.load(cutoff / (row["name"] + ".npz"))
        assert np.array_equal(raw["fidelity"], row["fidelity"])
        stage = raw["stage_edge"]
        norms = raw["stage_norm_error"]
        g = row["stage_gates"]["thresholds"]
        assert np.max(stage.mean(axis=0)) < g["mean_edge"]
        assert np.max(stage) < g["individual_edge"] and np.max(norms) < g["norm"]
        assert float(np.max(stage)) == row["stage_gates"]["max_edge"]
        assert float(np.max(norms)) == row["stage_gates"]["max_norm_error"]
        assert row["numerical_gates_pass"]
        checks["cutoff_raw_cases_replayed"] += 1
    for row in comparisons:
        low = np.load(cutoff / f'N4096_{row["case"]}.npz')["fidelity"]
        high = np.load(cutoff / f'N5120_{row["case"]}.npz')["fidelity"]
        difference = (high - low).reshape(6, 8, 3)
        means = np.mean(difference, axis=1)
        mu = np.mean(means, axis=0)
        residual = difference - means[:, None, :]
        se = np.sqrt(np.sum(residual ** 2, axis=(0, 1)) / (7 * 36 * 8))
        critical = t.ppf(1 - .05 / 36, 7)
        interval = np.array([mu - critical * se, mu + critical * se]).T
        assert np.max(np.abs(interval - row["simultaneous_interval"])) < 1e-12
        assert np.max(np.abs(mu - row["mean_high_minus_low"])) < 1e-12
        checks["cutoff_intervals_replayed"] += 1
    project = Path(__file__).resolve().parents[1]
    original = (core / "source/quantum/torch_reference.py").read_text()
    current = (project / "quantum/torch_reference.py").read_text()
    checks["active_torch_ast_matches_frozen_science_except_docstrings"] = (
        strip_docstrings(ast.parse(original)) == strip_docstrings(ast.parse(current)))
    assert checks["active_torch_ast_matches_frozen_science_except_docstrings"]
    original_grid = ast.parse((core / "source/experiments/open_system_decoders.py").read_text())
    current_grid = ast.parse((project / "experiments/open_system_decoders.py").read_text())
    get_run = lambda tree: next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "run")
    checks["active_decoder_grid_run_function_matches_frozen"] = (
        ast.dump(get_run(original_grid)) == ast.dump(get_run(current_grid)))
    assert checks["active_decoder_grid_run_function_matches_frozen"]
    for name in ("quantum/channels.py", "quantum/reference_runner.py", "quantum/qutip_reference.py",
                 "quantum/quality.py", "quantum/continuous_ancilla.py", "quantum/reference_noise.py"):
        assert sha(project / name) == sha(core / "source" / name), name
    checks["six_shared_physics_sources_byte_identical"] = True
    save(out / "integrity_receipt.json", checks)
    core_result = json.loads((core / "result.json").read_text())
    cutoff_result = json.loads((cutoff / "result.json").read_text())
    summary = {"status": "CPU component validation passed; noisy cutoff convergence inconclusive",
               "channels_passed": sum(r["pass"] for r in channels), "channels_total": len(channels),
               "max_channel_trace_distance": max(r.get("trace_distance_mesolve", 0) for r in channels),
               "max_ode_refinement": max(r.get("ode_refinement", 0) for r in channels),
               "max_channel_quadrature_refinement": max(r.get("quadrature_refinement", 0) for r in channels),
               "ports_passed": sum(r["pass"] for r in ports), "ports_total": len(ports),
               "max_port_array_error": max(max(r["errors"].values()) for r in ports),
               "max_port_ket_error": max(r["max_aligned_ket_error"] for r in ports),
               "max_complex64_fidelity_error": max(r.get("complex64", {}).get("max_fidelity_error", 0) for r in ports),
               "max_complex64_norm_error": max(r.get("complex64", {}).get("stage_gates", {}).get("max_norm_error", 0) for r in ports),
               "complex64_diagnostics_passed": sum(r.get("complex64", {}).get("deviation_pass", False) for r in ports),
               "large_cutoff_gate_passes": sum(r["numerical_gates_pass"] for r in observations),
               "max_large_cutoff_norm_error": max(r["stage_gates"]["max_norm_error"] for r in observations),
               "max_large_cutoff_mean_edge": max(r["stage_gates"]["max_mean_edge"] for r in observations),
               "max_large_cutoff_individual_edge": max(r["stage_gates"]["max_edge"] for r in observations),
               "max_large_cutoff_extraction_error": max(r["extraction_trace_error"] for r in observations),
               "max_large_cutoff_inverse_cdf_error": max(r["inverse_cdf_residual"] for r in observations),
               "cutoff_comparisons": comparisons,
               "core_seconds": core_result["seconds"], "cutoff_seconds": cutoff_result["seconds"],
               "max_process_peak_rss_bytes": max(core_result["process_peak_rss_bytes"], cutoff_result["process_peak_rss_bytes"]),
               "fresh_regression_checks": {"passed": 46, "skipped_cuda": 1, "seconds": 4.45,
                                           "scope": "five targeted suites, before status-only documentation/metadata corrections"},
               "cuda_validation": "unexecuted; no CUDA device available",
               "generality": "six input states, registered noise/controls only; two-cycle cutoff study; no hardware or decoder superiority claim"}
    save(out / "summary.json", summary)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4.6), layout="constrained")
    labels = ["No added noise", "Loss", "Dephasing", "Combined · NL", "Combined · Bayes", "Combined · LSTM"]
    y = np.arange(len(comparisons))
    mu = np.array([r["mean_high_minus_low"][-1] for r in comparisons])
    intervals = np.array([r["simultaneous_interval"][-1] for r in comparisons])
    ax.axvspan(-.01, .01, color="#e4edf7", label="Registered equivalence band ±0.01")
    ax.axvline(0, color="#677383", linewidth=.8)
    ax.errorbar(mu, y, xerr=np.stack([mu - intervals[:, 0], intervals[:, 1] - mu]),
                fmt="o", color="#453c80", capsize=4)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlabel("Mean logical fidelity: 5120 minus 4096 levels, cycle 2")
    ax.set_title("Only the no-added-noise control establishes equivalence\n48 paired trajectories/case; nominal simultaneous Student-t intervals", fontsize=11)
    ax.legend(loc="lower right", fontsize=8)
    ax.spines[["right", "top"]].set_visible(False)
    fig.savefig(out / "cutoff_equivalence.png", dpi=180)
    plt.close(fig)
    table = []
    for label, row in zip(labels, comparisons):
        lo, hi = row["simultaneous_interval"][-1]
        table.append(f'| {label} | {row["mean_high_minus_low"][-1]:+.6f} | [{lo:+.6f}, {hi:+.6f}] | {row["status"]} |')
    report = f'''# Torch open-system validation — 30 November 2026

**CPU channel and port checks passed. Noisy cutoff convergence remains inconclusive.**
This validates selected components of the lumped finite-ancilla engine. It does
not establish CUDA accuracy, eight-cycle convergence, hardware agreement or
decoder superiority. No simulator evolution fix was indicated by these checks.

| Check | Observed result | Scope |
| --- | --- | --- |
| Deterministic channels vs QuTiP | {summary["channels_passed"]}/{summary["channels_total"]} pass; maximum trace distance {summary["max_channel_trace_distance"]:.3g} | Finite-dimensional loss, dephasing, combination and endpoints |
| CPU/Torch trajectories | {summary["ports_passed"]}/{summary["ports_total"]} pass; maximum common-array difference {summary["max_port_array_error"]:.3g} | Six cardinal states, 24 paths/case, three cycles, 48/96 levels |
| Conditional states | Maximum phase-aligned ket norm error {summary["max_port_ket_error"]:.3g} | Every cycle boundary in the same eighteen cases |
| Large-cutoff numerical gates | 12/12 pass | 4096/5120 levels, 48 paths/case, two cycles |
| Mean-fidelity cutoff equivalence | 1/6 configurations pass; 5/6 inconclusive | Registered band ±.01, all cycle samples |
| complex64 diagnostics | 14 loose deviation checks pass; default norm gates fail | Maximum norm error {summary["max_complex64_norm_error"]:.3g} > 1e-7; production remains unsupported |
| Targeted pre-validation regression | 46 pass, one CUDA skip, 4.45 seconds | Five suites; not a full repository test run |
| CUDA | Unexecuted | This Mac has no CUDA device |

## Methods and provenance

[Registered protocol](../../../../docs/torch_open_system_validation_2026-11-30.md),
[core manifest](../core_v1/manifest.json), [cutoff manifest](../cutoff_v1/manifest.json).
Each run freezes 1,085 source/protocol files, exact configuration, source hashes,
HEAD, dirty-tree status, Python/library versions and the frozen LSTM checkpoint
hash. Source bodies implementing physics have not changed. Active docstrings,
documentation and decoder-grid status metadata were corrected after the runs;
AST/function and shared-source checks are in [the integrity receipt](integrity_receipt.json).

The channel density is a deterministic weighted sum of normalized Torch loss
states and/or Gaussian quadrature over phase rotations. It is compared with
independently integrated QuTiP densities using collapse operators sqrt(kappa) a
and sqrt(gamma_phi) n, following [QuTiP's Lindblad convention, Eq. (3)](https://qutip.readthedocs.io/en/stable/guide/dynamics/dynamics-master.html#the-lindblad-master-equation).
Maximum ODE refinement difference is {summary["max_ode_refinement"]:.3g}; maximum
64-to-128-node quadrature difference is {summary["max_channel_quadrature_refinement"]:.3g}.
These deterministic errors have no Monte Carlo confidence intervals.

End-to-end port checks use common host streams, exact loss-count agreement,
all shared arrays and complete conditional kets. Cases include isolated channels,
combined AR(1) drift, gate/delay/detector/gain/rotation/cooling switches, binned
and smooth resources, changing resource width, Bayes and a frozen LSTM.
The 48/96-level population-gate failures are negative controls retained in raw
evidence; they are not upgraded to physical-accuracy passes.

## Large-cutoff result

Delta=.30; smooth sigma_m=.05 L, L=sqrt(pi), hbar=1. The four NL conditions are
no added noise, loss kappa=.1/cycle, number dephasing gamma_phi=.01/cycle, and
both with independent q/p stationary Gaussian AR(1) displacements (sigma_q=.05 L,
rho=.9). Combined Bayes and frozen LSTM cases use the same physical settings.
Gate/delay durations are zero, cycle time one, detector ideal, unit coupling and
gain, no cooling. All six cardinal states have eight independently generated
trajectories each; case seeds 261130200–261130205 are paired across cutoffs.
There is no new training. Bayes here is `bayes_gaussian`; the grid's heuristic
matched/mismatched parameter mapping is not tested by this study.

The metric is equal-cardinal mean logical-state fidelity at initialization and
each of two cycles. Higher fidelity is better; for convergence the absolute
high-minus-low cutoff difference should remain within ±.01. Intervals below
are stratified paired Student-t intervals, df=7, Bonferroni over 18 samples
(six cases × three cycle samples). Their coverage is approximate with only
eight trajectories per stratum; this is not a distribution-free guarantee.

| Case | Mean difference, cycle 2 | Nominal simultaneous interval | Across all cycles |
| --- | ---: | --- | --- |
{chr(10).join(table)}

![Registered cutoff equivalence check](cutoff_equivalence.png)

Every recorded primitive stage passes: maximum mean/individual boundary
population {summary["max_large_cutoff_mean_edge"]:.3g}/{summary["max_large_cutoff_individual_edge"]:.3g},
maximum norm error {summary["max_large_cutoff_norm_error"]:.3g}, extraction trace
error {summary["max_large_cutoff_extraction_error"]:.3g} and inverse-CDF residual
{summary["max_large_cutoff_inverse_cdf_error"]:.3g}. These gates are necessary;
they do not replace statistical cutoff equivalence or a continuous-time bound.

The wide noisy intervals neither establish an error in the engine nor show
equivalence. Common seed inputs do not ensure identical environmental loss
counts or measured outcomes across different Fock dimensions. Do not treat
per-path cutoff discrepancies as deterministic truncation errors, or a wide
interval containing zero as agreement. No sample sizes or thresholds were
changed after these observations.

## Evidence, execution and next decision

Core phase: {summary["core_seconds"]:.3f} seconds; cutoff phase: {summary["cutoff_seconds"]:.3f} seconds,
including operator construction and evidence writes but excluding Python imports
and source freezing. Maximum process peak RSS {summary["max_process_peak_rss_bytes"] / 1024**3:.3f} GiB.
No guard interruptions; no CUDA/cloud/production decoder-grid run was launched.
The cutoff phase comprises 576 simulated paths across 12 cases; 288 pairs share
seeds across the two cutoffs and must not be called 576 independent comparisons.

Raw evidence: [core channels](../core_v1/channel_checks.json),
[core trajectories](../core_v1/port_checks.json),
[cutoff observations](../cutoff_v1/cutoff_observations.json),
[cutoff intervals](../cutoff_v1/cutoff_comparisons.json), corresponding local
`.npz` files, and both evidence manifests. The analysis rehashed
{checks["sealed_files_verified"]} sealed artifacts, replayed all 18 port pairs,
16 non-endpoint channel densities and all 12 cutoff observations/six intervals.
No new trajectories were generated by analysis.

Next: register an adequately powered noisy-convergence study or a stronger
common-record coupling, retain these five inconclusive results, extend to the
actual eight-cycle horizon, and separately validate CUDA before GPU use.
The finite-duration data/ancilla QuTiP engine and earlier external spot checks
remain distinct evidence; a lumped-port match cannot certify that approximation.

Reproduction commands (fresh output paths required):

```sh
OMP_NUM_THREADS=2 .venv/bin/python -m experiments.validate_torch_reference --phase core --out results/torch_open_system_validation/20261130/core_fresh
OMP_NUM_THREADS=2 .venv/bin/python -m experiments.validate_torch_reference --phase cutoff --out results/torch_open_system_validation/20261130/cutoff_fresh
.venv/bin/python -m experiments.analyze_torch_validation --root results/torch_open_system_validation/20261130 --out results/torch_open_system_validation/20261130/review_fresh
```

The analysis command audits the original immutable `core_v1` and `cutoff_v1` runs;
it does not automatically replace evidence with newly generated runs.
'''
    (out / "report.md").write_text(report)
    shutil.copy2(__file__, out / "analyze_torch_validation.py")
    save(out / "analysis_manifest.json", {"sha256": {str(p.relative_to(out)): sha(p)
                                                       for p in sorted(out.rglob("*")) if p.is_file()}})
    print(json.dumps({"report": str(out / "report.md"), "integrity": checks,
                      "status": summary["status"]}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.root.resolve(), args.out.resolve())


if __name__ == "__main__":
    main()
