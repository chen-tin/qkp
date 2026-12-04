# Torch CUDA equivalence protocol, 3 December 2026

Status: registered before numerical runs. This protocol closes item 3 of
"Still required" in [docs/open_system_gpu.md](open_system_gpu.md) only as far
as numerical equivalence of the CUDA path goes. It extends the
[30 November CPU protocol](torch_open_system_validation_2026-11-30.md) to the
CUDA device; physics, cases, seeds, tolerances and statistics are unchanged
from that protocol unless stated here.

Scope: the lumped, finite-ancilla PyTorch port (`quantum/torch_reference.py`)
executed on a CUDA device in complex128. A pass shows that the CUDA path
reproduces the already-validated CPU paths to the stated tolerances. It does
not establish cutoff convergence, eight-cycle accuracy, the decoder grid's
heuristic Bayes mapping, finite-duration dynamics, hardware agreement or any
decoder advantage. It is not the production decoder-grid run.

## Device

Local NVIDIA GeForce RTX 5080 Laptop GPU (16 GiB) under WSL2. Exact Torch,
CUDA runtime, driver and device properties are frozen in the run manifest.
complex64 is not tested (it already fails the default norm gate on CPU).

## Part A — CUDA vs CPU reference runner (mirrors the core port checks)

Same nine cases as the core phase (off, loss, dephasing, combined, bayes,
lstm, all_switches, binned, width_schedule), cutoffs 48 and 96, Delta=.30,
logical bins 96, six cardinal states x 4 trajectories, 3 cycles, case seeds
261130100+i. Compare `reference_runner.simulate` (CPU, NumPy) with
`torch_reference.simulate` on CUDA, complex128.

Pass per case: maximum absolute difference over every shared recorded array
<=1e-8; phase-aligned conditional-ket norm difference at every cycle boundary
<=1e-8; loss counts identical; stage labels identical. Also reported (no
decision): the CUDA vs Torch-CPU differences on the same case.

## Part B — CUDA vs Torch CPU at production cutoffs (mirrors the cutoff phase)

Same six cases as the cutoff phase, cutoffs 4096 and 5120, Delta=.30, logical
bins 192, six cardinal states x 8 trajectories, 2 cycles, case seeds
261130200+i. For each case run Torch on CPU and on CUDA (complex128) in the
same process from the same CPU `Oscillator`.

Pass per case: same three agreement criteria as Part A (arrays <=1e-8, aligned
kets <=1e-8, identical loss counts and stage labels), and the CUDA run passes
the existing numerical gates (stage gates, extraction trace error <=1e-7,
inverse-CDF residual <=1e-10).

Reported, no decision:
- CUDA run-to-run reproducibility: each CUDA case is run twice with the same
  seed; maximum shared-array and ket differences.
- Cross-platform drift: maximum fidelity difference between this CUDA run and
  the committed macOS CPU observations in
  `results/torch_open_system_validation/20261130/cutoff_v1/cutoff_observations.json`.
- Runtime: CPU setup seconds, per-case CPU and CUDA wall seconds (CUDA timed
  with device synchronization), and peak CUDA memory allocated per case.
  These are two-cycle, 48-trajectory timings, not a production-run estimate.

Deterministic agreement errors carry no Monte Carlo intervals. Any failure is
preserved; no tolerance change, tuning or rerun replaces a registered result.
A discrete divergence (a different loss count, sampled outcome or decoder
correction) is a failure, recorded with the first diverging cycle.

## Resource limits and evidence

Serial local execution, BLAS/Torch CPU at 2 threads. Stop at 15 minutes or
sampled process RSS 9 GiB (this WSL2 host has 11 GiB). No cloud allocation.
Runner: `experiments/validate_torch_reference.py --phase cuda`. Each run
refuses overwrite and freezes this protocol, source snapshots, git state,
environment, device properties, config, raw arrays, per-case observations,
completion status and artifact hashes. A `--smoke` run (two cases, reduced
size) exercises the code path only; it is never evidence for this protocol.

## Amendment, 3 December 2026 (before run cuda_v2)

Run `cuda_v1` completed under this protocol (30/30 pass) but its source
snapshot copied every tracked `.py` file, including the frozen snapshots of
earlier runs under `results/` (3,422 files, 44 MB). For the cuda phase only,
`freeze()` now skips tracked files under `results/`. Nothing else changes:
cases, seeds, tolerances and decision rules are identical. The registered
evidence run is `cuda_v2`; `cuda_v1` is retained locally, uncommitted, and its
outcome is reported alongside.
