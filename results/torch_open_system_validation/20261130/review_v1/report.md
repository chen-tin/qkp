# Torch open-system validation — 30 November 2026

**CPU channel and port checks passed. Noisy cutoff convergence remains inconclusive.**
This validates selected components of the lumped finite-ancilla engine. It does
not establish CUDA accuracy, eight-cycle convergence, hardware agreement or
decoder superiority. No simulator evolution fix was indicated by these checks.

| Check | Observed result | Scope |
| --- | --- | --- |
| Deterministic channels vs QuTiP | 18/18 pass; maximum trace distance 3.04e-14 | Finite-dimensional loss, dephasing, combination and endpoints |
| CPU/Torch trajectories | 18/18 pass; maximum common-array difference 7.11e-13 | Six cardinal states, 24 paths/case, three cycles, 48/96 levels |
| Conditional states | Maximum phase-aligned ket norm error 5.62e-14 | Every cycle boundary in the same eighteen cases |
| Large-cutoff numerical gates | 12/12 pass | 4096/5120 levels, 48 paths/case, two cycles |
| Mean-fidelity cutoff equivalence | 1/6 configurations pass; 5/6 inconclusive | Registered band ±.01, all cycle samples |
| complex64 diagnostics | 14 loose deviation checks pass; default norm gates fail | Maximum norm error 8.94e-07 > 1e-7; production remains unsupported |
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
Maximum ODE refinement difference is 3.32e-13; maximum
64-to-128-node quadrature difference is 4.66e-16.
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
| No added noise | -0.000006 | [-0.000167, +0.000155] | equivalent |
| Loss | -0.006725 | [-0.063831, +0.050380] | inconclusive |
| Dephasing | -0.037652 | [-0.144461, +0.069156] | inconclusive |
| Combined · NL | +0.057411 | [-0.086496, +0.201318] | inconclusive |
| Combined · Bayes | +0.004110 | [-0.044646, +0.052867] | inconclusive |
| Combined · LSTM | -0.007041 | [-0.150842, +0.136760] | inconclusive |

![Registered cutoff equivalence check](cutoff_equivalence.png)

Every recorded primitive stage passes: maximum mean/individual boundary
population 1.03e-25/1.31e-24,
maximum norm error 6.33e-13, extraction trace
error 3.27e-11 and inverse-CDF residual
1.39e-16. These gates are necessary;
they do not replace statistical cutoff equivalence or a continuous-time bound.

The wide noisy intervals neither establish an error in the engine nor show
equivalence. Common seed inputs do not ensure identical environmental loss
counts or measured outcomes across different Fock dimensions. Do not treat
per-path cutoff discrepancies as deterministic truncation errors, or a wide
interval containing zero as agreement. No sample sizes or thresholds were
changed after these observations.

## Evidence, execution and next decision

Core phase: 0.869 seconds; cutoff phase: 58.622 seconds,
including operator construction and evidence writes but excluding Python imports
and source freezing. Maximum process peak RSS 4.274 GiB.
No guard interruptions; no CUDA/cloud/production decoder-grid run was launched.
The cutoff phase comprises 576 simulated paths across 12 cases; 288 pairs share
seeds across the two cutoffs and must not be called 576 independent comparisons.

Raw evidence: [core channels](../core_v1/channel_checks.json),
[core trajectories](../core_v1/port_checks.json),
[cutoff observations](../cutoff_v1/cutoff_observations.json),
[cutoff intervals](../cutoff_v1/cutoff_comparisons.json), corresponding local
`.npz` files, and both evidence manifests. The analysis rehashed
2243 sealed artifacts, replayed all 18 port pairs,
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
