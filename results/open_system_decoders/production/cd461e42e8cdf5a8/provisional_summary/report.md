# Open-system decoder grid, run cd461e42e8cdf5a8 — PROVISIONAL

**Status: UNVALIDATED.** These are metrics from a saved run, not decoder
findings. The run's own cutoff check (below) does not converge under strong
noise. Decoder differences under stress noise are about the same size as the
differences between the two Fock cutoffs, so they cannot be interpreted.

## Run

- Produced on 1 December 2026 by `experiments/open_system_decoders.py` at
  commit `95330db` (PR #1); all nine recorded source hashes match that commit.
- Local CUDA run (RTX 5080 Laptop GPU), complex128, lumped finite-ancilla model.
  The CUDA path was later shown equivalent to CPU (PR #3); noisy cutoff
  convergence remains unresolved.
- Configuration:
  - Delta=.30, 192 logical bins, smooth measurement resource sigma_m=.05 L.
  - Cutoffs 4096 and 5120, 8 QEC cycles, 6 cardinal states × 64 trajectories (384 per cell), seed 26113001.
  - The same seed is shared by every decoder and both cutoffs, so all differences are paired.
- Noise per cycle:
  - Loss kappa·t: off, hw_sivak = 0.01614 (rough Sivak et al. 2023 anchor), or stress = 0.1.
  - Number dephasing gamma_phi·t: off, stress_low = 0.001, or stress = 0.01. These are stress values only, with no hardware anchor.
  - Displacement: off, or AR(1) with sigma_q=.05 L and rho=.9.
- Decoders:
  - NL: nearest lattice.
  - Bm: Bayes with the derived "matched" noise mapping, a heuristic first-order proxy.
  - Bx: Bayes deliberately mismatched, with doubled sigma and flipped rho.
  - LSTM: the frozen `h256_l3_s0` checkpoint.
- Every stage numerical gate passes in all 112 cells.

## Metric

Six-cardinal-state mean logical fidelity at cycle 8; higher is better. Intervals
are 95% normal, with the SE stratified by cardinal state. They are unadjusted
for the 56 comparisons per table. Δ vs NL and the cutoff difference
(N5120 − N4096) are paired per trajectory. The ±0.01 cutoff band reuses the
30 November protocol's threshold, but here it is a diagnostic, not a
registered decision rule. Full tables: [metrics.csv](metrics.csv),
[cutoff_check.csv](cutoff_check.csv), [summary.json](summary.json).

## Cutoff check: 16 within band, 37 inconclusive, 3 outside

| Noise | Cutoff agreement (N5120 − N4096) |
| --- | --- |
| No dephasing, loss off or hw_sivak (4 conditions) | 16/16 within ±0.01 |
| Stress loss, no dephasing | 7 inconclusive; Bm outside (−0.085) |
| Any dephasing (8 conditions) | 30 inconclusive; Bx outside (+0.062, stress dephasing), Bm outside (+0.060, stress loss + dephasing + AR(1)) |

## Fidelity at cycle 8, N=5120 (± 95% half-width), Δ vs NL [95% CI]

| Loss / dephasing / displacement | NL | Bm Δ | Bx Δ | LSTM Δ |
| --- | --- | --- | --- | --- |
| off / off / off | .9958 ± .0005 | +.0000 | +.0000 | −.0021 [−.0062, +.0020] |
| off / off / AR(1) | .9938 ± .0044 | +.0000 | +.0000 | −.0000 |
| hw / off / off | .9956 ± .0003 | +.0000 | +.0000 | +.0000 |
| hw / off / AR(1) | .9955 ± .0003 | +.0000 | +.0000 | −.0026 [−.0076, +.0025] |
| stress / off / off | .6350 ± .0457 | −.0752 [−.139, −.012] | +.1540 [+.097, +.211] | +.1130 [+.054, +.172] |
| stress / off / AR(1) | .6454 ± .0448 | −.0463 [−.108, +.015] | +.1293 [+.068, +.191] | +.1279 [+.068, +.188] |
| off / low / off | .8352 ± .0362 | −.0030 [−.038, +.032] | −.0221 [−.056, +.011] | −.0103 [−.046, +.025] |
| off / low / AR(1) | .8206 ± .0373 | −.0067 [−.027, +.014] | −.0064 [−.029, +.016] | −.0246 [−.062, +.013] |
| off / stress / off | .5539 ± .0352 | −.0082 [−.035, +.018] | −.0050 [−.048, +.038] | −.0199 [−.066, +.026] |
| off / stress / AR(1) | .5267 ± .0352 | +.0102 [−.000, +.021] | −.0203 [−.061, +.020] | −.0133 [−.053, +.027] |
| hw / low / off | .7761 ± .0409 | +.0354 [+.005, +.066] | +.0047 [−.028, +.038] | −.0101 [−.047, +.026] |
| hw / low / AR(1) | .7631 ± .0417 | +.0106 [−.007, +.028] | −.0050 [−.048, +.038] | −.0226 [−.065, +.020] |
| stress / stress / off | .4952 ± .0353 | +.0001 [−.050, +.050] | +.0150 [−.033, +.063] | +.0256 [−.028, +.079] |
| stress / stress / AR(1) | .4995 ± .0355 | +.0027 [−.041, +.041] | −.0014 [−.051, +.048] | +.0085 [−.041, +.058] |

## What can and cannot be read from this

- **Low noise (first four rows):** cutoffs agree and all decoders are
  indistinguishable at about 0.995. LSTM is the only one that departs, and
  only within its interval. This is the only regime where the numbers are
  numerically trustworthy, and there is nothing to separate the decoders.
- **Stress loss (κt = 0.1):** the largest apparent effects are mismatched Bayes
  and LSTM above NL by about 0.11–0.15, with matched Bayes below NL. The
  cutoff differences in these same cells reach −0.085, and Bm is outside the
  band. That mismatched beats matched also suggests the heuristic loss→σ
  mapping is poor at κt = 0.1. **Treat these differences as hypotheses only.**
- **Dephasing:** fidelity drops to 0.5–0.84, and no decoder separates from NL
  beyond its interval except Bm at hw/low/off (+0.035, unadjusted). Every
  cutoff check is inconclusive or outside the band.
- The run's `scope` field still says no Torch/CPU equivalence check has run.
  That was true when the run was made. CPU (30 Nov) and CUDA (3 Dec)
  equivalence have since passed; cutoff convergence has not.

Reproduce (needs the run's local, gitignored NPZ files):
`python -m experiments.summarize_open_system_grid results/open_system_decoders/production/cd461e42e8cdf5a8 results/open_system_decoders/production/cd461e42e8cdf5a8/provisional_summary`
