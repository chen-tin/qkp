# Results overview

One place for the project's results and visualizations. Everything here is regenerated from committed results by

```sh
python -m experiments.build_overview
```

| Path | Contents |
|---|---|
| [figures/](figures) | December figures (cutoff study, calibration, hardware grid, throughput, gap diagnosis) |
| [tables/](tables) | consolidated CSV tables of the headline numbers |
| [catalog.md](catalog.md) | every committed figure, report and HTML page in the repository, by location |

The run directories under [results/](../results/README.md) remain the evidence of record and are not moved. Earlier figures stay where their studies wrote them, and the catalog lists all of them.

**Scope.** All December numbers come from an effective lumped model (Steane-type homodyne rounds plus sBs-derived ancilla jumps). They compare decoders inside that model and are not hardware predictions. Two post-result amendments apply: a [weight tolerance](../docs/cutoff_weight_amendment_2026-12-04.md) for the cutoff test, and the [cycle-4 decay estimator](../docs/decay_estimator_amendment_2026-12-04.md). Full write-up: [results report](../docs/results_report_2026-12-04.md).

## Hardware-anchored decoder grid (4 Dec)

The grid is 23 conditions × 4 decoders, 92/92 cells passing their numerical gates. Against nearest lattice, with Holm correction over 69 comparisons, **no decoder is better anywhere**:
- Bayes matched: no detected difference in 23/23 conditions.
- Bayes mismatched: worse in 2.
- LSTM 256×3: worse in 19.

Data: [hardware_grid_gamma.csv](tables/hardware_grid_gamma.csv), [hardware_grid_vs_nearest.csv](tables/hardware_grid_vs_nearest.csv).

![grid gamma](figures/grid_gamma.png)

![grid vs nearest](figures/grid_vs_nearest.png)

## Why the model is 17× hardware at the Sivak anchor (4 Dec, exploratory)

Removing cavity dephasing cuts the decay five-fold. Loss, jumps and timing each matter less than 10%. In every valid cell the mean photon number runs from 5 to about 65 over 8 cycles, because the model has no finite-energy envelope stabilization, and dephasing grows with the photon number. Passive cooling makes the decay worse.

Data: [sivak_gap_ablation.csv](tables/sivak_gap_ablation.csv). Write-up: [diagnosis](../docs/sivak_gap_diagnosis_2026-12-04.md).

![ablation](figures/sivak_gap_ablation.png)

## Jump calibration (4 Dec)

The registered cycle-24 estimator is undefined because the model saturates. At cycle 4, nearest lattice's flip response is 0.41 (Y) and 0.46 (Z) of Sivak's, a shortfall, so `sivak_stark` (flip p × 2.19) was added to the grid.

Data: [calibration_flip_fit.csv](tables/calibration_flip_fit.csv).

![calibration decay](figures/calibration_decay.png)

![calibration flips](figures/calibration_flips.png)

## Noisy Fock-cutoff convergence (3–4 Dec)

The registered test flagged 50/56 cells at 6144 vs 5120 levels. Every flag comes from a replay-weight offset below 1e-10. The largest fidelity difference is 7.6e-8, against a band of 0.01. Under the weight amendment, 56/56 cells are equivalent.

Data: [cutoff_cells.csv](tables/cutoff_cells.csv).

![cutoff study](figures/cutoff_study.png)

## Throughput (4 Dec)

The single GPU is limited by FP64: more worker threads add nothing, and the zero-displacement fast path adds about 23%.

Data: [benchmark_workers.csv](tables/benchmark_workers.csv).

![throughput](figures/throughput.png)

## Earlier visual results (Nov)

| What | Where |
|---|---|
| GKP Wigner function, logical error rate, noise trace | [figures/](../figures) |
| E1–E8 decoder experiments (rounds, ρ, σq, σm sweeps, mismatch, switching, timing, horizon) | [results/figures/](../results/figures) |
| Torch open-system validation figures | [results/torch_open_system_validation/20261130/figures_v1](../results/torch_open_system_validation/20261130/figures_v1) |
| QuTiP root-cause review | [results/qutip_reference/root_cause_review_20261119](../results/qutip_reference/root_cause_review_20261119) |
| EC2 production snapshot plots | [results/ec2_runs/…/live](../results/ec2_runs/production_20261119/snapshots/20261120T194213Z/live) |
| LaTeX report (PDF) and its figures | [writeup/report.pdf](../writeup/report.pdf), [writeup/figures/png](../writeup/figures/png) |
| Interactive walkthrough and metrics dashboard (HTML; serve locally, see the [README](../README.md#browse-the-html-reports)) | [writeup/artifact](../writeup/artifact) |
| Simulator validation | [docs/sim_validation.pdf](../docs/sim_validation.pdf) |

Full list: [catalog.md](catalog.md).
