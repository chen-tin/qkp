# Results report — 4 December 2026

Four runs on one RTX 5080 Laptop GPU: the noisy cutoff study, the worker benchmark, the transmon-jump calibration and the hardware-anchored decoder grid. Every figure below is generated from committed results by `python -m experiments.report_figures docs/figures/results_2026-12-04`.

**Scope.** Everything here is an effective lumped model (Steane-type homodyne rounds plus sBs-derived ancilla jumps). These are comparisons inside that model, not hardware predictions. Two amendments were made after results came in, and both are labelled wherever they apply:

- [cutoff weight amendment](cutoff_weight_amendment_2026-12-04.md): a replay weight counts as a support violation only if it is more than 1e-6 from 1 *and* past the critical z.
- [decay-estimator amendment](decay_estimator_amendment_2026-12-04.md): decay is read at cycle 4, not the registered cycle 24.

## Headline

| Run | Outcome |
|---|---|
| Cutoff study (168 cells) | As registered, P1 was **not met**: 50/56 cells were flagged as support violations. Under the weight amendment, **56/56 are equivalent** at 6144 vs 5120 levels, so the grid uses a 5120 cutoff. |
| Worker benchmark | Throughput is limited by FP64 on the GPU. More threads add nothing (435–438 cells/h); the zero-displacement fast path adds about 23% (537 cells/h). |
| Jump calibration (18 runs) | The registered cycle-24 estimator is **undefined** because the model saturates. Under the cycle-4 amendment the result is a **shortfall**: the flip response is 0.41–0.46 of Sivak's, so `sivak_stark` (flip p × 2.19) was added. |
| Hardware grid (92 cells) | 92/92 cells passed their numerical gates. Against nearest lattice, with Holm correction over 69 comparisons, **no decoder is better anywhere**. Bayes matched shows no detected difference in 23/23 conditions, Bayes mismatched is worse in 2/23, and the LSTM is worse in 19/23. |
| Open problem | At the Sivak anchor, model decay is **18–32×** the hardware rate Γ̄ = 5.41e-3 per cycle. This is not yet explained. |

## 1. Cutoff convergence by record replay

![cutoff study](figures/results_2026-12-04/cutoff_study.png)

Each of the 56 noisy cells was replayed at 6144 Fock levels against 5120. The registered support test flagged 50 cells, but every flag (red) comes from a mean replay weight that differs from 1 by less than 1e-10. Those offsets are significant only because the weight spread is tiny. The largest |w − 1| is 4.9e-11, and the largest fidelity difference over cycles 1–8 is 7.6e-8, against an equivalence band of 0.01. Data: [`results/cutoff_convergence_replay/20261203`](../results/cutoff_convergence_replay/20261203).

## 2. Jump calibration (P2)

![calibration decay](figures/results_2026-12-04/calibration_decay.png)

At the Sivak anchor with no added flips, the logical signal 2F − 1 for every decoder is near zero well before cycle 24, where the registered estimator reads γ. The dashed line is the hardware decay. This saturation is why the estimator was moved to cycle 4.

![calibration flips](figures/results_2026-12-04/calibration_flips.png)

For nearest lattice, the added decay rises with ancilla flip probability at 0.41× (Y) and 0.46× (Z) of Sivak's measured sensitivity. Both confidence intervals exclude 1, so the registered decision is a **shortfall**. The Stark factor is k = 1/ratio_Z = 2.19, which gives the `sivak_stark` condition flip p = 2.77e-3. Data: [`results/transmon_jump_calibration/20261204/v1`](../results/transmon_jump_calibration/20261204/v1/amended_gamma_cycle_4/report.md).

## 3. Hardware-anchored decoder grid

![grid gamma](figures/results_2026-12-04/grid_gamma.png)

The setup is 23 conditions × 4 decoders, 64 trajectories per cardinal state, 24 cycles, cutoff 5120, with γ read at cycle 4. The run took 3,625 s with 0 failed runs and 0 gate failures. Every condition sits far to the right of the hardware rate (dashed line). Only the lowest-dephasing sweeps and the `future` anchor come within a factor of 2–5.

![grid vs nearest](figures/results_2026-12-04/grid_vs_nearest.png)

Each decoder is compared with nearest lattice by a paired bootstrap Δγ̄. Holm correction is applied over all 69 comparisons: the registered 66 plus 3 for `sivak_stark`, which is slightly stricter than registered. All 21 rejections are "worse". The Bayes matched decoder's point estimate is below zero in several sweeps, at high loss and large σ_m, but none survives correction.

Descriptive results, with no decision attached:
- The jump channels' share of γ̄ at `sivak` is 0.001–0.007 per cycle, against γ̄ ≈ 0.1.
- γ̄ is driven mostly by dephasing. It is 0.008–0.016 at dephasing 1e-4 and 0.5 at 3e-2.

Data: [`results/hardware_grid/20261204/v1`](../results/hardware_grid/20261204/v1/report.md).

## 4. Throughput

![throughput](figures/results_2026-12-04/throughput.png)

The benchmark ran 4-cycle cells at N = 5120. The grid ran at 2 workers with the fast path on, which gave about 96 of its 24-cycle cells per hour. Data: [`results/benchmark_workers/20261204/workers.json`](../results/benchmark_workers/20261204/workers.json).

## What this does and does not show

- **It shows** that, in this model at these anchors, neither Bayes decoder improves on nearest lattice, and the frozen LSTM is worse in most conditions.
- **It does not show** hardware behaviour. The model decays 13–36× faster than the hardware at the Sivak anchor, so absolute rates and any decoder ranking that depends on the noise level need that gap explained first.
- **Next step:** diagnose the gap at the Sivak anchor. Candidates include the dephasing scale, the envelope Δ and the round structure. Re-run the anchors only once the base decay is within a small factor of hardware.
