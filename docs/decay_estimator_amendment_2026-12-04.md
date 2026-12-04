# Amendment: decay estimator at cycle 4, and the `sivak_stark` condition, 4 December 2026

Amends the [jump calibration protocol](transmon_jumps_2026-12-04.md) (P2) and
the [hardware-anchored grid protocol](hardware_anchored_grid_2026-12-04.md).

**Registered after the calibration result was seen, before the grid ran.**
Approved by the project owner on 4 December 2026 ("continue the runs"), after
being told that the registered calibration was undefined. For the
calibration this is a post-result change and is labelled so. For the grid it
is fixed before any grid cell is simulated.

## Why

At the Sivak anchor the model decays at about 0.06–0.26 per cycle. Sivak's
hardware rates are 4.5e-3 (X, Z) and 7.2e-3 (Y). By cycle 24, 2F̄ − 1 is near
0 or negative, so the registered estimator
γ_A = −ln[(2F̄_A(24) − 1)/(2F̄_A(0) − 1)]/24 is undefined for every decoder
([registered outcome](../results/transmon_jump_calibration/20261204/v1/report.md)).

## Change

- **Estimator cycle t = 4** instead of 24, in both the calibration and the
  grid: γ_A = −ln[(2F̄_A(4) − 1)/(2F̄_A(0) − 1)]/4. Everything else is unchanged:
  bootstrap, slopes, Holm family of 66, decision bands.
- **How t was chosen (seen data):** the largest cycle at which the base
  2F̄ − 1 stays at or above 0.3 on every axis for every calibration decoder
  (LSTM Y is 0.33 at t = 4 and 0.23 at t = 5).
- **The grid still simulates 24 cycles.** The cycle-24 estimate is reported
  descriptively, with no decision.
- **Deciding decoder for P2:** nearest lattice. The protocol did not name one;
  the registered prediction was derived for nearest, so nearest is used.

## Calibration result under the amendment

[Amended analysis](../results/transmon_jump_calibration/20261204/v1/amended_gamma_cycle_4/report.md),
from the saved arrays, with no new simulation.

| Decoder | Decision | Ratio to Sivak, Y [95% CI] | Ratio to Sivak, Z [95% CI] |
| --- | --- | --- | --- |
| nearest (deciding) | shortfall | 0.41 [0.03, 0.84] | 0.46 [0.11, 0.86] |
| bayes_matched | shortfall | 0.30 [−0.09, 0.74] | 0.01 [−0.41, 0.41] |
| lstm_256x3_s0 | shortfall | 0.04 [−0.84, 0.92] | 0.65 [0.04, 1.31] |

The intervals are wide. With the estimator at cycle 4, the bootstrap SE of Δγ
is about 0.02 per cycle.

## Consequence: `sivak_stark`

P2 allows one condition after a "shortfall": `sivak_stark`, with flip
p = 1.26e-3 × k, where k is the measured Z-axis shortfall factor.
- k = 1/0.4556 = **2.195**, so p = **2.77e-3**.
- The 95% interval of the Z ratio, [0.11, 0.86], gives k between 1.17 and 8.8.
  Only the point value is used.

The grid then has 23 conditions × 4 decoders = 92 cells.

## Labels on grid results

- "Cutoff validated under the 4 December post-result weight amendment."
- "Decay rates from cycle 4 under the 4 December estimator amendment; the
  model decays 13–36× faster than the hardware at the Sivak anchor."
