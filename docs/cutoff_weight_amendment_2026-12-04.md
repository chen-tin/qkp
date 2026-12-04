# Amendment to the cutoff replay study's weight test, 4 December 2026

Amends [the noisy cutoff replay protocol](cutoff_convergence_replay_2026-12-03.md)
and, through it, precondition P1 of the
[hardware-anchored grid protocol](hardware_anchored_grid_2026-12-04.md).

**Registered after the result was seen.** This amendment was written on
4 December 2026, after `study_v2` completed and its registered outcome
(6 equivalent, 50 support violations on N6144 − N5120) was known. It was
approved by the project owner on that date. The registered outcome stays on
record unchanged in
[`study_v2/decisions.json`](../results/cutoff_convergence_replay/20261203/study_v2/decisions.json).
Nothing was rerun, no cell was dropped, and the band, intervals, multiplicity
and gates are unchanged.

## Why

The registered support test flags a cell when the final-cycle mean weight
differs from 1 by more than the critical value (4.12) in standard errors, with
no practical tolerance. In study_v2 the mean weights differ from 1 by
1.7e-12 to 4.9e-11 (N6144). Their standard errors are of a similar size, so
the test flags rounding-level deviations, with |z| up to 25. The effective
sample size stays at the full 384. A weight bias of 1e-11 cannot move a
fidelity difference measured against a ±0.01 band. The test, as written,
detects floating-point behaviour rather than loss of support.

## Amended rule

A cell is a **support violation** only if both hold:
- |mean weight − 1| > **1e-6**, and
- |mean weight − 1| / SE > the registered critical value.

All other rules and their precedence are as registered. The tolerance 1e-6 is
four orders of magnitude below the band and five above the largest observed
N6144 deviation.

## Result under the amendment

Computed by
[`experiments/cutoff_replay_amendment.py`](../experiments/cutoff_replay_amendment.py)
from the saved observations. With the tolerance set to 0 it reproduces all
112 registered statuses exactly.
[Amended decisions](../results/cutoff_convergence_replay/20261203/study_v2_amended/decisions.json).

| Comparison | Equivalent | Other |
| --- | --- | --- |
| N6144 − N5120 (decision) | 56 | 0 |
| N4096 − N5120 (trend only) | 55 | 1 gate failure (N4096) |

- Largest |mean fidelity difference|, N6144 − N5120: 7.6e-8.
- Largest weight deviation: 4.9e-11 at N6144; 7.2e-7 at N4096. The N4096
  value is close to the tolerance, which is noted but carries no decision.
- **P1 is met under the amendment:** all 32 cells with loss ≤ 0.0163 and
  dephasing ≤ 0.001 are equivalent. The grid launches at 5120.

## Reading

Grid results at 5120 carry the label "cutoff validated under the
4 December post-result weight amendment", not an unqualified "cutoff
validated". The three sweep points outside the study's range (dephasing 0.01
and 0.03, loss 0.05) keep the labelling P1 already specified.
