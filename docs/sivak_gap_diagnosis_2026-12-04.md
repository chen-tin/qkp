# Diagnosis: model decay at the Sivak anchor is 17× the hardware rate

Exploratory, not registered. Script: `experiments/sivak_gap_ablation.py`. Data: [`results/sivak_gap_ablation/20261204/v1/ablation.json`](../results/sivak_gap_ablation/20261204/v1/ablation.json).

## Setup

Each cell is the grid's `sivak` anchor with one ingredient removed or changed. All cells use:
- the nearest-lattice decoder;
- cutoff 5120;
- 64 trajectories per cardinal state;
- 8 cycles;
- the grid seed.

γ is the mean over axes at cycle 4, as in the amended grid. Hardware Γ̄ = 5.41e-3 per cycle.

## Results

| cell | γ (cycle 4) | × hardware | mean photons, cycles 0 / 4 / 8 | valid |
|---|---|---|---|---|
| sivak | 0.094 | 17 | 5.1 / 36 / 65 | yes |
| no loss | 0.092 | 17 | 5.1 / 37 / 69 | yes |
| no jumps | 0.092 | 17 | 5.1 / 35 / 64 | yes |
| no gate/feedback timing | 0.084 | 16 | 5.1 / 36 / 68 | yes |
| **no dephasing** | **0.018** | **3.4** | 5.1 / 35 / 63 | yes |
| no loss, no dephasing | 0.012 | 2.2 | 5.1 / 36 / 69 | yes |
| σm only (no cavity, jumps, timing) | 0.008 | 1.5 | 5.1 / 36 / 69 | yes |
| Δ = 0.34 | 0.110 | 20 | 3.8 / 33 / 64 | yes |
| Δ = 0.25 | 0.118 | 22 | 7.5 / 39 / 67 | yes |
| passive cooling η = 0.98 / 0.95 / 0.90 / 0.80 | 0.110 / 0.163 / 0.353 / 0.583 | 20–108 | n̄ at cycle 8: 60 / 54 / 44 / 27 | yes |
| cooling 0.90, no dephasing | 0.211 | 39 | 5.1 / 32 / 48 | yes |
| σm = 0.01 L (and `only_cavity`, `floor*`) | — | — | reaches ~2,200 by cycle 4 | **no**: boundary mass 0.75–0.94 |

## Findings

1. **Cavity dephasing causes about 80% of the gap.** Removing it lowers γ from 0.094 to 0.018. Removing loss, the transmon jumps or the timing each changes γ by less than 10%.
2. **Dephasing is expensive because the photon number runs away.**
   - In every valid cell n̄ grows from 5 to about 36 by cycle 4 and about 65 by cycle 8, whatever the physics.
   - A phase error θ moves lattice peaks by about θ√(2n̄). With √0.0039 ≈ 0.062 rad per cycle, that is about 0.54 at n̄ = 38, against a correctable L/2 = 0.89. This gives roughly a 10% error rate per quadrature per round, which matches γ ≈ 0.1.
   - At hardware's n̄ ≈ 5 the same dephasing would be negligible.
   - This growth is also why the signal is gone before cycle 24, which is what forced the [estimator amendment](decay_estimator_amendment_2026-12-04.md).
3. **The growth comes from the syndrome measurement itself.**
   - Each finite-width homodyne round narrows the peaks and widens the envelope, and the lumped model has no step that restores the envelope.
   - Hardware sBs is dissipative envelope stabilization and holds n̄ fixed.
   - With σm → 0.01 L the energy diverges past the Fock cutoff, which is why those cells are invalid.
4. **Passive cooling does not substitute for stabilization.** As a pure-loss channel it lowers n̄ a little (60 → 27 at cycle 8) but adds displacement noise faster, so γ rises monotonically with cooling strength, with or without dephasing.
5. **Δ is not the lever.** The initial envelope is erased by the growth within a few rounds.
6. **There is a residual floor of 1.5–2.2× hardware** with no cavity noise at all: measurement noise acting on the grown state.

## Consequence

The 13–36× gap is a missing-mechanism error, not wrong hardware parameters. The effective Steane/homodyne model has no finite-energy envelope stabilization, so at hardware dephasing it runs at 7–13× the hardware photon number.

The grid's decoder comparisons stand as statements about this model. Absolute rates, and the dephasing-dominated parts of the ranking, would change under a stabilized model.

## Next step (proposed)

1. Add an envelope-preserving correction step, for example finite-energy (sBs-style) small-displacement trimming or a Δ-damped feedback.
2. Check that n̄ stays near 1/(2Δ²) over 24 cycles.
3. Re-run this ablation and then the Sivak anchor.
4. Register the fix before re-running the grid.

Caveats: single seed, 64 trajectories per state, no intervals on γ, exploratory design.
