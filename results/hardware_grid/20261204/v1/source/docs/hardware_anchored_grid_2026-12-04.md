# Hardware-anchored open-system decoder grid, 4 December 2026

Status: **registered before any run and before its runner exists.** Launch
is gated on the preconditions below. Planned runner:
`experiments/hardware_grid.py`, which is not yet written. Its smoke run must
pass before launch.

This supersedes, for new work, the noise levels of
`experiments/open_system_decoders.py` (grid run `cd461e42e8cdf5a8`). Those
levels are not hardware-anchored:
- loss "stress" 0.1 is outside every experiment;
- dephasing "stress_low" 0.001 is better than hardware;
- AR(1) at 0.05 L with ρ = 0.9 has no measured source.

That grid's results stay as recorded; they are not rerun.

## Question

How do the four decoders compare, in per-cycle logical decay, at noise
settings anchored to superconducting-cavity GKP experiments and along
one-at-a-time sweeps from the Sivak 2023 operating point? This is a
**model-based comparison inside an effective model**: a Steane/homodyne
extraction with sBs-derived transmon jumps (see
`docs/transmon_jumps_2026-12-04.md`). It is not a hardware prediction.

## Units and fixed settings

- Time unit: one cycle (`cycle_time = 1`).
- `loss_rate` = t_cycle/T1. `dephasing_rate` = 2·t_cycle/Tφ, the Lindblad
  D[n] rate.
- Torch lumped backend, complex128, CUDA.
- Δ = 0.30 and 192 logical bins, as in the validated simulator. Sivak's
  Δ = 0.34 is noted but not used.
- Cutoff 5120, subject to precondition P1.
- Fixed physics:
  - detector efficiency 1, detector std 0 (transmon readout errors enter
    through σm and the misassignment channel);
  - `cooling_transmissivity` 1, `control_rotation` 0 (Sivak compensates it
    with virtual rotations);
  - `coupling` = `feedback_gain` = 1, `cross_correlation` 0;
  - schedules stationary within a trajectory;
  - `ancilla_flip_length` 2 (J = 2L).

## Conditions (22)

### Anchors (5)

| Anchor | loss_rate | dephasing_rate | gate / feedback | σm (L) | flip p | misassign p | Sources and assumptions |
|---|---|---|---|---|---|---|---|
| sivak | 0.0163 | 0.0039 | 0.162 / 0.287 | 0.10 | 1.26e-3 | 1.1e-3 | Sivak Tables S1, S3; Sec. S2 (Tφ = 5.1 ms); flip = 0.354 µs/280 µs; misassign from readout fidelities. σm from `docs/hardware.md` |
| sivak_nojump | 0.0163 | 0.0039 | 0.162 / 0.287 | 0.10 | 0 | 0 | Control: the anchor without the jump channels |
| brock | 0.0222 | 0.0050 | 0.114 / 0.202 | 0.10 | 1.20e-3 | 1.1e-3 | Brock Table S I (T1,c = 631 µs, T1,q = 295 µs), Eq. S2 (κφ = (5.6 ms)⁻¹); cycle 2 × 7 µs. **Assumed:** Sivak's absolute gate, feedback and Big-gate durations, Sivak's misassignment rate, σm 0.10 L |
| campagne_ibarcq | 0.020 | 0.0019 | 0.224 / 0.276 | 0.10 | 1.1e-2 | 0 | Table 1 (T_s = 245 µs, T1 = 50 µs); conditional displacement 1.1 µs; readout 0.7 µs. Cycle ≈ 4.9 µs, derived from "a factor of a hundred shorter" than T_s (Sec. VI). Misassignment 0: an echo, not a virtual rotation, cancelled the dispersive rotation (Sivak Sec. S3C). **Assumed:** Tφ = 5.1 ms (not reported), σm 0.10 L |
| future | 0.0020 | 0.00026 | 0.162 / 0.287 | 0.10 | 1.26e-3 | 1.1e-3 | **Projection, uncited:** T1 = 5 ms, transmon n_th = 0.4% (Lachance-Quirion Table SII) with T1,q = 300 µs, giving Tφ ≈ n_th/T1,q = 75 ms; Sivak timing and jumps |

### One-at-a-time sweeps from `sivak` (17)

All other values stay at the `sivak` anchor.

| Axis | Levels | Basis |
|---|---|---|
| loss_rate | 0.001, 0.005, 0.03, 0.05 | Range of t/T1 for ms-scale to ~200 µs cavities |
| dephasing_rate | 1e-4, 0.001, 0.01, 0.03 | From a cold ancilla (Lachance-Quirion) to a hot one (n_th ≈ 10%, T1,q = 50 µs; derived) |
| σm | 0.08, 0.136 L | `docs/hardware.md` calibration bracket |
| ancilla_flip_probability | 0, 5e-3, 1e-2 | Ancilla T1 from 280 µs down to 50 µs (Campagne-Ibarcq) and below |
| misassign_probability | 0, 5e-3 | Readout errors up to about 0.5% (Campagne-Ibarcq: "above 99.5%") |
| displacement (σq, ρ) | white 0.02 L with ρ = 0; drift 0.02 L with ρ = 0.99 | **Uncited assumption.** No experiment measures a white Gaussian kick; the drift form follows Sivak's week-scale retraining (Sec. S4J) |

## Decoders and sample

- Decoders: nearest lattice; Bayes matched; Bayes mismatched; frozen LSTM
  `h256_l3_s0`. They are built with
  `experiments/open_system_decoders.decoder_factory`.
- The matched Bayes decoder uses `bayes_parameters(loss, dephasing, σq, ρ,
  σm, Δ)`. It is **jump-unaware by construction**, and is reported as
  matched to the Gaussian part only.
- 22 conditions × 4 decoders = 88 cells.
- 64 trajectories per cardinal state (384 per cell), 24 cycles.
- Seed 261205001 for every cell, so the four decoders in a condition share
  common random numbers.
- Estimated cost: about 65 s per cell plus about 2 minutes setup, roughly
  1.7 h on the local GPU. Guards: 9 GiB sampled RSS and 4 h. The run refuses
  to overwrite and freezes the protocol, sources, config, git state,
  environment and checkpoint hash.

## Metrics and decision rules

**Primary metric.** For Pauli axis A:
- F̄_A(t) is the mean conditional-state fidelity over the axis's two cardinal
  states.
- γ_A = −ln[(2F̄_A(24) − 1)/(2F̄_A(0) − 1)]/24 per cycle.
- γ̄ = (γ_X + γ_Y + γ_Z)/3, the same average as Sivak's Γ.

**Decoder comparison** (the confirmatory family):
- For each condition, the paired difference Δγ̄ = γ̄(decoder) − γ̄(nearest)
  for the three non-nearest decoders.
- 95% CI from a paired bootstrap over trajectory indices (5,000 resamples,
  resampled jointly within each cardinal state).
- Holm correction over 22 × 3 = 66 tests at familywise α = 0.05, with the
  p-value from the bootstrap distribution's sign.
- "Better" or "worse" only if the Holm-adjusted test rejects. Otherwise "no
  detected difference".
- Cells that fail numerical gates (`quality.Gates` stage gates) are excluded
  from claims and listed.

**Reported descriptively, with no decision:**
- γ_A per axis.
- Sweep curves of γ̄ against each axis.
- The jump-channel share at `sivak`: γ̄(sivak) − γ̄(sivak_nojump).
- The ratio of model γ̄ to hardware at each anchor where it exists. Sivak:
  Γ = (1.82 ms)⁻¹ = 5.41e-3 per cycle. This is not a validation criterion.

No condition, level or decoder is added, dropped, tuned or rerun after
observing results, except by a dated amendment registered before launch (see
P2).

## Preconditions for launch

**P1, cutoff.** `results/cutoff_convergence_replay/20261203/study_v2` must
complete.
- If every cell with loss ≤ 0.0163 and dephasing ≤ 0.001 is "equivalent",
  launch at 5120.
- Otherwise register an amendment first, either a higher cutoff or a replay
  cutoff check for the anchors.
- **Outcome, 4 December:** the registered rule gave 6 equivalent and 50
  support violations, all from rounding-level weight deviations. Under the
  [post-result weight amendment](cutoff_weight_amendment_2026-12-04.md) all
  56 cells, and all 32 P1 cells, are equivalent, so the grid launches at 5120
  with that label.
- The grid's noise is mostly at or below the old "hw" level, but three sweep
  points exceed what that study covers: dephasing 0.01 and 0.03, and loss
  0.05. Their cutoff status is reported from the study's nearest conditions
  and labelled.

**P2, calibration.** `results/transmon_jump_calibration/20261204/v1` must
complete.
- If its decision is "shortfall", one amendment is allowed before launch: add
  a single condition `sivak_stark` with flip p = 1.26e-3 × k, where k is the
  measured Z-axis shortfall factor.
- No other level changes on the basis of the calibration.
- **Outcome, 4 December:** the registered cycle-24 estimator was undefined (the
  model saturates). Under the [decay-estimator amendment](decay_estimator_amendment_2026-12-04.md)
  (cycle 4 for both calibration and grid, registered after the calibration and
  before the grid) the nearest-decoder decision is "shortfall", k = 2.195, so
  `sivak_stark` is added with flip p = 2.77e-3.

**P3, runner.** `experiments/hardware_grid.py` passes a smoke run and tests
for the configuration table (each condition's physics equals this table).

## Limits

- An effective model, not a transmon sBs simulation. A gap to hardware rates
  is expected and is not a failure of the run.
- Lumped noise around an instantaneous measurement. Step 0 supports this for
  cavity loss in the gate, not for every mechanism.
- The Brock, Campagne-Ibarcq and future anchors contain the assumptions
  stated above. The future anchor is a projection.
- Missing mechanisms:
  - syndrome-bit corruption by flips;
  - transmon leakage;
  - Kerr (n²);
  - heating;
  - drifting frequency noise.
