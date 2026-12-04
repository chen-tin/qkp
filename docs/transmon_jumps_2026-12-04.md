# Transmon-ancilla jump channels, 4 December 2026

Status: step 0 and implementation done; calibration registered here before
its run. Code: `quantum/transmon_jumps.py`, wired into
`quantum/torch_reference.py` and `quantum/reference_runner.py`. Step 0:
`experiments/ecd_error_model.py`. Calibration runner:
`experiments/transmon_jump_calibration.py`. Tests: `tests/test_transmon_jumps.py`.

## Why

Our trajectory model is a Steane-type extraction: a finite-energy GKP
ancilla, a SUM gate and homodyne readout. The superconducting GKP experiments
use small-Big-small (sBs) with a transmon ancilla instead: Sivak et al. 2023
[arXiv:2211.09116], Campagne-Ibarcq et al. 2020 [arXiv:1907.12487] and Brock
et al. 2025 [arXiv:2409.15065]. In those experiments the dominant or leading
logical error comes from the transmon, and it enters as discrete jumps:
- Campagne-Ibarcq, Sec. VI: bit flips and the finite correction rate are
  "about half" each.
- Sivak, Fig. S22: sensitivity to the transmon T1 is 65× the sensitivity to
  its dephasing.
- Brock: transmon bit flips are among the three largest sources.

Our model had no knob for these jumps. The scope (4 December) named three
candidate additions:
1. transmon bit-flip jumps;
2. cavity loss that grows with the ECD amplitude;
3. readout-misassignment rotations.

## Step 0: what an ECD does under loss and transmon decay (done)

`experiments/ecd_error_model.py` simulates an echoed conditional displacement
in QuTiP: a qubit plus the oscillator, H = (χ/2)σ_z n, with instantaneous
displacements and π pulse, following Eickbusch et al. 2022
[arXiv:2111.06414]. Constants: χ/2π = 46.5 kHz and T1 = 606 µs (Sivak Table
S1), |β| = √(2π) (Sivak Table S2, Big step), Δ = 0.34 (Sivak Sec. S4). The
intermediate amplitude α₀ ∈ {2, 4, 8, 12}; at α₀ = 12 the gate takes 0.716 µs,
matching Sivak's 708 ns Big layer (Table S3). Evidence:
`results/ecd_error_model/20261204/v1/result.json` (code at c369568 plus the
uncommitted runner; the runner is committed with this document).

**A, loss.** κ was set to 5× Sivak to stay above solver tolerance; the
effects are first order in κ. The metric is loss per κt of three quantities,
read after undoing the ideal gate:
- the stabilizers |⟨D(√(2π))⟩| and |⟨D(i√(2π))⟩|;
- the ancilla coherence ⟨σ_x⟩.

| α₀ | gate (µs) | stab_q real / lumped | stab_p real / lumped | ancilla σ_x real / lumped |
|---|---|---|---|---|
| 2 | 4.64 | 2.091 / 2.090 | 2.062 / 2.062 | 1.42 / 1.57 |
| 4 | 2.18 | 2.078 / 2.074 | 2.062 / 2.062 | 1.17 / 1.57 |
| 8 | 1.08 | 2.073 / 2.063 | 2.060 / 2.060 | 1.17 / 1.57 |
| 12 | 0.72 | 2.075 / 2.059 | 2.059 / 2.059 | 1.22 / 1.57 |

"Lumped" is our simulator's model: plain data loss for half the gate time
before an ideal gate and half after. Stabilizer damage per κt agrees with the
lumped model to within 0.8% and does not grow with α₀. The large intermediate
displacement is common to both qubit branches, so its loss terms are
coherent. **Decision: no loss multiplier for the ECD amplitude. Candidate 2
is dropped.**

**B, transmon decay.** The data starts in vacuum and a single σ₋ jump occurs
at fraction f of the gate. The displacement error is (1 − f)·β along the β
direction, to within 0.1% for f from 0.025 to 0.975. The sign depends on the
branch: + for decay in the first half, when the qubit started in |e⟩, and −
in the second half. In quadrature units, |β|√2 = 2L.

## Channels (implemented)

All parameters are fields of `quantum.quality.Physics`, default 0 (off). The
channels exist only in the lumped backend and the `finite_ancilla` arm.

**Ancilla flip.**
- Each syndrome round, with probability `ancilla_flip_probability`, the
  quadrature conjugate to the one being corrected is kicked by
  J·(1 − f)·s(f), where J = `ancilla_flip_length`·L (default 2, so J = 2L),
  f ~ U[0, 1], and s = +1 if f < 1/2, −1 otherwise. This is the step 0B law.
- The kick is applied after the round's measurement. A displacement of the
  conjugate quadrature commutes with that measurement.
- Hardware anchor: p = (T_Big/2)/T1ᵗ = 0.354 µs / 280 µs = 1.26e-3 per round
  (Sivak Tables S1 and S3; the qubit spends half the Big gate in |e⟩).
  Sivak calls their analogous estimate "an optimistic lower bound", because
  T1ᵗ degrades during the gate.
- Omitted: the small steps (|β| = 0.2) and the syndrome-bit corruption a
  decay also causes in sBs, which has no counterpart in a continuous
  syndrome.

**Readout misassignment.**
- With probability `misassign_probability` per round, the oscillator is
  rotated by exp(−iθn), θ = ±u·`misassign_angle`, with u ~ U[0, 1] and the
  sign uniform.
- Source: Sivak Sec. S4, misread outcomes give an "erroneous rotation angle
  distributed in the range 0.0−0.6 radians". The rotation that would have
  been applied for the other outcome differs by χ·t_reset = 2π × 46.5 kHz ×
  2.332 µs = 0.68 rad (*derived*).
- Anchor: p ≈ 0.9 × (1 − 0.9997) + 0.1 × (1 − 0.9914) ≈ 1.1e-3, from Sivak's
  readout fidelities and the ~0.9 probability of a g outcome (Sec. S3).
  *Derived*.

**Randomness.** Both channels draw from their own streams,
SeedSequence([seed, 7355]) and SeedSequence([seed, 7356]), on the host, and
are shared by the CPU and CUDA backends. When a channel is off nothing is
drawn and no stage is logged. When it is on, every trajectory draws every
round, so a sweep in p uses common random numbers. Jumps do not depend on
the state, so cutoff replay regenerates them from the seed and the
reweighting identity is unchanged.

## Checks run (4 December)

- `tests/test_transmon_jumps.py`, 14 passed. Covers:
  - the law of each sampler;
  - stream independence;
  - the kick moving the next conjugate outcome (paired, in expectation);
  - torch against the NumPy runner, with identical jumps;
  - exact self-replay with jumps;
  - rejection of invalid settings;
  - CPU against CUDA.
- The 172 other tests that touch these modules pass. The 8 that fail also
  fail at the base commit c369568: they need untracked result files.
- Default-path identity: with loss 0.1, dephasing 0.01, stage timing and
  control rotation, for nearest, Bayes and LSTM decoders, all 138 output
  arrays of both backends are bit-identical between c369568 and this code.

## Calibration (registered; not yet run)

Question: does the flip channel, at its derived anchor, account for Sivak's
measured sensitivity of logical decay to the transmon T1, dγ_Z/dγ₁ᵗ = 0.17
and dγ_Y/dγ₁ᵗ = 0.25 (Fig. S22)?

**Model.** Torch backend, CUDA, complex128. Cutoff 5120, Δ = 0.30, 192
logical bins (the grid's settings). Resource width σm = 0.10 L, the value in
`docs/hardware.md` that reproduces Sivak's p_X. Other settings:
- displacement channel off (σq = 0);
- loss_rate 0.0163, dephasing_rate 0.0039;
- gate_duration 0.162, feedback_delay 0.287 (Sivak Table S3; idle 0.102).

**Settings.**
- base;
- flip p ∈ {1.26e-3, 5e-3, 2e-2};
- misassignment p ∈ {1.1e-3, 1e-2} with angle 0.68.

**Decoders.** nearest; Bayes matched (the Gaussian mapping of loss and
dephasing; it is jump-unaware); frozen LSTM `h256_l3_s0`.

**Sample.** Seed 261204001, shared by all settings (common random numbers).
24 cycles, 64 trajectories per cardinal state.

**Metric.**
- For a Pauli axis A, F̄_A(t) is the mean fidelity over the axis's two
  cardinal states.
- The decay rate is γ_A = −ln[(2F̄_A(24) − 1)/(2F̄_A(0) − 1)]/24 per cycle.
- Δγ_A is the difference from base. Its SE is a paired bootstrap over
  trajectory indices (2,000 resamples).
- The flip slope g_A is a least-squares fit through the origin of Δγ_A on p,
  over the three flip settings.
- Conversion to Sivak's quantity: γ₁ᵗ = 2p/T_Big and t_cycle = 9.848 µs, so
  dγ_A/dγ₁ᵗ = g_A·T_Big/(2 t_cycle) = 0.0359·g_A.

**Pre-registered prediction** (derived, nearest decoder). A flip in one
quadrature corrupts one logical Pauli with probability ½, since the kick is
uniform over half a 2L cell. Hence g_Z ≈ g_X ≈ 1 and g_Y ≈ 2, which gives
dγ/dγ₁ᵗ ≈ 0.036 (Z) and ≈ 0.072 (Y). That is a factor of 4.7 (Z) and 3.5 (Y)
below Sivak.

**Decision rule.**
- "Explains": the measured S_Z and S_Y both lie within [0.5, 2]× Sivak's
  values.
- Otherwise, report the shortfall factor per axis together with its
  bootstrap interval.
- No parameter is tuned after the run.

**Also reported.**
- Misassignment cost per event, Δγ_A/p, at each p.
- Base γ_A against Sivak's T_X = T_Z = 2.20 ms and T_Y = 1.36 ms, i.e.
  4.5e-3 and 7.2e-3 per cycle.
- Numerical gates, maximum edge population, and runtimes.

**Limits.** This is an effective model: a Steane/homodyne extraction with
sBs-derived jumps, not a transmon sBs simulation. A match in slope does not
validate the protocol equivalence.
