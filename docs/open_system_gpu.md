# Open-system decoder comparison on a GPU trajectory backend

Status, 30 November 2026: **CPU component validation passed; noisy cutoff
convergence inconclusive.** CUDA complex128 equivalence passed on 3 December
(30/30 registered checks). Eighteen deterministic channel
checks against QuTiP and eighteen CPU/Torch trajectory comparisons passed.
All twelve 4096/5120-level two-cycle cases passed numerical gates; only the
no-added-noise control met the registered cutoff-equivalence criterion. The
five noisy/controller comparisons were inconclusive. See the [validation
report](../results/torch_open_system_validation/20261130/review_v1/report.md)
and [registered protocol](torch_open_system_validation_2026-11-30.md).
No decoder advantage or eight-cycle production accuracy follows from these checks.

## Question

Does a decoder with memory (Bayes grid filter, frozen LSTM) still beat nearest
lattice (NL) once the finite-energy Steane-type reference includes real
dissipation, photon loss and number dephasing? The design must be able to show
no advantage. Nothing is tuned on simulation outcomes. The decoders are fixed in
advance, every decoder sees the same host-drawn randomness, and the mismatched
Bayes variant is part of the design from the start.

## Files

- `quantum/torch_reference.py` is a PyTorch port of the finite-ancilla arm of
  `quantum/reference_runner.simulate` with the lumped (instantaneous-gate)
  backend. It also ports `channels.pure_loss` and `channels.dephasing`.
- `experiments/open_system_decoders.py` is the paired decoder grid.
- `tests/test_torch_reference.py` contains interface checks only: decoder
  input, the independent switches, the seed-stream names and CUDA execution.
  It does not validate any numbers.
- `experiments/validate_torch_reference.py` runs the separate numerical checks
  and saves immutable source/config snapshots, raw states and result manifests.

## Model and conventions

- `[q,p]=i`, `L=sqrt(pi)`, and the data code is `Delta=.30`. Scoring uses the
  six-cardinal modular-subsystem logical fidelity, as in
  `docs/qutip_reference.md`. Extraction is the existing SUM plus ideal
  homodyne Kraus update with the smooth continuous resource (`sigma_m/L=.05`
  by default), using the shortest-representative correction.
- Time unit: one QEC cycle (`Physics.cycle_time=1`). With gate and feedback
  durations at zero, all dissipation is applied in the cycle's idle stage
  before the displacement and extraction stages, as in the CPU runner.
- Loss: collapse operator `sqrt(kappa) a`, `loss_rate=kappa*cycle`,
  `eta=exp(-cycle/T1)`, applied as the exact pure-loss Kraus trajectory.
- Dephasing: collapse operator `sqrt(gamma_phi) n`, `dephasing_rate=gamma_phi*cycle`.
  The unravelling is a random rotation `exp(-i theta n)`, `theta~N(0,gamma_phi*t)`,
  and coherences decay as `exp[-gamma_phi t (n-m)^2/2]`.
  **Factor-of-2 caveat:** papers define Tphi differently. If a source defines
  `rho_01 ~ exp(-t/Tphi)` for a qubit-like `(n-m)=1` coherence, then
  `gamma_phi = 2/Tphi` in this convention. Some sources use `gamma_phi = 1/Tphi`
  with collapse operator `sqrt(2 gamma_phi) n`. Convert explicitly before
  entering any hardware number.
- Correlated displacement: an optional AR(1) per-round displacement from
  `reference_noise.sample_noise` (`sigma_q`, `rho`), in independent q/p streams.
  Markovian loss produces essentially no round-to-round correlation, so the
  two assumptions are kept separate. The drift is labelled independent
  provenance and is not a proxy for loss, so it does not double-count the
  explicit loss.
- Switches. Each switch can be set on its own: loss `{off, hw_sivak, stress}`,
  dephasing `{off, stress_low, stress}` and displacement `{off, ar1_stress}`.

| Label | Value per cycle | Provenance |
| --- | --- | --- |
| loss `hw_sivak` | `kappa t = 9.848/610 = 0.01614` | Sivak et al. 2023 (arXiv:2211.09116) T1 and cycle, as already used in docs/hardware.md; a rough anchor only |
| loss `stress` | `kappa t = 0.10` | project stress value |
| dephasing `stress_low`, `stress` | `gamma_phi t = 1e-3`, `1e-2` | project stress values; no primary-sourced cavity Tphi exists in the repo, so there is **no hardware dephasing anchor** |
| displacement `ar1_stress` | `sigma_q=.05 L`, `rho=.90` | project stress value |

The default grid has 7 loss/dephasing combinations × 2 displacement settings,
which makes 14 conditions.

## Decoders and the Bayes mapping

- **NL** (`simulator.sim.NearestLattice`).
- **LSTM**: the frozen `h256_l3_s0.pt` checkpoint used by
  `experiments/qutip_reference.py`. It is present on main. It is not retrained.
- **bayes_matched** (`BayesGridDecoder`, `n_x=96`). Its parameters come only
  from the declared settings, never from realized trajectories:
  - `sigma^2 = sigma_q^2 + (1-eta)/eta + gamma_phi t / (2 tanh Delta^2)`.
  - Loss term: pure loss followed by a quantum-limited amplifier of gain
    `1/eta` is a Gaussian displacement channel. Its added variance, with vacuum
    variance 1/2, follows from the covariance algebra
    `G(eta V+(1-eta)/2)+(G-1)/2 = V+(1-eta)/eta`. The simulated channel is
    not amplified, so this term is a first-order proxy only.
  - Dephasing term: a small rotation shifts q by about `theta p`, and the
    Delta-envelope code has `<p^2> ~ 1/(2 tanh Delta^2)`. This is a heuristic,
    because the induced error grows with |q| and is not a uniform displacement.
  - `rho_eff = rho sigma_q^2 / sigma^2` is the lag-1 correlation of the summed
    process. `sigma_m` is the resource width.
  - The filter has a floor of `sigma >= .01 L`, so the noise-free control still
    defines a filter.
- **bayes_mismatched** is deliberately wrong. It doubles the displacement
  standard deviation and flips rho (`rho_eff>=.45 -> 0`, otherwise `.90`).

## Metrics

For every cycle the experiment reports the stratified six-state mean logical
fidelity with its SE and 95% interval (`experiments.qutip_reference.estimate`),
and the paired difference of each decoder minus NL on the same trajectory
index. The randomness is common: every decoder in a condition uses the same
seed and named host streams. It also reports `per_cycle_error_from_mean`,
equal to `.5(1-((2F_t-1)/(2F_0-1))^(1/t))`, which is a derived summary and not
a sampled Bernoulli rate. Stage gates are the existing `quality.stage_gates`:
norm, boundary population and inverse-CDF residual at every primitive stage.
The modular-extraction trace error is checked when the Oscillator is built.
The decoder-grid CLI does not perform cutoff-equivalence analysis itself.
The separate validation runner applies a registered `±0.01` band to paired
high-minus-low-cutoff mean logical fidelity, with nominal simultaneous
Student-t intervals. Noisy cases were inconclusive at the registered sample size.

## How the GPU backend mirrors the CPU runner

- The CPU `Oscillator` still builds every operator. The torch copy holds the
  real q eigenvectors, and p is `diag(i^n)` times them. The logical operators
  are real or `i`×real, so every basis change is a single real matmul on the
  stacked real and imaginary parts.
- The stage sequence, labels, dissipation placement, measurement sampler
  (auxiliary eigenvalue index plus resource inverse CDF), Kraus update,
  correction sign convention and wrap/shortest-representative feedback all
  follow `reference_runner.simulate` line for line.
- Random numbers are drawn on the host with numpy, from `sample_noise(seed)`
  and the named streams `SeedSequence([seed,7351/7352/7353])`, in the same
  order. Only the state-dependent auxiliary loss index is computed on the
  device and copied to the host for its binomial draw. This keeps
  trajectory-by-trajectory equivalence testable. Eighteen CPU-device cases
  passed, including all recorded common arrays and cycle-boundary conditional
  states; CUDA equivalence has not been tested.
- Decoders run on the host. They receive one argument, the wrapped reported
  syndrome. Loss counts, displacements and latent outcomes are stored only as
  diagnostics.
- complex128 is the default. The backend accepts complex64, but the CLI does not
  expose it until a deviation test exists.
- Not ported: the replay arm, the explicit QuTiP finite-gate backend, the
  binned resource with schedules (which is supported but not exercised), and
  state snapshots.

## Running

```sh
# Smoke (CPU, seconds): cutoff 96, 4 trajectories/state, 2 cycles, all 14 conditions
.venv/bin/python -m experiments.open_system_decoders --smoke

# GPU production; trajectory counts and cutoffs are arguments
.venv/bin/python -m experiments.open_system_decoders --device cuda \
  --cutoffs 4096 5120 --per-state 64 --rounds 8

# One switch alone, e.g. hardware-anchored loss only, no correlated drift
.venv/bin/python -m experiments.open_system_decoders --device cuda \
  --cutoffs 4096 --per-state 64 --rounds 8 --conditions hw_sivak:off --displacement off
```

Outputs go to `results/open_system_decoders/<profile>/<digest>/`:
`result.json`, plus per-case `.npz` raw arrays, which are git-ignored.

Rough memory at N=5120 and complex128: the kets take `N*6*per_state*16` bytes
(about 31 MB at 64 per state), the three logical operators and the eigenvectors
take about 840 MB, plus the matmul temporaries. This estimate is not measured.
On the RTX 5080, FP64 throughput is a small fraction of FP32, so runtime at
production cutoffs is unknown until measured.

## Validated vs not validated

Executed locally on 30 November (the linked manifests define the exact scope):

- 18 deterministic channel checks: exact loss-count summation and 64/128-node
  Gaussian quadrature agree with tighter QuTiP density solutions; maximum
  trace distance `3.04e-14`. Collapse conventions are documented in the protocol.
- 18 CPU/Torch complex128 comparisons at cutoffs 48/96, six cardinal states,
  four trajectories/state and three cycles. Includes no added noise, isolated
  loss/dephasing, AR(1) drift, all supported lumped switches, both resources,
  a changing resource width, Bayes and the frozen LSTM. Maximum shared-array
  difference `7.11e-13`, phase-aligned ket error `5.62e-14`.
- 12 large-cutoff cases: 4096/5120 levels, two cycles, eight trajectories/state,
  six configurations. Every recorded primitive stage passes default gates.
  The no-added-noise control passes the registered mean-fidelity equivalence
  check; the five noisy/controller cases are inconclusive. These are small-sample,
  approximate Student-t intervals, not distribution-free coverage guarantees.
- 14 complex64 deviation diagnostics at small cutoffs passed loose deviation
  tolerances, but violate the default normalization gate (maximum `8.94e-7`
  versus `1e-7`). Complex64 remains unsuitable under the current gates.
- Fresh targeted regression checks: 46 passed and one CUDA check skipped;
  exact command and elapsed time are in the canonical notebook. This is not a
  fresh full-repository test result.

Still required before treating the full decoder grid as physically converged:

1. Noisy cutoff equivalence with adequate precision, under a new registered
   plan; retain the current five inconclusive comparisons.
2. The declared eight-cycle horizon and remaining noise/controller coverage.
   The validation Bayes controller is the existing `bayes_gaussian` controller;
   it does not validate the grid's heuristic matched/mismatched noise mapping.
3. A measured production GPU run. CUDA numerical equivalence passed on
   3 December (30/30 registered checks, maximum difference 3.1e-12; see the
   [CUDA protocol](torch_cuda_equivalence_2026-12-03.md) and
   `results/torch_open_system_validation/20261203/cuda_v2/`).
4. A complex64 strategy that passes the declared numerical gates, if needed.
5. Separate checks of the finite-duration simultaneous Lindblad approximation
   wherever that model is claimed. The Torch backend is a lumped port and does
   not simulate ancilla dissipation during a coupled gate.

Reproduce the CPU validation in fresh output directories:

```sh
OMP_NUM_THREADS=2 .venv/bin/python -m experiments.validate_torch_reference \
  --phase core --out results/torch_open_system_validation/20261130/core_fresh
OMP_NUM_THREADS=2 .venv/bin/python -m experiments.validate_torch_reference \
  --phase cutoff --out results/torch_open_system_validation/20261130/cutoff_fresh
```
