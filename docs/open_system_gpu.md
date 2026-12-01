# Open-system decoder comparison on a GPU trajectory backend

Status, 30 November 2026: **implemented, UNVALIDATED.** No output of this
backend or experiment is a result. The validation checks listed at the end
have not been run. The smoke configuration has been executed once, only to
confirm that the code runs end to end.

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
No cutoff-equivalence analysis is implemented yet. The `±0.01` band convention
applies once it is.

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
  trajectory-by-trajectory equivalence testable. It has not been tested.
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

Done:
- The existing test suite still passes, apart from failures that were already
  present before this change (see the PR).
- The interface tests in `tests/test_torch_reference.py` check that a decoder
  receives only the wrapped reported syndrome, that each switch runs alone, that
  the host seed-stream naming matches the CPU runner, and that the CUDA path
  executes (when available).
- `--smoke` ran end to end on CPU. The CUDA path also executed at smoke size on
  one condition. This confirms execution only.

**Not done (required before any number is interpreted):**
1. Torch vs CPU `reference_runner.simulate` equivalence under shared random
   inputs, trajectory by trajectory, on CPU and CUDA devices.
2. Torch channel ports vs QuTiP `mesolve` at small cutoff: loss decay and
   dephasing coherence decay.
3. The noise-free limit reproduces the existing no-dissipation reference.
4. Fock-cutoff convergence: paired fidelity differences within ±0.01 and
   stage gates passing at the production cutoffs. At smoke cutoff 96 every
   stage gate fails, as expected for such a small basis.
5. A production GPU run, with measured runtime and memory.
6. A complex64 deviation test, before complex64 is used for anything.
