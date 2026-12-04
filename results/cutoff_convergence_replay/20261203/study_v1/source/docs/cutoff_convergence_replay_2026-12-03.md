# Noisy Fock-cutoff convergence by record replay, 3 December 2026

Status: registered before any registered run. Runner:
`experiments/cutoff_convergence_replay.py` (phases `validate` and `study`).

## Question

Is the open-system decoder grid converged in the Fock cutoff at 5120 levels
under every grid noise condition? The 30 November check and grid run
`cd461e42e8cdf5a8` were inconclusive for every noisy cell. Diagnosis on
`cd461e42e8cdf5a8`: with independent sampling at each cutoff, trajectories
that share a seed still decorrelate. A truncation-level change in a sampled
outcome or loss count changes the later path, so paired per-trajectory
fidelity differences reach O(1) under noise. Under stress loss, 195/384
nearest-lattice trajectories differ by more than 0.05 at cycle 8.
Inconclusive therefore reflects low precision, not demonstrated bias.

## Estimator

Sample each trajectory once at the reference cutoff N_r = 5120. Then replay
its latent measurement outcomes and loss counts at a target cutoff N_t,
regenerating every exogenous input (displacements, dephasing angles,
detector noise, resource uniforms) from the same seed. The decoders are
deterministic given the record, so they see identical syndromes. The backend
records log p_N(event | state) for every forced event:
- outcome density: log of the squared norm of the conditioned amplitude, which
  is exactly the inverse-CDF sampler's outcome law (data eigenvalue index
  times resource density);
- loss count: log of the squared norm of the Kraus output.
For cycle t, with w(t) = exp(sum over events in cycles < t of log p_Nt - log p_Nr):

    E_Nt[F(t)] - E_Nr[F(t)] = E_Nr[ w(t) F_Nt(t) - F_Nr(t) ].

The difference is estimated by the paired mean, with a standard error
stratified over the six cardinal states. This identity requires
p_Nr > 0 wherever p_Nt > 0 (support). Support can fail only through
probability mass near the truncation edge, so it is checked through E[w] = 1
and the edge gates (below).

## Validation phase (must pass before the study is interpreted)

V1, self-replay exactness. Replay at the sampling cutoff must reproduce the
run: every shared array, including fidelity, corrections, records,
log-densities, loss counts and stage diagnostics, within ≤1e-12, and
|log w| ≤1e-10.
- Cases: combined loss .1 + dephasing .01 + AR(1) with nearest, matched Bayes
  and frozen LSTM decoders, plus an all-switches nearest case.
- N=96, 4 trajectories per state, 3 cycles, on CPU and on CUDA.
- Also one combined nearest case at N=5120 on CUDA.

V2, reweighting identity. At a fixed cutoff (N=96, Delta=.30), so support is
identical, sample at one physics setting and replay at another. Then compare
the reweighted estimate with direct sampling at the target (independent seed).
- Cases: loss .10→.13; sigma_m .05→.06 L; loss .10→.12 together with
  sigma_m .05→.058 L and dephasing .01.
- 6×1000 trajectories, 3 cycles, nearest decoder.
- Pass: every cycle's |z| ≤ the Student-t critical value at familywise
  α = .05, Bonferroni over 12 tests (3 cases × 3 cycles + 3 mean-weight
  tests), df = 5994. The mean weight must also not differ from 1 at that
  critical value.
- The unweighted replay's z against direct sampling is reported as a power
  check. In a pre-registration scan with 6×1000 trajectories, the unweighted
  estimate missed by about 10 SE in two cases, while the reweighted one
  agreed within 1.2 SE.

## Study phase

The grid of `experiments/open_system_decoders.py`, unchanged:
- conditions: 7 loss/dephasing combinations × displacement {off, AR(1) σq=.05 L ρ=.9};
- decoders: nearest, Bayes matched, Bayes mismatched, frozen LSTM `h256_l3_s0`;
- 56 cells.

Settings: Delta=.30, 192 logical bins, smooth sigma_m=.05 L, 8 cycles,
6 cardinal states × 64 trajectories, seed 261203001. Reference cutoff 5120;
target cutoffs 4096 and 6144. One cutoff is built at a time, and complex128
runs on the local CUDA device, which passed equivalence on 3 December.

**Decision (per cell), on N6144 − N5120:**
- **equivalent:** every cycle 1–8 simultaneous interval lies inside ±0.01.
- **outside_band:** any interval lies entirely outside ±0.01.
- **inconclusive:** otherwise.
- **gate_failure:** stage gates fail at either cutoff. Gates are those of
  `quality.Gates`: mean boundary population <1e-4, individual <.01, norm
  error <1e-7.
- **support_violation:** the final-cycle mean weight differs from 1 at the
  critical value. This takes precedence over equivalence.
- **failed_run:** a run errors, for example a forced loss count exceeds the
  target cutoff.

Simultaneous intervals use Student-t with df = 63 (per-state count − 1),
Bonferroni over 56 cells × 8 cycles = 448.

The grid counts as converged at 5120 only if all 56 cells are equivalent.
N4096 − N5120 uses the same statistics and is reported to show the trend,
with no decision attached. Also reported: unweighted differences, mean weight
per cycle, final effective sample size, maximum |log w|, maximum edge
population, and runtimes.

No result is tuned, rerun or dropped. If the decision is inconclusive, a new
registered plan follows rather than a larger sample under this one.

## Limits

This covers truncation convergence of the lumped complex128 model only. It
does not cover finite-duration dynamics, the Bayes noise mapping, hardware
agreement, or decoder superiority. An equivalent outcome removes the cutoff
qualifier from grid numbers at 5120 levels. It does not make the decoder
differences findings on its own, because their own multiplicity and
registered comparison remain to be specified.

## Resources and evidence

Local only, 2 CPU threads, one cutoff's oscillator in memory at a time.
- Measured before registration: N=6144 setup takes 101 s, peak RSS 5.2 GB,
  1.4 GB of GPU memory.
- Guards: 9 GiB sampled RSS; 15 minutes for validate and 3 hours for study.
- Each run refuses to overwrite, and freezes this protocol, the tracked
  sources (excluding `results/`), the config, git state, environment and
  checkpoint hash.
- Raw NPZ files are local; their hashes go in `evidence_manifest.json`.
- `--smoke` runs check the code path only and are never evidence.
