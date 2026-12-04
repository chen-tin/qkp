# Open-source simulator spot checks — 28 November 2026

User authorization: run bounded comparisons of our open-system engine against
open-source implementations, in parallel. This is implementation verification
within matched finite models, not a full-paper reproduction or hardware study.

## Parallel workstreams

1. **Strawberry Fields:** execute the actual published bosonic phase-space
   backend in an isolated environment; compare shared oscillator preparation,
   Gaussian channels and one SUM/homodyne extraction where supported. Start
   with low-energy controls; a finite-energy GKP target requires matching the
   exponential envelope, logical superposition and quadrature convention.
2. **GQF:** execute pinned author TensorFlow `MESolve`/RK4 source for shared idle
   cavity photon loss. Compare against our sampled loss channel, an analytic
   control and QuTiP density evolution. The author oscillator–qubit sBs model
   does not equal our oscillator–bosonic-ancilla SUM protocol.
3. **Native consistency control:** execute our `FiniteGate.evolve` trajectory
   path and compare ensemble states/conditional instruments against QuTiP
   density-matrix evolution. Sharing QuTiP and Hamiltonian construction limits
   independence; this control isolates trajectory/conditioning consistency.

Primary references and checked read scopes are recorded in RESEARCH_NOTES.md,
28 November, “Open research references for independent simulator verification.”
Strawberry Fields implements Bourassa et al., PRX Quantum2,040315(2021).
GQF accompanies Puviani et al., PRL134,020601(2025).

## Registration and resource bounds

Each workstream freezes its own exact states, cutoffs, axes, coupling,
gate/idle durations, noise operators/rates and units, solver settings,
trajectory counts/seeds, metrics and acceptance rules **before** a scientific
launch. Plan/source/environment hashes and the launch identity are recorded
while active. Readiness smokes, installations and failed controls remain
distinct from scientific results. No changes to historical results or core
physics sources are authorized merely to improve agreement.

Results live under `results/open_source_spotcheck/20261128/{workstream}/`.
Keep immutable upstream code, pinned commits/package wheels, package versions,
adapter code, exact command, raw states/observations and per-run manifests.
Dependency work uses isolated environments, preserving the main `.venv`.
At most ten minutes of initial scientific execution per workstream on local
CPU, with modest low-energy finite dimensions and explicit memory checks.
Installation/readiness work is recorded separately. No cloud resources.

## Comparison rules

- Match `[q,p]=i` and the actual initial state. Strawberry Fields defaults to
  hbar2; compare converted physical quantities or use its supported hbar1
  setting consistently. Equal parameter names do not establish state equality.
- Match Lindblad generators, including the factor of two in dephasing
  conventions, integrated rate×duration, ancilla basis ordering and subsystem
  partial trace. GQF cavity loss does not independently validate oscillator
  number dephasing; qubit dephasing is a different channel.
- Compare unconditional density matrices or linear observables to stochastic
  trajectory **ensembles**, never to one hidden environmental realization.
  For homodyne, condition the averaged joint density at common physical
  outcome values; its conditional state can be mixed.
- Lower density trace distance/outcome total variation/conditional state
  difference is better. State trace, minimum eigenvalue, energy and boundary
  population are separate diagnostics. Specify squared versus root fidelity.
- Monte Carlo uncertainty applies to trajectory averages, using independent
  trajectories as the sampling unit. Report deterministic integrator,
  cutoff, phase-space truncation and quadrature sensitivity without invented
  Monte Carlo intervals. A CI containing zero is not an equivalence test.
- Prespecify numerical tolerances and practical agreement bands per matched
  component. Preserve all failed gates and incomplete targets. A finite-cutoff
  agreement does not certify the infinite oscillator, nominal high-energy GKP
  settings, long memories, decoding superiority or hardware accuracy.

Logical-fidelity comparison is deliberately outside the initial shared-engine
scope: our modular-position scorer and the ideal stabilizer decoder in Shaw
et al. require a separate convention-alignment study.

## Synthesis

The parent report will identify exactly which upstream code executed, which
physics was shared, the primary/reference metrics and uncertainty, numerical
validity, source/config/environment/raw evidence, failed controls and residual
coverage gaps. Native consistency, independent implementation agreement and
physical model validation will be reported separately.
