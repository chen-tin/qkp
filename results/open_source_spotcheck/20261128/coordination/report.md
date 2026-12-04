# Open-source simulator spot checks — 28 November 2026

Actual Strawberry Fields and GQF source executed in isolated environments. These results support matched components within the registered finite domains.

| Comparison | Completed coverage | Result |
|---|---|---|
| Strawberry Fields phase-space vs Fock GKP extraction | 24 fixed-outcome cases, two axes, two Fock cutoffs and two SF truncations | All registered probe/marginal/outcome checks pass; max marginal discrepancy 8.68e-6, max relative outcome-density discrepancy 2.48e-8 |
| SF Gaussian dissipative map vs actual FiniteGate ensembles | 1,024 paths at each of two cutoffs, coherent data/vacuum ancilla, simultaneous SUM and loss | Conditional density trace distances 6.405e-4 and 6.417e-4; all tested moments within one MC SE |
| GQF author RK4 vs shared cavity-loss references | 36 deterministic cells, 20 numerical refinements, 12 local ensembles of 16,384 paths | Max author–QuTiP trace distance 1.65e-7; max local sampled-density discrepancy 0.00454; all 60 registered observable checks pass |

Native gate consistency disposition, including every preserved failure and subsequent refinement:
[native_evidence.json](../native/native_evidence.json)

## Interpretation and independence

- Component checks at registered finite states, cutoffs, rates and single-extraction horizon only.
- SF GKP checks use a raw filtered logical-zero input and filtered-plus ancilla, with two marginal distributions and four coherent-overlap probes; they are not full-state or full-logical-channel tomography.
- SF Gaussian CPTP X,Y matrices are supplied by the declared analytic Van-Loan bridge; the backend independently applies the map/measurement, not the generator derivation.
- SF noisy cutoffs share 1023 of 1024 integer seed identities; no pooling as 2048 independent paths.
- GQF comparison covers idle cavity loss with stationary qubit only; constructor docstring indentation was repaired in a separate audited copy.
- Native consistency shares QuTiP/operators and retains initial cutoff, seed-adapter, positivity and resource failures.
- Native ideal zero-noise jobs have no Monte Carlo uncertainty; any noisy-job 99% Markov bound is per job, not simultaneous across the suite.
- Deterministic discrepancy/refinement has no Monte Carlo CI; ensemble uncertainty is reported only for appropriate sampled observables.
- No full GKP protocol, hardware, logical-fidelity convention, long-memory, or decoder-performance validation.

All raw arrays, source/package hashes, exact rates/units, states, seeds, cutoffs and commands are retained in the linked child plans and reports. GKP deterministic comparisons have no Monte Carlo intervals. The numerical-runtime fields exclude package installation/import overhead.

## Evidence

- [Parent protocol](protocol.md)
- [SF plan](../strawberryfields/b9cb2b77503dd440/plan.json) / [report](../strawberryfields/b9cb2b77503dd440/report.md) / [readback](../strawberryfields/b9cb2b77503dd440/postrun_audit.json)
- [GQF plan](../gqf/4fc5da1c7a55d74c/plan.json) / [report](../gqf/4fc5da1c7a55d74c/report.md) / [completion](../gqf/4fc5da1c7a55d74c/completion_receipt.json)
- [Combined machine-readable summary](summary.json)
- Parent independently rehashed 174 child-sealed artifacts; zero mismatches.
