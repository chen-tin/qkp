# Native open-system consistency spot check

shared-QuTiP consistency control; not external independent dynamics or a hardware benchmark

| Job | Paths | Trace distance MC vs density | Frobenius | Gates |
|---|---:|---:|---:|---|
| superposition_p_noisy_Nd32_Na40 | 1024 | 0.0015759 | 0.0018982 | True |

All registered checks pass: True

Actual native calls are retained separately from the batched same-operator extension. QuTiP density and trajectories share operators and solver library. Analytic first moments add a limited independent formula check. Endpoint cutoff gates are not continuous-time or infinite-dimensional guarantees. Conditional densities average hidden bath paths before normalization.

Mean CIs are pointwise normal Monte Carlo intervals; no MC interval is assigned to ODE/cutoff refinement. The Frobenius Markov bound is conservative at nominal99% for independent pure paths and an exact reference.
