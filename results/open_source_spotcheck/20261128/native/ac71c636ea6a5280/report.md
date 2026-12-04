# Native open-system consistency spot check

shared-QuTiP consistency control; not external independent dynamics or a hardware benchmark

| Job | Paths | Trace distance MC vs density | Frobenius | Gates |
|---|---:|---:|---:|---|
| coherent_q_ideal_Nd12_Na16 | 1 | 1.6396e-08 | 1.5551e-08 | False |
| coherent_q_noisy_Nd12_Na16 | 1024 | 0.0016378 | 0.0020179 | False |
| coherent_p_noisy_Nd12_Na16 | 1024 | 0.00073246 | 0.0009626 | False |
| superposition_q_noisy_Nd12_Na16 | 1024 | 0.0052117 | 0.0062999 | True |
| superposition_p_noisy_Nd12_Na16 | 1024 | 0.0028066 | 0.0035506 | False |
| coherent_q_ideal_Nd16_Na24 | 1 | 2.4218e-08 | 2.4686e-08 | True |
| coherent_q_noisy_Nd16_Na24 | 1024 | 0.0017161 | 0.0021143 | True |
| coherent_p_noisy_Nd16_Na24 | 1024 | 0.00076506 | 0.00084792 | True |
| superposition_q_noisy_Nd16_Na24 | 1024 | 0.0058998 | 0.0074665 | False |
| superposition_p_noisy_Nd16_Na24 | 1024 | 0.0035301 | 0.0044987 | False |

All registered checks pass: False

Actual native calls are retained separately from the batched same-operator extension. QuTiP density and trajectories share operators and solver library. Analytic first moments add a limited independent formula check. Endpoint cutoff gates are not continuous-time or infinite-dimensional guarantees. Conditional densities average hidden bath paths before normalization.

Mean CIs are pointwise normal Monte Carlo intervals; no MC interval is assigned to ODE/cutoff refinement. The Frobenius Markov bound is conservative at nominal99% for independent pure paths and an exact reference.
