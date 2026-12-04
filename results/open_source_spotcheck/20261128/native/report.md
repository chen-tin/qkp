# Native open-system consistency spot check

actual nativeFiniteGate.evolve and batchedsame-operator MC trajectories vs QuTiP mesolve density; sharedlibrary/operators, not independent externalengine

Final reanalysis: **10/10 jobs; all registered checks pass**, using the same8,192 noisy MC paths and2 deterministicidealpaths. No new MC paths were generated during density refinement.

| Job | Reusedpaths | Trace distance MC vs refineddensity | Gates |
|---|---:|---:|---|
| coherent_q_ideal_Nd24_Na32 | 1 | 4.09748e-09 | True |
| coherent_q_noisy_Nd24_Na32 | 1024 | 0.000979707 | True |
| coherent_p_noisy_Nd24_Na32 | 1024 | 0.00234418 | True |
| superposition_q_noisy_Nd24_Na32 | 1024 | 0.00250212 | True |
| superposition_p_noisy_Nd24_Na32 | 1024 | 0.00849289 | True |
| coherent_q_ideal_Nd32_Na40 | 1 | 5.17291e-09 | True |
| coherent_q_noisy_Nd32_Na40 | 1024 | 0.00168925 | True |
| coherent_p_noisy_Nd32_Na40 | 1024 | 0.000536055 | True |
| superposition_q_noisy_Nd32_Na40 | 1024 | 0.00420074 | True |
| superposition_p_noisy_Nd32_Na40 | 1024 | 0.00157593 | True |

Maximum cutoff trace distance24/32→32/40: 0.000387321 <.002. Maximum densityODE refinement Frobenius: 5.09719e-09 <1e-7.

Coarse references failed the−1e-8 positivity gate in5/10jobs. Those results and the initial low-cutoff, seed-adapter, memory-watchdog and reporting failures are preserved. The prospectively refinedcandidate references and an additional finerODE comparison pass the unchangedgates. This is numerical reanalysis of retainedobservations, not independent confirmation.

Measured chargedstagewall 331.660s plus10s conservativeunmeasured startup/analysisallowance = 341.660s <600s. The4GiBRSS interruption remains a negativeinfrastructureoutcome; successful freshprocesses stayedbelowcap.

No MC interval for ODE/cutoff/refinement. Pointwise normal MC intervals for linearmeans and conservative per-job99percentFrobeniusMarkov checks only on1024path noisyjobs. IdealN=1arms have no MC uncertainty; legacyzero-widthCI/bound fields notapplicable.

The data inputs are lowenergy coherent/superpositioncontrols, with a finite-energy GKP ancilla. No logical-fidelity, decoder superiority, fullmemory, infinite-cutoff, or hardwareclaim follows.

Final plan/result/raw data: `results/open_source_spotcheck/20261128/native/refine_0d6142f7a2d40636`. All exactstates/rates/seeds/source/environment/rawhashes are linked from that plan andnative_evidence.json. Root owns thecanonicalRESEARCH_NOTES update.
