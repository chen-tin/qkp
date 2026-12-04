# Strawberry Fields versus our open-system engine

Run `b9cb2b77503dd440` completed.
Published Strawberry Fields0.23.0 bosonic backend executed in isolated Python3.11.
Coordinates use explicit q_SF=sqrt(2) q_ours conversion; no logical scoring.

GKP conditional cases: 24; passing: 24.
Dissipative Gaussian ensemble cases: 2; passing: 2.
Cutoff/expansion refinement pass: True.

Finite-GKP data are raw filtered ideal zero, with a filtered plus ancilla; no symmetric orthonormalization is assumed.
Dissipative controls use coherent data and a declared vacuum ancilla override in the unchanged FiniteGate engine.
Conditional ensemble density is formed before normalization; paths are not individually normalized then averaged.
Moment uncertainty is path sampling uncertainty; deterministic marginals/refinements receive no MC CI.
See result.json for all passing/failed values and raw NPZ arrays for retained observations.
No result here certifies the full GKP simulator or a published lifetime.
