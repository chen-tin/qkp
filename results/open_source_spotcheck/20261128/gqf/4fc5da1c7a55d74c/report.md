# GQF author-code / local open-system component spot check

Shared model: idle cavity photon loss, stationary decoupled author qubit |1>. This does not compare the complete GKP correction protocol.

Actual author commit: `c9ab1ef2b3ff6fa6d6d24cd95fbd06e2872e016d`. Constructor docstring indentation repaired in a separate compatibility copy; upstream originals and numerical methods are preserved.

Deterministic cells: 36; refinement comparisons: 20; MC ensembles: 12 x 16384 independent trajectories.

Maximum author–QuTiP trace distance: 1.64970339e-07.
Maximum RK4/cutoff refinement trace distance: 6.0071402e-06.
Maximum empirical local-loss–author density trace distance: 0.00454354286.

Deterministic/refinement/MC observable decision flags: True/True/True.

All per-state densities, source/environment hashes and per-trajectory loss counts/observables are retained. MC expectation intervals are simultaneous normal approximations over the registered family. No CI is assigned to deterministic solver errors or empirical density trace distance.

Full GQF sBs feedback uses a cavity plus qubit, unlike our bosonic-ancilla SUM/homodyne protocol. These results establish only bounded component agreement, not hardware accuracy or decoder performance.
