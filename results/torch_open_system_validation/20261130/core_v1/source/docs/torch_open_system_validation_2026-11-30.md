# Torch open-system validation protocol, 30 November 2026

Status: registered before numerical runs. This protocol validates the lumped,
finite-ancilla PyTorch port, not a new finite-duration coupled Lindblad engine.
Frozen copies and source/environment hashes accompany each immutable run under
`results/torch_open_system_validation/20261130/`. CPU only on this Mac; CUDA
availability is recorded and unavailable CUDA checks remain unexecuted.

## Reference and scope

Compare `quantum/torch_reference.py` with `quantum/reference_runner.py`, exact
finite-dimensional channel formulas and QuTiP 5.3 `mesolve`. Collapse operators
are sqrt(kappa) a and sqrt(gamma_phi) n, using [QuTiP's Lindblad convention,
Eq. (3)](https://qutip.readthedocs.io/en/stable/guide/dynamics/dynamics-master.html#the-lindblad-master-equation).
Hamiltonian is zero for channel tests. Logical scoring and the smooth ancilla
are shared infrastructure, so backend agreement alone cannot validate those
shared components or establish hardware accuracy or decoder superiority.

## Core checks

1. Deterministic loss density: enumerate all possible loss counts for a
   normalized complex superposition supported on Fock levels 0, 1, 3, 6 at
   cutoff 12. Weight normalized Torch conditional states by analytically computed
   binomial probabilities (ordinary integer combinations). Eta .2, .79, .99,
   plus exact identity and complete-loss endpoints. Compare with independently
   integrated QuTiP density matrices and tighter ODE solutions.
2. Dephasing density: Gauss-Hermite integration of Torch rotations for strengths
   .001, .17, .7; compare 64/128 nodes with exact coherence decay and QuTiP.
   Test combined loss/dephasing densities too. Trace distance <=1e-9,
   deterministic refinement <=1e-10; unit trace and minimum eigenvalue >=-1e-10.
   These are deterministic errors with no Monte Carlo confidence intervals.
3. CPU port equivalence: all six cardinal states, 4 trajectories/state,
   3 cycles, independent condition seeds starting 261130100; cutoffs 48 and 96,
   Delta=.30, logical bins 96. Compare all shared recorded arrays, conditional
   state vectors up to global phase at each cycle, loss counts exactly, and
   stage labels. Default displacement sigma_q=.05 L, sigma_m=.05 L, rho=.9.
   Cases: all physical noise/displacement off; loss .1 only; dephasing .01
   only; both plus AR(1) displacement; nonzero gate/delay/detector/feedback/
   rotation/cooling settings; binned resource; changing smooth resource width;
   Bayes and frozen LSTM controllers. Exact configuration lives in manifest.
   Max absolute shared-array difference <=1e-8 and phase-aligned ket norm
   difference <=1e-8. Small-cutoff population failures are retained and do not
   invalidate a port-agreement check or become physical-accuracy passes.
4. Float32 diagnostic on the same small smooth cases, comparing complex64 with
   complex128: fidelity/record differences <=1e-4, aligned ket norm <=2e-3.
   Default norm/population gates still apply; passing these loose deviation
   diagnostics does not authorize complex64 production.

## Bounded cutoff checks

Cutoffs 4096 and 5120, Delta=.30, logical bins 192, smooth sigma_m=.05 L,
2 cycles, 8 trajectories per cardinal state (48 total) per configuration.
Four nearest-lattice conditions: no added noise; loss .1 only; dephasing .01
only; both with AR(1) displacement sigma_q=.05 L, rho=.9. Also combined-noise
Bayes and frozen LSTM cases. Independent case seeds start 261130200, shared
across cutoffs. No training or parameter fitting. All rates are per cycle;
gate duration/delay zero, cycle_time=1, detector ideal, feedback_gain=1,
coupling=1 and cooling eta=1 unless specified in the core control.

Require existing Gates at every recorded primitive stage (mean boundary
population <1e-4, individual <.01, norm error <1e-7), inverse-CDF residual
<=1e-10 and logical extraction trace error <=1e-7. Report all failures.
For cutoff differences, report each cycle's equal-cardinal mean fidelity
change (high minus low cutoff), its stratified paired SE, and conservative
Student-t intervals using df=7 and Bonferroni over all six cases and all three
cycle samples. Equivalence requires every interval inside [-.01,.01].
Intervals overlapping a boundary are inconclusive; no automatic sample-size
increase or tuning follows. This is a bounded two-cycle check, not the
eight-cycle decoder grid. Measured runtime and process peak RSS are recorded.

Resource limit: serial local execution, BLAS/Torch at 2 threads, no cloud
allocation; stop a phase at 15 minutes or sampled process RSS 12 GiB. Preserve
partial results and exact interruption identity. No production CUDA run.

## Evidence and reporting

Runner: `experiments/validate_torch_reference.py`; phases `core` and `cutoff`.
Every run refuses overwrite and saves protocol, source snapshots, git state,
environment, config, raw arrays, per-case observations, completion status and
artifact hashes. Preserve initial failures; any correction receives a new run
directory. Record commands, numerical counts and coverage in RESEARCH_NOTES.md.
