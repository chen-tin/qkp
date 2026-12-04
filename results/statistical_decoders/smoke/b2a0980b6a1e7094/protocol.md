# Classical statistical-decoder comparison

Drafted 2026-11-28, before evaluation. This is a bounded exploratory local
comparison, not completion of E9–E15 or a hardware/finite-energy benchmark.
The run freezes this protocol, configuration, and source hashes before launch.

## Question and scope

Can inexpensive regression, learned switching between physical-model experts,
volatility/change adaptation, or alternative posterior approximations improve
logical decoding under the repository's classical displacement noise?
Implementations are project adaptations, not reproductions of finance papers.
Method precedents and verified read scopes are in RESEARCH_NOTES.md, 28 November.

Every deployable method sees only causal canonical nearest-lattice syndromes.
It predicts cumulative NL parity K; the physical logical-error record is
K XOR predicted_K. Supervised labels are available only during regression
training. The schedule oracle is a separately marked informed reference.

## Registered local profile

- Scalar q, L=sqrt(pi), hbar=1. Gaussian AR(1) increments, stationary start;
  independent Gaussian readout. Nonstationary recurrence is exactly
  simulator/nonstationary.py, including sigma_t/sigma_(t-1) rescaling.
- 100 rounds and 2,048 fresh evaluation episodes per scenario. Eight scenarios:
  nominal (.20L,.05L,.90); independent increments (.20L,.05L,0);
  high readout (.20L,.10L,.90); sigma step .12L to .32L;
  rho step .95 to .20; sinusoidal sigma with base .20L, relative amplitude .5,
  period 60 rounds and random phase; sigma telegraph [.12L,.32L] with
  switch probability .04/round; one-round extra Gaussian burst SD .50L.
  Unspecified base parameters are nominal. Step/burst times are drawn uniformly
  by existing code in the middle half of the episode, independently per trial.
- Three independent training-data seeds, each with 2,048 episodes; 512 validation
  episodes/seed. Mixture: .5 stationary parameter box sigma_q/L [.12,.30],
  sigma_m/L [.03,.10], rho [.1,.97]; .25 sigma step .14L to .28L;
  .25 sigma telegraph [.14L,.28L], switching probability .025. Same physical
  recurrence as evaluation. Training and evaluation parameter supports overlap;
  this tests new trajectories and some untrained interventions, not universal OOD.
- Logistic regression sees at most 80,000 training rows/seed. Adaptive aggregators
  train/calibrate on the first 512 training episodes, without labels. Forgetting
  is selected by training predictive likelihood; CUSUM thresholds use training
  surprise statistics. Validation predictions are diagnostic only, with no tuning.
  All training/evaluation arrays and realized schedules are retained in the run.
- Expert bank: sigma_q/L {.14,.20,.28} × rho {.3,.9}, assumed sigma_m/L .05.
  Main grid 64 points over 2L, CPU block 32. Learned switching is an HMM over
  fixed-model expert predictive scores; its physical expert posteriors are not
  mixed across regimes, so it is an approximation to a joint switching model.
  Discounted model likelihood is a volatility-adaptation proxy, not GARCH.
  Change adaptation resets model weights only, preserving physical parity history.
- Gaussian-sum: at most 12 components, nominal parameters. Robust variant models
  readout contamination, not heavy-tail displacement. Particle candidate:
  512 particles and three independent inference seeds, nominal parameters.
  Exact final constructor configurations are frozen in config/fit metadata.
- Baselines: nearest lattice, fixed nominal grid Bayes, fixed model averaging,
  existing joint IMM (hazard .01), schedule-informed Bayes oracle.
  Grid resolution sensitivity: nominal Bayes and oracle at 96 points on the
  first 256 evaluation episodes/scenario; mixture sensitivity doubles its
  component budget, particle sensitivity uses 2,048 particles on the first 128.
  These are numerical sensitivity diagnostics, not rigorous error bounds.
- SeedSequence entropy 20261128, namespace 704, disjoint split keys recorded by
  the runner. All methods share each evaluation scenario's exact d/nu arrays.
  No test feedback selects settings. CPU single-thread math to limit contention;
  no cloud resources. Local wall budget 30 minutes for the initial run, with
  checkpointed per-arm results and explicit incomplete status on interruption.

## Metrics and decision rule

Primary: P_L(100), errors/2,048 episodes, lower better. Report errors and pointwise
95% Wilson intervals per fitted/inference seed. Also retain P_L(t), time-averaged
error, runtime and invalid-numerical diagnostics. No fitted per-round decay
metric is substituted for terminal failure. No pooling of seed repetitions as
independent evaluation shots. Seed mean/range are descriptive training or
inference variability, separate from sampling intervals.

Paired differences versus fixed nominal use discordant episode outcomes.
Conservative 95% intervals subtract simultaneous 97.5% exact binomial intervals
for each discordance probability. Exact McNemar p-values are Holm adjusted
across every registered method/seed/scenario comparison. These exploratory
comparisons establish neither universal superiority nor a practical-effect
margin. No tuning follows observed evaluation results. Report all failed arms,
optimizer nonconvergence, filter resets, pruning/particle limits and missing cells.
Numerical sensitivity is reported separately from sampling uncertainty.

## Evidence and reproduction

`python -m experiments.statistical_benchmark --prepare --profile local`
creates an immutable digest directory and frozen source/protocol snapshots.
`python -m experiments.statistical_benchmark --run RUN_DIRECTORY` executes it.
The manifest records source/environment/config/raw/checkpoint hashes and actual
counts; status.json distinguishes prepared, running, interrupted and complete.
Results remain local until a separate publication request. Raw arrays fit in a
few hundred MB. No frozen historical source or result is changed.
