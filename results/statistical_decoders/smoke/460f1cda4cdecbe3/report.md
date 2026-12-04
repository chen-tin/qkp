# Statistical decoder comparison

Bounded exploratory classical q-displacement study. Lower P_L is better.
Seed means below share evaluation episodes; they are not additional shots.

| Method | nominal | sigma_step |
|---|---|---|
| nearest_lattice | 0.0312 | 0.2188 |
| nominal_bayes | 0.0000 | 0.0625 |
| logistic_parity | 0.0625 | 0.2500 |
| logistic_jump | 0.0312 | 0.1250 |
| learned_markov | 0.0000 | 0.0312 |
| discounted_likelihood | 0.0000 | 0.0312 |
| change_point | 0.0000 | 0.0312 |
| model_average | 0.0000 | 0.0312 |
| gaussian_sum | 0.0000 | 0.0625 |
| gaussian_sum_robust | 0.0000 | 0.1250 |
| particle | 0.0000 | 0.0625 |
| schedule_oracle | 0.0000 | 0.0625 |

Individual counts, Wilson intervals, paired intervals, Holm-adjusted tests and timings are in results.json.
Numerical resolution/pruning/particle sensitivity is separate in sensitivity/*.json.
Failures: 2. Runtime: 0.3 s.

This does not validate finite-energy dynamics or hardware. Learned switching mixes expert scores,
not their physical posteriors; discounted likelihood is not a fitted GARCH process.
Readout contamination is a distinct likelihood assumption from displacement bursts.
A frozen protocol, source/environment records, raw arrays and prediction files accompany this report.
