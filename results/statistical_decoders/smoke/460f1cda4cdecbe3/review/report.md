# Statistical-decoder results and audit

Run `460f1cda4cdecbe3`: 24/26 recorded cells; 2 failed arms; 32 common episodes per scenario, 12 rounds.

Terminal logical error (%); seeded methods show mean [minimum–maximum across seeds]. Evaluation episodes are shared across seeds, so this is not a larger shot count.

| Method | nominal | sigma_step |
|---|---|---|
| nearest_lattice | 3.12 | 21.88 |
| nominal_bayes | 0.00 | 6.25 |
| logistic_parity | 6.25 | 25.00 |
| logistic_jump | 3.12 | 12.50 |
| learned_markov | 0.00 | 3.12 |
| discounted_likelihood | 0.00 | 3.12 |
| change_point | 0.00 | 3.12 |
| model_average | 0.00 | 3.12 |
| gaussian_sum | 0.00 | 6.25 |
| gaussian_sum_robust | 0.00 | 12.50 |
| particle | 0.00 | 6.25 |
| schedule_oracle | 0.00 | 6.25 |

All individual errors/denominators, Wilson intervals, paired discordance intervals and Holm-adjusted exact McNemar tests remain in ../results.json.

## Numerical and fitting limitations

No sensitivity result below changes a saved measurement or excludes an arm. A nonzero comparison is a numerical/approximation diagnostic, not a confidence interval.

| Scenario | Method/refinement | Terminal decisions changed | Episodes |
|---|---|---:|---:|

Markov fits not reaching tolerance: 1/1. Logistic fits not converged: 0/2.

Adaptive policies weight fixed full-history physical experts; they are not a fitted full joint switching physical model. Discounted likelihood and CUSUM are not GARCH or exact run-length-posterior inference. Training CUSUM quantiles do not certify false-alarm rates.

The robust Gaussian-sum variant assumes readout contamination, whereas the burst scenario injects displacement. Its finite beam can also introduce substantial error. Particle populations can lose logical hypotheses. Inspect approximation refinements before attributing performance changes to model choice.

The schedule oracle has privileged parameters/events and a finite grid. It is an informed reference, not a numerically certified bound. High-readout noise is outside the expert bank's fixed readout SD. All claims concern this classical scalar model and horizon.

Integrity: 82 sealed files checked; 0 prediction replay mismatches.
