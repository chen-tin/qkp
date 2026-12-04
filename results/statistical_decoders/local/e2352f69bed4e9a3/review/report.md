# Statistical-decoder results and audit

Run `e2352f69bed4e9a3`: 200/200 recorded cells; 0 failed arms; 2048 common episodes per scenario, 100 rounds.

Terminal logical error (%); seeded methods show mean [minimum–maximum across seeds]. Evaluation episodes are shared across seeds, so this is not a larger shot count.

| Method | nominal | white | readout | sigma_step | rho_step | sinusoid | telegraph | burst |
|---|---|---|---|---|---|---|---|---|
| nearest_lattice | 37.55 | 47.12 | 49.41 | 50.39 | 44.19 | 43.90 | 45.70 | 45.36 |
| nominal_bayes | 0.15 | 48.97 | 36.87 | 6.98 | 42.53 | 1.90 | 9.72 | 32.13 |
| logistic_parity | 37.86 [37.35–38.23] | 47.17 [46.73–47.46] | 49.38 [49.22–49.56] | 47.14 [46.78–47.36] | 46.06 [45.41–46.44] | 43.64 [43.60–43.70] | 47.05 [46.97–47.22] | 45.25 [45.07–45.41] |
| logistic_jump | 14.32 [13.92–15.14] | 49.20 [49.02–49.56] | 47.36 [46.73–47.85] | 40.53 [39.65–41.46] | 41.55 [40.87–42.04] | 30.96 [30.47–31.79] | 42.11 [40.97–43.75] | 38.69 [38.23–39.45] |
| learned_markov | 0.24 [0.24–0.24] | 48.50 [48.39–48.58] | 42.79 [41.94–43.46] | 5.73 [5.62–5.81] | 40.17 [39.70–40.82] | 2.20 [2.20–2.20] | 9.21 [9.08–9.33] | 32.23 [32.13–32.37] |
| discounted_likelihood | 0.24 [0.24–0.24] | 49.17 [49.17–49.17] | 43.07 [43.07–43.07] | 6.25 [6.25–6.25] | 39.21 [39.21–39.21] | 1.95 [1.95–1.95] | 8.69 [8.69–8.69] | 32.08 [32.08–32.08] |
| change_point | 0.24 [0.24–0.24] | 47.61 [47.61–47.61] | 44.71 [44.68–44.73] | 5.96 [5.96–5.96] | 39.45 [39.36–39.60] | 1.71 [1.71–1.71] | 8.06 [8.06–8.06] | 32.08 [32.08–32.08] |
| model_average | 0.15 | 47.85 | 44.34 | 5.71 | 41.02 | 1.56 | 8.15 | 32.03 |
| gaussian_sum | 0.15 | 48.19 | 37.16 | 6.69 | 42.72 | 1.71 | 9.18 | 32.13 |
| gaussian_sum_robust | 1.90 | 49.12 | 38.18 | 26.32 | 48.68 | 11.04 | 27.78 | 33.79 |
| particle | 0.63 [0.59–0.68] | 50.85 [50.59–51.37] | 39.70 [39.31–40.09] | 12.99 [12.35–13.48] | 44.73 [43.31–45.61] | 4.51 [4.20–5.08] | 16.37 [15.97–16.75] | 32.68 [32.47–32.86] |
| joint_imm | 0.34 | 47.90 | 44.19 | 6.74 | 39.16 | 2.20 | 8.94 | 32.13 |
| schedule_oracle | 0.15 | 47.85 | 30.03 | 4.49 | 39.01 | 1.32 | 4.49 | 32.13 |

All individual errors/denominators, Wilson intervals, paired discordance intervals and Holm-adjusted exact McNemar tests remain in ../results.json.

## Numerical and fitting limitations

No sensitivity result below changes a saved measurement or excludes an arm. A nonzero comparison is a numerical/approximation diagnostic, not a confidence interval.

| Scenario | Method/refinement | Terminal decisions changed | Episodes |
|---|---|---:|---:|
| sinusoid | gaussian_sum_robust | 4 | 256 |
| sinusoid | particle | 5 | 128 |
| readout | learned_markov_s0 | 1 | 256 |
| readout | discounted_likelihood_s0 | 1 | 256 |
| readout | change_point_s0 | 3 | 256 |
| readout | learned_markov_s1 | 1 | 256 |
| readout | discounted_likelihood_s1 | 1 | 256 |
| readout | change_point_s1 | 3 | 256 |
| readout | discounted_likelihood_s2 | 1 | 256 |
| readout | change_point_s2 | 3 | 256 |
| readout | model_average | 3 | 256 |
| readout | gaussian_sum | 1 | 256 |
| readout | gaussian_sum_robust | 21 | 256 |
| readout | particle | 39 | 128 |
| rho_step | nominal_grid | 1 | 256 |
| rho_step | learned_markov_s0 | 3 | 256 |
| rho_step | change_point_s0 | 2 | 256 |
| rho_step | change_point_s1 | 3 | 256 |
| rho_step | learned_markov_s2 | 2 | 256 |
| rho_step | change_point_s2 | 2 | 256 |
| rho_step | model_average | 3 | 256 |
| rho_step | oracle_grid | 2 | 256 |
| rho_step | gaussian_sum_robust | 25 | 256 |
| rho_step | particle | 31 | 128 |
| white | nominal_grid | 2 | 256 |
| white | learned_markov_s0 | 1 | 256 |
| white | discounted_likelihood_s0 | 4 | 256 |
| white | change_point_s0 | 5 | 256 |
| white | learned_markov_s1 | 2 | 256 |
| white | discounted_likelihood_s1 | 4 | 256 |
| white | change_point_s1 | 5 | 256 |
| white | learned_markov_s2 | 1 | 256 |
| white | discounted_likelihood_s2 | 4 | 256 |
| white | change_point_s2 | 5 | 256 |
| white | model_average | 6 | 256 |
| white | oracle_grid | 5 | 256 |
| white | gaussian_sum | 13 | 256 |
| white | gaussian_sum_robust | 52 | 256 |
| white | particle | 52 | 128 |
| burst | change_point_s0 | 1 | 256 |
| burst | change_point_s1 | 1 | 256 |
| burst | change_point_s2 | 1 | 256 |
| burst | model_average | 1 | 256 |
| burst | gaussian_sum_robust | 3 | 256 |
| burst | particle | 4 | 128 |
| sigma_step | gaussian_sum_robust | 20 | 256 |
| sigma_step | particle | 9 | 128 |
| telegraph | change_point_s0 | 1 | 256 |
| telegraph | change_point_s1 | 1 | 256 |
| telegraph | change_point_s2 | 1 | 256 |
| telegraph | gaussian_sum_robust | 17 | 256 |
| telegraph | particle | 14 | 128 |
| nominal | gaussian_sum_robust | 1 | 256 |

Markov fits not reaching tolerance: 3/3. Logistic fits not converged: 0/6.

The nominal expert inside the six-model bank uses a wider increment grid than standalone nominal Bayes (about ±1.4L versus ±1L). Retained-output support checks are in audit.json. This post-hoc diagnostic changes no primary score and prevents attributing every small difference to learned regime weighting; x-grid refinement alone does not test this support.

Adaptive policies weight fixed full-history physical experts; they are not a fitted full joint switching physical model. Discounted likelihood and CUSUM are not GARCH or exact run-length-posterior inference. Training CUSUM quantiles do not certify false-alarm rates.

The robust Gaussian-sum variant assumes readout contamination, whereas the burst scenario injects displacement. Its finite beam can also introduce substantial error. Particle populations can lose logical hypotheses. Inspect approximation refinements before attributing performance changes to model choice.

The schedule oracle has privileged parameters/events and a finite grid. It is an informed reference, not a numerically certified bound. High-readout noise is outside the expert bank's fixed readout SD. All claims concern this classical scalar model and horizon.

Runtime measurements cover batched sequence inference, including required expert extraction for adaptive arms; they are not serial real-time or tail-latency measurements. Particle seed spread is inference randomness; learned-method seed spread is training-data variation. Their shared evaluation episodes are not independent repetitions.

Integrity: 313 sealed files checked; 0 prediction replay mismatches.
