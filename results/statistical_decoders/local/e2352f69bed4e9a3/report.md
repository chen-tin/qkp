# Statistical decoder comparison

Bounded exploratory classical q-displacement study. Lower P_L is better.
Seed means below share evaluation episodes; they are not additional shots.

| Method | nominal | white | readout | sigma_step | rho_step | sinusoid | telegraph | burst |
|---|---|---|---|---|---|---|---|---|
| nearest_lattice | 0.3755 | 0.4712 | 0.4941 | 0.5039 | 0.4419 | 0.4390 | 0.4570 | 0.4536 |
| nominal_bayes | 0.0015 | 0.4897 | 0.3687 | 0.0698 | 0.4253 | 0.0190 | 0.0972 | 0.3213 |
| logistic_parity | 0.3786 [0.3735–0.3823] | 0.4717 [0.4673–0.4746] | 0.4938 [0.4922–0.4956] | 0.4714 [0.4678–0.4736] | 0.4606 [0.4541–0.4644] | 0.4364 [0.4360–0.4370] | 0.4705 [0.4697–0.4722] | 0.4525 [0.4507–0.4541] |
| logistic_jump | 0.1432 [0.1392–0.1514] | 0.4920 [0.4902–0.4956] | 0.4736 [0.4673–0.4785] | 0.4053 [0.3965–0.4146] | 0.4155 [0.4087–0.4204] | 0.3096 [0.3047–0.3179] | 0.4211 [0.4097–0.4375] | 0.3869 [0.3823–0.3945] |
| learned_markov | 0.0024 [0.0024–0.0024] | 0.4850 [0.4839–0.4858] | 0.4279 [0.4194–0.4346] | 0.0573 [0.0562–0.0581] | 0.4017 [0.3970–0.4082] | 0.0220 [0.0220–0.0220] | 0.0921 [0.0908–0.0933] | 0.3223 [0.3213–0.3237] |
| discounted_likelihood | 0.0024 [0.0024–0.0024] | 0.4917 [0.4917–0.4917] | 0.4307 [0.4307–0.4307] | 0.0625 [0.0625–0.0625] | 0.3921 [0.3921–0.3921] | 0.0195 [0.0195–0.0195] | 0.0869 [0.0869–0.0869] | 0.3208 [0.3208–0.3208] |
| change_point | 0.0024 [0.0024–0.0024] | 0.4761 [0.4761–0.4761] | 0.4471 [0.4468–0.4473] | 0.0596 [0.0596–0.0596] | 0.3945 [0.3936–0.3960] | 0.0171 [0.0171–0.0171] | 0.0806 [0.0806–0.0806] | 0.3208 [0.3208–0.3208] |
| model_average | 0.0015 | 0.4785 | 0.4434 | 0.0571 | 0.4102 | 0.0156 | 0.0815 | 0.3203 |
| gaussian_sum | 0.0015 | 0.4819 | 0.3716 | 0.0669 | 0.4272 | 0.0171 | 0.0918 | 0.3213 |
| gaussian_sum_robust | 0.0190 | 0.4912 | 0.3818 | 0.2632 | 0.4868 | 0.1104 | 0.2778 | 0.3379 |
| particle | 0.0063 [0.0059–0.0068] | 0.5085 [0.5059–0.5137] | 0.3970 [0.3931–0.4009] | 0.1299 [0.1235–0.1348] | 0.4473 [0.4331–0.4561] | 0.0451 [0.0420–0.0508] | 0.1637 [0.1597–0.1675] | 0.3268 [0.3247–0.3286] |
| joint_imm | 0.0034 | 0.4790 | 0.4419 | 0.0674 | 0.3916 | 0.0220 | 0.0894 | 0.3213 |
| schedule_oracle | 0.0015 | 0.4785 | 0.3003 | 0.0449 | 0.3901 | 0.0132 | 0.0449 | 0.3213 |

Individual counts, Wilson intervals, paired intervals, Holm-adjusted tests and timings are in results.json.
Numerical resolution/pruning/particle sensitivity is separate in sensitivity/*.json.
Failures: 0. Runtime: 602.2 s.

This does not validate finite-energy dynamics or hardware. Learned switching mixes expert scores,
not their physical posteriors; discounted likelihood is not a fitted GARCH process.
Readout contamination is a distinct likelihood assumption from displacement bursts.
A frozen protocol, source/environment records, raw arrays and prediction files accompany this report.
