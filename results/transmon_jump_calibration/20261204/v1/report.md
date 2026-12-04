# Transmon jump calibration

Protocol: `docs/transmon_jumps_2026-12-04.md`. Smoke: False. Cutoff 5120, 64 per state, 24 cycles, seed 261204001.

## nearest: undefined

| axis | slope g (per round prob.) | dγ/dγ1 model [95% CI] | predicted | Sivak | ratio [95% CI] |
|---|---|---|---|---|---|
| X | nan | nan [-0.3770, 0.0647] | 0.0359 |  |  |
| Y | nan | nan [nan, nan] | 0.0719 | 0.25 | nan [nan, nan] |
| Z | nan | nan [-0.3074, -0.0903] | 0.0359 | 0.17 | nan [-1.81, -0.53] |

| setting | p | Δγ_X | Δγ_Y | Δγ_Z (per cycle ± SE) |
|---|---|---|---|---|
| base | 0 | nan ± 0.0e+00 | nan ± 0.0e+00 | nan ± 0.0e+00 |
| flip_1.26e-3 | 0.00126 | nan ± 6.0e-02 | nan ± nan | nan ± 6.3e-02 |
| flip_5e-3 | 0.005 | nan ± 5.1e-02 | nan ± 6.6e-02 | nan ± 5.5e-02 |
| flip_2e-2 | 0.02 | nan ± 6.0e-02 | nan ± 6.6e-02 | nan ± 6.1e-02 |
| misassign_1.1e-3 | 0.0011 | nan ± 6.4e-02 | nan ± 5.8e-02 | nan ± 5.1e-02 |
| misassign_1e-2 | 0.01 | nan ± 6.4e-02 | nan ± 6.5e-02 | nan ± 6.0e-02 |

Base γ per cycle (model vs Sivak): X nan vs 4.48e-03, Y nan vs 7.24e-03, Z nan vs 4.48e-03

## bayes_matched: undefined

| axis | slope g (per round prob.) | dγ/dγ1 model [95% CI] | predicted | Sivak | ratio [95% CI] |
|---|---|---|---|---|---|
| X | nan | nan [-0.3004, 0.2029] | 0.0359 |  |  |
| Y | nan | nan [-0.2871, 0.2120] | 0.0719 | 0.25 | nan [-1.15, 0.85] |
| Z | nan | nan [-0.2659, 0.1977] | 0.0359 | 0.17 | nan [-1.56, 1.16] |

| setting | p | Δγ_X | Δγ_Y | Δγ_Z (per cycle ± SE) |
|---|---|---|---|---|
| base | 0 | 0.00e+00 ± 0.0e+00 | 0.00e+00 ± 0.0e+00 | nan ± 0.0e+00 |
| flip_1.26e-3 | 0.00126 | -3.83e-02 ± 6.1e-02 | nan ± 6.5e-02 | nan ± 5.4e-02 |
| flip_5e-3 | 0.005 | nan ± 6.5e-02 | nan ± 6.6e-02 | nan ± 5.9e-02 |
| flip_2e-2 | 0.02 | -1.97e-02 ± 6.0e-02 | -2.44e-02 ± 5.7e-02 | nan ± 5.8e-02 |
| misassign_1.1e-3 | 0.0011 | -5.48e-02 ± 5.4e-02 | nan ± 6.0e-02 | nan ± 5.8e-02 |
| misassign_1e-2 | 0.01 | -6.74e-02 ± 5.0e-02 | -3.88e-02 ± 5.9e-02 | nan ± 6.3e-02 |

Base γ per cycle (model vs Sivak): X 1.48e-01 vs 4.48e-03, Y 1.56e-01 vs 7.24e-03, Z nan vs 4.48e-03

## lstm_256x3_s0: undefined

| axis | slope g (per round prob.) | dγ/dγ1 model [95% CI] | predicted | Sivak | ratio [95% CI] |
|---|---|---|---|---|---|
| X | nan | nan [-0.0985, 0.2083] | 0.0359 |  |  |
| Y | -5.286 | -0.1900 [-0.2898, 0.2218] | 0.0719 | 0.25 | -0.76 [-1.16, 0.89] |
| Z | nan | nan [-0.2822, 0.2506] | 0.0359 | 0.17 | nan [-1.66, 1.47] |

| setting | p | Δγ_X | Δγ_Y | Δγ_Z (per cycle ± SE) |
|---|---|---|---|---|
| base | 0 | 0.00e+00 ± 0.0e+00 | 0.00e+00 ± 0.0e+00 | nan ± 0.0e+00 |
| flip_1.26e-3 | 0.00126 | nan ± 6.1e-02 | -1.34e-01 ± 5.4e-02 | nan ± 7.1e-02 |
| flip_5e-3 | 0.005 | nan ± 6.0e-02 | -9.19e-02 ± 6.2e-02 | nan ± 7.0e-02 |
| flip_2e-2 | 0.02 | nan ± 6.8e-02 | -8.13e-02 ± 6.4e-02 | nan ± 6.7e-02 |
| misassign_1.1e-3 | 0.0011 | nan ± 7.3e-02 | -1.37e-01 ± 5.4e-02 | nan ± 6.2e-02 |
| misassign_1e-2 | 0.01 | -1.37e-01 ± 6.4e-02 | nan ± 6.3e-02 | nan ± 6.4e-02 |

Base γ per cycle (model vs Sivak): X 2.99e-01 vs 4.48e-03, Y 2.32e-01 vs 7.24e-03, Z nan vs 4.48e-03

