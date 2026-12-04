# Results-overview figures (matplotlib)

Static matplotlib versions of the charts in the private claude.ai dashboard *QKP research results overview*. Each section is a Jupyter notebook, and running a notebook writes its PNGs to [`png/`](png/). Every number is read from result files already saved under `results/`. Nothing is re-simulated, trained or re-evaluated.

| Notebook | Dashboard section | PNGs |
| --- | --- | --- |
| [01_status_and_baseline](01_status_and_baseline.ipynb) | Status; classical baseline E1–E7 | `01_status_counts`, `01_e1_e6_intervals`, `01_e2_e4_sweeps`, `01_e5_mismatch`, `01_e7_latency` |
| [02_memory_and_pareto](02_memory_and_pareto.ipynb) | Memory vs accuracy; Pareto frontiers | `02_memory_vs_accuracy`, `02_pareto_memory`, `02_pareto_cost` |
| [03_noise_heatmaps](03_noise_heatmaps.ipynb) | Noise heatmaps (run `e940f6fb63229b90`) | `03_heatmap_sigmaq_rho`, `03_heatmap_sigmaq_sigmam`, `03_heatmap_rho_sigmam`, `03_heatmap_all_decoders_sigmaq_rho` |
| [04_lstm_size_sweep](04_lstm_size_sweep.ipynb) | LSTM size sweep (run `9aab4963bc37dcea`) | `04_lstm_size_sweep` |
| [05_statistical_binary_continuous](05_statistical_binary_continuous.ipynb) | Statistical decoders (run `e2352f69bed4e9a3`); E14; E15 | `05_statistical_decoders`, `05_e14_binary`, `05_e15_continuous` |
| [06_reproductions_and_validation](06_reproductions_and_validation.ipynb) | Paper reproductions; simulator validation | `06_reproductions`, `06_validation_checks` |
| [07_without_matched_bayes](07_without_matched_bayes.ipynb) | New: ranking without the matched (oracle) Bayes filter | `07_ranking_without_matched_bayes`, `07_gain_over_nl_per_cell`, `07_memory_vs_accuracy_without_matched` |

## Reproduce

From the repository root, using the project venv:

```bash
uv pip install --python .venv/bin/python -r writeup/figures/requirements.txt
.venv/bin/python writeup/figures/make_notebooks.py            # build, execute and save all notebooks and PNGs
.venv/bin/python writeup/figures/make_notebooks.py --only 07_without_matched_bayes
```

[`make_notebooks.py`](make_notebooks.py) is the single source for the notebook cells. It writes each `.ipynb`, executes it with `nbclient` (working directory `writeup/figures/`) and saves the outputs. To change a figure, edit the generator and rebuild; edits made directly in a notebook are overwritten the next time it is regenerated. [`qkp_figs.py`](qkp_figs.py) loads the data and sets the shared style:

- Most datasets come from the dashboard builder's dataset functions in [`writeup/artifact/build_results_dashboard.py`](../artifact/build_results_dashboard.py).
- `memory()` takes Bayes grid-posterior sizes from `experiments.noise_heatmaps.make_decoder` at the nominal cell (n_x = 96) and LSTM state sizes (2 × hidden × layers) from the training specs in the heatmap config.
- `cost()` reads `results/benchmarks/cost_pareto.csv` (RTX 5080 laptop GPU).

Colours come from the validated reference palette in the dataviz skill. Heatmaps use one blue ramp on a log scale, and status colours appear only on state/pass–fail marks.

## Scope and caveats

- Everything except notebook 06 is a classical displacement study. It does not validate finite-energy hardware.
- `Bayes · matched` is given the true σq, σm and ρ at every cell. It is an oracle reference, not a deployable decoder. Notebook 07 removes it.
- The heatmap grid uses 1,024 development-split trials per cell. No paired significance test was run, so the roughly 1-point gaps among the leading decoders in notebook 07 are not established as significant. "Best in cell" counts include ties.
- Bayes memory is the 96-point grid posterior. That size is an implementation choice, not a minimum the filter needs.
- The statistical-decoder results are exploratory. The robust beam and particle decoders are under-resolved, and the Markov fits hit their iteration caps.
- Validation rows are component checks only. Deterministic errors carry no Monte Carlo interval.
