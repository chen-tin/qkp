# Open-system validation figures

Generated with Matplotlib from the existing immutable `core_v1` and `cutoff_v1`
JSON results. No simulations, decoder training, or new statistical tests ran.
PNG files are for viewing; SVG files provide vector exports.

- [Implementation checks](01_implementation_checks.png): deterministic channel
  density errors against QuTiP and complete CPU–Torch array/ket discrepancies.
  These plots have no Monte Carlo confidence intervals.
- [Cutoff convergence](02_cutoff_convergence.png): cycles 1 and 2, high-minus-low
  cutoff mean fidelity with the original nominal simultaneous Student-t intervals.
  The ±.01 band, df=7 and Bonferroni over 18 samples are unchanged. Only the
  no-added-noise control establishes equivalence; five noisy cases remain
  inconclusive. Coverage is approximate at eight trajectories per cardinal state.
- [Numerical gates](03_numerical_gates.png): worst values relative to registered
  limits across 12 large-cutoff cases, plus normalization error by cutoff/dtype.
  Passing gates does not establish noisy cutoff convergence. complex64 violates
  the existing norm gate; small 48/96 bases fail population gates independently.

Methods, full configurations, seeds, units and caveats remain in the
[original report](../review_v1/report.md), [core manifest](../core_v1/manifest.json)
and [cutoff manifest](../cutoff_v1/manifest.json). The figures introduce no new
physical/hardware/decoder-superiority claims. `plot_data.json` contains plotted
values; `plot_manifest.json` records exact source/output hashes and software.

Reproduce in a fresh output directory:

```sh
.venv/bin/python -m experiments.plot_torch_validation --root results/torch_open_system_validation/20261130 --out results/torch_open_system_validation/20261130/figures_fresh
```
