# GKP decoding and simulator validation

Research code for Gottesman–Kitaev–Preskill (GKP) error correction: classical displacement-noise models, nearest-lattice and Bayesian decoders, learned sequence decoders, and finite-energy oscillator references checked against QuTiP.

For results and figures at a glance, see [overview/](overview/README.md). Start with [RESEARCH_NOTES.md](RESEARCH_NOTES.md) for the current evidence, corrections, methods, and unresolved questions. Historical baseline results are in [RESULTS.md](RESULTS.md). The project directory is named `qkp`; the quantum code is GKP.

## Current evidence

| Study | Status |
| --- | --- |
| Decoder heatmaps | 20 decoders across 61 stationary noise settings; development evaluation |
| LSTM size sweep | 36 width × depth × seed models, 2,196 evaluations; [coverage audit](docs/lstm_size_sweep.md) |
| Published-result reproductions | Partial and mismatched targets remain explicit; [reproduction status](docs/published_reproductions.md) |
| Other architectures | Eleven paper-specific workspaces with reproduction infrastructure; [catalog and readiness](misc%20methods/README.md) |
| Local instrument versus explicit QuTiP | Completed within the stated finite-operator, single-extraction scope; [method and results](docs/qutip_engine_benchmark_results.md) |
| Open-system GPU backend | Torch/CUDA trajectory backend matches the CPU reference (30/30 CUDA equivalence checks); [validation](docs/torch_cuda_equivalence_2026-12-03.md) |
| Noisy Fock-cutoff convergence | 56/56 cells equivalent at 6144 vs 5120 levels under a post-result weight amendment; [protocol](docs/cutoff_convergence_replay_2026-12-03.md), [amendment](docs/cutoff_weight_amendment_2026-12-04.md) |
| Hardware-anchored decoder grid | 23 conditions × 4 decoders, 92/92 cells pass numerical gates; no decoder beats nearest lattice, LSTM worse in 19/23 (Holm, 69 tests); [results report with figures](docs/results_report_2026-12-04.md) |
| Model vs hardware gap | Model decay is 17× hardware at the Sivak anchor: dephasing acting on unbounded photon-number growth (no finite-energy envelope stabilization); [diagnosis](docs/sivak_gap_diagnosis_2026-12-04.md) |
| Simulation-quality production suite | Interrupted; EC2 stopped after23November recovery. Numerical2/2 and noise14/14 pass registered sample checks; physics16/20 archived and refined; four supplemental configurations are now fully observed/refined locally under new source/environment identities, with a passive4096stage failure retained; broader suites unrun. [Current audit/repair record](RESEARCH_NOTES.md), [repair evidence](results/simulator_accuracy_actions/20261123/summary.json) |

The EC2 snapshot was captured on **20 November 2026 at 19:42 UTC**. It is a historical checkpoint. The23November audit identifies four inconclusive physics cutoff comparisons; all eight small-basis finite-gate controls remain numerically invalid. The missing16th physics raw job has been recovered to S3. Local source repairs pass121 directed/reference checks; they have not been deployed to EC2. The24November local work passes263software tests, completes full4096/5120finite-grid instrument checks and all targeted runs, and resolves the four original cutoff comparisons with a separately registered direct-CDF coupling study. Physical approximation and finite-cutoff limits remain explicit in the [local completion record](docs/simulator_accuracy_local_20261124.md). Broader coverage remains incomplete. Passing the numerical baseline does not establish hardware accuracy.

## Repository map

| Path | Contents |
| --- | --- |
| [overview/](overview/README.md) | **results and visualizations in one place**: gallery, consolidated CSV tables, catalog of every figure |
| [RESEARCH_NOTES.md](RESEARCH_NOTES.md) | canonical dated research notebook (rules in [AGENTS.md](AGENTS.md)) |
| [docs/](docs/README.md) | protocols, amendments, results reports and audits, indexed by topic |
| [results/](results/README.md) | immutable run directories, indexed by study |
| `quantum/` | finite-energy oscillator models, QuTiP references, Torch/CUDA open-system backend, jump channels |
| `simulator/` | classical displacement-noise GKP simulator (stationary, nonstationary, switching, closed loop) |
| `decoders/` | nearest-lattice, Bayesian, statistical (adaptive, mixture, particle, regression) and learned (LSTM/GRU, binary LSTM) decoders |
| `training/`, `rl/` | decoder training scripts; DQN closed-loop controller |
| `experiments/` | entry points for every study (`python -m experiments.<name>`) |
| `tests/` | pytest suite |
| `checkpoints/` | trained decoder checkpoints with `.meta.json` provenance |
| `reproductions/`, `misc methods/` | published-paper reproductions and paper-specific workspaces |
| `writeup/` | LaTeX report, HTML walkthrough and metrics dashboard |
| `figures/` | top-level summary figures |
| `ops/` | EC2 launch and run scripts |

## Setup and checks

Use Python 3.13 for the recorded reference environment. The exact production package versions and platform are saved in the [environment record](results/ec2_runs/production_20261119/snapshots/20261120T194213Z/environment.json); `requirements.txt` lists the top-level dependencies without pinning them.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pytest -q tests/test_simulation_quality.py tests/test_continuous_ancilla.py tests/test_qutip_reference.py tests/test_qutip_engine_benchmark.py tests/test_quantum_channels.py
```

These are bounded software/reference checks. They do not launch the production benchmark, train the full LSTM sweep, or validate hardware. Paper-specific workspaces have their own dependencies and protocols.

## Browse the HTML reports

From the repository root:

```sh
.venv/bin/python -m http.server 8765 --bind 127.0.0.1
```

Then open:

- [Illustrated walkthrough and decoder heatmaps](http://127.0.0.1:8765/writeup/artifact/gkp-walkthrough/viewer.html).
- [Metrics dashboard](http://127.0.0.1:8765/writeup/artifact/metrics/viewer.html).
- [Captured EC2 production plots](http://127.0.0.1:8765/results/ec2_runs/production_20261119/snapshots/20261120T194213Z/live/).

The HTML and its assets are included in Git; GitHub's file viewer does not execute the interactive pages. The walkthrough contains illustrative trajectories as well as measured results; their labels distinguish them.

## Reproduce or extend

- [Simulation-quality methods and acceptance criteria](docs/simulation_quality.md).
- [Infrastructure validation and its limits](docs/simulation_quality_validation.md).
- [EC2 execution and metrics retrieval](docs/ec2_production.md).
- [LSTM sweep configuration and regeneration](docs/lstm_size_sweep.md).
- [Smooth-resource experiment and decision](docs/smooth_ancilla_results.md).
- [Research recordkeeping requirements](AGENTS.md).

Compact summaries, protocols, source snapshots, figures, and the frozen production controller are versioned. Large raw trajectory arrays, training datasets, resume checkpoints, logs, live EC2 downloads, and duplicate ZIP bundles are excluded from Git. Exact raw/config/checkpoint hashes remain in the saved manifests. Production raw data is retained separately in the private S3 run archive; it is not publicly downloadable from this repository. Reproducing analyses that consume omitted raw arrays requires regenerating them or obtaining the corresponding archive.
