# Results index

For a consolidated view (figures, CSV tables, catalog) see [overview/](../overview/README.md).

Each study writes to `results/<study>/<date or profile>/<run>/`, usually with a `manifest.json` (configuration and hashes), `runs.json` or `status.json`, a `summary.json`, and a `report.md`. Raw trajectory arrays (`*.npz`, `*.npy`), resume checkpoints and logs are excluded from Git (see [.gitignore](../.gitignore)). Their hashes stay in the manifests, and production raw data is archived separately.

Run directories are immutable evidence: they are not renamed or edited after the fact. Corrections are recorded in [RESEARCH_NOTES.md](../RESEARCH_NOTES.md) and in amendment documents. The protocol for each study is listed in [docs/README.md](../docs/README.md).

## Open-system GPU work (Nov 30 – Dec 4)

| Folder | What | Protocol / write-up |
|---|---|---|
| [torch_open_system_validation](torch_open_system_validation) | Torch backend vs CPU reference (`20261130`); CUDA equivalence 30/30 (`20261203`) | [validation](../docs/torch_open_system_validation_2026-11-30.md), [CUDA](../docs/torch_cuda_equivalence_2026-12-03.md) |
| [open_system_decoders](open_system_decoders) | provisional open-system decoder grid (unvalidated) | [open_system_gpu.md](../docs/open_system_gpu.md) |
| [cutoff_convergence_replay](cutoff_convergence_replay) | noisy cutoff study: `study_v2` complete, `study_v2_amended` after the weight amendment. `study_v1` was interrupted and superseded; its `status.json` still says "running" | [protocol](../docs/cutoff_convergence_replay_2026-12-03.md), [amendment](../docs/cutoff_weight_amendment_2026-12-04.md) |
| [ecd_error_model](ecd_error_model) | step 0 of the jump work: QuTiP ECD check of the transmon-jump error model | [transmon_jumps](../docs/transmon_jumps_2026-12-04.md) |
| [transmon_jump_calibration](transmon_jump_calibration) | P2 jump calibration: registered decision undefined; `amended_gamma_cycle_4` gives a shortfall | [amendment](../docs/decay_estimator_amendment_2026-12-04.md) |
| [benchmark_workers](benchmark_workers) | GPU worker/fast-path throughput | [results report §4](../docs/results_report_2026-12-04.md) |
| [hardware_grid](hardware_grid) | 23 conditions × 4 decoders, 92/92 cells; `preconditions.json` records P1–P3 | [protocol](../docs/hardware_anchored_grid_2026-12-04.md), [report](../docs/results_report_2026-12-04.md) |
| [sivak_gap_ablation](sivak_gap_ablation) | 19-cell ablation of the Sivak anchor | [diagnosis](../docs/sivak_gap_diagnosis_2026-12-04.md) |

## Simulator accuracy and references (Nov 19 – Nov 28)

| Folder | What |
|---|---|
| [simulation_quality_infrastructure](simulation_quality_infrastructure) | benchmark plans and pilots |
| [ec2_runs](ec2_runs) | EC2 production snapshot (20 Nov) |
| [simulator_accuracy_actions](simulator_accuracy_actions), [simulator_accuracy_completion](simulator_accuracy_completion) | 23–24 Nov repairs and local completion |
| [qutip_reference](qutip_reference) | QuTiP finite-energy reference runs |
| [qutip_engine_benchmark](qutip_engine_benchmark) | explicit QuTiP vs local engine |
| [smooth_ancilla_experiment](smooth_ancilla_experiment) | smooth-measurement decision experiment |
| [open_system_planning](open_system_planning) | PIQS planning run |
| [open_source_spotcheck](open_source_spotcheck) | other-engine spot checks |
| [github_publication](github_publication) | 24 Nov publication snapshot |

## Decoder experiments E0–E15 and reproductions (Nov 9 – Nov 28)

| Folder / file | What |
|---|---|
| `E0_*`, `E1–E7_*`, `summary.json`, `run_log_pass*.txt`, `train_log*.txt` | original experiment summaries ([findings](../docs/findings.md), [RESULTS.md](../RESULTS.md)) |
| [figures](figures) | E1–E8 figures |
| [logs](logs) | committed experiment logs (E5b, E9–E15) |
| [benchmarks](benchmarks) | real-data and variance benchmarks |
| [noise_heatmaps](noise_heatmaps) | decoder heatmaps across 61 noise settings |
| [lstm_size_sweep](lstm_size_sweep) | LSTM width × depth sweep (includes the frozen production controller) |
| [statistical_decoders](statistical_decoders) | classical statistical decoders |
| [reproduce_baireuther2018](reproduce_baireuther2018), [reproduce_convy2022](reproduce_convy2022), [reproduce_wan2020](reproduce_wan2020) | published-result reproductions ([status](../docs/published_reproductions.md)) |
