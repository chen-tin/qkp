# Documentation index

The canonical record is [RESEARCH_NOTES.md](../RESEARCH_NOTES.md). The documents below are its protocols, amendments, results and audits, grouped by topic and listed oldest first within each group.

Files are not moved. Run manifests, frozen protocols and the notebook link to these paths, and [AGENTS.md](../AGENTS.md) forbids editing frozen records. New documents should follow the `topic_YYYY-MM-DD.md` naming used since November and be added here.

## Start here

- [Results overview](../overview/README.md): gallery, consolidated tables and a catalog of every visualization.
- [Results report, 4 December 2026](results_report_2026-12-04.md): cutoff study, calibration, hardware grid and throughput, with figures.
- [Sivak-anchor gap diagnosis, 4 December 2026](sivak_gap_diagnosis_2026-12-04.md): why model decay is 17× the hardware rate.
- [Findings log](findings.md): historical findings (E0–E15 era).
- [Original user research notes](user_research_notes_2026-11-19.md): preserved verbatim.

## Open-system GPU backend and hardware-anchored grid (Nov 30 – Dec 4)

| Document | Kind |
|---|---|
| [open_system_experiment_decisions.md](open_system_experiment_decisions.md) | decisions before execution |
| [open_system_gpu.md](open_system_gpu.md) | GPU trajectory backend and decoder grid |
| [torch_open_system_validation_2026-11-30.md](torch_open_system_validation_2026-11-30.md) | protocol: Torch vs CPU reference |
| [torch_cuda_equivalence_2026-12-03.md](torch_cuda_equivalence_2026-12-03.md) | protocol: CUDA equivalence |
| [cutoff_convergence_replay_2026-12-03.md](cutoff_convergence_replay_2026-12-03.md) | protocol: noisy cutoff convergence by replay |
| [cutoff_weight_amendment_2026-12-04.md](cutoff_weight_amendment_2026-12-04.md) | post-result amendment (weight tolerance) |
| [transmon_jumps_2026-12-04.md](transmon_jumps_2026-12-04.md) | transmon-ancilla jump channels |
| [hardware_anchored_grid_2026-12-04.md](hardware_anchored_grid_2026-12-04.md) | protocol: hardware-anchored grid (P1–P3) |
| [decay_estimator_amendment_2026-12-04.md](decay_estimator_amendment_2026-12-04.md) | post-result amendment (cycle-4 estimator, `sivak_stark`) |
| [results_report_2026-12-04.md](results_report_2026-12-04.md) | results report with figures |
| [sivak_gap_diagnosis_2026-12-04.md](sivak_gap_diagnosis_2026-12-04.md) | exploratory ablation and diagnosis |

## Simulator accuracy and QuTiP references (Nov 19 – Nov 28)

| Document | Kind |
|---|---|
| [sim_validation.md](sim_validation.md) ([tex](sim_validation.tex), [pdf](sim_validation.pdf)) | validation of `simulator/sim.py` |
| [simulation_quality.md](simulation_quality.md) | simulation-quality methods and acceptance criteria |
| [simulation_quality_validation.md](simulation_quality_validation.md) | infrastructure verification, 19 Nov |
| [qutip_reference.md](qutip_reference.md) | QuTiP finite-energy reference comparison |
| [qutip_reference_next_stage.md](qutip_reference_next_stage.md) | next reference stage |
| [qutip_engine_benchmark.md](qutip_engine_benchmark.md) | protocol: explicit QuTiP vs local engine |
| [qutip_engine_benchmark_results.md](qutip_engine_benchmark_results.md) | result |
| [smooth_ancilla_experiment.md](smooth_ancilla_experiment.md) | protocol: smooth finite-energy measurement |
| [smooth_ancilla_results.md](smooth_ancilla_results.md) | decision: adopt the smooth measurement |
| [simulator_accuracy_local_20261124.md](simulator_accuracy_local_20261124.md) | local accuracy completion, 24 Nov |
| [local_finite_gate_accuracy_2026-11-24.md](local_finite_gate_accuracy_2026-11-24.md) | finite-duration gate controls |
| [open_source_simulator_spotcheck_2026-11-28.md](open_source_simulator_spotcheck_2026-11-28.md) | Strawberry Fields / other-engine spot checks |

## Decoder experiments E0–E15 (Nov 9 – Nov 28)

| Document | Kind |
|---|---|
| [benchmarks.md](benchmarks.md) | real data and simulation variance |
| [performance.md](performance.md) | where time goes; GPU fast paths |
| [lstm_size_sweep.md](lstm_size_sweep.md) | LSTM width × depth sweep |
| [statistical_decoder_benchmark.md](statistical_decoder_benchmark.md) | classical statistical decoders |
| [nonstationary.md](nonstationary.md) | E9–E11 nonstationary noise |
| [hardware.md](hardware.md) | E12 hardware-scale noise |
| [learned.md](learned.md) | E13 learned decoders |
| [binary.md](binary.md) | E14 one-bit syndromes |
| [continuous_rl.md](continuous_rl.md) | E15 continuous corrections and DQN |
| [e9_e15_audit_2026-11-28.md](e9_e15_audit_2026-11-28.md) | E9–E15 completion audit |

## Published-result reproductions

| Document | Kind |
|---|---|
| [published_reproductions.md](published_reproductions.md) | status of all reproductions |
| [baireuther2018_reproduction.md](baireuther2018_reproduction.md) | Baireuther 2018 Fig. 3 |
| [convy2022_reproduction.md](convy2022_reproduction.md), [convy2022_control_audit.md](convy2022_control_audit.md) | Convy 2022 |
| [wan2020_reproduction.md](wan2020_reproduction.md), [wan2020_fidelity_audit.md](wan2020_fidelity_audit.md) | Wan 2020 |

## Operations

| Document | Kind |
|---|---|
| [ec2_production.md](ec2_production.md) | EC2 production execution and retrieval |
| [ec2_parallelism.md](ec2_parallelism.md) | EC2 job parallelism |
