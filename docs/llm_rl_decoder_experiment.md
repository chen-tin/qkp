# LLM-written GKP decoders trained with RL against the open-system simulator: pre-run protocol

Registered 2026-12-07, before any qualification measurement or LLM generation. Status: **Phase 0–1 registered; no run started.** Plan of record: the 2026-12-07 RESEARCH_NOTES entry "LLM-RL environment around the open-system simulator". A frozen copy of this file is taken before any Phase 3 training run. Any change after an observation is a dated amendment below; this text is not edited.

## Question

Can an LLM, fine-tuned with RL on verifiable simulator rewards (pocketrl, Dr. GRPO), write closed-loop GKP decoders whose finite-energy open-system logical fidelity matches or exceeds an AR(1) Bayes grid filter, on conditions it was trained on and on held-out noise? How does it compare with the same LLM used without weight updates (best-of-N, evolutionary search) and with CMA-ES over Bayes-filter parameters, all at the same reward-call budget?

Literature basis and novelty assessment: RESEARCH_NOTES 2026-12-07 entry. Claims stay within the open-system lumped model (`quantum/torch_reference.py`), smooth ancilla, Δ = 0.30, displacement-noise conditions below, and an 8-cycle horizon. The model lacks finite-energy envelope stabilization (RESEARCH_NOTES 2026-12-04, Sivak-gap diagnosis), so nothing here is a hardware prediction.

## Environment

**Task (one prompt → one completion).** The prompt describes the GKP feedback loop, the noise family, and, for the *disclosed* variant only, its parameters in units of L = √π. The completion must contain one ```python block defining:

```python
class Decoder:
    def reset(self, trials: int) -> None: ...
    def decode(self, s: "np.ndarray") -> "np.ndarray": ...
```

This is the `simulator/sim.py` `Decoder` contract. `simulate()` builds one instance per quadrature. Each round it calls `decode` with that quadrature's wrapped reported syndrome s ∈ [−L/2, L/2), shape (trials,). It then applies c ← ((c + L) mod 2L − L) · feedback_gain and displaces by −c.

**Isolation.** The candidate runs in a separate child process. That process imports only numpy and math, under CPU-time, address-space and open-file limits, with an empty environment and a scratch working directory. Calls exchange JSON control messages and raw float64 buffers, never pickles. The child receives syndromes only. It never sees the start state, logical axis, residual displacement, noise draws or any simulator object. Per-call wall timeout: 2 s; per-run limit: 60 s CPU. This is process isolation with resource limits, not a hardened sandbox. CUDA-host training runs must add an OS-level jail (container or bubblewrap) before launch.

## Conditions (σ in units of L; σm = 0.05 for all; loss and dephasing off unless stated)

Stationary conditions use the default noise path. Nonstationary conditions pass `noise_extension={'schedule': spec}` to `sample_noise` (`quantum/reference_noise.py`), whose spec values are in units of L.

| id | split | family | parameters |
| --- | --- | --- | --- |
| S1 | train | stationary | σq .15, ρ .90 |
| S2 | train | stationary (nominal) | σq .20, ρ .90 |
| S3 | train | stationary | σq .25, ρ .90 |
| S4 | train | stationary | σq .15, ρ .50 |
| S5 | train | stationary | σq .20, ρ .50 |
| S6 | train | stationary | σq .25, ρ .50 |
| N1 | train | step on σq | .15 → .25 at an unannounced round, τ ∈ [0.25, 0.75]·rounds; ρ .90 |
| N2 | train | telegraph on σq | levels (.15, .25), p_switch .20; ρ .90 |
| N3 | train | ramp on ρ | .50 → .95; σq .20 |
| N4 | train | sinusoid on σq | base .20, amp .30, period 8 rounds, random phase; ρ .90 |
| H1 | held-out | stationary | σq .22, ρ .75 (interpolation) |
| H2 | held-out | stationary | σq .30, ρ .90 (extrapolation) |
| H3 | held-out | telegraph on ρ | levels (.50, .95), p_switch .20; σq .20 (unseen target) |
| H4 | held-out | burst | nominal base, kick .50, duration 1 (unseen family) |
| H5 | held-out | stationary nominal + photon loss | σq .20, ρ .90, loss_rate 9.848/610 per cycle (Sivak T1; robustness, labelled) |

Each condition appears in a disclosed and a blind prompt variant. The blind variant names only the family class ("time-correlated displacement noise whose statistics may change"), so the decoder must adapt online.

Loss/dephasing stress settings from the 14-condition grid are excluded from training for two reasons. In the provisional grid `cd461e42e8cdf5a8` they either have no headroom (fidelity at the ceiling) or are dominated by cutoff-unconverged energy growth (RESEARCH_NOTES 2026-12-03 and 2026-12-04). A learned program could exploit that artefact.

**Reference decoders per condition.** NL (`NearestLattice`). B = `BayesGridDecoder(σq_base·L, σm·L, ρ_base, n_x=96)`, matched to the condition's base stationary parameters. For nonstationary conditions B is therefore the nominal-model filter, not a matched one.

## Reward (registered)

For completion x on condition c with seed u, using the same seed for NL, B and x (common host randomness), with F̄₈ the six-state stratified mean fidelity at cycle 8 (`experiments/qutip_reference.estimate`):

- If parsing, the import allowlist, an exception, a timeout, or a non-finite or wrongly shaped output fails: r = −1.5 (kind `invalid`).
- Else, if `stage_gates` fail before cycle 8: r = −1.0 (kind `gate_failure`, logged separately; never reported as a decoder result).
- Else r = clip((F̄₈(x) − F̄₈(NL)) / max(F̄₈(B) − F̄₈(NL), 0.02), −1, 2).

So r = 0 is NL level and r = 1 is B level. Within a reward call, all completions of one prompt share u. Seeds rotate per prompt over the pool `26120710 + k` (k = 0…7). Baseline runs are cached per (cutoff, condition, seed, per_state, rounds); candidate runs are cached by (SHA-256 of the extracted code, same key). The training reward is a provisional, gate-checked model number, not a validated logical-error result.

## Phase 1 decision rules (registered before measurement)

Run identity: `results/llm_env/qualification/<config digest>/`, seed 26120701, 64 trajectories per cardinal state, 8 cycles, CPU complex128, training conditions S1–S6 and N1–N4, decoders NL and B, cutoffs 1024, 2048, 3072, 4096.

1. **Headroom (at N = 4096).** Δ_B(c) = F̄₈(B) − F̄₈(NL), with a 95% interval from `estimate` applied to per-trajectory paired differences. A condition is *trainable* if the interval's lower end exceeds 0.02. **Go** if at least 4 of the 10 training conditions are trainable. Only trainable conditions enter the training set. Otherwise **no-go** for open-system training rewards: use the classical shift-model tier for training and the open-system simulator for evaluation only, and record it as such.
2. **Training cutoff.** A candidate N < 4096 qualifies if, for every trainable condition and both decoders:
   - stage gates pass through cycle 8 at N and at 4096; and
   - F̄₈(N) − F̄₈(4096) (same seed; per-trajectory difference; 95% interval) lies within ±0.01.

   The smallest qualifying N is the training cutoff. If none qualifies, training uses 4096, subject to rule 3.
3. **Cost.** Record wall seconds per `simulate` call per cutoff, including the oscillator setup. If the projected reward wall time per 128-completion update exceeds about 2× the measured generation time (Phase 2 on the CUDA host) with the available workers, apply the classical-tier fallback from rule 1.

## Phase 2 go/no-go (registered)

Base model (Qwen2.5-Coder-1.5B-Instruct; Qwen2.5-1.5B-Instruct if the former cannot be loaded by pocketrl), 8 samples on each of 24 training prompts (12 conditions or fewer after rule 1, both variants), temperature 1.0. **Go** to Phase 3 if at least 20% of completions are valid and at least half of the prompts have nonzero within-group reward variance. Otherwise, build an SFT warm start from existing decoders rewritten as numpy code and re-register.

## Phase 3–4 (outline; registered by amendment before launch, needs owner go-ahead)

- **Training.** pocketrl pinned to commit `ab1aa2d`, separate venv, recipe `rl/llm_env/recipes/`, single CUDA GPU.
- **Evaluation.** Held-out H1–H5 plus training conditions with fresh seeds at N = 4096 and 5120, 64 per state, 8 cycles, CPU complex128. A value counts only if gates pass through cycle 8 at both cutoffs. Report paired differences against NL and B with 95% intervals; the multiplicity rule is fixed at amendment time. Baselines are 2–4 from the plan at an equal number of simulator reward calls.

## Amendments

### Amendment 1 — 2026-12-07, after the Phase 1 observations (labelled post-result)

Phase 1 registered run [`results/llm_env/qualification/registered/76754b11caa50e62`](../results/llm_env/qualification/registered/76754b11caa50e62/result.json) (381 s wall, 4 workers, Apple M5 CPU):

- **Rule 1: go.** Trainable: S1, S2, S3, S5, N1, N2, N3, N4 (8/10). S4 (+0.029, 95% CI [+0.009, +0.048]) and S6 (+0.055, [+0.004, +0.105]) are excluded.
- **Rule 2: no N < 4096 qualifies.** The training cutoff is 4096. 1024 and 2048 fail stage gates. At 3072, gates pass but several paired intervals exceed ±0.01, for example S3 nearest [−0.036, +0.010].
- **Rule 3 (CPU, 64 per state, 8 cycles, one thread per worker, 4 concurrent workers).** Seconds per run: 17.7 (NL) and 16.8 (B) at 4096, 12.8 at 3072, 9.7 at 2048, 5.5 at 1024. Setup at 4096: 34 s; peak RSS 2.2 GB.

Changes adopted (post-result, chosen from timing only, before any candidate is scored at this cutoff):

- The training reward config is [rl/llm_env/configs/train.json](../rl/llm_env/configs/train.json): cutoff 4096, 8 cycles, the 8 trainable conditions, 8 workers.
- Trajectories per cardinal state are 16, not 64, to cut reward cost about 4×. This widens per-completion reward noise; the Phase 2 within-group variance check covers it. Evaluation (Phase 4) stays at 64 per state at 4096 and 5120.
- The Phase 2 prompt set is the trainable conditions only (16 prompts: 8 conditions × 2 variants). Held-out prompts are written separately and are not used before Phase 4. Prompt files: `results/llm_env/prompts/phase1_trainable/{train,heldout}.jsonl`.
