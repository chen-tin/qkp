"""CPU cost-vs-accuracy benchmark for every decoder family (Pareto study).

Re-times the decoders in experiments/benchmark_cost.py and adds the LSTM size
sweep, the remaining main LSTMs, the switching Bayes filter and the statistical
decoders, all on one machine, one CPU thread, and one nominal workload, so the
frontier is internally consistent. It does not replace the RTX 5080 numbers in
results/benchmarks/; those were taken on different hardware.

Workload (same streams as benchmark_cost.matched_accuracy): stationary nominal
noise sigma_q=0.2L, sigma_m=0.05L, rho=0.9, 50 rounds, make_rng("dev",
"benchmark_cost", 11); 8000 trials, or 2000 for the heaviest decoders.

Accuracy: time-averaged logical error (mean of the trials x rounds record),
final-round P_L(50) with its error count, and logical flips per round.
Cost: wall time per trial-round on one thread. Loop decoders are timed through
experiments.common.run_blocked (simulator loop + decoding, one warm-up slice
first). Statistical decoders are timed from precomputed syndromes; expert-bank
methods include the shared expert extraction. Fitting/training time is recorded
separately and is not in the per-trial-round cost.

Usage (repo root, project venv):
    .venv/bin/python -m experiments.benchmark_pareto_cpu --profile smoke
    .venv/bin/python -m experiments.benchmark_pareto_cpu --profile local
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
STUDY = "cost_pareto_cpu"
SWEEP = ROOT / "results/lstm_size_sweep/full/9aab4963bc37dcea/checkpoints"
STAT_RUN = ROOT / "results/statistical_decoders/local/e2352f69bed4e9a3"
HEAVY = ("Bayes-window", "Bayes-IMM", "particle", "gaussian_sum")


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(value, indent=1, default=float) + "\n")
    tmp.replace(path)


def config(profile):
    smoke = profile == "smoke"
    return dict(study=STUDY, profile=profile, rounds=50, trials=64 if smoke else 8000,
                heavy_trials=32 if smoke else 2000, seed=11, stream=["dev", "benchmark_cost"],
                threads=1, device="cpu", n_x_stat=64, stat_seed=0,
                lstm_limit=2 if smoke else None, heavy_prefixes=list(HEAVY))


def environment(cfg):
    import torch
    return dict(python=sys.version, platform=platform.platform(), machine=platform.machine(),
                cpu=subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], text=True,
                                   capture_output=True).stdout.strip() or platform.processor(),
                packages={k: importlib.metadata.version(k) for k in ("numpy", "scipy", "torch")},
                torch_threads=torch.get_num_threads(), cuda=torch.cuda.is_available(),
                load_avg_start=os.getloadavg(),
                git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                git_status_short=subprocess.check_output(["git", "status", "--short"], cwd=ROOT, text=True),
                command=" ".join(sys.argv))


def loop_factories(cfg):
    """name -> (group, make, state note). Decoders run through the simulator loop."""
    import torch
    from decoders.bayesian.adaptive import OracleBayesDecoder, RegimeBankDecoder, WindowedBayesDecoder
    from decoders.bayesian.grid_filter import BayesGridDecoder, MultiModelBayesDecoder
    from decoders.LSTM.model import LSTMDecoder, load_model
    from experiments import run_all
    from experiments.common import NOMINAL
    from experiments.run_nonstationary import ADAPTIVE_GRID, IMM_HAZARD, WINDOWS
    from simulator.sim import NearestLattice

    dev = torch.device("cpu")
    sw = run_all.SWITCHING
    f = {"NL": ("Memoryless", lambda: NearestLattice())}
    for nx in (64, 96, 128, 192):
        f[f"Bayes (matched) n_x={nx}"] = ("Bayes filter", lambda nx=nx: BayesGridDecoder(**NOMINAL, n_x=nx, device=dev))
    f["Bayes-broad"] = ("Bayes filter", lambda: MultiModelBayesDecoder(run_all.BROAD_COMPONENTS, n_x=96, device=dev))
    f["Bayes (switching)"] = ("Bayes filter", lambda: BayesGridDecoder(
        sw["sigma_q"], sw["sigma_m"], sw["rho_lo"], rho_hi=sw["rho_hi"], p_switch=sw["p_switch"], n_x=96, device=dev))
    f["Bayes (oracle)"] = ("Bayes filter", lambda: OracleBayesDecoder(n_x=96, device=dev))
    f["Bayes-IMM"] = ("Bayes filter", lambda: RegimeBankDecoder(ADAPTIVE_GRID, hazard=IMM_HAZARD, n_x=96, device=dev))
    for w in WINDOWS:
        f[f"Bayes-window {w}"] = ("Bayes filter", lambda w=w: WindowedBayesDecoder(ADAPTIVE_GRID, window=w, n_x=96, device=dev))

    def lstm(path, label):
        def make():
            model, ck = load_model(path, dev)
            return LSTMDecoder(model, head=ck["chosen_head"], name=label, device=dev)
        return make
    mains = sorted((ROOT / "checkpoints").glob("lstm_*.pt"))
    sweep = sorted(SWEEP.glob("h*_l*_s*.pt"))
    sweep = [p for p in sweep if not p.name.endswith(".resume.pt")]
    if cfg["lstm_limit"]:
        mains, sweep = mains[:cfg["lstm_limit"]], sweep[:cfg["lstm_limit"]]
    for p in mains:
        f[f"LSTM {p.stem.removeprefix('lstm_')}"] = ("LSTM (main models)", lstm(p, p.stem))
    for p in sweep:
        f[f"LSTM sweep {p.stem}"] = ("LSTM (size sweep)", lstm(p, p.stem))
    return f


def workload(cfg, trials):
    from experiments.common import make_rng
    from simulator import nonstationary as ns
    return ns.sample(ns.spec("stationary"), make_rng(*cfg["stream"], cfg["seed"]), trials, cfg["rounds"])


def summarize(rec, seconds, trials, rounds):
    from experiments.common import flips_per_trial
    rec = np.asarray(rec, dtype=bool)
    per_trial = rec.mean(axis=1)
    flips = flips_per_trial(rec) / rounds
    final = int(rec[:, -1].sum())
    return dict(trials=trials, rounds=rounds, mean_ler=float(rec.mean()),
                mean_ler_se=float(per_trial.std(ddof=1) / math.sqrt(trials)),
                final_errors=final, p_l50=final / trials,
                flip_rate=float(flips.mean()), flip_rate_se=float(flips.std(ddof=1) / math.sqrt(trials)),
                seconds=seconds, us_per_trial_round=seconds / (trials * rounds) * 1e6)


def time_loop(make, d, n, sch):
    from experiments.common import run_blocked
    dec = make()
    k = min(len(d), 16)
    run_blocked(dec, d[:k], n[:k], len(d), schedule=sch.slice(0, k))      # warm-up
    t0 = time.perf_counter()
    rec = run_blocked(dec, d, n, len(d), schedule=sch)
    return rec, time.perf_counter() - t0


def stat_models(cfg, log):
    """Fit/load the statistical decoders exactly as the frozen statistical run did (one seed)."""
    from decoders.statistical_adaptive import (ChangePointDecoder, DiscountedLikelihoodDecoder,
                                               LearnedMarkovDecoder, extract_expert_cache)
    from decoders.statistical_regression import CircularLogisticDecoder
    from experiments import statistical_benchmark as sb

    scfg = json.loads((STAT_RUN / "config.json").read_text())
    seed = cfg["stat_seed"]
    out, fit = {}, {}
    for target in ("parity", "jump"):
        path = STAT_RUN / "checkpoints" / f"logistic_{target}_s{seed}.npz"
        out[f"logistic_{target}"] = CircularLogisticDecoder.load(path)
        fit[f"logistic_{target}"] = dict(source=str(path.relative_to(ROOT)), sha256=sha(path),
                                         fit_s=json.loads(path.with_suffix(".json").read_text()).get("fit_s"))
    log("statistical: regenerating adaptive training cache (frozen config, seed %d)" % seed)
    train, _ = sb.dataset(scfg, "train", seed)
    val, _ = sb.dataset(scfg, "validation", seed)
    t0 = time.perf_counter()
    tc = extract_expert_cache(train["syndromes"][:scfg["adaptive_train_trials"]], n_x=scfg["n_x"],
                              block=scfg["block"], device="cpu")
    vc = extract_expert_cache(val["syndromes"], n_x=scfg["n_x"], block=scfg["block"], device="cpu")
    cache_s = time.perf_counter() - t0
    for name, cls in (("learned_markov", LearnedMarkovDecoder),
                      ("discounted_likelihood", DiscountedLikelihoodDecoder),
                      ("change_point", ChangePointDecoder)):
        m = cls(n_x=scfg["n_x"], block=scfg["block"])
        t0 = time.perf_counter()
        m.fit_cache(tc)
        if hasattr(m, "calibrate_cache"):
            m.calibrate_cache(vc)
        fit[name] = dict(fit_s=time.perf_counter() - t0 + cache_s, refit="same frozen config and train/validation streams")
        frozen = json.loads((STAT_RUN / "checkpoints" / f"{name}_s{seed}.json").read_text())
        fit[name]["matches_frozen_to_dict"] = json.dumps(m.to_dict(), sort_keys=True, default=float) == \
            json.dumps(frozen, sort_keys=True, default=float)
        out[name] = m
    return out, fit, scfg


def run_statistical(cfg, d, n, dh, nh, add, fail, log):
    from scipy.special import softmax
    from decoders.statistical_adaptive import extract_expert_cache
    from decoders.statistical_mixture import FixedGaussianSumDecoder
    from decoders.statistical_particle import ParticleParityDecoder
    from decoders.fast import FastGridDecoder, run as run_fast
    from simulator.fast import syndromes_and_nl
    import torch

    models, fit, scfg = stat_models(cfg, log)
    s, K = syndromes_and_nl(d, n)
    sh, Kh = syndromes_and_nl(dh, nh)
    rounds = cfg["rounds"]
    t0 = time.perf_counter()
    experts = extract_expert_cache(s, n_x=scfg["n_x"], block=scfg["block"], device="cpu")
    expert_s = time.perf_counter() - t0
    common = dict(timing_scope="decoding from precomputed syndromes")

    def rec_from(p, labels):
        return labels ^ (np.asarray(p) > .5)

    for target in ("parity", "jump"):
        name = f"logistic_{target}"
        try:
            t0 = time.perf_counter(); p = models[name].predict_proba(s); sec = time.perf_counter() - t0
            add(name, "Statistical", rec_from(p, K), sec, len(s), dict(common, **fit[name]))
        except Exception as exc:
            fail(name, exc)
    for name in ("learned_markov", "discounted_likelihood", "change_point"):
        try:
            t0 = time.perf_counter(); p = models[name].predict_from_cache(experts); sec = time.perf_counter() - t0
            add(name, "Statistical", rec_from(p, K), sec + expert_s, len(s),
                dict(common, **fit[name], expert_extraction_s=expert_s, aggregation_s=sec))
        except Exception as exc:
            fail(name, exc)
    try:
        t0 = time.perf_counter()
        w = softmax(np.cumsum(experts.log_emissions, axis=1), axis=2)
        p = np.sum(w * experts.probabilities, axis=2); sec = time.perf_counter() - t0
        add("model_average", "Statistical", rec_from(p, K), sec + expert_s, len(s),
            dict(common, expert_extraction_s=expert_s, aggregation_s=sec, fit_s=0.0))
    except Exception as exc:
        fail("model_average", exc)
    for name, kw in (("gaussian_sum", dict(max_components=12)),
                     ("gaussian_sum_robust", dict(max_components=12, outlier_probability=.05, outlier_scale=4.))):
        try:
            m = FixedGaussianSumDecoder(**kw)
            t0 = time.perf_counter(); p = m.predict_proba(sh); sec = time.perf_counter() - t0
            add(name, "Statistical", rec_from(p, Kh), sec, len(sh), dict(common, fit_s=0.0))
        except Exception as exc:
            fail(name, exc)
    try:
        m = ParticleParityDecoder(particles=scfg["particle_count"], seed=cfg["stat_seed"], block=32)
        t0 = time.perf_counter(); p = m.predict_proba(sh); sec = time.perf_counter() - t0
        add("particle", "Statistical", rec_from(p, Kh), sec, len(sh), dict(common, fit_s=0.0, particles=scfg["particle_count"]))
    except Exception as exc:
        fail("particle", exc)
    try:
        dec = FastGridDecoder(experts.models, n_x=scfg["n_x"], joint=True, hazard=.01, device=torch.device("cpu"))
        t0 = time.perf_counter(); rec = run_fast(dec, d, n, block=scfg["block"]); sec = time.perf_counter() - t0
        add("joint_imm", "Statistical", rec, sec, len(d), dict(timing_scope="vectorised simulator + decoding", fit_s=0.0))
    except Exception as exc:
        fail("joint_imm", exc)
    return s, K


def main():
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", choices=("smoke", "local"), default="smoke")
    args = ap.parse_args()
    cfg = config(args.profile)
    torch.set_num_threads(cfg["threads"])
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    sources = [Path(__file__), *sorted((ROOT / "decoders").rglob("*.py")), *sorted((ROOT / "simulator").rglob("*.py")),
               ROOT / "experiments/common.py", ROOT / "experiments/run_all.py", ROOT / "experiments/run_nonstationary.py",
               ROOT / "experiments/statistical_benchmark.py"]
    hashes = {str(p.relative_to(ROOT)): sha(p) for p in sources}
    ident = hashlib.sha256(json.dumps(dict(config=cfg, sources=hashes), sort_keys=True).encode()).hexdigest()[:16]
    run = ROOT / "results" / STUDY / args.profile / ident
    run.mkdir(parents=True, exist_ok=False)
    write_json(run / "config.json", cfg)
    write_json(run / "source_manifest.json", hashes)
    env = environment(cfg)
    write_json(run / "environment.json", env)
    logf = open(run / "execution.log", "a")

    def log(msg):
        line = f"{now()} {msg}"
        print(line, flush=True); logf.write(line + "\n"); logf.flush()

    rows, failures = [], []
    started = time.monotonic()

    def status(state, stage=""):
        write_json(run / "status.json", dict(status=state, stage=stage, run_id=ident, updated_at=now(),
                                             elapsed_s=time.monotonic() - started, rows=len(rows), failures=len(failures)))

    def add(name, group, rec, seconds, trials, extra=None):
        row = dict(decoder=name, group=group, **summarize(rec, seconds, trials, cfg["rounds"]), **(extra or {}))
        rows.append(row)
        np.savez_compressed(run / "raw" / f"{len(rows):03d}.npz", errors=np.asarray(rec, dtype=bool))
        row["raw"] = f"raw/{len(rows):03d}.npz"
        write_json(run / "partial_results.json", dict(rows=rows, failures=failures))
        log(f"{name:<34} {row['us_per_trial_round']:10.2f} us/tr  mean_ler {row['mean_ler']:.5f}  P_L50 {row['p_l50']:.4f}")

    def fail(name, exc):
        failures.append(dict(decoder=name, error=repr(exc), traceback=traceback.format_exc()))
        write_json(run / "partial_results.json", dict(rows=rows, failures=failures))
        log(f"FAILED {name}: {exc!r}")

    (run / "raw").mkdir()
    status("running", "workload")
    try:
        d, n, sch = workload(cfg, cfg["trials"])
        dh, nh, schh = workload(cfg, cfg["heavy_trials"])
        log(f"run {ident}: {cfg['trials']} / {cfg['heavy_trials']} trials x {cfg['rounds']} rounds, threads={cfg['threads']}")
        for name, (group, make) in loop_factories(cfg).items():
            status("running", name)
            heavy = name.startswith(HEAVY)
            dd, nn, ss = (dh, nh, schh) if heavy else (d, n, sch)
            try:
                rec, sec = time_loop(make, dd, nn, ss)
                add(name, group, rec, sec, len(dd), dict(timing_scope="simulator loop + decoding", fit_s=None))
            except Exception as exc:
                fail(name, exc)
        status("running", "statistical")
        s, K = run_statistical(cfg, d, n, dh, nh, add, fail, log)
        # Control: the NL record from the loop must equal the syndrome-path NL labels.
        nl = next((r for r in rows if r["decoder"] == "NL"), None)
        control = dict(nl_loop_equals_syndrome_path=bool(nl and np.array_equal(np.load(run / nl["raw"])["errors"], K)))
        log(f"control: {control}")
        env["load_avg_end"] = os.getloadavg()
        write_json(run / "environment.json", env)
        result = dict(status="complete_with_failures" if failures else "complete", config=cfg, rows=rows,
                      failures=failures, controls=control, elapsed_s=time.monotonic() - started, finished_at=now())
        write_json(run / "results.json", result)
        manifest = {str(p.relative_to(run)): sha(p) for p in run.rglob("*") if p.is_file() and p.name != "status.json"}
        write_json(run / "artifact_manifest.json", manifest)
        status(result["status"], "done")
        log(f"done in {result['elapsed_s']:.0f} s; failures={len(failures)}; {run}")
    except BaseException as exc:
        write_json(run / "partial_results.json", dict(rows=rows, failures=failures))
        status("interrupted", repr(exc))
        log(f"INTERRUPTED: {exc!r}")
        raise


if __name__ == "__main__":
    main()
