"""Read-only scientific audit of a completed statistical-decoder run.

Writes a separate review/ directory; never repairs or replaces frozen results.
"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def analyze(run):
    run=Path(run).resolve()
    state=json.loads((run/"status.json").read_text())
    if state["status"] not in ("complete","complete_with_failures"):
        raise RuntimeError("analysis requires completed observations")
    result=json.loads((run/"results.json").read_text())
    cfg=result["config"]
    review=run/"review"
    review.mkdir(exist_ok=False)
    expected=json.loads((run/"artifact_manifest.json").read_text())
    bad=[rel for rel,h in expected.items() if not (run/rel).is_file() or sha(run/rel)!=h]
    if bad:
        raise RuntimeError(f"sealed artifacts changed: {bad}")
    groups=defaultdict(list)
    replay_errors=[]
    terminal_prediction_cache={}
    for row in result["rows"]:
        groups[row["method"],row["scenario"]].append(row)
        with np.load(run/row["prediction_file"]) as z:
            errors=z["errors"]
            if int(errors[:,-1].sum())!=row["errors"]:
                replay_errors.append(row["prediction_file"]+": count")
            if "probabilities" in z:
                with np.load(run/"raw"/(row["scenario"]+".npz")) as raw:
                    expected_errors=raw["labels"]^(z["probabilities"]>.5)
                if not np.array_equal(errors,expected_errors):
                    replay_errors.append(row["prediction_file"]+": parity replay")
            terminal_prediction_cache[row["method"],row["scenario"],row["seed"]]=errors[:,-1].copy()
    summary=[]
    for (method,case),rs in groups.items():
        ps=[r["P_L"] for r in rs]
        summary.append(dict(method=method,scenario=case,mean_P_L=float(np.mean(ps)),
                            seed_range=[min(ps),max(ps)],seed_count=len(rs),
                            errors_by_seed={str(r["seed"]):r["errors"] for r in rs},
                            pointwise_wilson_by_seed={str(r["seed"]):r["ci95"] for r in rs},
                            mean_inference_s=float(np.mean([r["inference_s"] for r in rs])),
                            adjusted_significant_seed_count=sum(
                                r["paired_vs_nominal"]["holm_p"]<.05 for r in rs)))
    fits=[]
    for seed in cfg["seeds"]:
        for target in ("parity","jump"):
            m=json.loads((run/"checkpoints"/f"logistic_{target}_s{seed}.json").read_text())
            fits.append(dict(method="logistic_"+target,seed=seed,**m["fit"]))
        m=json.loads((run/"checkpoints"/f"learned_markov_s{seed}.json").read_text())
        ll=m["train_log_likelihood_history"]
        last=ll[-1]-ll[-2] if len(ll)>1 else None
        fits.append(dict(method="learned_markov",seed=seed,iterations=len(ll)-1,
            iteration_cap=m["max_iter"],last_gain_nats=last,
            monotone=bool(np.all(np.diff(ll)>=-1e-8)),
            tolerance_reached=last is not None and last<=m["tolerance"]*max(1,abs(ll[-1])),
            note="transition weights fitted; physical regime parameters fixed"))
    sensitivities={p.stem:json.loads(p.read_text()) for p in (run/"sensitivity").glob("*.json")}
    support_checks={}
    for case in cfg["scenarios"]:
        with np.load(run/"raw"/f"{case}_experts.npz") as z:
            # Frozen expert order: {.14,.20,.28}L x {.3,.9}.
            bank_p=z["probabilities"][:,:,3]
        with np.load(run/"predictions"/f"{case}__nominal_bayes__s-1.npz") as z:
            solo_p=z["probabilities"]
        with np.load(run/"raw"/f"{case}.npz") as z:
            bank_errors=z["labels"]^(bank_p>.5)
        support_checks[case]=dict(
            solo_increment_range_L=1.,bank_increment_range_L=1.4,
            terminal_decision_disagreements=int(np.sum((bank_p[:,-1]>.5)!=(solo_p[:,-1]>.5))),
            all_round_decision_disagreement_fraction=float(np.mean((bank_p>.5)!=(solo_p>.5))),
            maximum_probability_difference=float(np.max(abs(bank_p-solo_p))),
            common_bank_nominal_terminal_errors=int(bank_errors[:,-1].sum()),
            episodes=cfg["trials"],
            interpretation="Post-hoc diagnostic using retained predictions only; primary frozen baseline unchanged")
    # These are descriptive flags, not post-hoc exclusion or acceptance gates.
    flags=[]
    for case,checks in sensitivities.items():
        for method,v in checks.items():
            disagreements=v.get("terminal_decision_disagreements",v.get("terminal_disagreements",0))
            if disagreements:
                flags.append(dict(scenario=case,method=method,
                                  terminal_disagreements=disagreements,episodes=v["episodes"]))
    audit=dict(completed_observations=state["status"],rows=len(result["rows"]),
        registered_rows=result["registered_comparisons"],failed_arms=result["failures"],
        sealed_artifacts_verified=len(expected),sealed_artifact_mismatches=bad,
        probability_replay_mismatches=replay_errors,summary=summary,fit_diagnostics=fits,
        sensitivities=sensitivities,nonzero_sensitivity_flags=flags,
        increment_support_sensitivity=support_checks,
        interpretation="Seed averages share episodes; numerical sensitivity is not sampling uncertainty.",
        analysis_source_sha256=sha(Path(__file__)),input_results_sha256=sha(run/"results.json"))
    (review/"audit.json").write_text(json.dumps(audit,indent=2,allow_nan=False)+"\n")
    cases=list(cfg["scenarios"])
    methods=list(dict.fromkeys(row["method"] for row in result["rows"]))
    lookup={(s["method"],s["scenario"]):s for s in summary}
    lines=["# Statistical-decoder results and audit", "",
        f"Run `{run.name}`: {len(result['rows'])}/{result['registered_comparisons']} recorded cells; "
        f"{len(result['failures'])} failed arms; {cfg['trials']} common episodes per scenario, "
        f"{cfg['rounds']} rounds.","",
        "Terminal logical error (%); seeded methods show mean [minimum–maximum across seeds]. "
        "Evaluation episodes are shared across seeds, so this is not a larger shot count.","",
        "| Method | "+" | ".join(cases)+" |","|---|"+"---|"*len(cases)]
    for method in methods:
        values=[]
        for case in cases:
            s=lookup.get((method,case))
            if s is None:
                values.append("FAILED")
                continue
            value=f"{100*s['mean_P_L']:.2f}"
            if s["seed_count"]>1:
                value+=f" [{100*s['seed_range'][0]:.2f}–{100*s['seed_range'][1]:.2f}]"
            values.append(value)
        lines.append("| "+method+" | "+" | ".join(values)+" |")
    lines += ["", "All individual errors/denominators, Wilson intervals, paired discordance intervals and "
              "Holm-adjusted exact McNemar tests remain in ../results.json.", "",
              "## Numerical and fitting limitations", "",
              "No sensitivity result below changes a saved measurement or excludes an arm. "
              "A nonzero comparison is a numerical/approximation diagnostic, not a confidence interval.", "",
              "| Scenario | Method/refinement | Terminal decisions changed | Episodes |", "|---|---|---:|---:|"]
    for f in flags:
        lines.append(f"| {f['scenario']} | {f['method']} | {f['terminal_disagreements']} | {f['episodes']} |")
    capped=[f for f in fits if f["method"]=="learned_markov" and not f["tolerance_reached"]]
    unconverged=[f for f in fits if f["method"].startswith("logistic") and not f["converged"]]
    lines += ["",f"Markov fits not reaching tolerance: {len(capped)}/{len(cfg['seeds'])}. "
                  f"Logistic fits not converged: {len(unconverged)}/{2*len(cfg['seeds'])}.","",
              "The nominal expert inside the six-model bank uses a wider increment grid than standalone "
              "nominal Bayes (about ±1.4L versus ±1L). Retained-output support checks are in audit.json. "
              "This post-hoc diagnostic changes no primary score and prevents attributing every small "
              "difference to learned regime weighting; x-grid refinement alone does not test this support.","",
              "Adaptive policies weight fixed full-history physical experts; they are not a fitted full "
              "joint switching physical model. Discounted likelihood and CUSUM are not GARCH or exact "
              "run-length-posterior inference. Training CUSUM quantiles do not certify false-alarm rates.","",
              "The robust Gaussian-sum variant assumes readout contamination, whereas the burst scenario "
              "injects displacement. Its finite beam can also introduce substantial error. Particle "
              "populations can lose logical hypotheses. Inspect approximation refinements before "
              "attributing performance changes to model choice.","",
              "The schedule oracle has privileged parameters/events and a finite grid. It is an informed "
              "reference, not a numerically certified bound. High-readout noise is outside the expert "
              "bank's fixed readout SD. All claims concern this classical scalar model and horizon.","",
              "Runtime measurements cover batched sequence inference, including required expert "
              "extraction for adaptive arms; they are not serial real-time or tail-latency measurements. "
              "Particle seed spread is inference randomness; learned-method seed spread is training-data "
              "variation. Their shared evaluation episodes are not independent repetitions.","",
              f"Integrity: {len(expected)} sealed files checked; {len(replay_errors)} prediction replay mismatches."]
    (review/"report.md").write_text("\n".join(lines)+"\n")
    import shutil
    shutil.copy2(__file__,review/"analysis_source.py")
    (review/"manifest.json").write_text(json.dumps({p.name:sha(p) for p in review.iterdir()
                                                   if p.is_file()},indent=2)+"\n")
    print(json.dumps({k:audit[k] for k in ("rows","registered_rows","sealed_artifacts_verified",
                                         "probability_replay_mismatches")}),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    analyze(parser.parse_args().run)
