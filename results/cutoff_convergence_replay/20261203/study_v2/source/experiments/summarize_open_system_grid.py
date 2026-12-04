"""Summarize a saved open-system decoder-grid run as PROVISIONAL metrics.

Reads result.json and the per-trajectory NPZ files written by
experiments/open_system_decoders.py. No simulation runs here. The backend's
noisy cutoff convergence is unresolved (docs/open_system_gpu.md), so every
output is labelled UNVALIDATED and nothing here is a decoder finding.

Metric: six-cardinal-state mean logical fidelity at the final cycle (higher is
better). Intervals are 95% normal intervals with a standard error stratified by
cardinal state. Decoder and cutoff differences are paired per trajectory,
because every decoder and both cutoffs share one seed (common random numbers).

  python -m experiments.summarize_open_system_grid RUN_DIR OUT_DIR
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

Z = 1.959963984540054
BAND = .01
STATUS = "UNVALIDATED (provisional): noisy cutoff convergence unresolved; not a decoder finding"


def stratified(values, per_state):
    """Mean and stratified SE over equal-size cardinal-state strata."""
    strata = values.reshape(6, per_state)
    return float(strata.mean()), float(np.sqrt(strata.var(axis=1, ddof=1).sum() / per_state) / 6)


def interval(values, per_state):
    mean, se = stratified(values, per_state)
    return {"mean": mean, "se": se, "ci95_low": mean - Z * se, "ci95_high": mean + Z * se}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    result = json.loads((args.run / "result.json").read_text())
    config = result["config"]
    if not result.get("complete"):
        raise SystemExit("run is not complete")
    ps, decoders, cutoffs = config["per_state"], config["decoders"], config["cutoffs"]
    final = config["rounds"]
    meta = {r["condition"]: r for r in result["rows"] if r["cutoff"] == cutoffs[0]}
    gates = {(r["cutoff"], r["condition"], d): r["decoders"][d]["stage_gates"]["pass"]
             for r in result["rows"] for d in decoders}

    fid, inputs = {}, {}
    for n in cutoffs:
        for cond in meta:
            for d in decoders:
                path = args.run / f"N{n}_{cond}_{d}.npz"
                fid[n, cond, d] = np.load(path)["fidelity"][:, final]
                inputs[path.name] = sha(path)

    metrics, cutoff_rows = [], []
    for cond, row in meta.items():
        for d in decoders:
            for n in cutoffs:
                entry = {"condition": cond, "loss_per_cycle": row["loss_per_cycle"],
                         "dephasing_per_cycle": row["dephasing_per_cycle"],
                         "displacement_sigma_q_over_L": row["displacement_sigma_q_over_L"],
                         "displacement_rho": row["displacement_rho"], "decoder": d, "cutoff": n,
                         "cycle": final, "stage_gates_pass": gates[n, cond, d]}
                entry.update({f"fidelity_{k}": v for k, v in interval(fid[n, cond, d], ps).items()})
                diff = interval(fid[n, cond, d] - fid[n, cond, "nearest"], ps)
                entry.update({f"minus_nearest_{k}": (v if d != "nearest" else None) for k, v in diff.items()})
                metrics.append(entry)
            hi, lo = cutoffs[-1], cutoffs[0]
            delta = interval(fid[hi, cond, d] - fid[lo, cond, d], ps)
            inside = delta["ci95_low"] >= -BAND and delta["ci95_high"] <= BAND
            outside = delta["ci95_low"] > BAND or delta["ci95_high"] < -BAND
            cutoff_rows.append({"condition": cond, "decoder": d, "cycle": final,
                                "comparison": f"N{hi}-N{lo}", **delta,
                                "status": "within_band" if inside else "outside_band" if outside else "inconclusive"})

    args.out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("metrics.csv", metrics), ("cutoff_check.csv", cutoff_rows)):
        with (args.out / name).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    counts = {s: sum(r["status"] == s for r in cutoff_rows) for s in ("within_band", "inconclusive", "outside_band")}
    summary = {"status": STATUS, "run": str(args.run), "result_json_sha256": sha(args.run / "result.json"),
               "npz_sha256": inputs, "metric": "six-state mean logical fidelity at final cycle; higher is better",
               "cycle": final, "per_state": ps, "trajectories_per_cell": 6 * ps, "cutoffs": cutoffs,
               "decoders": decoders, "conditions": len(meta),
               "interval": "95% normal, SE stratified by cardinal state; differences paired per trajectory",
               "cutoff_band": BAND, "cutoff_check_note": "diagnostic, not a registered decision rule; "
               "unadjusted for multiplicity", "cutoff_check_counts": counts,
               "all_stage_gates_pass": all(gates.values()), "scope": result.get("scope"),
               "run_config": {k: config[k] for k in config if k != "source_hashes"},
               "run_source_hashes": config.get("source_hashes")}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"metrics": len(metrics), "cutoff_check": counts,
                      "all_stage_gates_pass": summary["all_stage_gates_pass"]}))


if __name__ == "__main__":
    main()
