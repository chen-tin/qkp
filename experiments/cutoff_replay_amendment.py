"""Re-decide the 3 December cutoff replay study under the 4 December weight-test amendment.

Amendment (registered 4 December 2026, after study_v2's result was seen, and labelled as such):
a cell is a support violation only if its final-cycle mean weight differs from 1 by more than
WEIGHT_TOLERANCE in absolute value AND by more than the registered critical value in standard
errors. Every other rule (band, intervals, multiplicity, gates, precedence) is unchanged.

Reads observations.json from the study; never touches the study's own files.

    python -m experiments.cutoff_replay_amendment STUDY_DIR OUT_DIR
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t

BAND = .01
WEIGHT_TOLERANCE = 1e-6
P1_LOSS = {"off", "hw_sivak"}         # loss <= .0163 per cycle
P1_DEPHASING = {"off", "stress_low"}  # dephasing <= .001 per cycle


def decide(observations, per_state=64, rounds=8, reference=5120, targets=(4096, 6144)):
    names = list(dict.fromkeys(o["cell"] for o in observations))
    multiplicity = len(names) * rounds
    critical = float(student_t.ppf(1 - .05 / (2 * multiplicity), per_state - 1))
    rows = []
    for name in names:
        by = {o["cutoff"]: o for o in observations if o["cell"] == name}
        row = {"cell": name, "critical": critical, "df": per_state - 1, "multiplicity": multiplicity,
               "weight_tolerance": WEIGHT_TOLERANCE}
        for n in targets:
            o, ref = by.get(n, {}), by.get(reference, {})
            entry = {"comparison": f"N{n}-N{reference}", "decision": n == max(targets)}
            if not (o.get("ok") and ref.get("ok")):
                entry["status"] = "failed_run"
                row[f"N{n}"] = entry
                continue
            c = o["comparison"]
            mean, se = np.asarray(c["mean_diff"][1:]), np.asarray(c["se"][1:])
            lo, hi = mean - critical * se, mean + critical * se
            dev = abs(c["mean_weight_final"] - 1)
            wz = dev / max(c["mean_weight_se_final"], 1e-300)
            gates = o["stage_gates_pass"] and ref["stage_gates_pass"]
            registered_support = bool(wz <= critical)
            support = registered_support or dev <= WEIGHT_TOLERANCE
            if not gates:
                status = "gate_failure"
            elif not support:
                status = "support_violation"
            elif np.all(lo >= -BAND) and np.all(hi <= BAND):
                status = "equivalent"
            elif np.any((lo > BAND) | (hi < -BAND)):
                status = "outside_band"
            else:
                status = "inconclusive"
            entry.update({"interval": np.stack([lo, hi], 1).tolist(), "max_abs_mean_diff": float(np.abs(mean).max()),
                          "mean_weight_final": c["mean_weight_final"], "mean_weight_deviation": dev,
                          "mean_weight_z": float(wz), "registered_support": registered_support,
                          "gates_pass": bool(gates), "status": status})
            row[f"N{n}"] = entry
        rows.append(row)
    return rows


def in_p1(cell):
    loss = cell.split("_deph-")[0].removeprefix("loss-")
    deph = cell.split("_deph-")[1].split("_disp-")[0]
    return loss in P1_LOSS and deph in P1_DEPHASING


def summarize(rows):
    def counts(key, sel):
        out = {}
        for r in rows:
            if sel(r["cell"]):
                s = r[key]["status"]
                out[s] = out.get(s, 0) + 1
        return out
    p1 = [r for r in rows if in_p1(r["cell"])]
    return {"primary_comparison": "N6144-N5120",
            "primary_counts": counts("N6144", lambda c: True),
            "secondary_counts_N4096": counts("N4096", lambda c: True),
            "all_equivalent": all(r["N6144"]["status"] == "equivalent" for r in rows),
            "p1_cells": len(p1),
            "p1_counts": counts("N6144", in_p1),
            "p1_met": bool(p1) and all(r["N6144"]["status"] == "equivalent" for r in p1),
            "not_equivalent": [r["cell"] for r in rows if r["N6144"]["status"] != "equivalent"]}


def main(study, out):
    study, out = Path(study), Path(out)
    rows = decide(json.loads((study / "observations.json").read_text()))
    out.mkdir(parents=True, exist_ok=True)
    summary = summarize(rows)
    (out / "decisions.json").write_text(json.dumps({"summary": summary, "cells": rows}, indent=1))
    result = {"amendment": "docs/cutoff_weight_amendment_2026-12-04.md", "study": str(study),
              "registered_after_result": True, "weight_tolerance": WEIGHT_TOLERANCE, "summary": summary}
    (out / "result.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:3])
