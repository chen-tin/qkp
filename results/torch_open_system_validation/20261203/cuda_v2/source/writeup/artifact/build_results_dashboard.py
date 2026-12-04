"""Build the data files behind the QKP results-overview dashboard.

Reads saved result files under results/ plus the status table in
RESEARCH_NOTES.md and writes one JSON file per dataset, each shaped
{"rows": [...], "meta": [...]}. Nothing is re-simulated; every number is
copied or aggregated from files already in the repository.

Usage:
    python writeup/artifact/build_results_dashboard.py OUT_DIR
"""
import csv
import json
import re
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "results"
SELF = Path(__file__).read_text()
BUILT = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def num(x):
    if x is None or x == "":
        return None
    try:
        v = float(x)
    except ValueError:
        return None
    return None if v != v else v


def write(out, name, rows, inputs, notes=None):
    meta = [
        {"label": "build_results_dashboard.py", "value": SELF, "type": "code", "lang": "python"},
        {"label": "Input", "value": ", ".join(inputs)},
        {"label": "Built", "value": BUILT},
    ]
    if notes:
        meta.append({"label": "Notes", "value": notes})
    (out / f"{name}.json").write_text(json.dumps({"rows": rows, "meta": meta}))
    print(name, len(rows))


# ---------------------------------------------------------------- workstreams
# State labels are a reading of the notebook's status column, not a field the
# notebook stores. Keyed by the first words of each work item.
STATE = [
    ("Classical stationary comparison", "Complete"),
    ("Stationary decoder heatmaps", "Complete"),
    ("LSTM width", "Complete"),
    ("Convy 2022", "Target not met"),
    ("Baireuther 2018", "Target not met"),
    ("Wan 2020", "Partial"),
    ("Other research-backed", "Partial"),
    ("Finite-energy decoder reference", "Partial"),
    ("Open-system QuTiP availability", "Inconclusive"),
    ("Torch open-system backend", "Partial"),
    ("External open-system validation", "Complete"),
    ("Explicit QuTiP versus local", "Complete"),
    ("Smooth-resource", "Complete"),
    ("Simulation-quality infrastructure", "Complete"),
    ("Production EC2", "Partial"),
    ("Simulator accuracy source-directed", "Complete"),
    ("24November local accuracy", "Partial"),
    ("E9–E15", "Partial"),
    ("Agentic/RL", "Design only"),
    ("Statistical/quant-finance", "Complete"),
]
AREA = {
    "Classical stationary comparison": "Classical decoding",
    "Stationary decoder heatmaps": "Classical decoding",
    "LSTM width": "Classical decoding",
    "E9–E15": "Classical decoding",
    "Statistical/quant-finance": "Classical decoding",
    "Agentic/RL": "Classical decoding",
    "Convy 2022": "Paper reproduction",
    "Baireuther 2018": "Paper reproduction",
    "Wan 2020": "Paper reproduction",
    "Other research-backed": "Paper reproduction",
}


def clean_md(s):
    s = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", s)
    s = s.replace("**", "").replace("`", "")
    s = re.sub(r"(\d)([A-Za-z])", r"\1 \2", s)  # notebook drops some spaces
    s = re.sub(r"([a-z])(\d)", r"\1 \2", s)
    s = re.sub(r"([a-z])\.(\d)", r"\1. \2", s)
    return re.sub(r"\s+", " ", s).strip()


def workstreams(out):
    text = (ROOT / "RESEARCH_NOTES.md").read_text().splitlines()
    start = next(i for i, l in enumerate(text) if l.startswith("| Work item"))
    rows = []
    for line in text[start + 2:]:
        if not line.startswith("|"):
            break
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        item, status, evidence = cells[0], cells[1], cells[2]
        state = next((s for k, s in STATE if item.replace(" ", "").startswith(k.replace(" ", ""))), "Unclassified")
        area = next((a for k, a in AREA.items() if item.replace(" ", "").startswith(k.replace(" ", ""))), "Simulator & validation")
        link = re.search(r"\]\(([^)]+)\)", evidence)
        rows.append({
            "item": clean_md(item), "area": area, "state": state,
            "status": clean_md(status), "evidence": clean_md(evidence),
            "evidence_path": link.group(1).replace("%20", " ") if link else None,
        })
    write(out, "workstreams", rows, ["RESEARCH_NOTES.md (Research question and current status table)"],
          "State is a one-word reading of each status cell, keyed in STATE in the script; the status text is the notebook's own.")


# ---------------------------------------------------------------- E1–E7
CORE = ["NL", "No correction", "Bayes (matched)", "Bayes (nominal)", "Bayes-broad", "Bayes (per-round)",
        "LSTM-nominal", "LSTM-broad", "LSTM-matched", "LSTM-nominal s0 (k0 head)",
        "Bayes (regime-aware)", "Bayes (rho=0.9)", "Bayes (rho=0.97)", "LSTM-switching"]


def csv_rows(name):
    return list(csv.DictReader(open(R / name)))


def stat_row(r, extra=None):
    d = {"decoder": r["decoder"], "trials": int(float(r["trials"])),
         "ler50": num(r["ler50"]), "ler50_lo": num(r["ler50_lo"]), "ler50_hi": num(r["ler50_hi"]),
         "ler50_events": num(r.get("ler50_events")), "ler50_upper": num(r.get("ler50_upper")),
         "mean_ler": num(r["mean_ler"]), "mean_ler_se": num(r["mean_ler_se"])}
    if extra:
        d.update(extra)
    return d


def e_series(out):
    e1 = [stat_row(r) for r in csv_rows("E1_summary.csv") if r["decoder"] in CORE]
    write(out, "e1_nominal", e1, ["results/E1_summary.csv"],
          "Nominal point sigma_q=0.2L, sigma_m=0.05L, rho=0.9; 50 rounds. Per-seed LSTM rows dropped; LSTM-nominal/LSTM-broad are the 3-seed mean rows (no binomial interval).")

    sweeps = []
    for exp, f, var in [("E2", "E2_summary.csv", "rho"), ("E3", "E3_summary.csv", "sigma_q"), ("E4", "E4_summary.csv", "sigma_m")]:
        for r in csv_rows(f):
            if r["decoder"] not in CORE:
                continue
            series = exp
            if exp == "E2":
                series = f"E2 (sigma_q={float(r['sigma_q']):g}L, sigma_m={float(r['sigma_m']):g}L)"
            sweeps.append(stat_row(r, {"exp": exp, "series": series, "x_var": var, "x": num(r[var]),
                                       "sigma_q": num(r["sigma_q"]), "sigma_m": num(r["sigma_m"]), "rho": num(r["rho"])}))
    write(out, "sweeps", sweeps, ["results/E2_summary.csv", "results/E3_summary.csv", "results/E4_summary.csv"],
          "E2 sweeps rho at two noise levels, E3 sweeps sigma_q, E4 sweeps sigma_m; other parameters at nominal. Per-seed LSTM rows dropped.")

    e5 = []
    for r in csv_rows("E5_summary.csv"):
        m = re.match(r"Bayes rho'=([\d.]+) sq'x([\d.]+)", r["decoder"])
        rho_p, sq_mult = (float(m.group(1)), float(m.group(2))) if m else (None, None)
        if r["decoder"] == "Bayes (matched)":
            rho_p, sq_mult = 0.9, 1.0
        if not m and r["decoder"] not in CORE and not r["decoder"].startswith("Bayes sm'"):
            continue
        e5.append(stat_row(r, {"assumed_rho": rho_p, "assumed_sq_mult": sq_mult}))
    write(out, "e5_mismatch", e5, ["results/E5_summary.csv"],
          "True noise at nominal (rho=0.9, sigma_q=0.2L). assumed_rho / assumed_sq_mult give the filter's assumed rho' and sigma_q' multiplier; Bayes (matched) is rho'=0.9, x1.0.")

    e6 = [stat_row(r) for r in csv_rows("E6_summary.csv") if r["decoder"] in CORE]
    write(out, "e6_switching", e6, ["results/E6_summary.csv"], "Regime-switching noise; per-seed LSTM rows dropped.")

    e7 = [{"decoder": r["decoder"], "device": r["device"], "batch": int(r["batch"]),
           "latency_ms_per_round": num(r["latency_ms_per_round"]),
           "throughput": num(r["throughput_trial_rounds_per_s"]),
           "peak_gpu_gb": num(r["peak_gpu_gb"])} for r in csv_rows("E7_timing.csv")]
    write(out, "e7_timing", e7, ["results/E7_timing.csv"])

    e14 = []
    for r in json.load(open(R / "E14_summary.json")):
        e14.append({k: r.get(k) for k in ["point", "decoder", "scale", "sigma_q", "sigma_m", "rho", "visibility",
                                         "p_flip", "m", "horizon", "pl_h", "eps", "diff_vs_binary_bayes", "diff_se"]})
    write(out, "e14_binary", e14, ["results/E14_summary.json"],
          "One-bit syndromes. pl_h = logical error at horizon; eps = fitted error per round. Bit-LSTM never trained, so absent.")
    e15 = [{k: r.get(k) for k in ["point", "decoder", "horizon", "pl_h", "eps", "diff_vs_bayes_parity", "diff_se", "trials"]}
           for r in json.load(open(R / "E15_summary.json"))]
    write(out, "e15_continuous", e15, ["results/E15_summary.json"], "Fine (continuous) corrections; DQN never trained, so absent.")


# ---------------------------------------------------------------- heatmaps
def heatmaps(out):
    p = R / "noise_heatmaps/e940f6fb63229b90/summary.json"
    d = json.load(open(p))
    cfg = d["config"]
    names = {m["id"]: m["name"] for m in cfg["decoders"]}
    rounds = cfg["rounds"]
    rows = []
    for cell in d["cells"].values():
        pr = cell["parameters"]
        for mid, rec in cell["models"].items():
            if rec.get("status") != "complete" or len(rec["counts"]) != rounds:
                continue
            k = rec["counts"][rounds - 1]
            rows.append({"decoder_id": mid, "decoder": names.get(mid, mid),
                         "sigma_q": pr["sigma_q"], "sigma_m": pr["sigma_m"], "rho": pr["rho"],
                         "errors": k, "trials": cfg["trials"], "p_fail": k / cfg["trials"]})
    write(out, "heatmaps", rows, [str(p.relative_to(ROOT))],
          f"Shot failure at round {rounds} (counts[{rounds - 1}] / trials), {cfg['trials']} trials per cell, split={cfg['split']}. "
          f"{d['completed_cells']}/{d['expected_cells']} cells complete. Planes: " + "; ".join(
              f"{pl['x']} x {pl['y']} at {pl['fixed']}={pl['value']}" for pl in cfg["planes"]))


# ---------------------------------------------------------------- LSTM sweep
def lstm(out):
    base = R / "lstm_size_sweep/full/9aab4963bc37dcea"
    rows = [{"model": r["model"], "hidden": int(r["hidden"]), "layers": int(r["layers"]), "seed": int(r["seed"]),
             "parameters": int(r["parameters"]), "best_epoch": int(r["best_epoch"]), "stop_reason": r["stop_reason"],
             "training_seconds": num(r["training_seconds"]),
             "nominal_errors": int(r["nominal_errors"]), "trials": int(r["trials_per_cell"]),
             "nominal_p": num(r["nominal_probability"]), "grid_mean_p": num(r["mean_probability_over_grid"]),
             "cells_above_10pct": int(r["cells_estimate_above_10pct"])}
            for r in csv.DictReader(open(base / "size_comparison.csv"))]
    comp = json.load(open(base / "completion.json"))
    write(out, "lstm_sweep", rows, [str((base / "size_comparison.csv").relative_to(ROOT))],
          f"One row per trained model. nominal_p = shot failure at the nominal cell (sigma_q=0.2L, sigma_m=0.05L, rho=0.9), 50 rounds; "
          f"grid_mean_p = mean over the 61-cell heatmap grid; 1024 trials per cell. "
          f"Completion: {comp['trained']} models trained, {comp['evaluations']} evaluations, complete={comp['complete']}.")


# ---------------------------------------------------------------- statistical decoders
def statistical(out):
    p = R / "statistical_decoders/local/e2352f69bed4e9a3/results.json"
    d = json.load(open(p))
    groups = defaultdict(list)
    for r in d["rows"]:
        groups[(r["method"], r["scenario"])].append(r)
    rows = []
    for (method, scen), rs in groups.items():
        ps = [r["P_L"] for r in rs]
        rows.append({"method": method, "scenario": scen, "seeds": len(rs), "trials": rs[0]["trials"],
                     "rounds": rs[0]["rounds"], "p_mean": sum(ps) / len(ps), "p_min": min(ps), "p_max": max(ps),
                     "errors_seed0": rs[0]["errors"]})
    write(out, "statistical", rows, [str(p.relative_to(ROOT))],
          f"Terminal logical error after {d['config']['rounds']} rounds, {d['config']['trials']} shared evaluation episodes per scenario. "
          "Seeded methods: mean and min/max over 3 seeds on the same episodes (not a larger shot count).")


# ---------------------------------------------------------------- reproductions
def reproductions(out):
    b = R / "reproduce_baireuther2018/figure3/aaacc7ab3e3a280d/result.json"
    bd = json.load(open(b))
    doc = (ROOT / "docs/baireuther2018_reproduction.md").read_text()
    target = float(re.search(r"recover epsilon=([\d.]+)", doc).group(1))
    curve = [{"cycle": c, "fidelity": f} for c, f in zip(bd["cycles"], bd["fidelities"])]
    write(out, "baireuther_curve", curve, [str(b.relative_to(ROOT))], f"{bd['n']} trials per cycle count.")

    rows = [{"study": "Baireuther 2018, Fig. 3", "arm": "Two-network LSTM", "metric": "epsilon per cycle",
             "measured": bd["epsilon_per_cycle"], "lo": bd["epsilon_bootstrap95"][0], "hi": bd["epsilon_bootstrap95"][1],
             "published": target, "n": bd["n"],
             "verdict": "Interval excludes published target" if not (bd["epsilon_bootstrap95"][0] <= target <= bd["epsilon_bootstrap95"][1]) else "Interval contains published target"}]
    cbase = R / "reproduce_convy2022/anchor/bfcba380fc8e8c55"
    status = json.load(open(cbase / "status.json"))
    for arm, f in [("LSTM seed 0", "lstm_s0"), ("LSTM seed 1", "lstm_s1"), ("LSTM seed 2", "lstm_s2"), ("Bayesian", "bayesian")]:
        m = json.load(open(cbase / f"{f}_metrics.json"))
        rows.append({"study": "Convy 2022 (anchor)", "arm": arm, "metric": "final-step fidelity",
                     "measured": m["final_fidelity"], "lo": m["wilson95"][0], "hi": m["wilson95"][1],
                     "published": None, "n": m["n"],
                     "verdict": "Diagnostic only; full paper reproduced: " + str(status["full_paper_reproduced"]).lower()})
    write(out, "reproductions", rows, [str(b.relative_to(ROOT)), "docs/baireuther2018_reproduction.md", str(cbase.relative_to(ROOT))],
          "Baireuther: bootstrap 95% interval. Convy: Wilson 95% interval; published-control mismatch unresolved (docs/convy2022_control_audit.md), so no target is compared.")


# ---------------------------------------------------------------- validation checks
def validation(out):
    tp = R / "torch_open_system_validation/20261130/review_v1/summary.json"
    t = json.load(open(tp))
    sp = R / "open_source_spotcheck/20261128/coordination/summary.json"
    s = json.load(open(sp))
    sf, gq, nat = s["external"]["strawberryfields"], s["external"]["gqf"], s["native"]
    eq = sum(c["status"] == "equivalent" for c in t["cutoff_comparisons"])
    rows = [
        {"study": "Torch backend (30 Nov)", "check": "Deterministic channels vs QuTiP", "passed": t["channels_passed"], "total": t["channels_total"], "max_error": t["max_channel_trace_distance"], "error_kind": "trace distance"},
        {"study": "Torch backend (30 Nov)", "check": "CPU/Torch trajectory ports", "passed": t["ports_passed"], "total": t["ports_total"], "max_error": t["max_port_array_error"], "error_kind": "array difference"},
        {"study": "Torch backend (30 Nov)", "check": "Large-cutoff numerical gates", "passed": t["large_cutoff_gate_passes"], "total": 12, "max_error": t["max_large_cutoff_norm_error"], "error_kind": "norm error"},
        {"study": "Torch backend (30 Nov)", "check": "Cutoff equivalence (fidelity ±0.01)", "passed": eq, "total": len(t["cutoff_comparisons"]), "max_error": None, "error_kind": "others inconclusive"},
        {"study": "Torch backend (30 Nov)", "check": "complex64 norm gate (1e-7)", "passed": 0, "total": 1, "max_error": t["max_complex64_norm_error"], "error_kind": "norm error"},
        {"study": "Torch backend (30 Nov)", "check": "CUDA validation", "passed": None, "total": None, "max_error": None, "error_kind": t["cuda_validation"]},
        {"study": "Open-source spot checks (28 Nov)", "check": "Strawberry Fields GKP extraction", "passed": sf["gkp_cases"] if sf["registered_checks_pass"] else 0, "total": sf["gkp_cases"], "max_error": sf["metrics"]["max_marginal_absolute_error"], "error_kind": "marginal abs. error"},
        {"study": "Open-source spot checks (28 Nov)", "check": "SF Gaussian dissipative map", "passed": sf["gaussian_cases"] if sf["refinement_pass"] else 0, "total": sf["gaussian_cases"], "max_error": max(sf["metrics"]["gaussian_conditional_trace_distances"]), "error_kind": "trace distance"},
        {"study": "Open-source spot checks (28 Nov)", "check": "GQF author RK4 vs QuTiP", "passed": gq["deterministic_cases"] if gq["deterministic_pass"] else 0, "total": gq["deterministic_cases"], "max_error": gq["max_trace_distance_author_qutip"], "error_kind": "trace distance"},
        {"study": "Open-source spot checks (28 Nov)", "check": "GQF Monte Carlo ensembles", "passed": gq["mc_ensembles"] if gq["observable_checks_pass"] else 0, "total": gq["mc_ensembles"], "max_error": gq["max_trace_distance_empirical_author"], "error_kind": "sampled discrepancy"},
        {"study": "Open-source spot checks (28 Nov)", "check": "Native gate vs QuTiP (refined)", "passed": nat["completed_density_jobs"] if nat["all_registered_final_checks_pass"] else 0, "total": nat["completed_density_jobs"], "max_error": nat["statistics"]["mc_trace_distance_range"][1], "error_kind": "MC trace distance"},
    ]
    for r in rows:
        r["result"] = ("Not run" if r["total"] is None else "Pass" if r["passed"] == r["total"] else "Fail" if r["passed"] == 0 else "Mixed")
    write(out, "validation", rows, [str(tp.relative_to(ROOT)), str(sp.relative_to(ROOT))],
          "Deterministic errors carry no Monte Carlo interval. Component checks only: no full-protocol, hardware or decoder-performance validation.")


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    workstreams(out)
    e_series(out)
    heatmaps(out)
    lstm(out)
    statistical(out)
    reproductions(out)
    validation(out)
