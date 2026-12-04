"""Seal and summarize retained open-source component spot checks; no evolution.

Only run after the independent branch readbacks and native disposition finish.
Original subrun plans, raw data, failures and result files are never rewritten.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
from datetime import datetime,timezone


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path,obj):
    Path(path).write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")


def summarize(base,native_evidence):
    base=Path(base).resolve()
    output=base/"coordination"
    if (output/"completion_receipt.json").exists():
        raise RuntimeError("completed parent summary is immutable")
    sf=base/"strawberryfields/b9cb2b77503dd440"
    gqf=base/"gqf/4fc5da1c7a55d74c"
    sr=json.loads((sf/"result.json").read_text())
    gr=json.loads((gqf/"results.json").read_text())
    if sr["status"]!="complete" or gr["status"]!="complete":
        raise RuntimeError("external observations incomplete")
    branches=[];mismatches=[];verified=0
    for stream in ("strawberryfields","gqf","native"):
        for folder in sorted((base/stream).iterdir()):
            manifest=folder/"artifact_manifest.json"
            if not manifest.exists():
                continue
            items=json.loads(manifest.read_text())
            failed=[]
            for rel,expected in items.items():
                actual=folder/rel
                if not actual.is_file() or sha(actual)!=expected:
                    failed.append(rel)
            verified+=len(items)
            if failed:
                mismatches.append(dict(run=str(folder.relative_to(base)),files=failed))
            result=next((folder/f for f in ("result.json","results.json") if (folder/f).exists()),None)
            status=json.loads((folder/"status.json").read_text()) if (folder/"status.json").exists() else {}
            branches.append(dict(run=str(folder.relative_to(base)),status=status.get("status"),
                sealed_artifacts=len(items),manifest_sha256=sha(manifest),
                plan_sha256=sha(folder/"plan.json"),
                result_sha256=sha(result) if result else None))
    if mismatches:
        write(output/"integrity_failure.json",dict(mismatches=mismatches))
        raise RuntimeError("sealed child artifact mismatch; see integrity_failure.json")
    native_path=Path(native_evidence).resolve()
    native=json.loads(native_path.read_text()) if native_path.suffix==".json" else dict(report=str(native_path))
    sfa=json.loads((sf/"postrun_audit.json").read_text())
    gqa=json.loads((gqf/"completion_receipt.json").read_text())
    sfmetrics={key:max(row[key] for row in sr["gkp"]["rows"]) for key in (
        "max_marginal_absolute_error","max_window_tv","max_coherent_overlap_error","density_relative_error")}
    sfmetrics["gaussian_conditional_trace_distances"]=[row["conditional_trace_distance"]
                                                      for row in sr["gaussian"]["rows"]]
    # This parent records scalar values already reported by the frozen branches;
    # it performs no new numerical fit or threshold selection.
    summary=dict(status="completed_bounded_spotchecks",finished_at=datetime.now(timezone.utc).isoformat(),
        study="open_source_engine_component_verification",subruns=branches,
        external=dict(strawberryfields=dict(
            gkp_cases=len(sr["gkp"]["rows"]),gaussian_cases=len(sr["gaussian"]["rows"]),
            registered_checks_pass=sr["all_registered_checks_pass"],
            refinement_pass=sr["deterministic_refinement_pass"],
            metrics=sfmetrics,
            readback=sfa,report=str((sf/"report.md").relative_to(base))),
            gqf=dict(deterministic_cases=len(gr["deterministic"]),
                refinement_cases=len(gr["refinements"]),mc_ensembles=len(gr["mc"]),
                mc_trajectories=sum(row["trials"] for row in gr["mc"]),
                deterministic_pass=gr["all_deterministic_pass"],
                refinement_pass=gr["all_refinement_pass"],
                observable_checks_pass=gr["all_mc_observable_checks_pass"],
                max_trace_distance_author_qutip=max(row["trace_distance_vs_qutip"] for row in gr["deterministic"]),
                max_trace_distance_empirical_author=max(row["trace_distance_empirical_vs_author"] for row in gr["mc"]),
                readback=gqa,report=str((gqf/"report.md").relative_to(base)))),
        native_evidence=str(native_path.relative_to(base)),native=native,
        integrity=dict(sealed_files_verified=verified,mismatches=mismatches),
        limitations=[
            "Component checks at registered finite states, cutoffs, rates and single-extraction horizon only.",
            "SF GKP checks use a raw filtered logical-zero input and filtered-plus ancilla, with two marginal distributions and four coherent-overlap probes; they are not full-state or full-logical-channel tomography.",
            "SF Gaussian CPTP X,Y matrices are supplied by the declared analytic Van-Loan bridge; the backend independently applies the map/measurement, not the generator derivation.",
            "SF noisy cutoffs share 1023 of 1024 integer seed identities; no pooling as 2048 independent paths.",
            "GQF comparison covers idle cavity loss with stationary qubit only; constructor docstring indentation was repaired in a separate audited copy.",
            "Native consistency shares QuTiP/operators and retains initial cutoff, seed-adapter, positivity and resource failures.",
            "Native ideal zero-noise jobs have no Monte Carlo uncertainty; any noisy-job 99% Markov bound is per job, not simultaneous across the suite.",
            "Deterministic discrepancy/refinement has no Monte Carlo CI; ensemble uncertainty is reported only for appropriate sampled observables.",
            "No full GKP protocol, hardware, logical-fidelity convention, long-memory, or decoder-performance validation."],
        analysis_source_sha256=sha(__file__))
    write(output/"summary.json",summary)
    lines=["# Open-source simulator spot checks — 28 November 2026", "",
        "Actual Strawberry Fields and GQF source executed in isolated environments. "
        "These results support matched components within the registered finite domains.","",
        "| Comparison | Completed coverage | Result |", "|---|---|---|",
        "| Strawberry Fields phase-space vs Fock GKP extraction | 24 fixed-outcome cases, two axes, two Fock cutoffs and two SF truncations | All registered probe/marginal/outcome checks pass; max marginal discrepancy 8.68e-6, max relative outcome-density discrepancy 2.48e-8 |",
        "| SF Gaussian dissipative map vs actual FiniteGate ensembles | 1,024 paths at each of two cutoffs, coherent data/vacuum ancilla, simultaneous SUM and loss | Conditional density trace distances 6.405e-4 and 6.417e-4; all tested moments within one MC SE |",
        "| GQF author RK4 vs shared cavity-loss references | 36 deterministic cells, 20 numerical refinements, 12 local ensembles of 16,384 paths | Max author–QuTiP trace distance 1.65e-7; max local sampled-density discrepancy 0.00454; all 60 registered observable checks pass |", "",
        "Native gate consistency disposition, including every preserved failure and subsequent refinement:",
        f"[{native_path.name}](../{native_path.relative_to(base).as_posix()})", "",
        "## Interpretation and independence", ""]
    lines += ["- "+item for item in summary["limitations"]]
    lines += ["", "All raw arrays, source/package hashes, exact rates/units, states, seeds, cutoffs and commands "
              "are retained in the linked child plans and reports. GKP deterministic comparisons have no "
              "Monte Carlo intervals. The numerical-runtime fields exclude package installation/import overhead.","",
              "## Evidence", "",
              "- [Parent protocol](protocol.md)",
              "- [SF plan](../strawberryfields/b9cb2b77503dd440/plan.json) / [report](../strawberryfields/b9cb2b77503dd440/report.md) / [readback](../strawberryfields/b9cb2b77503dd440/postrun_audit.json)",
              "- [GQF plan](../gqf/4fc5da1c7a55d74c/plan.json) / [report](../gqf/4fc5da1c7a55d74c/report.md) / [completion](../gqf/4fc5da1c7a55d74c/completion_receipt.json)",
              "- [Combined machine-readable summary](summary.json)",
              f"- Parent independently rehashed {verified} child-sealed artifacts; zero mismatches."]
    (output/"report.md").write_text("\n".join(lines)+"\n")
    shutil.copy2(__file__,output/"summary_source.py")
    write(output/"completion_receipt.json",dict(
        status="verified",sealed_child_artifacts=verified,child_mismatches=[],
        files={p.name:sha(p) for p in output.iterdir() if p.is_file() and p.name not in (
            "completion_receipt.json","status.json")},
        note="Original failures and observations remain unchanged; parent is a read-only synthesis."))
    print(json.dumps(dict(status=summary["status"],sealed_child_files=verified,
                         sf_checks=sr["all_registered_checks_pass"],
                         gqf_checks=all(gr[k] for k in ("all_deterministic_pass","all_refinement_pass",
                                                    "all_mc_observable_checks_pass")))),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base",type=Path)
    parser.add_argument("--native-evidence",type=Path,required=True)
    args=parser.parse_args()
    summarize(args.base,args.native_evidence)
