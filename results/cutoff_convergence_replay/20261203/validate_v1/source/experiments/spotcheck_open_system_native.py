"""Bounded consistency control: native finite-gate trajectories vs QuTiP density.

This is shared-QuTiP numerical consistency, not an independent external engine.
Frozen plans and raw outputs live separately from historical evidence.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import shutil
import signal
import sys
import time
from datetime import datetime, timezone

import numpy as np
import qutip as qt
from scipy.integrate import trapezoid
from scipy.linalg import expm

from quantum.finite_gate import FiniteGate
from quantum.measurement_benchmark import qutip_wave_basis
from quantum.quality import Physics

ROOT = Path(__file__).resolve().parents[1]


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def serial(x):
    if isinstance(x,np.ndarray): return x.tolist()
    if isinstance(x,np.generic): return x.item()
    if isinstance(x,dict): return {k:serial(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)): return [serial(v) for v in x]
    return x


def write(path,x):
    path=Path(path);temp=path.with_suffix(path.suffix+".tmp")
    temp.write_text(json.dumps(serial(x),indent=2,allow_nan=False)+"\n")
    temp.replace(path)


def configuration(continuation_job=None):
    cfg=dict(study="native_open_system_spotcheck", created_date="2026-11-28",
        model="two finite Fock oscillators, one q/p SUM, hbar=1",
        resource_sigma_absolute=.5, coupling=1.,gate_duration=.2,
        loss_rate=.1,dephasing_rate=.03,ancilla_loss_rate=0.,ancilla_dephasing_rate=0.,
        declared_time_unit="arbitrary common unit, not calibrated seconds",
        noise="Markovian photon loss and number-dephasing Lindblad generators; no added classical displacement",
        cutoffs=[[24,32],[32,40]],
        cases=[dict(state="coherent",axis="q",noise=False),
               dict(state="coherent",axis="q",noise=True),
               dict(state="coherent",axis="p",noise=True),
               dict(state="superposition",axis="q",noise=True),
               dict(state="superposition",axis="p",noise=True)],
        coherent_alpha=[.35,.2],superposition="normalized |0>+0.6i|2>",
        rounds=1,trajectories_per_noisy_job=1024,direct_native_paths=64,
        seed_entropy=20261128,seed_namespace=813,training_seeds=[],
        seed_mapping="native integer -> SeedSequence(integer).spawn(1)[0]; identical mapping in batched extension",
        conditional_outcomes=[-.5,0.,.5],outcome_radius=10.,outcome_dy=.025,
        mesolve_atol=1e-11,mesolve_rtol=1e-10,ode_refinement_factor=.1,
        frobenius_markov_alpha=.01,linear_observable_z=5.,
        tolerances=dict(norm=1e-7,density_trace=1e-8,min_eigenvalue=-1e-8,
            endpoint_boundary=.001,cutoff_trace_distance=.002,
            deterministic_ode_frobenius=1e-7,analytic_first_moment=3e-4,
            homodyne_grid_mass=.0001,native_batched_same_seed_infidelity=1e-10),
        bootstrap_replicates=400,bootstrap_seed=20261128812,
        cpu_threads=1,scientific_wall_cap_s=570,
        supersedes_for_refinement="ac71c636ea6a5280; original cutoffs/seed-plumbing failures preserved",
        physical_scope="low-energy single finite-duration extraction, no decoder or logical fidelity",
        source_scope="native FiniteGate.evolve plus qt.mcsolve same-operator batched extension, qt.mesolve reference")
    if continuation_job is not None:
        index=int(continuation_job)+2
        cfg.update(cutoffs=[[32,40]],seed_cutoff_indices=[1],
                   cases=[dict(cfg["cases"][index],seed_case_index=index)],
                   scientific_wall_cap_s=120,
                   continuation_from="467fb7e3616b4cc7: interrupted after7jobs by4GiBRSSguard; complete remaining highcutoffjob in fresh process")
    return cfg


def prepare(continuation_job=None):
    cfg=configuration(continuation_job)
    paths=[Path(__file__).resolve(),ROOT/"quantum/finite_gate.py",ROOT/"quantum/quality.py",
           ROOT/"quantum/measurement_benchmark.py",ROOT/"quantum/qutip_reference.py"]
    sources={str(p.relative_to(ROOT)):sha(p) for p in paths}
    identity=hashlib.sha256(json.dumps(dict(config=cfg,sources=sources),sort_keys=True).encode()).hexdigest()[:16]
    run=ROOT/"results/open_source_spotcheck/20261128/native"/identity
    run.mkdir(parents=True,exist_ok=False)
    write(run/"plan.json",dict(config=cfg,sources=sources))
    for rel in sources:
        dest=run/"source_snapshot"/rel;dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(ROOT/rel,dest)
    write(run/"environment.json",dict(python=sys.version,platform=platform.platform(),
        executable=sys.executable,device="local CPU",packages={k:importlib.metadata.version(k)
        for k in ("qutip","numpy","scipy","threadpoolctl")}))
    write(run/"status.json",dict(status="prepared",run_id=identity,created_at=now(),
                                  plan_sha256=sha(run/"plan.json")))
    print(run,flush=True)


def input_state(n,cfg,name):
    if name=="coherent": return qt.coherent(n,complex(*cfg["coherent_alpha"]))
    return (qt.basis(n,0)+.6j*qt.basis(n,2)).unit()


def native_seed_sequence(seed):
    """QuTiP int seeds spawn a child; list entries are used without spawning."""
    return np.random.SeedSequence(int(seed)).spawn(1)[0]


def trace_distance(a,b):
    delta=(a-b+(a-b).conj().T)/2
    return float(np.abs(np.linalg.eigvalsh(delta)).sum()/2)


def conditional_density(rho,nd,na,axis,y):
    """Unnormalized data density after ancilla homodyne, averaged over bath."""
    phi=qutip_wave_basis(na,np.atleast_1d(y))
    if axis=="p": phi=phi*(1j**np.arange(na))[:,None]
    tensor=rho.reshape(nd,na,nd,na)
    return np.einsum("ay,iajb,by->yij",phi.conj(),tensor,phi,optimize=True)


def trajectory_conditionals(paths,nd,na,axis,y):
    """Unnormalized conditional kets; square/average BEFORE normalization."""
    phi=qutip_wave_basis(na,np.atleast_1d(y))
    if axis=="p":phi=phi*(1j**np.arange(na))[:,None]
    return np.einsum("tia,ay->tyi",paths.reshape(-1,nd,na),phi.conj(),optimize=True)


def analytic_first_moments(initial,nd,na,axis,cfg,noisy):
    a=qt.destroy(nd);b=qt.destroy(na)
    q=(a+a.dag())/math.sqrt(2);p=-1j*(a-a.dag())/math.sqrt(2)
    qa=(b+b.dag())/math.sqrt(2);pa=-1j*(b-b.dag())/math.sqrt(2)
    observables=[qt.tensor(q,qt.qeye(na)),qt.tensor(p,qt.qeye(na)),
                 qt.tensor(qt.qeye(nd),qa),qt.tensor(qt.qeye(nd),pa)]
    x=np.array([qt.expect(o,initial) for o in observables])
    A=np.zeros((4,4));decay=(cfg["loss_rate"]+cfg["dephasing_rate"])*cfg["gate_duration"]/2 if noisy else 0.
    A[0,0]=A[1,1]=-decay
    if axis=="q":A[1,3]=-cfg["coupling"];A[2,0]=cfg["coupling"]
    else:A[0,2]=-cfg["coupling"];A[3,1]=cfg["coupling"]
    return observables,expm(A)@x


def execute(run):
    run=Path(run).resolve();plan=json.loads((run/"plan.json").read_text());cfg=plan["config"]
    if json.loads((run/"status.json").read_text())["status"]!="prepared":raise RuntimeError("fresh prepared run required")
    for rel,h in plan["sources"].items():
        if sha(ROOT/rel)!=h or sha(run/"source_snapshot"/rel)!=h:raise RuntimeError("frozen source mismatch: "+rel)
    (run/"raw").mkdir();rows=[];references={};begin=time.monotonic()
    def progress(stage):
        print(stage,flush=True);write(run/"status.json",dict(status="running",stage=stage,
            updated_at=now(),elapsed_s=time.monotonic()-begin,completed_jobs=len(rows)))
    try:
        for ni,(nd,na) in enumerate(cfg["cutoffs"]):
            for ci,case in enumerate(cfg["cases"]):
                key=f"{case['state']}_{case['axis']}_{'noisy' if case['noise'] else 'ideal'}_Nd{nd}_Na{na}"
                progress(key)
                noisy=case["noise"]
                phy=Physics(gate_backend="qutip",gate_duration=cfg["gate_duration"],
                    coupling=cfg["coupling"],loss_rate=cfg["loss_rate"] if noisy else 0.,
                    dephasing_rate=cfg["dephasing_rate"] if noisy else 0.,gate_ancilla_cutoff=na,
                    homodyne_radius=cfg["outcome_radius"],homodyne_dy=cfg["outcome_dy"],max_joint_dimension=1600)
                gate=FiniteGate(nd,cfg["resource_sigma_absolute"],phy)
                data=input_state(nd,cfg,case["state"])
                anc=gate.ancilla if case["axis"]=="q" else gate.ancilla*gate.phase
                initial=qt.tensor(data,qt.Qobj(anc[:,None]));initialrho=qt.ket2dm(initial)
                opts=dict(store_states=False,store_final_state=True,progress_bar="",
                          atol=cfg["mesolve_atol"],rtol=cfg["mesolve_rtol"],nsteps=100000)
                ref=qt.mesolve(gate.hamiltonians[case["axis"]],initialrho,[0.,1.],gate.collapse,
                    options=opts).final_state.full()
                tight=qt.mesolve(gate.hamiltonians[case["axis"]],initialrho,[0.,1.],gate.collapse,
                    options={**opts,"atol":opts["atol"]*.1,"rtol":opts["rtol"]*.1}).final_state.full()
                count=cfg["trajectories_per_noisy_job"] if noisy else 1
                seed_ni=cfg.get("seed_cutoff_indices",list(range(len(cfg["cutoffs"]))))[ni]
                seed_ci=case.get("seed_case_index",ci)
                sequence=np.random.SeedSequence(cfg["seed_entropy"],spawn_key=(cfg["seed_namespace"],seed_ni,seed_ci))
                seeds=sequence.generate_state(count,dtype=np.uint32)
                direct=min(count,cfg["direct_native_paths"])
                paths=[gate.evolve(data.full().ravel(),case["axis"],int(seeds[j])).ravel() for j in range(direct)]
                if count>direct:
                    result=qt.mcsolve(gate.hamiltonians[case["axis"]],initial,[0.,1.],gate.collapse,
                        ntraj=count-direct,seeds=[native_seed_sequence(x) for x in seeds[direct:]],
                        options={**opts,"keep_runs_results":True})
                    paths.extend(x.full().ravel() for x in result.runs_final_states)
                paths=np.asarray(paths)
                # Same-seed native/batched plumbing control, not extra shots.
                matched=[]
                if noisy:
                    result=qt.mcsolve(gate.hamiltonians[case["axis"]],initial,[0.,1.],gate.collapse,
                        ntraj=min(8,count),seeds=[native_seed_sequence(x) for x in seeds[:8]],
                        options={**opts,"keep_runs_results":True})
                    matched=[float(max(0.,1-abs(np.vdot(paths[j],s.full().ravel()))**2))
                             for j,s in enumerate(result.runs_final_states)]
                empirical=paths.T@paths.conj()/count
                frob=float(np.linalg.norm(empirical-ref));purity=float(np.trace(ref@ref).real)
                # E||rho_hat-rho||F²=(1-Tr(rho²))/N for iid pure trajectories.
                # Markov's inequality supplies a conservative one-sided bound.
                mc_bound=math.sqrt(max(0.,1-purity)/(count*cfg["frobenius_markov_alpha"]))+1e-6
                ops,analytic=analytic_first_moments(initial,nd,na,case["axis"],cfg,noisy)
                ops += [qt.tensor(qt.num(nd),qt.qeye(na)),qt.tensor(qt.qeye(nd),qt.num(na))]
                samples=np.stack([np.einsum("ti,ij,tj->t",paths.conj(),o.full(),paths,optimize=True).real for o in ops],axis=1)
                targets=np.array([np.trace(ref@o.full()).real for o in ops]);means=samples.mean(axis=0)
                se=samples.std(axis=0,ddof=1)/math.sqrt(count) if count>1 else np.zeros(len(ops))
                intervals=np.stack([means-1.96*se,means+1.96*se],axis=1)
                yd=np.linspace(-cfg["outcome_radius"],cfg["outcome_radius"],801)
                cond_ref=conditional_density(ref,nd,na,case["axis"],yd)
                cond_emp=conditional_density(empirical,nd,na,case["axis"],yd)
                pref=np.trace(cond_ref,axis1=1,axis2=2).real;pemp=np.trace(cond_emp,axis1=1,axis2=2).real
                yp=np.array(cfg["conditional_outcomes"])
                selected_ref=conditional_density(ref,nd,na,case["axis"],yp)
                selected_emp=conditional_density(empirical,nd,na,case["axis"],yp)
                cps=trajectory_conditionals(paths,nd,na,case["axis"],yp)
                conditional=[]
                boot=np.random.default_rng(np.random.SeedSequence(cfg["bootstrap_seed"],spawn_key=(ni,ci)))
                qdata=ops[0].full().reshape(nd,na,nd,na)[:,0,:,0]
                # qdata extracted from q tensor I above.
                for j,y in enumerate(yp):
                    pr=float(np.trace(selected_ref[j]).real);pe=float(np.trace(selected_emp[j]).real)
                    normalized_ref=selected_ref[j]/pr;normalized_emp=selected_emp[j]/pe
                    den=np.sum(abs(cps[:,j])**2,axis=1)
                    num=np.einsum("ti,ij,tj->t",cps[:,j].conj(),qdata,cps[:,j],optimize=True).real
                    bootmean=[]
                    for _ in range(cfg["bootstrap_replicates"]):
                        idx=boot.integers(0,count,count);bootmean.append(float(num[idx].sum()/den[idx].sum()))
                    conditional.append(dict(outcome=float(y),reference_density=pr,empirical_density=pe,
                        trace_distance=trace_distance(normalized_emp,normalized_ref),
                        q_mean_empirical=float(num.sum()/den.sum()),q_mean_reference=float(np.trace(normalized_ref@qdata).real),
                        q_mean_bootstrap_ci95=np.quantile(bootmean,[.025,.975]).tolist()))
                # Easier direct population extraction avoids tensor-axis ambiguity.
                pop=np.real(np.diag(ref)).reshape(nd,na)
                edge_data=float(pop[-max(2,nd//10):].sum());edge_anc=float(pop[:,-max(2,na//10):].sum())
                raw=dict(trajectory_states=paths,trajectory_seeds=seeds,reference_density=ref,
                    refined_reference_density=tight,empirical_density=empirical,observable_samples=samples,
                    outcome_grid=yd,reference_outcome_density=pref,empirical_outcome_density=pemp,
                    fixed_outcomes=yp,reference_conditional_unnormalized=selected_ref,
                    empirical_conditional_unnormalized=selected_emp,initial_ket=initial.full().ravel())
                np.savez_compressed(run/"raw"/(key+".npz"),**raw)
                gates=dict(trajectory_norm=bool(np.max(abs(np.sum(abs(paths)**2,axis=1)-1))<cfg["tolerances"]["norm"]),
                    reference_trace=bool(abs(np.trace(ref)-1)<cfg["tolerances"]["density_trace"]),
                    reference_positive=bool(np.linalg.eigvalsh(ref).min()>cfg["tolerances"]["min_eigenvalue"]),
                    endpoint_boundary=bool(max(edge_data,edge_anc)<cfg["tolerances"]["endpoint_boundary"]),
                    ode_refinement=bool(np.linalg.norm(tight-ref)<cfg["tolerances"]["deterministic_ode_frobenius"]),
                    homodyne_mass=bool(abs(trapezoid(pref,yd)-1)<cfg["tolerances"]["homodyne_grid_mass"]),
                    trajectory_density_conservative_mc_bound=bool(frob<=mc_bound),
                    linear_means=bool(np.all(abs(means-targets)<=cfg["linear_observable_z"]*se+1e-6)),
                    analytic_first_moments=bool(np.max(abs(targets[:4]-analytic))<cfg["tolerances"]["analytic_first_moment"]),
                    native_batch_same_seed=bool(max(matched,default=0)<cfg["tolerances"]["native_batched_same_seed_infidelity"]))
                row=dict(key=key,case=case,cutoffs=[nd,na],trajectories=count,direct_native_trajectories=direct,
                    batched_same_operator_trajectories=count-direct,physical_parameters=phy.record(),
                    reference_purity=purity,trace_distance=trace_distance(empirical,ref),frobenius_distance=frob,
                    frobenius_99pct_markov_upper_bound=mc_bound,observables=["q_data","p_data","q_ancilla","p_ancilla","n_data","n_ancilla"],
                    empirical_means=means,reference_means=targets,mean_mc_se=se,mean_ci95=intervals,
                    analytic_first_moments=analytic,analytic_max_difference=float(np.max(abs(targets[:4]-analytic))),
                    endpoint_data_boundary=edge_data,endpoint_ancilla_boundary=edge_anc,
                    ode_refinement_frobenius=float(np.linalg.norm(tight-ref)),
                    outcome_mass=float(trapezoid(pref,yd)),outcome_total_variation=float(.5*trapezoid(abs(pref-pemp),yd)),
                    fixed_outcome_conditionals=conditional,native_batch_infidelities=matched,gates=gates,
                    all_job_gates_pass=all(gates.values()),raw_path="raw/"+key+".npz")
                rows.append(row);references[(ci,ni)]=ref
                write(run/"partial_results.json",dict(rows=rows,elapsed_s=time.monotonic()-begin))
        cutoff=[]
        for ci,case in enumerate(cfg["cases"] if len(cfg["cutoffs"])==2 else []):
            low=references[ci,0];high=references[ci,1]
            nd,na=cfg["cutoffs"][0];hd,ha=cfg["cutoffs"][1]
            embedded=np.zeros((hd,ha,hd,ha),complex);embedded[:nd,:na,:nd,:na]=low.reshape(nd,na,nd,na)
            dist=trace_distance(embedded.reshape(hd*ha,hd*ha),high)
            cutoff.append(dict(case=case,trace_distance=dist,pass_gate=dist<cfg["tolerances"]["cutoff_trace_distance"]))
        outcome=dict(status="complete",rows=rows,cutoff_comparisons=cutoff,elapsed_s=time.monotonic()-begin,
            all_registered_checks_pass=all(r["all_job_gates_pass"] for r in rows) and all(x["pass_gate"] for x in cutoff),
            scope="shared-QuTiP consistency control; not external independent dynamics or a hardware benchmark")
        write(run/"result.json",outcome)
        lines=["# Native open-system consistency spot check","",outcome["scope"],"",
            "| Job | Paths | Trace distance MC vs density | Frobenius | Gates |","|---|---:|---:|---:|---|"]
        for r in rows:lines.append(f"| {r['key']} | {r['trajectories']} | {r['trace_distance']:.5g} | {r['frobenius_distance']:.5g} | {r['all_job_gates_pass']} |")
        lines += ["",f"All registered checks pass: {outcome['all_registered_checks_pass']}","",
            "Actual native calls are retained separately from the batched same-operator extension. "
            "QuTiP density and trajectories share operators and solver library. Analytic first moments "
            "add a limited independent formula check. Endpoint cutoff gates are not continuous-time "
            "or infinite-dimensional guarantees. Conditional densities average hidden bath paths before normalization.","",
            "Mean CIs are pointwise normal Monte Carlo intervals; no MC interval is assigned to ODE/cutoff refinement. "
            "The Frobenius Markov bound is conservative at nominal99% for independent pure paths and an exact reference."]
        (run/"report.md").write_text("\n".join(lines)+"\n")
        write(run/"artifact_manifest.json",{str(p.relative_to(run)):sha(p) for p in run.rglob("*") if p.is_file() and p.name not in ("artifact_manifest.json","status.json","execution.log")})
        write(run/"status.json",dict(status="complete",finished_at=now(),completed_jobs=len(rows),
            all_registered_checks_pass=outcome["all_registered_checks_pass"],elapsed_s=time.monotonic()-begin,
            result_sha256=sha(run/"result.json")))
    except BaseException as exc:
        write(run/"status.json",dict(status="interrupted",error=repr(exc),completed_jobs=len(rows),elapsed_s=time.monotonic()-begin))
        raise


def main():
    p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group(required=True)
    g.add_argument("--prepare",action="store_true");g.add_argument("--run",type=Path)
    p.add_argument("--continuation-job",type=int,choices=[0,1,2]);a=p.parse_args()
    if a.prepare:prepare(a.continuation_job);return
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        budget=json.loads((a.run/"plan.json").read_text())["config"]["scientific_wall_cap_s"]
        def timeout(signum,frame):raise TimeoutError("native scientific budget expired")
        signal.signal(signal.SIGALRM,timeout);signal.setitimer(signal.ITIMER_REAL,budget)
        try:execute(a.run)
        finally:signal.setitimer(signal.ITIMER_REAL,0)


if __name__=="__main__":main()
