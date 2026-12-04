"""Bounded independent author-GQF versus local photon-loss spot check.

Run with the isolated TensorFlow interpreter recorded in the prepared plan.
Author code is preserved; a docstring-only indentation repair permits import.
No GKP correction protocol, logical fidelity, or hardware claim is made here.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import shutil
import signal
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/"results/open_source_spotcheck/20261128/gqf"
COMMIT="c9ab1ef2b3ff6fa6d6d24cd95fbd06e2872e016d"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path,value):
    Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+"\n")


def utc():
    return datetime.now(timezone.utc).isoformat()


def repair_constructor_docstring(source):
    """Indent ONLY the malformed author's constructor docstring one level."""
    lines=source.splitlines(keepends=True)
    start=next(i for i,line in enumerate(lines) if line.strip()=="'''" )
    stop=next(i for i in range(start+1,len(lines)) if lines[i].strip()=="'''")
    if not lines[start].startswith("    '''") or lines[start].startswith("        ''"):
        raise ValueError("pinned upstream docstring layout changed")
    lines[start:stop+1]=["    "+line if line.strip() else line for line in lines[start:stop+1]]
    repaired="".join(lines)
    if repaired.split("    def f_fast",1)[1]!=source.split("    def f_fast",1)[1]:
        raise RuntimeError("numerical methods changed during compatibility repair")
    compile(repaired,"gqf_compat_mesolve.py","exec")
    return repaired


def plan_config():
    return dict(scope="shared idle cavity photon-loss component; not full GKP/sBs protocol",
        upstream_url="https://github.com/Matteo-Puviani/GQF",upstream_commit=COMMIT,
        upstream_class="MESolve",upstream_methods=["f_fast","RK4"],
        compatibility="constructor docstring indentation only; all numerical method text unchanged",
        noise_level="low",Hamiltonian="off",qubit_index=1,
        qubit_convention="author sigmap=[[0,0],[1,0]] annihilates |1>; this stationary qubit decouples",
        cavity_Ts=610.,qubit_T1=280.,qubit_T2=238.,
        time_units="arbitrary author-declared common time unit; no hardware calibration claim",
        integrated_cavity_loss=[.05,.20],times=[30.5,122.],
        distribution="Markovian Lindblad D[a]; transmissivity exp(-time/Ts), no classical displacement",
        cutoffs=[8,12,16],rk4_steps=[32,64,128],
        input_states=dict(coherent=dict(alpha_real=.4,alpha_imag=.2),
                          superposition="(|0>+i|2>)/sqrt(2)"),
        initial_prep="same normalized finite-cutoff pure input supplied to each engine",
        local_engine="quantum.channels.pure_loss; exact loss-Kraus trajectory implementation",
        mc_trials=16384,mc_seeds=[262611280,262611281,262611282],
        mc_streams="SeedSequence(seed, spawn_key=(state_index, integrated_loss_index)); disjoint condition/seed streams",
        mc_cutoff=16,mc_observables=["n","q","p","X02","Y02"],
        mc_split="fresh spotcheck namespace GQF 20261128; physical inputs fixed, no training",
        mc_uncertainty="simultaneous 95% normal-approximation intervals over 60 expectation comparisons; independent trajectories, seed spread separate",
        gates=dict(deterministic_trace_distance=2e-5,rk4_trace_distance=2e-5,
                   cutoff_trace_distance=2e-5,trace_error=2e-5,minimum_eigenvalue=-2e-6,
                   rhs_max_abs_error=2e-7,mc_abs_floor=2e-5),
        wall_budget_s=600,device="CPU",threads=1)


def prepare():
    upstream=BASE/"setup/upstream"
    head=subprocess.check_output(["git","-C",str(upstream),"rev-parse","HEAD"],text=True).strip()
    if head!=COMMIT:
        raise RuntimeError("upstream commit mismatch")
    source=upstream/"GQF"
    original=(source/"mesolve.py").read_text()
    try:
        compile(original,"upstream_mesolve.py","exec")
        preflight=dict(status="unexpectedly_importable")
    except SyntaxError as exc:
        preflight=dict(status="failed_upstream_syntax",kind=type(exc).__name__,
                       line=exc.lineno,message=exc.msg)
    repaired=repair_constructor_docstring(original)
    originals={name:sha(source/name) for name in ("mesolve.py","operators.py","qutils.py","states.py")}
    local={str(p.relative_to(ROOT)):sha(p) for p in (Path(__file__),ROOT/"quantum/channels.py")}
    cfg=plan_config()
    identity=hashlib.sha256(json.dumps(dict(config=cfg,upstream=originals,local=local),
                                     sort_keys=True).encode()).hexdigest()[:16]
    run=BASE/identity
    run.mkdir(parents=True,exist_ok=False)
    save(run/"plan.json",cfg)
    save(run/"upstream_syntax_preflight.json",preflight)
    for sub in ("upstream_original","upstream_compat","local_source","raw"):
        (run/sub).mkdir()
    for name in originals:
        shutil.copy2(source/name,run/"upstream_original"/name)
        shutil.copy2(source/name,run/"upstream_compat"/name)
    (run/"upstream_compat/mesolve.py").write_text(repaired)
    for rel in local:
        dst=run/"local_source"/rel;dst.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(ROOT/rel,dst)
    save(run/"source_manifest.json",dict(local=local,upstream_original=originals,
        upstream_compat={name:sha(run/"upstream_compat"/name) for name in originals},
        unchanged_numerical_methods_sha256=hashlib.sha256(original.split("    def f_fast",1)[1].encode()).hexdigest()))
    save(run/"environment.json",dict(python=sys.version,platform=platform.platform(),
        executable=sys.executable,packages={p:importlib.metadata.version(p) for p in (
            "tensorflow","numpy","scipy","qutip","threadpoolctl")},device="CPU",
        command=sys.argv,created_at=utc()))
    save(run/"status.json",dict(status="prepared",run_id=identity,prepared_at=utc(),
        plan_sha256=sha(run/"plan.json")))
    print(run,flush=True)


def input_ket(name,n):
    if name=="coherent":
        alpha=.4+.2j
        c=np.array([alpha**k/math.sqrt(math.factorial(k)) for k in range(n)],complex)
        return c/np.linalg.norm(c)
    if name=="superposition":
        c=np.zeros(n,complex);c[0]=1/math.sqrt(2);c[2]=1j/math.sqrt(2)
        return c
    raise ValueError(name)


def trace_distance(a,b):
    delta=a-b
    return float(np.abs(np.linalg.eigvalsh((delta+delta.conj().T)/2)).sum()/2)


def diagnostics(rho):
    return dict(trace_error=float(abs(np.trace(rho)-1)),
                hermiticity_error=float(np.max(abs(rho-rho.conj().T))),
                minimum_eigenvalue=float(np.linalg.eigvalsh((rho+rho.conj().T)/2).min()),
                edge_population=float(np.diag(rho).real[-max(1,int(math.ceil(.1*len(rho)))):].sum()))


def superposition_analytic(n,eta):
    rho=np.zeros((n,n),complex)
    rho[0,0]=(1+(1-eta)**2)/2;rho[1,1]=eta*(1-eta);rho[2,2]=eta**2/2
    rho[0,2]=-.5j*eta;rho[2,0]=.5j*eta
    return rho


def load_author(run):
    path=run/"upstream_compat"
    sys.path.insert(0,str(path))
    spec=importlib.util.spec_from_file_location("gqf_author_mesolve",path/"mesolve.py")
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def run_spotcheck(run):
    os.environ.setdefault("CUDA_VISIBLE_DEVICES","-1")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL","2")
    import tensorflow as tf
    import qutip as qt
    from scipy.stats import norm
    from quantum.channels import pure_loss
    from threadpoolctl import threadpool_limits
    tf.config.set_visible_devices([],"GPU")
    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    cfg=json.loads((run/"plan.json").read_text())
    previous=json.loads((run/"status.json").read_text())
    if previous["status"]!="prepared":
        raise RuntimeError("fresh prepared directory required")
    sources=json.loads((run/"source_manifest.json").read_text())
    for rel,h in sources["local"].items():
        if sha(ROOT/rel)!=h or sha(run/"local_source"/rel)!=h:
            raise RuntimeError("local source changed since plan")
    for group in ("upstream_original","upstream_compat"):
        for name,h in sources[group].items():
            if sha(run/group/name)!=h:
                raise RuntimeError("upstream source changed since plan")
    began=time.monotonic();rows=[];mc_rows=[];rhos={}
    def progress(stage):
        elapsed=time.monotonic()-began
        save(run/"status.json",dict(status="running",stage=stage,updated_at=utc(),elapsed_s=elapsed))
        print(stage,flush=True)
        if elapsed>cfg["wall_budget_s"]:
            raise TimeoutError("spotcheck wall budget reached")
    try:
        with threadpool_limits(1):
            progress("import actual author code")
            author=load_author(run)
            for n in cfg["cutoffs"]:
                model=author.MESolve(N=n,batch_size=1,noise_level="low",Hamiltonian=sys.intern("off"))
                for name in cfg["input_states"]:
                    ket=input_ket(name,n);rho=np.outer(ket,ket.conj())
                    joint=np.zeros((2*n,2*n),complex);joint[n:,n:]=rho
                    tf_rho=tf.constant(joint[None],dtype=tf.complex64)
                    rhs=np.asarray(model.f_fast(tf_rho))[0,n:,n:]
                    a=qt.destroy(n).full()/math.sqrt(cfg["cavity_Ts"])
                    AdA=a.conj().T@a
                    independent_rhs=a@rho@a.conj().T-.5*(AdA@rho+rho@AdA)
                    rhs_error=float(np.max(abs(rhs-independent_rhs)))
                    for integrated,t in zip(cfg["integrated_cavity_loss"],cfg["times"]):
                        eta=math.exp(-integrated)
                        reference=qt.mesolve(0*qt.num(n),qt.Qobj(ket[:,None]),[0.,t],
                            [qt.destroy(n)/math.sqrt(cfg["cavity_Ts"])],
                            options=dict(atol=1e-12,rtol=1e-12,nsteps=100000)).final_state.full()
                        for steps in cfg["rk4_steps"]:
                            progress(f"author RK4 N{n} {name} loss{integrated} steps{steps}")
                            out=np.asarray(model.RK4(tf_rho,time_steps=steps,tmax=t))[0]
                            reduced=out[:n,:n]+out[n:,n:]
                            tag=f"{name}_N{n}_loss{integrated}_steps{steps}"
                            np.savez_compressed(run/"raw"/(tag+".npz"),
                                input_ket=ket,author_joint=out,author_reduced=reduced,qutip_reference=reference)
                            d=diagnostics(reduced)
                            err=trace_distance(reduced,reference)
                            analytic=trace_distance(reduced,superposition_analytic(n,eta)) if name=="superposition" else None
                            n_op=np.diag(np.arange(n))
                            expected_n=float(eta*np.vdot(ket,n_op@ket).real)
                            row=dict(state=name,cutoff=n,integrated_loss=integrated,time=t,
                                rk4_steps=steps,trace_distance_vs_qutip=err,
                                trace_distance_vs_analytic=analytic,rhs_max_abs_error=rhs_error,
                                mean_photon_error=float(abs(np.trace(reduced@n_op).real-expected_n)),
                                diagnostics=d,raw_file=f"raw/{tag}.npz")
                            row["passes"]=(err<=cfg["gates"]["deterministic_trace_distance"] and
                                rhs_error<=cfg["gates"]["rhs_max_abs_error"] and
                                d["trace_error"]<=cfg["gates"]["trace_error"] and
                                d["minimum_eigenvalue"]>=cfg["gates"]["minimum_eigenvalue"])
                            rows.append(row);rhos[name,n,integrated,steps]=reduced
                            save(run/"partial_results.json",dict(deterministic=rows,mc=mc_rows))
            refinements=[]
            for name in cfg["input_states"]:
                for loss in cfg["integrated_cavity_loss"]:
                    for n in cfg["cutoffs"]:
                        d=trace_distance(rhos[name,n,loss,32],rhos[name,n,loss,128])
                        refinements.append(dict(kind="RK4_32_to_128",state=name,loss=loss,cutoff=n,
                                                trace_distance=d,passes=d<=cfg["gates"]["rk4_trace_distance"]))
                    for lo,hi in zip(cfg["cutoffs"][:-1],cfg["cutoffs"][1:]):
                        padded=np.pad(rhos[name,lo,loss,128],((0,hi-lo),(0,hi-lo)))
                        d=trace_distance(padded,rhos[name,hi,loss,128])
                        refinements.append(dict(kind="cutoff",state=name,loss=loss,low=lo,high=hi,
                                                trace_distance=d,passes=d<=cfg["gates"]["cutoff_trace_distance"]))
            n=cfg["mc_cutoff"]
            a=qt.destroy(n).full();X=np.zeros((n,n),complex);X[0,2]=X[2,0]=1
            Y=np.zeros((n,n),complex);Y[0,2]=-1j;Y[2,0]=1j
            observables=dict(n=np.diag(np.arange(n)),q=(a+a.conj().T)/math.sqrt(2),
                             p=-1j*(a-a.conj().T)/math.sqrt(2),X02=X,Y02=Y)
            family=len(cfg["input_states"])*len(cfg["integrated_cavity_loss"])*len(cfg["mc_seeds"])*len(observables)
            z=float(norm.ppf(1-.05/(2*family)))
            for name in cfg["input_states"]:
                ket=input_ket(name,n)
                for loss in cfg["integrated_cavity_loss"]:
                    reference=rhos[name,n,loss,128]
                    for seed in cfg["mc_seeds"]:
                        progress(f"local loss ensemble {name} loss{loss} seed{seed}")
                        stream=np.random.SeedSequence(seed,spawn_key=(
                            list(cfg["input_states"]).index(name),cfg["integrated_cavity_loss"].index(loss)))
                        out,lost=pure_loss(np.repeat(ket[:,None],cfg["mc_trials"],axis=1),
                                          math.exp(-loss),np.random.default_rng(stream))
                        empirical=out@out.conj().T/cfg["mc_trials"]
                        checks={};raw={}
                        for oname,op in observables.items():
                            values=np.einsum("ib,ij,jb->b",out.conj(),op,out,optimize=True).real
                            mean=float(values.mean());se=float(values.std(ddof=1)/math.sqrt(len(values)))
                            target=float(np.trace(reference@op).real)
                            checks[oname]=dict(mean=mean,se=se,simultaneous_ci95=[mean-z*se,mean+z*se],
                                author_target=target,passes=abs(mean-target)<=z*se+cfg["gates"]["mc_abs_floor"])
                            raw[oname]=values
                        tag=f"mc_{name}_loss{loss}_seed{seed}"
                        np.savez_compressed(run/"raw"/(tag+".npz"),output_kets=out,loss_counts=lost,
                            empirical_density=empirical,author_density=reference,**raw)
                        mc_rows.append(dict(state=name,integrated_loss=loss,seed=seed,
                            trials=cfg["mc_trials"],trace_distance_empirical_vs_author=trace_distance(empirical,reference),
                            observables=checks,passes=all(c["passes"] for c in checks.values()),
                            raw_file=f"raw/{tag}.npz"))
                        save(run/"partial_results.json",dict(deterministic=rows,mc=mc_rows))
            result=dict(status="complete",scope=cfg["scope"],deterministic=rows,refinements=refinements,
                mc=mc_rows,all_deterministic_pass=all(r["passes"] for r in rows),
                all_refinement_pass=all(r["passes"] for r in refinements),
                all_mc_observable_checks_pass=all(r["passes"] for r in mc_rows),
                simultaneous_normal_critical_value=z,mc_family_size=family,
                elapsed_s=time.monotonic()-began,finished_at=utc(),
                limitations=["idle cavity loss only; qubit held in author stationary |1>",
                    "author code uses complex64; deterministic differences have no Monte Carlo CI",
                    "MC normal intervals are finite-sample approximations; density trace distance has no claimed CI",
                    "no number-dephasing-on-cavity or complete sBs/SUM protocol comparison",
                    "no logical-state fidelity or hardware validation"])
            save(run/"results.json",result)
            report(run,cfg,result)
            artifacts={str(p.relative_to(run)):sha(p) for p in run.rglob("*") if p.is_file()
                       and p.name not in ("artifact_manifest.json","status.json") and "__pycache__" not in p.parts}
            save(run/"artifact_manifest.json",artifacts)
            save(run/"status.json",dict(status="complete",finished_at=utc(),elapsed_s=result["elapsed_s"],
                passed=result["all_deterministic_pass"] and result["all_refinement_pass"] and result["all_mc_observable_checks_pass"],
                results_sha256=sha(run/"results.json")))
    except BaseException as exc:
        save(run/"status.json",dict(status="interrupted",error=repr(exc),traceback=traceback.format_exc(),
                                    elapsed_s=time.monotonic()-began,updated_at=utc()))
        raise


def report(run,cfg,result):
    det=result["deterministic"];mc=result["mc"]
    lines=["# GQF author-code / local open-system component spot check","",
        "Shared model: idle cavity photon loss, stationary decoupled author qubit |1>. "
        "This does not compare the complete GKP correction protocol.","",
        f"Actual author commit: `{COMMIT}`. Constructor docstring indentation repaired in a separate "
        "compatibility copy; upstream originals and numerical methods are preserved.","",
        f"Deterministic cells: {len(det)}; refinement comparisons: {len(result['refinements'])}; "
        f"MC ensembles: {len(mc)} x {cfg['mc_trials']} independent trajectories.","",
        f"Maximum author–QuTiP trace distance: {max(r['trace_distance_vs_qutip'] for r in det):.9g}.",
        f"Maximum RK4/cutoff refinement trace distance: {max(r['trace_distance'] for r in result['refinements']):.9g}.",
        f"Maximum empirical local-loss–author density trace distance: {max(r['trace_distance_empirical_vs_author'] for r in mc):.9g}.","",
        f"Deterministic/refinement/MC observable decision flags: {result['all_deterministic_pass']}/"
        f"{result['all_refinement_pass']}/{result['all_mc_observable_checks_pass']}.","",
        "All per-state densities, source/environment hashes and per-trajectory loss counts/observables are retained. "
        "MC expectation intervals are simultaneous normal approximations over the registered family. "
        "No CI is assigned to deterministic solver errors or empirical density trace distance.","",
        "Full GQF sBs feedback uses a cavity plus qubit, unlike our bosonic-ancilla SUM/homodyne protocol. "
        "These results establish only bounded component agreement, not hardware accuracy or decoder performance."]
    (run/"report.md").write_text("\n".join(lines)+"\n")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare",action="store_true")
    mode.add_argument("--run",type=Path)
    args=p.parse_args()
    if args.prepare:prepare()
    else:
        run=args.run.resolve()
        def timeout(signum,frame):
            raise TimeoutError("registered 600s process wall deadline")
        signal.signal(signal.SIGALRM,timeout)
        signal.setitimer(signal.ITIMER_REAL,600)
        try:
            run_spotcheck(run)
        finally:
            signal.setitimer(signal.ITIMER_REAL,0)


if __name__=="__main__":main()
