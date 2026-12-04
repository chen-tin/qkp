"""Independent Strawberry Fields phase-space/our QuTiP spot checks.

The installed published SF backend is executed unchanged. No logical decoder
or logical-fidelity convention is involved. Preparation/gate/measurement and
finite-basis limits are recorded explicitly, including finite-GKP failures.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import itertools
import json
import os
from pathlib import Path
import platform
import shutil
import signal
import sys
import time

import numpy as np
from scipy.linalg import expm

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/"results/open_source_spotcheck/20261128/strawberryfields"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def clean(v):
    if isinstance(v,np.ndarray):return v.tolist()
    if isinstance(v,np.generic):return v.item()
    if isinstance(v,Path):return str(v)
    if isinstance(v,dict):return {str(k):clean(x) for k,x in v.items()}
    if isinstance(v,(tuple,list)):return [clean(x) for x in v]
    return v


def save(path,obj):
    path=Path(path);tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(clean(obj),indent=2,allow_nan=False)+"\n");tmp.replace(path)


def now():return datetime.now(timezone.utc).isoformat()


def plan_config():
    return dict(scope="bounded one-extraction and Gaussian dissipative gate spot checks",
        physical=dict(hbar_ours=1.,hbar_sf=2.,scale_sf_coordinates=np.sqrt(2),
            sum_coupling=.5,gkp_delta=.5,gkp_epsilon=.25,ancilla_sigma=.5,
            ancilla_epsilon=float(np.arctanh(.5)),homodyne_outcomes=[0.,.3,.8],
            axes=["q","p"],classical_displacement_noise=None,detector_noise=0.,
            dephasing_rate=0.,ancilla_dephasing_rate=0.,feedback="none; pre-feedback instrument"),
        gkp=dict(cutoffs=[48,72],sf_amplitude_cutoffs=[1e-8,1e-10],
            marginal_radius=8.,marginal_points=401,coherent_probes=[[0.,0.],[.5,0.],[0.,.5],[.4,.3]]),
        dissipative=dict(data_coherent=[.35,.2],ancilla="vacuum override of FiniteGate.ancilla",
            gate_duration=.4,data_loss_rate=.2,ancilla_loss_rate=.2,
            integrated_loss=.08,cutoffs=[24,36],trajectories=1024,
            seeds=[65112810,65112811],homodyne_outcome=.3,axis="q",
            collapse_convention="sqrt(rate*gate_duration)*a on normalized solver time[0,1]"),
        gates=dict(max_gkp_marginal_absolute_error=2e-4,max_gkp_window_tv=2e-4,
            max_gkp_coherent_overlap_error=2e-4,max_gkp_density_relative_error=.001,
            max_boundary_mass=1e-4,max_ensemble_norm_error=1e-8,
            deterministic_refinement=2e-4,gaussian_moment_absolute_floor=5e-5,
            gaussian_moment_sigma=4.,gaussian_density_trace_distance=.04),
        resources=dict(device="CPU",math_threads=1,wall_budget_s=600,
            peak_memory_intent="under2GiB; no certified RSS bound"),
        uncertainty="Deterministic refinement has no MC CI; noisy ensemble observable means use path-level SE/delta-method ratio SE. Four-SE checks are per tested observable, not a whole-channel certificate.",
        sources=dict(paper="https://arxiv.org/abs/2103.05530",
            package="StrawberryFields==0.23.0",implementation="actual installed bosonic backend",
            framework_independence="SF Gaussian functions in phase space versus our finite-Fock QuTiP evolution; common physical specifications, no shared evolution code"))


def gaussian_map(coupling,integrated_loss,axis="q",hbar=2.):
    """Exact Gaussian channel of quadratic SUM+equal local loss, xxpp order.

    Van Loan block exponential solves covariance Lyapunov propagation. This
    bridge supplies the specified channel to SF's independent implementation;
    it is not a claim that SF itself integrates our Lindblad equation.
    """
    A=-.5*integrated_loss*np.eye(4)
    if axis=="q":A[1,3]=-coupling;A[2,0]=coupling
    elif axis=="p":A[0,2]=-coupling;A[3,1]=coupling
    else:raise ValueError(axis)
    D=.5*hbar*integrated_loss*np.eye(4)
    matrix=np.block([[A,D],[np.zeros_like(A),-A.T]])
    van=expm(matrix);X=van[:4,:4];Y=van[:4,4:]@X.T
    reorder=[0,2,1,3]
    return X[np.ix_(reorder,reorder)],Y[np.ix_(reorder,reorder)]


def prepare():
    import qutip
    import strawberryfields
    from strawberryfields.backends.bosonicbackend import backend,bosoniccircuit
    from strawberryfields.backends import states
    cfg=plan_config()
    ours=[Path(__file__),ROOT/"quantum/finite_gate.py",ROOT/"quantum/quality.py",
          ROOT/"quantum/measurement_benchmark.py",ROOT/"quantum/qutip_reference.py"]
    ext=[Path(m.__file__) for m in (backend,bosoniccircuit,states)]
    hashes={str(p.relative_to(ROOT)):sha(p) for p in ours}
    external={str(p):sha(p) for p in ext}
    identity=hashlib.sha256(json.dumps(dict(config=cfg,ours=hashes,external=external),
                                      sort_keys=True).encode()).hexdigest()[:16]
    out=BASE/identity;out.mkdir(exist_ok=False,parents=True)
    for rel in hashes:
        target=out/"source_snapshot"/rel;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(ROOT/rel,target)
    for p in ext:
        target=out/"upstream_source"/p.name;target.parent.mkdir(exist_ok=True)
        shutil.copy2(p,target)
    versions={d.metadata["Name"]:d.version for d in importlib.metadata.distributions()}
    save(out/"plan.json",dict(run_id=identity,created_at=now(),config=cfg,
        source_sha256=hashes,external_sha256=external,environment=dict(
            python=sys.version,executable=sys.executable,platform=platform.platform(),
            packages=versions,device="CPU",math_threads=1),
        reproduce=f"OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 {sys.executable} -m experiments.spotcheck_strawberryfields run {out}"))
    save(out/"status.json",dict(status="prepared",created_at=now(),run_id=identity))
    print(out,flush=True)


def sf_backend(kind,amp_cutoff,axis="q"):
    from strawberryfields.backends.bosonicbackend import BosonicBackend
    b=BosonicBackend();b.begin_circuit(2)
    if kind=="gkp":
        parts=[b.prepare_gkp([0.,0.],.25,amp_cutoff),
               b.prepare_gkp([np.pi/2,0.],np.arctanh(.5),amp_cutoff)]
        (wa,ma,ca),(wb,mb,cb)=parts
        na,nb=len(wa),len(wb)
        b.circuit.weights=np.kron(wa,wb)
        b.circuit.means=np.concatenate((np.repeat(ma,nb,axis=0),np.tile(mb,(na,1))),axis=1)
        cov=np.zeros((na*nb,4,4),complex)
        cov[:,:2,:2]=np.repeat(ca,nb,axis=0)
        cov[:,2:,2:]=np.tile(cb,(na,1,1));b.circuit.covs=cov
    elif kind=="gaussian":
        alpha=.35+.2j
        b.prepare_coherent_state(abs(alpha),np.angle(alpha),0)
    else:raise ValueError(kind)
    if axis=="p":b.rotation(np.pi/2,1)
    return b


def sf_capture(b,coordinate_grid,probes):
    state=b.state(0)
    marginal=np.stack([np.real(state.marginal(0,np.sqrt(2)*coordinate_grid,phi=phi))*np.sqrt(2)
                       for phi in (0.,np.pi/2)])
    overlap=np.array([float(np.real(state.fidelity_coherent([complex(*a)]))) for a in probes])
    return dict(marginals=marginal,overlaps=overlap,mean_photon=float(np.real(state.mean_photon(0)[0])))


def qutip_capture(ket,grid,probes):
    import qutip as qt
    from quantum.measurement_benchmark import qutip_wave_basis
    phi=qutip_wave_basis(len(ket),grid)
    q=np.abs(ket@phi)**2
    p=np.abs((ket*((-1j)**np.arange(len(ket))))@phi)**2
    overlap=np.array([abs(np.vdot(qt.coherent(len(ket),complex(*a)).full().ravel(),ket))**2
                      for a in probes])
    return dict(marginals=np.stack((q,p)),overlaps=overlap,
                mean_photon=float(np.sum(np.arange(len(ket))*abs(ket)**2)))


def compare_captures(a,b,grid):
    return dict(max_marginal_absolute_error=float(np.max(abs(a["marginals"]-b["marginals"]))),
        max_window_tv=float(np.max(.5*np.trapz(abs(a["marginals"]-b["marginals"]),grid,axis=1))),
        max_coherent_overlap_error=float(np.max(abs(a["overlaps"]-b["overlaps"]))),
        mean_photon_difference=float(a["mean_photon"]-b["mean_photon"]))


def deterministic_gkp(out,cfg,progress):
    from quantum.finite_gate import FiniteGate
    from quantum.quality import Physics
    from quantum.qutip_reference import raw_code
    from quantum.measurement_benchmark import qutip_wave_basis
    gp=cfg["gkp"];grid=np.linspace(-gp["marginal_radius"],gp["marginal_radius"],gp["marginal_points"])
    rows=[];snapshots={}
    for amp in gp["sf_amplitude_cutoffs"]:
        for axis in cfg["physical"]["axes"]:
            b=sf_backend("gkp",amp,axis)
            initial=sf_capture(b,grid,gp["coherent_probes"])
            X,Y=gaussian_map(.5,0,axis)
            b.gaussian_cptp([0,1],X,Y)
            sf_density=np.real(b.state().marginal(1,np.sqrt(2)*np.array(cfg["physical"]["homodyne_outcomes"]),
                                                  phi=0. if axis=="q" else np.pi/2))*np.sqrt(2)
            for n in gp["cutoffs"]:
                progress(f"GKP amp={amp} axis={axis} cutoff={n}")
                data=raw_code(n,.5)[:,0];data=data/np.linalg.norm(data)
                gate=FiniteGate(n,.5,Physics(coupling=.5,gate_ancilla_cutoff=n,homodyne_radius=8.,homodyne_dy=.02))
                joint=gate.evolve(data,axis,0)
                edge=max(float(np.sum(abs(joint[-max(4,n//10):,:])**2)),
                         float(np.sum(abs(joint[:,-max(4,n//10):])**2)))
                prep=compare_captures(qutip_capture(data,grid,gp["coherent_probes"]),initial,grid)
                for iy,y in enumerate(cfg["physical"]["homodyne_outcomes"]):
                    # Fresh SF backend for each fixed measurement avoids using
                    # a state already conditioned at another outcome.
                    bs=sf_backend("gkp",amp,axis);bs.gaussian_cptp([0,1],X,Y)
                    bs.measure_homodyne(0. if axis=="q" else np.pi/2,1,select=np.sqrt(2)*y)
                    ref=sf_capture(bs,grid,gp["coherent_probes"])
                    weighted=joint if axis=="q" else joint*((-1j)**np.arange(n))[None,:]
                    v=weighted@qutip_wave_basis(n,np.array([y]))[:,0]
                    density=float(np.vdot(v,v).real);v/=np.sqrt(density)
                    current=qutip_capture(v,grid,gp["coherent_probes"])
                    metrics=compare_captures(current,ref,grid)
                    relative=abs(density-sf_density[iy])/max(float(sf_density[iy]),1e-15)
                    key=f"gkp_{axis}_N{n}_a{amp}_y{y}"
                    snapshots[key+"_ket"]=v
                    snapshots[key+"_qt_marginals"]=current["marginals"]
                    snapshots[key+"_sf_marginals"]=ref["marginals"]
                    row=dict(key=key,axis=axis,cutoff=n,sf_amplitude_cutoff=amp,homodyne_y=y,
                        qutip_density=density,sf_density=float(sf_density[iy]),density_relative_error=relative,
                        boundary_mass=edge,norm_error=float(abs(np.vdot(joint,joint).real-1)),
                        preparation_metrics=prep,**metrics)
                    gates=cfg["gates"]
                    row["pass"]=(metrics["max_marginal_absolute_error"]<gates["max_gkp_marginal_absolute_error"]
                        and metrics["max_window_tv"]<gates["max_gkp_window_tv"]
                        and metrics["max_coherent_overlap_error"]<gates["max_gkp_coherent_overlap_error"]
                        and relative<gates["max_gkp_density_relative_error"] and edge<gates["max_boundary_mass"]
                        and row["norm_error"]<gates["max_ensemble_norm_error"]
                        and prep["max_marginal_absolute_error"]<gates["max_gkp_marginal_absolute_error"])
                    rows.append(row);save(out/"gkp_partial.json",rows)
    np.savez_compressed(out/"gkp_raw.npz",coordinate_grid=grid,**snapshots)
    # Comparisons with identical physical settings isolate finite-basis and
    # SF Gaussian expansion sensitivity. These receive no MC interval.
    sensitivity=[]
    for axis in cfg["physical"]["axes"]:
        for y in cfg["physical"]["homodyne_outcomes"]:
            low=f"gkp_{axis}_N48_a1e-10_y{y}"
            high=f"gkp_{axis}_N72_a1e-10_y{y}"
            sensitivity.append(dict(axis=axis,y=y,
                qutip_cutoff_marginal_max=float(np.max(abs(snapshots[low+"_qt_marginals"]-snapshots[high+"_qt_marginals"]))),
                sf_expansion_marginal_max=float(np.max(abs(snapshots[f'gkp_{axis}_N72_a1e-08_y{y}_sf_marginals']-
                                                             snapshots[high+"_sf_marginals"])))))
    save(out/"gkp_result.json",dict(rows=rows,sensitivity=sensitivity))
    return dict(rows=rows,sensitivity=sensitivity)


def expectation(ket,operator):return float(np.vdot(ket,operator@ket).real)


def dissipative_gaussian(out,cfg,progress):
    import qutip as qt
    from quantum.finite_gate import FiniteGate
    from quantum.quality import Physics
    from quantum.measurement_benchmark import qutip_wave_basis
    d=cfg["dissipative"];rows=[]
    for n,seed in zip(d["cutoffs"],d["seeds"]):
        progress(f"dissipative FiniteGate cutoff={n} trajectories={d['trajectories']}")
        b=sf_backend("gaussian",1e-10)
        X,Y=gaussian_map(.5,d["integrated_loss"]);b.gaussian_cptp([0,1],X,Y)
        sf_density=float(np.real(b.state().marginal(1,np.array([np.sqrt(2)*d["homodyne_outcome"]])))[0]*np.sqrt(2))
        b.measure_homodyne(0.,1,select=np.sqrt(2)*d["homodyne_outcome"])
        sf_rho=np.asarray(b.state().reduced_dm(0,cutoff=n),complex)
        physical=Physics(coupling=.5,gate_duration=d["gate_duration"],loss_rate=d["data_loss_rate"],
            ancilla_loss_rate=d["ancilla_loss_rate"],gate_backend="qutip",gate_ancilla_cutoff=n,
            homodyne_radius=8.,homodyne_dy=.02)
        gate=FiniteGate(n,.5,physical)
        # Declared shared low-energy input override, without changing any
        # Hamiltonian, collapse operator, evolution or measurement source.
        gate.ancilla=qt.basis(n,0).full().ravel()
        initial=qt.coherent(n,complex(*d["data_coherent"])).full().ravel()
        a=qt.destroy(n).full();q=(a+a.conj().T)/np.sqrt(2);p=-1j*(a-a.conj().T)/np.sqrt(2)
        observables=[q,p,q@q,p@p,a.conj().T@a]
        names=["q","p","q2","p2","photon"]
        ref=np.array([np.trace(sf_rho@o).real/np.trace(sf_rho).real for o in observables])
        rho=np.zeros((n,n),complex);den=[];num=[]
        kets=np.empty((d["trajectories"],n,n),complex)
        max_norm=0.;max_edge=0.
        h=qutip_wave_basis(n,np.array([d["homodyne_outcome"]]))[:,0]
        for j in range(d["trajectories"]):
            joint=gate.evolve(initial,"q",seed+j)
            kets[j]=joint
            max_norm=max(max_norm,float(abs(np.vdot(joint,joint).real-1)))
            max_edge=max(max_edge,float(np.sum(abs(joint[-max(4,n//10):,:])**2)),
                         float(np.sum(abs(joint[:,-max(4,n//10):])**2)))
            v=joint@h;weight=float(np.vdot(v,v).real)
            rho+=np.outer(v,v.conj());den.append(weight)
            num.append([expectation(v,o) for o in observables])
            if (j+1)%256==0:progress(f"dissipative N{n}: {j+1}/{d['trajectories']}")
        denominator=np.array(den);numerator=np.array(num)
        mean_den=denominator.mean();estimate=numerator.mean(axis=0)/mean_den
        rho/=np.trace(rho).real
        se=np.std(numerator-denominator[:,None]*estimate,axis=0,ddof=1)/np.sqrt(len(denominator))/mean_den
        delta=estimate-ref;ci=np.stack([delta-1.96*se,delta+1.96*se],axis=1)
        diff=rho-sf_rho/np.trace(sf_rho)
        distance=float(np.sum(abs(np.linalg.eigvalsh(diff)))/2)
        checks=abs(delta)<=cfg["gates"]["gaussian_moment_sigma"]*se+cfg["gates"]["gaussian_moment_absolute_floor"]
        density_se=float(np.std(denominator,ddof=1)/np.sqrt(len(denominator)))
        row=dict(cutoff=n,seed=seed,trajectories=d["trajectories"],conditional_trace_distance=distance,
            density_estimate=float(mean_den),sf_density=sf_density,density_se=density_se,
            density_difference=float(mean_den-sf_density),observable_names=names,mean=estimate,
            sf_mean=ref,difference=delta,se=se,ci95_difference=ci,
            observable_4se_checks=checks,norm_error=max_norm,boundary_mass=max_edge,
            sf_truncated_density_trace=float(np.trace(sf_rho).real),
            noise_model="simultaneous SUM + data/ancilla pure loss; no dephasing/classical AR noise",
            conditioning="sum unnormalized projected path densities, normalize once after averaging")
        row["pass"]=bool(checks.all() and distance<cfg["gates"]["gaussian_density_trace_distance"]
            and max_norm<cfg["gates"]["max_ensemble_norm_error"] and max_edge<cfg["gates"]["max_boundary_mass"]
            and abs(mean_den-sf_density)<=4*density_se+5e-5)
        np.savez_compressed(out/f"gaussian_N{n}_raw.npz",joint_paths=kets,denominator=denominator,
            numerator=numerator,conditional_rho=rho,sf_conditional_rho=sf_rho)
        rows.append(row);save(out/"gaussian_partial.json",rows)
    save(out/"gaussian_result.json",dict(rows=rows))
    return dict(rows=rows)


def run(out):
    out=Path(out).resolve();plan=json.loads((out/"plan.json").read_text());cfg=plan["config"]
    if json.loads((out/"status.json").read_text())["status"]!="prepared":raise RuntimeError("fresh prepared run required")
    for rel,h in plan["source_sha256"].items():
        if sha(ROOT/rel)!=h or sha(out/"source_snapshot"/rel)!=h:raise RuntimeError(f"source changed {rel}")
    for path,h in plan["external_sha256"].items():
        if sha(path)!=h:raise RuntimeError("upstream source changed")
    started=time.monotonic()
    def progress(stage):
        save(out/"status.json",dict(status="running",stage=stage,elapsed_s=time.monotonic()-started,updated_at=now()))
        print(stage,flush=True)
    def timeout(signum,frame):raise TimeoutError("600-second registered scientific wall budget")
    signal.signal(signal.SIGALRM,timeout);signal.setitimer(signal.ITIMER_REAL,cfg["resources"]["wall_budget_s"])
    try:
        progress("starting deterministic finite-GKP controls")
        gkp=deterministic_gkp(out,cfg,progress)
        gaussian=dissipative_gaussian(out,cfg,progress)
        gate=cfg["gates"]["deterministic_refinement"]
        sensitivity_pass=all(s["qutip_cutoff_marginal_max"]<gate and s["sf_expansion_marginal_max"]<gate
                             for s in gkp["sensitivity"])
        result=dict(status="complete",run_id=plan["run_id"],finished_at=now(),
            elapsed_s=time.monotonic()-started,gkp=gkp,gaussian=gaussian,
            all_registered_checks_pass=all(r["pass"] for r in gkp["rows"]+gaussian["rows"]) and sensitivity_pass,
            deterministic_refinement_pass=sensitivity_pass,
            limits="Physical-state/marginal spot checks only; no logical fidelity, decoder superiority, hardware or long-horizon validation")
        save(out/"result.json",result)
        lines=["# Strawberry Fields versus our open-system engine", "",f"Run `{plan['run_id']}` completed.",
            "Published Strawberry Fields0.23.0 bosonic backend executed in isolated Python3.11.",
            "Coordinates use explicit q_SF=sqrt(2) q_ours conversion; no logical scoring.","",
            f"GKP conditional cases: {len(gkp['rows'])}; passing: {sum(r['pass'] for r in gkp['rows'])}.",
            f"Dissipative Gaussian ensemble cases: {len(gaussian['rows'])}; passing: {sum(r['pass'] for r in gaussian['rows'])}.",
            f"Cutoff/expansion refinement pass: {sensitivity_pass}.","",
            "Finite-GKP data are raw filtered ideal zero, with a filtered plus ancilla; no symmetric orthonormalization is assumed.",
            "Dissipative controls use coherent data and a declared vacuum ancilla override in the unchanged FiniteGate engine.",
            "Conditional ensemble density is formed before normalization; paths are not individually normalized then averaged.",
            "Moment uncertainty is path sampling uncertainty; deterministic marginals/refinements receive no MC CI.",
            "See result.json for all passing/failed values and raw NPZ arrays for retained observations.",
            "No result here certifies the full GKP simulator or a published lifetime."]
        (out/"report.md").write_text("\n".join(lines)+"\n")
        save(out/"status.json",dict(status="complete",elapsed_s=result["elapsed_s"],all_registered_checks_pass=result["all_registered_checks_pass"]))
        save(out/"artifact_manifest.json",{str(p.relative_to(out)):sha(p) for p in out.rglob("*")
                                         if p.is_file() and p.name not in ("status.json","artifact_manifest.json","execution.log")})
    except BaseException as exc:
        import traceback
        save(out/"status.json",dict(status="interrupted",error=repr(exc),traceback=traceback.format_exc(),elapsed_s=time.monotonic()-started))
        raise
    finally:signal.setitimer(signal.ITIMER_REAL,0)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest="action",required=True)
    sub.add_parser("prepare");sub.add_parser("run").add_argument("folder",type=Path)
    args=parser.parse_args()
    prepare() if args.action=="prepare" else run(args.folder)
