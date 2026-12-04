"""Frozen, auditable local comparison of classical statistical decoders.

Prepare before running; raw observations and every prediction are retained.
See docs/statistical_decoder_benchmark.md for scope and statistical conventions.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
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
from scipy.stats import beta, binomtest, norm

ROOT = Path(__file__).resolve().parents[1]
STUDY = "statistical_decoders"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def plain(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, Path):
        return str(x)
    if isinstance(x, dict):
        return {str(k): plain(v) for k, v in x.items()}
    if isinstance(x, (tuple, list)):
        return [plain(v) for v in x]
    return x


def write_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(plain(value), indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def now():
    return datetime.now(timezone.utc).isoformat()


def config(profile="local"):
    from simulator.noise import L
    base = dict(sigma_q=.20 * L, sigma_m=.05 * L, rho=.90)
    def sp(family, **kw):
        return dict(base, family=family, **kw)
    scenarios = {
        "nominal": sp("stationary"),
        "white": dict(sp("stationary"), rho=0.),
        "readout": dict(sp("stationary"), sigma_m=.10 * L),
        "sigma_step": sp("step", target="sigma_q", before=.12*L, after=.32*L),
        "rho_step": sp("step", target="rho", before=.95, after=.20),
        "sinusoid": sp("sinusoid", target="sigma_q", amp=.5, period=60., phase="random"),
        "telegraph": sp("telegraph", target="sigma_q", levels=[.12*L,.32*L], p_switch=.04),
        "burst": sp("burst", kick=.50*L, duration=1),
    }
    training = [
        (.5, dict(family="stationary", sigma_q=[.12*L,.30*L],
                  sigma_m=[.03*L,.10*L], rho=[.1,.97])),
        (.25, sp("step", target="sigma_q", before=.14*L, after=.28*L)),
        (.25, sp("telegraph", target="sigma_q", levels=[.14*L,.28*L], p_switch=.025)),
    ]
    smoke = profile == "smoke"
    return dict(study=STUDY, profile=profile, rounds=12 if smoke else 100,
                trials=32 if smoke else 2048, train_trials=96 if smoke else 2048,
                validation_trials=32 if smoke else 512,
                adaptive_train_trials=32 if smoke else 512,
                seeds=[0] if smoke else [0,1,2], seed_entropy=20261128,
                seed_namespace=704, split_keys=dict(train=0, validation=1, evaluation=2),
                scenarios={k:v for k,v in scenarios.items() if not smoke or k in ("nominal","sigma_step")},
                training_mixture=training, n_x=32 if smoke else 64,
                refine_n_x=48 if smoke else 96,
                refine_trials=16 if smoke else 256,
                particle_refine_trials=8 if smoke else 128,
                particle_count=128 if smoke else 512, block=32,
                logistic=dict(window=8, l2=.001, max_train_rows=2000 if smoke else 80000,
                              max_iter=120),
                wall_budget_s=180 if smoke else 1800,
                assumptions=dict(units="q units; L=sqrt(pi), hbar=1", quadratures="scalar q",
                                 measurement="independent additive Gaussian",
                                 increment="Gaussian AR(1), stationary initialization; schedule rescaling",
                                 evaluation="exploratory fresh streams; common physical noise per scenario"))


def prepare(profile):
    cfg = config(profile)
    sources = sorted(set([p for folder in ("simulator", "decoders")
                          for p in (ROOT/folder).rglob("*.py")]
                         + [Path(__file__).resolve(), ROOT/"docs/statistical_decoder_benchmark.md"]))
    hashes = {str(p.relative_to(ROOT)): digest(p) for p in sources}
    identity = hashlib.sha256(json.dumps(dict(config=cfg, sources=hashes),
                                         sort_keys=True).encode()).hexdigest()[:16]
    run = ROOT/"results"/STUDY/profile/identity
    run.mkdir(parents=True, exist_ok=False)
    write_json(run/"config.json", cfg)
    write_json(run/"source_manifest.json", hashes)
    for rel in hashes:
        dest = run/"source_snapshot"/rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT/rel, dest)
    shutil.copy2(ROOT/"docs/statistical_decoder_benchmark.md", run/"protocol.md")
    write_json(run/"environment.json", dict(
        python=sys.version, platform=platform.platform(), executable=sys.executable,
        packages={k:importlib.metadata.version(k) for k in ("numpy","scipy","torch","matplotlib","threadpoolctl")},
        device="CPU", math_threads=1,
        git_head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
        git_status=subprocess.check_output(["git","status","--short"],cwd=ROOT,text=True),
        command=" ".join(sys.argv)))
    write_json(run/"status.json",dict(status="prepared",run_id=identity,created_at=now(),
                                     config_sha256=digest(run/"config.json")))
    print(run, flush=True)
    return run


def rng(cfg, split, seed, case=0):
    return np.random.default_rng(np.random.SeedSequence(cfg["seed_entropy"], spawn_key=(
        cfg["seed_namespace"],cfg["split_keys"][split],seed,case)))


def dataset(cfg, split, seed, spec=None, case=0):
    from simulator import nonstationary as ns
    from simulator.fast import syndromes_and_nl
    n = cfg[{"train":"train_trials","validation":"validation_trials","evaluation":"trials"}[split]]
    r = rng(cfg, split, seed, case)
    if spec is None:
        d, nu, schedule, family = ns.sample_mixture(cfg["training_mixture"],r,n,cfg["rounds"])
    else:
        d, nu, schedule = ns.sample(spec,r,n,cfg["rounds"])
        family = np.full(n,-1)
    s,K = syndromes_and_nl(d,nu)
    arrays = dict(d=d,nu=nu,syndromes=s,labels=K,family=family,
                  **{k:getattr(schedule,k) for k in ("sigma_q","sigma_m","rho","kick","tau")})
    return arrays,schedule


def wilson(errors, n, alpha=.05):
    z=norm.ppf(1-alpha/2); p=errors/n; den=1+z*z/n
    center=(p+z*z/(2*n))/den
    width=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return [float(max(0,center-width)),float(min(1,center+width))]


def exact_interval(k,n,alpha):
    return [0. if k==0 else float(beta.ppf(alpha/2,k,n-k+1)),
            1. if k==n else float(beta.ppf(1-alpha/2,k+1,n-k))]


def paired(a,b):
    a,b=np.asarray(a,bool),np.asarray(b,bool)
    if a.shape != b.shape or a.ndim != 1 or not len(a):
        raise ValueError("nonempty paired episode vectors required")
    n=len(a); worse=int(np.sum(a & ~b)); better=int(np.sum(~a & b))
    lo1,hi1=exact_interval(worse,n,.025)
    lo2,hi2=exact_interval(better,n,.025)
    return dict(difference=float(a.mean()-b.mean()),ci95=[lo1-hi2,hi1-lo2],
                worse=worse,better=better,
                exact_mcnemar_p=1. if worse+better==0 else float(binomtest(worse,worse+better,.5).pvalue),
                interval="Bonferroni simultaneous marginal Clopper-Pearson discordance intervals")


def holm(rows,family_size=None):
    ordered=sorted(rows,key=lambda r:r["paired_vs_nominal"]["exact_mcnemar_p"])
    family_size=len(ordered) if family_size is None else family_size
    if family_size<len(ordered):
        raise ValueError("registered family smaller than observed rows")
    prev=0.
    for i,row in enumerate(ordered):
        prev=max(prev,min(1.,(family_size-i)*row["paired_vs_nominal"]["exact_mcnemar_p"]))
        row["paired_vs_nominal"]["holm_p"]=prev


def checkpoint_state(obj):
    # Portable learned numeric state. Physical filter caches are regenerated
    # from the retained raw data; never pickle executable estimator objects.
    state={}
    for k,v in vars(obj).items():
        if isinstance(v,(str,int,float,bool,type(None),np.ndarray,np.generic,list,tuple,dict)):
            try:
                json.dumps(plain(v),allow_nan=False)
            except (TypeError,ValueError):
                continue
            state[k]=v
    return state


def run_benchmark(run):
    import torch
    from decoders.statistical_regression import CircularLogisticDecoder
    from decoders.statistical_adaptive import (extract_expert_cache,LearnedMarkovDecoder,
        DiscountedLikelihoodDecoder,ChangePointDecoder)
    from decoders.statistical_mixture import FixedGaussianSumDecoder
    from decoders.statistical_particle import ParticleParityDecoder
    from decoders.fast import FastGridDecoder,FastOracle,run as run_fast
    from simulator.noise import L

    run=Path(run).resolve(); cfg=json.loads((run/"config.json").read_text())
    status=json.loads((run/"status.json").read_text())
    if status["status"] != "prepared":
        raise RuntimeError("run directory must be fresh and prepared; completed evidence is immutable")
    for rel,h in json.loads((run/"source_manifest.json").read_text()).items():
        if digest(ROOT/rel)!=h or digest(run/"source_snapshot"/rel)!=h:
            raise RuntimeError(f"source changed after registration: {rel}")
    torch.set_num_threads(1)
    started=time.monotonic(); rows=[]; failures=[]; cells=[]; models=[]
    for name in ("raw","predictions","checkpoints","sensitivity"):
        (run/name).mkdir()
    def progress(stage):
        write_json(run/"status.json",dict(status="running",stage=stage,started_at=start_iso,
                   updated_at=now(),elapsed_s=time.monotonic()-started,completed_cells=cells,
                   failures=failures,config_sha256=digest(run/"config.json")))
        print(stage,flush=True)
        if time.monotonic()-started>cfg["wall_budget_s"]:
            raise TimeoutError("registered wall budget reached at stage boundary")
    def timed(fn):
        t=time.perf_counter(); value=fn(); return value,time.perf_counter()-t
    start_iso=now()
    def cache(s,n_x=None):
        return extract_expert_cache(s,n_x=n_x or cfg["n_x"],block=cfg["block"],device="cpu")
    def add(case,name,seed,errors,seconds,reference,p=None,diagnostics=None):
        errors=np.asarray(errors,dtype=bool)
        if errors.shape!=(cfg["trials"],cfg["rounds"]):
            raise ValueError("wrong error shape")
        key=f"{case}__{name}__s{seed}"
        arrays=dict(errors=errors)
        if p is not None:
            p=np.asarray(p)
            if p.shape!=errors.shape or not np.isfinite(p).all() or np.any((p< -1e-6)|(p>1+1e-6)):
                raise FloatingPointError("invalid posterior probabilities")
            arrays["probabilities"]=p.astype(np.float64)
        np.savez_compressed(run/"predictions"/(key+".npz"),**arrays)
        count=int(errors[:,-1].sum())
        row=dict(scenario=case,method=name,seed=seed,trials=len(errors),rounds=errors.shape[1],
                 errors=count,P_L=count/len(errors),ci95=wilson(count,len(errors)),
                 curve=errors.mean(axis=0),time_mean_error=float(errors.mean()),
                 inference_s=seconds,paired_vs_nominal=paired(errors[:,-1],reference[:,-1]),
                 diagnostics=diagnostics or {},prediction_file=f"predictions/{key}.npz")
        rows.append(row); cells.append(key)
        write_json(run/"partial_results.json",dict(rows=rows,failures=failures))
    try:
        for seed in cfg["seeds"]:
            progress(f"training seed {seed}: observations")
            train,_=dataset(cfg,"train",seed); val,_=dataset(cfg,"validation",seed)
            np.savez_compressed(run/"raw"/f"train_s{seed}.npz",**train)
            np.savez_compressed(run/"raw"/f"validation_s{seed}.npz",**val)
            bundle=dict(seed=seed,regression={})
            for target in ("parity","jump"):
                progress(f"training seed {seed}: logistic {target}")
                model=CircularLogisticDecoder(seed=seed,target=target,**cfg["logistic"])
                _,secs=timed(lambda:model.fit(train["syndromes"],train["labels"]))
                vp=model.predict_proba(val["syndromes"])
                model.save(run/"checkpoints"/f"logistic_{target}_s{seed}.npz")
                write_json(run/"checkpoints"/f"logistic_{target}_s{seed}.json",
                    dict(config=model.config(),fit=model.fit_info_,fit_s=secs,
                         validation_P_L=float(((vp>.5)^val["labels"])[:,-1].mean()),
                         validation_used_for_selection=False))
                bundle["regression"][target]=model
            progress(f"training seed {seed}: physical expert emissions")
            tc,secs=timed(lambda:cache(train["syndromes"][:cfg["adaptive_train_trials"]]))
            vc,vsecs=timed(lambda:cache(val["syndromes"]))
            np.savez_compressed(run/"raw"/f"expert_train_s{seed}.npz",
                log_emissions=tc.log_emissions,probabilities=tc.probabilities)
            write_json(run/"checkpoints"/f"expert_s{seed}.json",
                dict(models=tc.models,training_diagnostics=tc.diagnostics,
                     validation_diagnostics=vc.diagnostics,extraction_s=secs,
                     validation_extraction_s=vsecs,training_episodes=cfg["adaptive_train_trials"]))
            bundle["adaptive"]={}
            for name,cls in (("learned_markov",LearnedMarkovDecoder),
                             ("discounted_likelihood",DiscountedLikelihoodDecoder),
                             ("change_point",ChangePointDecoder)):
                progress(f"training seed {seed}: {name}")
                model=cls(n_x=cfg["n_x"],block=cfg["block"])
                model.fit_cache(tc)
                # Calibration API, if provided, receives validation only.
                if hasattr(model,"calibrate_cache"):
                    model.calibrate_cache(vc)
                bundle["adaptive"][name]=model
                write_json(run/"checkpoints"/f"{name}_s{seed}.json",model.to_dict())
            models.append(bundle)
            del train,val,tc,vc
        for case_index,(case,spec) in enumerate(cfg["scenarios"].items()):
            progress(f"{case}: evaluation observations")
            data,schedule=dataset(cfg,"evaluation",0,spec,case_index)
            np.savez_compressed(run/"raw"/(case+".npz"),**data)
            s,K=data["syndromes"],data["labels"]
            experts,expert_s=timed(lambda:cache(s))
            write_json(run/"raw"/f"{case}_expert_diagnostics.json",experts.diagnostics)
            np.savez_compressed(run/"raw"/f"{case}_experts.npz",
                log_emissions=experts.log_emissions,probabilities=experts.probabilities)
            nominal_idx=next(i for i,m in enumerate(experts.models)
                             if np.isclose(m["sigma_q"],.20*L) and np.isclose(m["rho"],.9))
            solo,nominal_s=timed(lambda:extract_expert_cache(s,
                models=[experts.models[nominal_idx]],n_x=cfg["n_x"],block=cfg["block"],device="cpu"))
            pnom=solo.probabilities[:,:,0]
            reference=K^(pnom>.5)
            add(case,"nearest_lattice",-1,K,0.,reference)
            add(case,"nominal_bayes",-1,reference,nominal_s,reference,pnom,
                dict(shared_six_expert_extraction_s=expert_s,n_x=cfg["n_x"],
                     standalone_extraction_s=nominal_s,
                     bank_vs_solo_max_probability_difference=float(np.max(abs(
                         pnom-experts.probabilities[:,:,nominal_idx])))))
            # Each arm saves failure independently; no missing method silently
            # disappears from the denominator or completion table.
            jobs=[]
            for bundle in models:
                seed=bundle["seed"]
                for target,model in bundle["regression"].items():
                    jobs.append((f"logistic_{target}",seed,lambda m=model:m.predict_proba(s),model))
                for name,model in bundle["adaptive"].items():
                    jobs.append((name,seed,lambda m=model:m.predict_from_cache(experts),model))
            fixed=DiscountedLikelihoodDecoder()
            # Fixed model averaging uses forward weights with no forgetting;
            # an explicit implementation avoids hidden constructor defaults.
            from scipy.special import softmax
            def model_average():
                w=softmax(np.cumsum(experts.log_emissions,axis=1),axis=2)
                return np.sum(w*experts.probabilities,axis=2)
            jobs.append(("model_average",-1,model_average,fixed))
            for robust in (False,True):
                kw=dict(max_components=12)
                if robust:
                    kw.update(outlier_probability=.05,outlier_scale=4.)
                model=FixedGaussianSumDecoder(**kw)
                jobs.append(("gaussian_sum_robust" if robust else "gaussian_sum",-1,
                             lambda m=model:m.predict_proba(s),model))
            for seed in cfg["seeds"]:
                model=ParticleParityDecoder(particles=cfg["particle_count"],seed=seed,block=32)
                jobs.append(("particle",seed,lambda m=model:m.predict_proba(s),model))
            for name,seed,fn,model in jobs:
                progress(f"{case}: {name} seed {seed}")
                try:
                    p,secs=timed(fn)
                    diag=getattr(model,"diagnostics_",getattr(model,"last_diagnostics_",{}))
                    if name in ("learned_markov","discounted_likelihood","change_point","model_average"):
                        diag=dict(diag,shared_expert_extraction_s=expert_s,aggregation_s=secs,
                                  end_to_end_inference_s=secs+expert_s)
                        secs+=expert_s
                    add(case,name,seed,K^(p>.5),secs,reference,p,diag)
                except Exception as exc:
                    failures.append(dict(scenario=case,method=name,seed=seed,error=repr(exc),
                                         traceback=traceback.format_exc()))
            for name,decoder in (("joint_imm",FastGridDecoder(experts.models,n_x=cfg["n_x"],
                                         joint=True,hazard=.01,device=torch.device("cpu"))),
                                 ("schedule_oracle",FastOracle(n_x=cfg["n_x"],device=torch.device("cpu")))):
                progress(f"{case}: {name}")
                try:
                    rec,secs=timed(lambda:run_fast(decoder,data["d"],data["nu"],
                                                  schedule=schedule,block=cfg["block"]))
                    add(case,name,-1,rec,secs,reference,diagnostics=dict(
                        resets=getattr(decoder,"resets",0),n_x=cfg["n_x"],
                        privileged_schedule=name=="schedule_oracle"))
                except Exception as exc:
                    failures.append(dict(scenario=case,method=name,error=repr(exc)))
            progress(f"{case}: numerical sensitivity")
            nref=min(cfg["refine_trials"],len(s)); sensitivities={}
            # Resolution checks use common first episodes and are diagnostics,
            # not confidence intervals on deterministic numerical error.
            high,secs=timed(lambda:cache(s[:nref],cfg["refine_n_x"]))
            highsolo=extract_expert_cache(s[:nref],models=[experts.models[nominal_idx]],
                n_x=cfg["refine_n_x"],block=cfg["block"],device="cpu")
            hp=highsolo.probabilities[:,:,0]
            sensitivities["nominal_grid"]=sensitivity(pnom[:nref],hp)
            sensitivities["nominal_grid"]["refinement_s"]=secs
            for bundle in models:
                for name,model in bundle["adaptive"].items():
                    f=run/"predictions"/f"{case}__{name}__s{bundle['seed']}.npz"
                    if f.exists():
                        hp=model.predict_from_cache(high)
                        sensitivities[f"{name}_s{bundle['seed']}"]=sensitivity(
                            np.load(f)["probabilities"][:nref],hp)
            f=run/"predictions"/f"{case}__model_average__s-1.npz"
            if f.exists():
                hp=np.sum(softmax(np.cumsum(high.log_emissions,axis=1),axis=2)*high.probabilities,axis=2)
                sensitivities["model_average"]=sensitivity(np.load(f)["probabilities"][:nref],hp)
            oracle=FastOracle(n_x=cfg["refine_n_x"],device=torch.device("cpu"))
            hr=run_fast(oracle,data["d"][:nref],data["nu"][:nref],
                        schedule=schedule.slice(0,nref),block=cfg["block"])
            op=run/"predictions"/f"{case}__schedule_oracle__s-1.npz"
            if op.exists():
                low=np.load(op)["errors"][:nref]
                sensitivities["oracle_grid"]=dict(episodes=nref,
                    terminal_disagreements=int(np.sum(low[:,-1]!=hr[:,-1])),
                    all_round_disagreement_fraction=float(np.mean(low!=hr)))
            for name,kwargs in (("gaussian_sum",{}),("gaussian_sum_robust",dict(
                    outlier_probability=.05,outlier_scale=4.))):
                f=run/"predictions"/f"{case}__{name}__s-1.npz"
                if f.exists():
                    hp=FixedGaussianSumDecoder(max_components=24,**kwargs).predict_proba(s[:nref])
                    sensitivities[name]=sensitivity(np.load(f)["probabilities"][:nref],hp)
            pn=min(cfg["particle_refine_trials"],len(s))
            hp=ParticleParityDecoder(particles=2048,seed=0).predict_proba(s[:pn])
            f=run/"predictions"/f"{case}__particle__s0.npz"
            if f.exists():
                sensitivities["particle"]=sensitivity(np.load(f)["probabilities"][:pn],hp)
            write_json(run/"sensitivity"/(case+".json"),sensitivities)
            np.savez_compressed(run/"sensitivity"/(case+"_grid.npz"),
                                nominal_probabilities=high.probabilities,oracle_errors=hr)
            del data,schedule,experts,high
        registered_comparisons=len(cfg["scenarios"])*(7+6*len(cfg["seeds"]))
        holm(rows,registered_comparisons)
        result=dict(status="complete_with_failures" if failures else "complete",
                    config=cfg,rows=rows,failures=failures,elapsed_s=time.monotonic()-started,
                    finished_at=now(),registered_comparisons=registered_comparisons,
                    sampling_intervals="pointwise 95%; seed spread separate",
                    claims="bounded exploratory scalar Gaussian-displacement study")
        write_json(run/"results.json",result)
        make_report(run,result)
        artifacts={str(p.relative_to(run)):digest(p) for p in run.rglob("*")
                   if p.is_file() and p.name not in ("artifact_manifest.json","status.json")}
        write_json(run/"artifact_manifest.json",artifacts)
        write_json(run/"status.json",dict(status=result["status"],finished_at=now(),
                   elapsed_s=result["elapsed_s"],completed_cells=cells,failures=failures,
                   results_sha256=digest(run/"results.json")))
    except BaseException as exc:
        write_json(run/"partial_results.json",dict(rows=rows,failures=failures))
        write_json(run/"status.json",dict(status="interrupted",error=repr(exc),
            traceback=traceback.format_exc(),updated_at=now(),elapsed_s=time.monotonic()-started,
            completed_cells=cells,failures=failures))
        raise


def sensitivity(low,high):
    delta=np.asarray(high)-np.asarray(low)
    return dict(episodes=len(low),mean_absolute_probability_change=float(np.mean(abs(delta))),
                max_absolute_probability_change=float(np.max(abs(delta))),
                terminal_decision_disagreements=int(np.sum((low[:,-1]>.5)!=(high[:,-1]>.5))),
                all_round_disagreement_fraction=float(np.mean((low>.5)!=(high>.5))))


def make_report(run,result):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows=result["rows"]; cases=list(result["config"]["scenarios"])
    methods=list(dict.fromkeys(r["method"] for r in rows))
    lines=["# Statistical decoder comparison", "", 
           "Bounded exploratory classical q-displacement study. Lower P_L is better.",
           "Seed means below share evaluation episodes; they are not additional shots.","",
           "| Method | " + " | ".join(cases)+" |", "|---|"+"---|"*len(cases)]
    fig,ax=plt.subplots(figsize=(12,6))
    for method in methods:
        vals=[]; cells=[]
        for case in cases:
            group=[r for r in rows if r["method"]==method and r["scenario"]==case]
            if not group:
                vals.append(np.nan);cells.append("FAILED");continue
            p=[r["P_L"] for r in group];vals.append(np.mean(p))
            cells.append(f"{np.mean(p):.4f}"+(f" [{min(p):.4f}–{max(p):.4f}]" if len(p)>1 else ""))
        lines.append("| "+method+" | "+" | ".join(cells)+" |")
        ax.plot(range(len(cases)),vals,marker="o",markersize=3,label=method,alpha=.8)
    ax.set_xticks(range(len(cases)),cases,rotation=25,ha="right")
    ax.set_ylabel(f"P_L({result['config']['rounds']}), seed mean where applicable")
    ax.set_ylim(-.005,.60);ax.grid(alpha=.2)
    ax.legend(fontsize=7,ncol=2,loc="upper left",bbox_to_anchor=(1.01,1))
    fig.tight_layout();fig.savefig(run/"comparison.png",dpi=170);plt.close(fig)
    lines += ["", "Individual counts, Wilson intervals, paired intervals, Holm-adjusted tests and timings are in results.json.",
              "Numerical resolution/pruning/particle sensitivity is separate in sensitivity/*.json.",
              f"Failures: {len(result['failures'])}. Runtime: {result['elapsed_s']:.1f} s.",
              "", "This does not validate finite-energy dynamics or hardware. Learned switching mixes expert scores,",
              "not their physical posteriors; discounted likelihood is not a fitted GARCH process.",
              "Readout contamination is a distinct likelihood assumption from displacement bursts.",
              "A frozen protocol, source/environment records, raw arrays and prediction files accompany this report."]
    (run/"report.md").write_text("\n".join(lines)+"\n")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    action=parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--prepare",action="store_true")
    action.add_argument("--run",type=Path)
    parser.add_argument("--profile",choices=("smoke","local"),default="local")
    args=parser.parse_args()
    if args.prepare:
        prepare(args.profile)
    else:
        from threadpoolctl import threadpool_limits,threadpool_info
        with threadpool_limits(limits=1):
            write_json(args.run/"runtime_environment.json",dict(command=sys.argv,
                threadpools=threadpool_info(),started_at=now(),
                environment={k:os.environ.get(k) for k in (
                    "QKP_FUSED","OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","VECLIB_MAXIMUM_THREADS")}))
            budget=json.loads((args.run/"config.json").read_text())["wall_budget_s"]
            def deadline(signum,frame):
                raise TimeoutError("registered wall budget expired")
            previous=signal.signal(signal.SIGALRM,deadline)
            signal.setitimer(signal.ITIMER_REAL,budget)
            try:
                run_benchmark(args.run)
            finally:
                signal.setitimer(signal.ITIMER_REAL,0)
                signal.signal(signal.SIGALRM,previous)


if __name__=="__main__":
    main()
