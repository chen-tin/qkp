"""Prospective deterministic reference refinement using retained MC observations."""
import argparse,dataclasses,hashlib,json,math,platform,sys,time
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
import numpy as np
import qutip as qt
from scipy.integrate import trapezoid
from quantum.finite_gate import FiniteGate
from quantum.quality import Physics
from experiments.spotcheck_open_system_native import conditional_density,trace_distance,analytic_first_moments,write,sha
BASE=Path(__file__).resolve().parent
ROOT=Path.cwd()

def prepare():
 source_runs=['467fb7e3616b4cc7','9238d31fa20529ad','cd5d70b8e57e37ff','b604b3d171aa7dfa'];jobs=[]
 for identity in source_runs:
  run=BASE/identity
  file=run/'result.json'
  if not file.exists():file=run/'partial_results.json'
  value=json.loads(file.read_text());cfg=json.loads((run/'plan.json').read_text())['config']
  for row in value['rows']:
   path=run/row['raw_path'];jobs.append(dict(source_run=identity,row=row,config=cfg,raw_path=str(path),raw_sha256=sha(path)))
 if len(jobs)!=10 or len({r['row']['key'] for r in jobs})!=10:raise RuntimeError('expected ten unique inherited jobs')
 plan=dict(question='Resolve coarse density positivity with prospectively tighter reference; reuse MC paths, no new shots',jobs=jobs,
  prior_analysis_attempts=['refine_2820ff82dae3345e: zero-collapse ket/density pre-metric failure','refine_26db838736ee5076: one saved refinement then stdout serialization failure'],candidate='retained prospectively computed refined_reference_density, atol1e-12/rtol1e-11',
  new_finer_atol=1e-13,new_finer_rtol=1e-12,thresholds='unchanged from original source plan',
  scientific_global_wall_cap_s=350,per_job_cap_s=45,rss_cap_bytes=4294967296,
  source_sha256=sha(Path(__file__)),native_driver_sha256=sha(ROOT/'experiments/spotcheck_open_system_native.py'),
  inherited_job0=dict(source_run='refine_26db838736ee5076',raw_sha256=sha(BASE/'refine_26db838736ee5076/raw/job_0.npz'),json_sha256=sha(BASE/'refine_26db838736ee5076/job_0.json'),reporting_changes='ideal MC bound marked N/A; deterministic1e-7agreement checked, no new solve'),source_provenance='same QuTiP+physics shared-source consistency; not external independent solver',
  deterministic_interval_correction='Ideal paths have no MC uncertainty; ignore legacy zero-width MC CI fields on ideal jobs.')
 identity='refine_'+hashlib.sha256(json.dumps(plan,sort_keys=True).encode()).hexdigest()[:16]
 out=BASE/identity;out.mkdir(exist_ok=False);(out/'raw').mkdir()
 write(out/'plan.json',plan);write(out/'status.json',dict(status='prepared',run_id=identity));
 import shutil
 shutil.copy2(__file__,out/'analysis_source.py')
 inherited=json.loads((BASE/'refine_26db838736ee5076/job_0.json').read_text());inherited.update(frobenius_99pct_markov_bound=None,monte_carlo_applicable=False,not_applicable_gates=['trajectory_density_conservative_mc_bound']);inherited['gates'].pop('trajectory_density_conservative_mc_bound');inherited['gates']['ideal_state_deterministic_agreement']=inherited['frobenius_mc_vs_density']<1e-7;inherited['all_job_gates_pass']=all(inherited['gates'].values());write(out/'job_0.json',inherited);shutil.copy2(BASE/'refine_26db838736ee5076/raw/job_0.npz',out/'raw/job_0.npz');print('reporting_preflight',inherited['key'],inherited['all_job_gates_pass'],flush=True)
 write(out/'environment.json',dict(python=sys.version,platform=platform.platform(),qutip=qt.__version__,numpy=np.__version__,device='CPU'))
 print(out,flush=True)

def job(folder,index):
 folder=Path(folder);plan=json.loads((folder/'plan.json').read_text());j=plan['jobs'][index];row=j['row'];cfg=j['config'];nd,na=row['cutoffs']
 if sha(Path(j['raw_path']))!=j['raw_sha256']:raise RuntimeError('raw changed')
 if sha(Path(__file__))!=plan['source_sha256']:raise RuntimeError('analysis source changed')
 from threadpoolctl import threadpool_limits
 start=time.monotonic()
 with threadpool_limits(limits=1):
  fields={f.name for f in dataclasses.fields(Physics)}
  phy=Physics(**{k:v for k,v in row['physical_parameters'].items() if k in fields})
  gate=FiniteGate(nd,cfg['resource_sigma_absolute'],phy)
  with np.load(j['raw_path']) as z:
   candidate=z['refined_reference_density'];emp=z['empirical_density'];initial=qt.Qobj(z['initial_ket'][:,None],dims=[[nd,na],[1,1]]);samples=z['observable_samples'];
  finer=qt.mesolve(gate.hamiltonians[row['case']['axis']],qt.ket2dm(initial),[0.,1.],gate.collapse,options=dict(atol=plan['new_finer_atol'],rtol=plan['new_finer_rtol'],nsteps=100000,store_states=False,store_final_state=True,progress_bar='')).final_state.full()
  pure=initial
  ops,analytic=analytic_first_moments(pure,nd,na,row['case']['axis'],cfg,row['case']['noise'])
  ops +=[qt.tensor(qt.num(nd),qt.qeye(na)),qt.tensor(qt.qeye(nd),qt.num(na))]
  means=samples.mean(axis=0);targets=np.array([np.trace(candidate@o.full()).real for o in ops]);N=row['trajectories']
  se=samples.std(axis=0,ddof=1)/math.sqrt(N) if N>1 else np.zeros(6)
  eig=np.linalg.eigvalsh(candidate);finer_min=float(np.linalg.eigvalsh(finer).min());pop=candidate.diagonal().real.reshape(nd,na)
  frob=float(np.linalg.norm(emp-candidate));purity=float(np.trace(candidate@candidate).real);bound=math.sqrt(max(0.,1-purity)/(N*.01))+1e-6
  grid=np.linspace(-10,10,801);conditional=conditional_density(candidate,nd,na,row['case']['axis'],grid);density=np.trace(conditional,axis1=1,axis2=2).real
  odec=float(np.linalg.norm(finer-candidate));edge_data=float(pop[-max(2,nd//10):].sum());edge_anc=float(pop[:,-max(2,na//10):].sum())
  gates=dict(trajectory_norm=row['gates']['trajectory_norm'],reference_trace=bool(abs(np.trace(candidate)-1)<1e-8),reference_positive=bool(eig.min()>-1e-8),finer_reference_positive=bool(finer_min>-1e-8),endpoint_boundary=max(edge_data,edge_anc)<.001,ode_refinement=odec<1e-7,homodyne_mass=abs(trapezoid(density,grid)-1)<.0001,trajectory_density_conservative_mc_bound=frob<=bound if N>1 else frob<1e-7,linear_means=bool(np.all(abs(means-targets)<=5*se+1e-6)),analytic_first_moments=bool(np.max(abs(targets[:4]-analytic))<3e-4),native_batch_same_seed=row['gates']['native_batch_same_seed'])
  if N==1:gates.pop('trajectory_density_conservative_mc_bound');gates['ideal_state_deterministic_agreement']=frob<1e-7
  outcome=dict(not_applicable_gates=['trajectory_density_conservative_mc_bound'] if N==1 else [],key=row['key'],source_run=j['source_run'],cutoffs=[nd,na],case=row['case'],trajectories_reused=N,new_trajectories=0,reference_min_eigenvalue=float(eig.min()),finer_min_eigenvalue=finer_min,reference_trace=float(np.trace(candidate).real),endpoint_data_boundary=edge_data,endpoint_ancilla_boundary=edge_anc,ode_refinement_frobenius=odec,trace_distance_mc_vs_density=trace_distance(emp,candidate),frobenius_mc_vs_density=frob,frobenius_99pct_markov_bound=bound if N>1 else None,monte_carlo_applicable=N>1,mean_reference=targets,mean_empirical=means,mean_mc_se=se if N>1 else None,mean_ci95=np.stack([means-1.96*se,means+1.96*se],axis=1) if N>1 else None,analytic_first_moment_max_difference=float(np.max(abs(targets[:4]-analytic))),gates=gates,all_job_gates_pass=all(gates.values()),elapsed_s=time.monotonic()-start)
  np.savez_compressed(folder/'raw'/f'job_{index}.npz',reference_density=candidate,finer_density=finer,outcome_grid=grid,reference_outcome_density=density)
  write(folder/f'job_{index}.json',outcome);print(row['key'],outcome['all_job_gates_pass'],outcome['elapsed_s'],flush=True)

def summarize(folder):
 folder=Path(folder);plan=json.loads((folder/'plan.json').read_text());rows=[json.loads((folder/f'job_{i}.json').read_text()) for i in range(10)];cutoffs=[]
 for ci in range(5):
  lo=next((i,r) for i,r in enumerate(rows) if r['cutoffs']==[24,32] and r['case']['state']==plan['jobs'][ci]['row']['case']['state'] and r['case']['axis']==plan['jobs'][ci]['row']['case']['axis'] and r['case']['noise']==plan['jobs'][ci]['row']['case']['noise']);base=lo[1]
  hi=next((i,r) for i,r in enumerate(rows) if r['cutoffs']==[32,40] and all(r['case'][k]==base['case'][k] for k in ['state','axis','noise']))
  with np.load(folder/'raw'/f'job_{lo[0]}.npz') as z:a=z['reference_density']
  with np.load(folder/'raw'/f'job_{hi[0]}.npz') as z:b=z['reference_density']
  embed=np.zeros((32,40,32,40),complex);embed[:24,:32,:24,:32]=a.reshape(24,32,24,32);dist=trace_distance(embed.reshape(1280,1280),b)
  cutoffs.append(dict(case=base['case'],trace_distance=dist,pass_gate=dist<.002))
 result=dict(status='complete',rows=rows,cutoff_comparisons=cutoffs,new_trajectories=0,all_registered_checks_pass=all(r['all_job_gates_pass'] for r in rows) and all(c['pass_gate'] for c in cutoffs),scope=plan['source_provenance'])
 write(folder/'result.json',result);write(folder/'status.json',dict(status='complete',jobs=10,all_registered_checks_pass=result['all_registered_checks_pass']))
 write(folder/'artifact_manifest.json',{str(p.relative_to(folder)):sha(p) for p in folder.rglob('*') if p.is_file() and p.name not in ['artifact_manifest.json','status.json']})
 print(json.dumps({'jobs':10,'all_checks_pass':result['all_registered_checks_pass'],'cutoffs':cutoffs}),flush=True)

p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group(required=True);g.add_argument('--prepare',action='store_true');g.add_argument('--run-job',type=Path);g.add_argument('--summarize',type=Path);p.add_argument('--job',type=int);a=p.parse_args()
if a.prepare:prepare()
elif a.run_job:job(a.run_job,a.job)
else:summarize(a.summarize)
