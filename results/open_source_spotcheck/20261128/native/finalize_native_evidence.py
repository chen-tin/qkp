import hashlib,json,time
from pathlib import Path
import numpy as np
BASE=Path(__file__).resolve().parent
ROOT=Path.cwd()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_text())
final=BASE/'refine_0d6142f7a2d40636';v=load(final/'result.json');plan=load(final/'plan.json');mismatches=[];verified=0
for j in plan['jobs']:
 p=Path(j['raw_path']);verified+=1
 if sha(p)!=j['raw_sha256']:mismatches.append(str(p))
for identity in ['ac71c636ea6a5280','467fb7e3616b4cc7','9238d31fa20529ad','cd5d70b8e57e37ff','b604b3d171aa7dfa']:
 r=BASE/identity
 for rel,h in load(r/'plan.json')['sources'].items():
  verified+=1
  if sha(r/'source_snapshot'/rel)!=h:mismatches.append(str(r/'source_snapshot'/rel))
 for rel,h in load(r/'plan.json')['sources'].items():
  if rel.startswith('quantum/') and sha(ROOT/rel)!=h:mismatches.append('active physics '+rel)
for rel,h in load(final/'artifact_manifest.json').items():
 verified+=1
 if sha(final/rel)!=h:mismatches.append(str(final/rel))
if sha(final/'analysis_source.py')!=plan['source_sha256']:mismatches.append('analysis source snapshot')
if sha(ROOT/'experiments/spotcheck_open_system_native.py')!=plan['native_driver_sha256']:mismatches.append('native helper active source')
if sha(final/'raw/job_0.npz')!=plan['inherited_job0']['raw_sha256']:mismatches.append('inherited raw copy')
coarse=[]
for identity in ['467fb7e3616b4cc7','9238d31fa20529ad','cd5d70b8e57e37ff','b604b3d171aa7dfa']:
 r=BASE/identity;file=r/'result.json'
 if not file.exists():file=r/'partial_results.json'
 coarse.extend(load(file)['rows'])
failed=[dict(key=r['key'],gates=[k for k,p in r['gates'].items() if not p]) for r in coarse if not r['all_job_gates_pass']]
charges=[dict(stage='initial lower-cutoff failedcontrols',seconds=load(BASE/'ac71c636ea6a5280/result.json')['elapsed_s']),dict(stage='higher-cutoff interruptedprocess',seconds=load(BASE/'467fb7e3616b4cc7/status.json')['elapsed_s'])]
for identity in ['9238d31fa20529ad','cd5d70b8e57e37ff','b604b3d171aa7dfa']:
 charges.append(dict(stage=identity,seconds=load(BASE/identity/'resource_guard_receipt.json')['charged_wall_s']))
for identity in ['refine_2820ff82dae3345e','refine_26db838736ee5076']:
 charges.append(dict(stage=identity,seconds=load(BASE/identity/'status.json')['charged_wall_s']))
charges.append(dict(stage='nine final fresh densityrefinements',seconds=load(final/'resource_total.json')['charged_wall_s']))
charges.append(dict(stage='final cutoff summary',seconds=load(final/'summary_execution_receipt.json')['charged_wall_s']))
measured=sum(r['seconds'] for r in charges);allowance=10.
rows=v['rows'];noisy=[r for r in rows if r['monte_carlo_applicable']];ideal=[r for r in rows if not r['monte_carlo_applicable']]
evidence=dict(schema='native_open_system_spotcheck/1',status='complete_after_explicit_numerical_refinement',comparison='actual nativeFiniteGate.evolve and batchedsame-operator MC trajectories vs QuTiP mesolve density; sharedlibrary/operators, not independent externalengine',
 final_run=str(final.relative_to(ROOT)),final_result=str((final/'result.json').relative_to(ROOT)),completed_density_jobs=len(rows),all_registered_final_checks_pass=v['all_registered_checks_pass'],
 zero_new_MCshots=True,reanalysis_new_MCshots=0,final_reused_noisy_MC_trajectories=sum(r['trajectories_reused'] for r in noisy),deterministic_ideal_calls=len(ideal),actual_native_calls_final_dataset=514,batched_same_operator_independent_paths=7680,same_seed_plumbing_repeats_not_added_shots=64,
 physical_scope=dict(hbar=1,rounds=1,data_states=['coherent alpha=.35+.2i','normalized |0>+.6i|2>'],ancilla='finite-energy GKPplus, sigma=.5absolute quadratureunits; not additive readoutSD',coupling=1,gate_duration=.2,data_loss_rate=.1,data_number_dephasing_rate=.03,rates_unit='per declared common arbitrarytimeunit',ancilla_loss_rate=0,ancilla_dephasing_rate=0,classical_displacements='none',cutoffs=[[24,32],[32,40]],seed_namespace=813,training='none'),
 statistics=dict(mc_trace_distance_range=[min(r['trace_distance_mc_vs_density'] for r in noisy),max(r['trace_distance_mc_vs_density'] for r in noisy)],max_mc_frobenius=max(r['frobenius_mc_vs_density'] for r in noisy),max_mc_frobenius_to_99percent_bound_ratio=max(r['frobenius_mc_vs_density']/r['frobenius_99pct_markov_bound'] for r in noisy),max_ode_refinement_frobenius=max(r['ode_refinement_frobenius'] for r in rows),min_candidate_eigenvalue=min(r['reference_min_eigenvalue'] for r in rows),min_finer_eigenvalue=min(r['finer_min_eigenvalue'] for r in rows),max_cutoff_trace_distance=max(r['trace_distance'] for r in v['cutoff_comparisons']),max_analytic_first_moment_difference=max(r['analytic_first_moment_max_difference'] for r in rows)),
 uncertainty='No MC interval for ODE/cutoff/refinement. Pointwise normal MC intervals for linearmeans and conservative per-job99percentFrobeniusMarkov checks only on1024path noisyjobs. IdealN=1arms have no MC uncertainty; legacyzero-widthCI/bound fields notapplicable.',
 prior_coarse_failed_jobs=failed,prior_coarse_failed_job_count=len(failed),all_original_failures_preserved=True,
 original_negative_controls=dict(initial_lowcutoff_run='ac71c636ea6a5280',lower_cutoff_trace_distance_range=[.010777364564693182,.018528502862482442],same_seed_adapter='initial int-versus-list semantics mismatched; spawnedchildfix independently tested',resource_interruption='467fb7e3616b4cc7 stoppedafter7/10 at4GiBRSSwatchdog',failed_analysis_attempts=['2820: zero-collapse ketreturnbeforemetrics/raw','26db: successfuljob0raw+JSON then NumPybool stdoutfailure; data inherited by finalanalysis'],prepared_no_launch='a549supersededpreparedtoinheritjob0ratherthanrepeatdeterministicsolve'),
 charged_resources=dict(measured_stage_wall_s=measured,startup_analysis_allowance_s=allowance,conservative_total_s=measured+allowance,total_budget_s=600,within_budget=measured+allowance<600,ledger=charges,initial_sampled_RSS_guard_failure_bytes=4296507392,rss_cap_bytes=4294967296,successful_continuation_peak_RSS_bytes=max(load(BASE/i/'resource_guard_receipt.json')['sampled_peak_rss_bytes'] for i in ['9238d31fa20529ad','cd5d70b8e57e37ff','b604b3d171aa7dfa']),final_refinement_peak_RSS_bytes=load(final/'resource_total.json')['max_sampled_rss_bytes']),
 integrity=dict(verified_file_count=verified,mismatches=mismatches,input_raw_hashes='frozenfinalplan',source_snapshots='eachrun/source_snapshot oranalysis_source.py',final_artifact_manifest_sha256=sha(final/'artifact_manifest.json')),
 software_tests=dict(passed=5,elapsed_s=.98,command='OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m pytest -q tests/test_spotcheck_open_system_native.py',test_source_sha256=sha(ROOT/'tests/test_spotcheck_open_system_native.py')),
 limitations=['sameQuTiPlibrary/sharedHamiltonian/collapseoperators','single lowenergyextractiononly,notfullGKPdatamemory','endpointboundarychecksnotcontinuous-timecertificate','nohardwarevalidation','reusedMCobservationsnotindependentconfirmation'])
if mismatches:raise RuntimeError(mismatches)
if not evidence['all_registered_final_checks_pass']:raise RuntimeError('finalchecksnotallpass')
(BASE/'native_evidence.json').write_text(json.dumps(evidence,indent=2)+'\n')
lines=['# Native open-system consistency spot check','',evidence['comparison'],'',f"Final reanalysis: **{len(rows)}/10 jobs; all registered checks pass**, using the same8,192 noisy MC paths and2 deterministicidealpaths. No new MC paths were generated during density refinement.",'','| Job | Reusedpaths | Trace distance MC vs refineddensity | Gates |','|---|---:|---:|---|']
for r in rows:lines.append(f"| {r['key']} | {r['trajectories_reused']} | {r['trace_distance_mc_vs_density']:.6g} | {r['all_job_gates_pass']} |")
lines +=['',f"Maximum cutoff trace distance24/32→32/40: {evidence['statistics']['max_cutoff_trace_distance']:.6g} <.002. Maximum densityODE refinement Frobenius: {evidence['statistics']['max_ode_refinement_frobenius']:.6g} <1e-7.",'','Coarse references failed the−1e-8 positivity gate in5/10jobs. Those results and the initial low-cutoff, seed-adapter, memory-watchdog and reporting failures are preserved. The prospectively refinedcandidate references and an additional finerODE comparison pass the unchangedgates. This is numerical reanalysis of retainedobservations, not independent confirmation.','',f"Measured chargedstagewall {measured:.3f}s plus10s conservativeunmeasured startup/analysisallowance = {measured+10:.3f}s <600s. The4GiBRSS interruption remains a negativeinfrastructureoutcome; successful freshprocesses stayedbelowcap.",'',evidence['uncertainty'],'','The data inputs are lowenergy coherent/superpositioncontrols, with a finite-energy GKP ancilla. No logical-fidelity, decoder superiority, fullmemory, infinite-cutoff, or hardwareclaim follows.','',f"Final plan/result/raw data: `{final.relative_to(ROOT)}`. All exactstates/rates/seeds/source/environment/rawhashes are linked from that plan andnative_evidence.json. Root owns thecanonicalRESEARCH_NOTES update."]
(BASE/'report.md').write_text('\n'.join(lines)+'\n')
manifest={str(p.relative_to(ROOT)):sha(p) for p in [BASE/'native_evidence.json',BASE/'report.md',final/'plan.json',final/'artifact_manifest.json',final/'result.json',Path(__file__)]}
(BASE/'evidence_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');print(json.dumps({'allpass':True,'jobs':len(rows),'charged_s':measured+10,'verified_files':verified,'statistics':evidence['statistics']}),flush=True)
