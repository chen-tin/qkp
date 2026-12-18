"""Phase 1 qualification for the LLM-RL reward (docs/llm_rl_decoder_experiment.md).

Registered rules, applied mechanically to the saved observations:
  1. headroom at N=4096: Bayes-minus-NL cycle-8 fidelity, 95% CI low > 0.02 => trainable;
     go if >= 4 of 10 training conditions are trainable
  2. training cutoff: smallest N < 4096 with gates passing through cycle 8 at N and 4096 and
     F8(N) - F8(4096) within +/-0.01 (95% CI) for every trainable condition and both decoders
  3. cost: wall seconds per simulate call per cutoff (projection is done at Phase 2)

  python -m experiments.llm_env_qualification            # registered run
  python -m experiments.llm_env_qualification --smoke    # infrastructure check only
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import platform
import resource
import sys
import time

for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_key, '1')

import numpy as np

from experiments.qutip_reference import estimate, save, sha

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ['S1', 'S2', 'S3', 'S4', 'S5', 'S6', 'N1', 'N2', 'N3', 'N4']
DECODERS = ['nearest', 'bayes']
HEADROOM, MARGIN, MIN_TRAINABLE, REFERENCE = .02, .01, 4, 4096
SOURCES = ['experiments/llm_env_qualification.py', 'rl/llm_env/conditions.py', 'rl/llm_env/simulation.py',
           'quantum/torch_reference.py', 'quantum/qutip_reference.py', 'quantum/continuous_ancilla.py',
           'quantum/reference_noise.py', 'quantum/quality.py', 'simulator/nonstationary.py',
           'decoders/bayesian/grid_filter.py', 'experiments/open_system_decoders.py',
           'docs/llm_rl_decoder_experiment.md']


def run_cutoff(args):
    """One worker per cutoff so its oscillator is built once."""
    cutoff, cfg, out = args
    from rl.llm_env.simulation import oscillator, run_task
    tick = time.monotonic();oscillator(cutoff);setup = time.monotonic()-tick
    cells = []
    for cid in cfg['conditions']:
        for name in DECODERS:
            r = run_task({'kind': 'reference', 'name': name, 'cid': cid, 'cutoff': cutoff,
                          'per_state': cfg['per_state'], 'rounds': cfg['rounds'], 'seed': cfg['seed']})
            cell = {'cutoff': cutoff, 'cid': cid, 'decoder': name, **r}
            cells.append(cell)
            save(Path(out)/'cells'/f'N{cutoff}_{cid}_{name}.json', cell)
            print(json.dumps({'cutoff': cutoff, 'cid': cid, 'decoder': name, 'gates': r['gates_pass'],
                              'F_final': round(float(np.mean(r['final_fidelity'])), 4),
                              'seconds': round(r['seconds'], 2)}), flush=True)
    return {'cutoff': cutoff, 'setup_seconds': setup, 'cells': cells,
            'peak_rss_mb': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(2**20 if sys.platform == 'darwin' else 2**10)}


def analyse(cfg, by_cutoff):
    ps, ref = cfg['per_state'], cfg['reference_cutoff']
    get = lambda n, cid, d: next(c for c in by_cutoff[n]['cells'] if c['cid'] == cid and c['decoder'] == d)
    last = lambda e: {k: e[k][-1] for k in ('mean', 'se', 'ci95_low', 'ci95_high')}
    headroom = {}
    for cid in cfg['conditions']:
        nl, b = get(ref, cid, 'nearest'), get(ref, cid, 'bayes')
        diff = (np.asarray(b['final_fidelity'])-np.asarray(nl['final_fidelity']))[:, None]
        e = last(estimate(diff, ps))
        valid = nl['gates_pass'] and b['gates_pass']
        headroom[cid] = {**e, 'gates_pass': valid, 'trainable': bool(valid and e['ci95_low'] > HEADROOM),
                         'F_nearest': float(np.mean(nl['final_fidelity'])), 'F_bayes': float(np.mean(b['final_fidelity']))}
    trainable = [c for c, h in headroom.items() if h['trainable']]
    cutoffs = {}
    for n in sorted(by_cutoff):
        if n == ref:
            continue
        checks = []
        for cid in trainable:
            for d in DECODERS:
                x, r = get(n, cid, d), get(ref, cid, d)
                diff = (np.asarray(x['final_fidelity'])-np.asarray(r['final_fidelity']))[:, None]
                e = last(estimate(diff, ps))
                ok = x['gates_pass'] and r['gates_pass'] and -MARGIN <= e['ci95_low'] and e['ci95_high'] <= MARGIN
                checks.append({'cid': cid, 'decoder': d, **e, 'gates_pass': x['gates_pass'], 'qualifies': bool(ok)})
        cutoffs[n] = {'qualifies': bool(trainable) and all(c['qualifies'] for c in checks), 'checks': checks}
    qualified = [n for n, v in cutoffs.items() if v['qualifies']]
    cost = {n: {'setup_seconds': v['setup_seconds'], 'peak_rss_mb': v['peak_rss_mb'],
                'seconds_per_run': {d: float(np.mean([c['seconds'] for c in v['cells'] if c['decoder'] == d]))
                                    for d in DECODERS}}
            for n, v in by_cutoff.items()}
    return {'rule1_headroom': headroom, 'trainable': trainable,
            'rule1_go': len(trainable) >= MIN_TRAINABLE, 'rule2_cutoffs': cutoffs,
            'training_cutoff': min(qualified) if qualified else ref, 'rule3_cost': cost}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--workers', type=int, default=4)
    args = ap.parse_args()
    cfg = {'schema': 1, 'profile': 'smoke' if args.smoke else 'registered', 'seed': 26120701,
           'per_state': 2 if args.smoke else 64, 'rounds': 2 if args.smoke else 8,
           'cutoffs': [64, 96] if args.smoke else [1024, 2048, 3072, 4096],
           'conditions': ['S2', 'N1'] if args.smoke else TRAIN, 'decoders': DECODERS,
           'device': 'cpu', 'dtype': 'complex128', 'delta': .30, 'sigma_m_over_L': .05,
           'rules': {'headroom_ci_low': HEADROOM, 'cutoff_margin': MARGIN, 'min_trainable': MIN_TRAINABLE}}
    cfg['reference_cutoff'] = max(cfg['cutoffs'])
    digest = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:16]
    out = ROOT/'results'/'llm_env'/'qualification'/cfg['profile']/digest
    import numpy, scipy, torch, qutip
    manifest = {'config': cfg, 'digest': digest, 'source_hashes': {s: sha(ROOT/s) for s in SOURCES},
                'python': platform.python_version(), 'numpy': numpy.__version__, 'scipy': scipy.__version__,
                'torch': torch.__version__, 'qutip': qutip.__version__, 'machine': platform.platform(),
                'processor': platform.processor(), 'command': ' '.join([sys.executable, '-m', __spec__.name, *sys.argv[1:]]),
                'started': time.strftime('%Y-%m-%dT%H:%M:%S%z')}
    if (out/'result.json').exists():
        raise SystemExit(f'{out} already complete; runs are immutable')
    save(out/'manifest.json', manifest)
    save(out/'status.json', {'status': 'running', 'started': manifest['started']})
    tick = time.monotonic()
    ctx = multiprocessing.get_context('spawn')
    order = sorted(cfg['cutoffs'], reverse=True)  # largest first: longest job starts first
    with ProcessPoolExecutor(min(args.workers, len(order)), mp_context=ctx) as pool:
        results = list(pool.map(run_cutoff, [(n, cfg, str(out)) for n in order]))
    by_cutoff = {r['cutoff']: r for r in results}
    decision = analyse(cfg, by_cutoff)
    save(out/'result.json', {'config': cfg, 'digest': digest, 'decision': decision,
                             'wall_seconds': time.monotonic()-tick, 'complete': True})
    save(out/'status.json', {'status': 'complete', 'started': manifest['started'],
                             'finished': time.strftime('%Y-%m-%dT%H:%M:%S%z')})
    print(json.dumps({'out': str(out.relative_to(ROOT)), 'trainable': decision['trainable'],
                      'rule1_go': decision['rule1_go'], 'training_cutoff': decision['training_cutoff']}))


if __name__ == '__main__':
    main()
