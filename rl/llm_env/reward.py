"""pocketrl reward: score LLM-written GKP decoders in the open-system simulator.

pocketrl calls reward(prompts, completions, **dataset_columns) -> list[float].
Use:  --reward rl/llm_env/reward.py:gkp_decoder_reward

Configuration is a JSON file named by QKP_LLM_ENV_CONFIG (see
rl/llm_env/configs/). Registered reward (docs/llm_rl_decoder_experiment.md):

  invalid program                    -> -1.5
  stage gates fail before the horizon -> -1.0   (logged as gate_failure)
  else clip((F(x)-F(NL)) / max(F(B)-F(NL), 0.02), -1, 2)

enforce_gates=false exists only for labelled smoke configs below the
qualified cutoff, so infrastructure checks exercise the scoring path.

F is the six-state stratified mean fidelity at the final cycle; x, NL and B
use the same seed. All completions of one prompt in a call share the seed.
"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import atexit
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import time

import numpy as np

from rl.llm_env.sandbox import CandidateError, check_code, code_hash, extract_code

ROOT = Path(__file__).resolve().parents[2]
INVALID, GATE_FAILURE, FLOOR, CLIP = -1.5, -1.0, .02, (-1., 2.)
DEFAULTS = {'cutoff': 96, 'per_state': 4, 'rounds': 2, 'workers': 1, 'seed_pool': [26120710+k for k in range(8)],
            'limits': {'call_timeout': 2., 'cpu_seconds': 60, 'memory_mb': 1024},
            'conditions': None, 'log_dir': None, 'profile': 'unset',
            'enforce_gates': True}


def normalized(f_candidate, f_nearest, f_bayes):
    gap = max(f_bayes-f_nearest, FLOOR)
    return float(np.clip((f_candidate-f_nearest)/gap, *CLIP))


def stratified_mean(final_fidelity, per_state):
    return float(np.asarray(final_fidelity).reshape(6, per_state).mean())


class Scorer:
    """Holds the pool and caches across pocketrl reward calls."""

    def __init__(self, config):
        self.config = {**DEFAULTS, **config}
        self.digest = hashlib.sha256(json.dumps(self.config, sort_keys=True).encode()).hexdigest()[:16]
        self.pool = None
        self.reference, self.candidate = {}, {}
        self.seen = Counter()
        self.log = None
        if self.config['log_dir']:
            d = ROOT/self.config['log_dir']/self.digest
            d.mkdir(parents=True, exist_ok=True)
            (d/'config.json').write_text(json.dumps(self.config, indent=2)+'\n')
            self.log = open(d/'scored.jsonl', 'a')

    def _executor(self):
        if self.pool is None:
            ctx = multiprocessing.get_context('spawn')
            self.pool = ProcessPoolExecutor(self.config['workers'], mp_context=ctx)
            atexit.register(self.close)
        return self.pool

    def close(self):
        if self.pool is not None:
            self.pool.shutdown(cancel_futures=True);self.pool = None
        if self.log:
            self.log.close();self.log = None

    def _task(self, kind, cid, seed, **extra):
        c = self.config
        return {'kind': kind, 'cid': cid, 'seed': seed, 'cutoff': c['cutoff'], 'per_state': c['per_state'],
                'rounds': c['rounds'], 'limits': c['limits'], **extra}

    def _run(self, tasks):
        """tasks: {key: task}; returns {key: result}, in parallel."""
        if not tasks:
            return {}
        if self.config['workers'] <= 1:
            from rl.llm_env.simulation import run_task
            out = {}
            for key, task in tasks.items():
                try:
                    out[key] = run_task(task)
                except Exception as e:
                    out[key] = {'simulator_error': f'{type(e).__name__}: {e}'[:300]}
            return out
        futures = {key: self._executor().submit(_run_task, task) for key, task in tasks.items()}
        out = {}
        for key, future in futures.items():
            try:
                out[key] = future.result()
            except Exception as e:
                out[key] = {'simulator_error': f'{type(e).__name__}: {e}'[:300]}
        return out

    def score(self, prompts, completions, condition_id, variant=None):
        tick = time.monotonic()
        n = len(completions)
        if len(prompts) != n or len(condition_id) != n:
            raise ValueError('prompts, completions and condition_id must align')
        allowed = self.config['conditions']
        pool = self.config['seed_pool']
        # one seed per distinct prompt in this call, rotating over the pool across calls
        seeds = {}
        for p, cid in zip(prompts, condition_id):
            if allowed is not None and cid not in allowed:
                raise ValueError(f'condition {cid} is not enabled in this reward config')
            if p not in seeds:
                seeds[p] = pool[self.seen[p] % len(pool)];self.seen[p] += 1
        records = []
        for p, text, cid in zip(prompts, completions, condition_id):
            rec = {'cid': cid, 'seed': seeds[p], 'prompt_sha': hashlib.sha256(p.encode()).hexdigest()[:12]}
            try:
                code = check_code(extract_code(text))
                rec['code'], rec['code_sha'] = code, code_hash(code)
            except CandidateError as e:
                rec['kind'], rec['reason'], rec['reward'] = 'invalid', str(e), INVALID
            records.append(rec)
        ref = {(name, r['cid'], r['seed']) for r in records if 'code' in r for name in ('nearest', 'bayes')}
        todo = {k: self._task('reference', k[1], k[2], name=k[0]) for k in ref if k not in self.reference}
        cand = {(r['code_sha'], r['cid'], r['seed']): r['code'] for r in records if 'code' in r}
        todo.update({k: self._task('candidate', k[1], k[2], code=code)
                     for k, code in cand.items() if k not in self.candidate})
        results = self._run(todo)
        for k, v in results.items():
            (self.reference if k[0] in ('nearest', 'bayes') else self.candidate)[k] = v
        ps, rewards = self.config['per_state'], []
        for r in records:
            if 'reward' not in r:
                self._finish(r, ps)
            rewards.append(r['reward'])
            if self.log:
                entry = {k: v for k, v in r.items() if k != 'code'}
                self.log.write(json.dumps(entry)+'\n')
        if self.log:
            self.log.write(json.dumps({'call': True, 'n': n, 'simulated': len(todo),
                                       'seconds': time.monotonic()-tick})+'\n')
            self.log.flush()
        return rewards

    def _finish(self, r, ps):
        nl, b = self.reference[('nearest', r['cid'], r['seed'])], self.reference[('bayes', r['cid'], r['seed'])]
        x = self.candidate[(r['code_sha'], r['cid'], r['seed'])]
        gates = self.config['enforce_gates']
        if 'invalid' in x:
            r['kind'], r['reason'], r['reward'] = 'invalid', x['invalid'], INVALID
            return
        if 'simulator_error' in nl or 'simulator_error' in b or (gates and not (nl['gates_pass'] and b['gates_pass'])):
            # harness or reference failure: valid programs get no signal; never a decoder result
            r['kind'], r['reward'] = 'reference_failure', 0.
            return
        if 'simulator_error' in x:
            r['kind'], r['reason'], r['reward'] = 'simulator_error', x['simulator_error'], GATE_FAILURE
            return
        if gates and not x['gates_pass']:
            r['kind'], r['reward'] = 'gate_failure', GATE_FAILURE
            r['valid_through_cycle'] = x['valid_through_cycle']
            return
        f = {k: stratified_mean(v['final_fidelity'], ps) for k, v in (('x', x), ('nl', nl), ('b', b))}
        r.update(kind='scored', reward=normalized(f['x'], f['nl'], f['b']), f_candidate=f['x'], f_nearest=f['nl'],
                 f_bayes=f['b'], energy_candidate=x['mean_energy_final'], energy_nearest=nl['mean_energy_final'],
                 seconds=x['seconds'])


def _run_task(task):
    from rl.llm_env.simulation import run_task
    return run_task(task)


_SCORER = None


def scorer():
    global _SCORER
    if _SCORER is None:
        path = os.environ.get('QKP_LLM_ENV_CONFIG')
        if not path:
            raise RuntimeError('Set QKP_LLM_ENV_CONFIG to a reward config JSON (rl/llm_env/configs/)')
        _SCORER = Scorer(json.loads(Path(path).read_text()))
    return _SCORER


def gkp_decoder_reward(prompts, completions, condition_id, variant=None, **kwargs):
    """pocketrl entry point. `condition_id` is the JSONL column of that name."""
    return scorer().score(list(prompts), list(completions), list(condition_id), variant)
