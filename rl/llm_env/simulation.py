"""Trusted simulator side: run one decoder on one condition and summarize it.

Runs inside reward worker processes. Oscillator operators are built once per
cutoff per process (dense eigh, O(N^3)) and reused.
"""
import os
import time

for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_key, '1')

import numpy as np
import torch

from experiments.open_system_decoders import decoder_factory
from quantum import torch_reference as tr
from quantum.continuous_ancilla import ContinuousAncilla
from quantum.quality import Gates, Physics, stage_gates
from quantum.qutip_reference import L, Oscillator
from rl.llm_env.conditions import SIGMA_M, condition
from rl.llm_env.sandbox import CandidateError, CandidateProcess

DELTA = .30
LOGICAL_BINS = 192
_OSCILLATORS = {}


def oscillator(cutoff):
    if cutoff not in _OSCILLATORS:
        torch.set_num_threads(1)
        _OSCILLATORS[cutoff] = tr.TorchOscillator(Oscillator(cutoff, DELTA, logical_bins=LOGICAL_BINS),
                                                  torch.device('cpu'), torch.complex128)
    return _OSCILLATORS[cutoff]


def reference_factory(name, cond):
    """'nearest' (NL) or 'bayes' (B: AR(1) grid filter matched to the base parameters)."""
    if name == 'nearest':
        return 'nearest'
    if name == 'bayes':
        matched = {'sigma_q': cond.sigma_q*L, 'sigma_m': SIGMA_M*L, 'rho': cond.rho}
        return decoder_factory('bayes_matched', cond.params, matched)[0]
    raise ValueError(name)


def simulate(cid, factory, cutoff, per_state, rounds, seed):
    cond = condition(cid)
    return tr.simulate(oscillator(cutoff), ContinuousAncilla(SIGMA_M*L), cond.params, factory, per_state, rounds,
                       seed, physics=Physics(**cond.physics), noise_extension=cond.noise_extension)


def summarize(raw, rounds, seconds):
    gate = stage_gates(raw, Gates())
    valid = gate['valid_through_cycle']
    return {'final_fidelity': raw['fidelity'][:, rounds].tolist(),
            'mean_fidelity': raw['fidelity'].mean(0).tolist(),
            'gates_pass': bool(gate['pass']), 'valid_through_cycle': None if valid is None else int(valid),
            'mean_energy_final': float(raw['energy'][:, rounds].mean()),
            'max_inverse_cdf_residual': float(raw['max_inverse_cdf_residual']),
            'seconds': seconds}


def run_task(task):
    """task: dict(kind='reference'|'candidate', cid, cutoff, per_state, rounds, seed, name|code, limits).

    Returns a JSON-serializable summary. Candidate failures are returned as
    {'invalid': reason}; simulator exceptions propagate (they are harness faults).
    """
    tick = time.monotonic()
    cid, n, ps, k, seed = task['cid'], task['cutoff'], task['per_state'], task['rounds'], task['seed']
    if task['kind'] == 'reference':
        raw = simulate(cid, reference_factory(task['name'], condition(cid)), n, ps, k, seed)
        return summarize(raw, k, time.monotonic()-tick)
    limits = task.get('limits', {})
    try:
        with CandidateProcess(task['code'], **limits) as cand:
            raw = simulate(cid, cand.factory, n, ps, k, seed)
            calls, decode_seconds = cand.calls, cand.decode_seconds
    except CandidateError as e:
        return {'invalid': str(e)[:300], 'seconds': time.monotonic()-tick}
    out = summarize(raw, k, time.monotonic()-tick)
    out.update(calls=calls, decode_seconds=decode_seconds)
    return out
