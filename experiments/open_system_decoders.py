"""Paired decoder comparison with photon loss, number dephasing and optional
correlated displacement, on the torch finite-ancilla trajectory backend.

Status: CPU component checks passed; noisy cutoff convergence is inconclusive
and CUDA is unvalidated (docs/open_system_gpu.md). Grid outputs still require
their own numerical and horizon checks before scientific interpretation.

Every decoder in a condition uses the same seed, hence the same host-drawn
exogenous randomness (common random numbers); fidelity differences are
paired per trajectory index. Loss, dephasing and correlated displacement are
independent switches. Nothing is tuned on simulation outcomes.

  python -m experiments.open_system_decoders --smoke
  python -m experiments.open_system_decoders --device cuda --cutoffs 4096 5120 --per-state 64 --rounds 8
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import time

for _key in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ.setdefault(_key, '1')

import numpy as np
import qutip
import scipy
import torch

from decoders.bayesian.grid_filter import BayesGridDecoder
from experiments.qutip_reference import CHECKPOINT, decoder as named_decoder, estimate, save, sha
from quantum.continuous_ancilla import ContinuousAncilla
from quantum.qutip_reference import Oscillator, L
from quantum.quality import Physics, Gates, stage_gates
from quantum import torch_reference as tr

ROOT = Path(__file__).resolve().parents[1]

# Hardware anchor (docs/hardware.md, docs/benchmarks.md): Sivak et al. 2023
# (arXiv:2211.09116) cavity T1 = 610 us and cycle 9.848 us. Time unit is one
# cycle, so loss_rate = kappa*cycle = cycle/T1 and eta = exp(-cycle/T1).
SIVAK_LOSS_PER_CYCLE = 9.848/610.
# No primary-sourced cavity Tphi exists in this repository; every dephasing
# value below is a project stress value, not a hardware anchor.
LOSS = {'off': 0., 'hw_sivak': SIVAK_LOSS_PER_CYCLE, 'stress': .10}
DEPHASING = {'off': 0., 'stress_low': 1e-3, 'stress': 1e-2}
# Independent-provenance drift added on top of loss; it is not a loss proxy,
# so it does not double-count loss (Physics.displacement_provenance='independent').
DISPLACEMENT = {'off': (0., 0.), 'ar1_stress': (.05, .90)}
CONDITIONS = [(l, d) for l, d in [('off', 'off'), ('hw_sivak', 'off'), ('stress', 'off'),
                                  ('off', 'stress_low'), ('off', 'stress'),
                                  ('hw_sivak', 'stress_low'), ('stress', 'stress')]]
DECODERS = ['nearest', 'bayes_matched', 'bayes_mismatched', 'lstm_256x3_s0']
BAYES_FLOOR = .01  # sigma/L floor so the noise-free control still defines a filter


def bayes_parameters(loss_rate, dephasing_rate, sigma_q, rho, sigma_m, delta=.30):
    """Map declared physics settings (never realized trajectories) to the
    Gaussian AR(1) model the grid filter assumes. All sigmas in q units.

    - Loss: eta=exp(-loss_rate); pure loss followed by a quantum-limited
      amplifier of gain 1/eta equals a Gaussian random-displacement channel
      with per-quadrature variance (1-eta)/eta (vacuum variance 1/2). The
      simulated channel is not amplified, so this is a first-order proxy.
    - Dephasing: rotation theta~N(0,gamma_phi*t) shifts q by ~theta*p; with
      <p^2> of the Delta-envelope code ~ 1/(2 tanh Delta^2), variance
      gamma_phi*t/(2 tanh Delta^2). Heuristic: the true error is not uniform.
    - Correlated displacement: variance sigma_q^2 and lag-1 correlation rho;
      mixed with the white proxies, lag-1 correlation rho*sigma_q^2/total.
    """
    eta = math.exp(-loss_rate)
    variance = sigma_q**2+(1-eta)/eta+dephasing_rate/(2*math.tanh(delta*delta))
    sigma = max(math.sqrt(variance), BAYES_FLOOR*L)
    rho_eff = rho*sigma_q**2/variance if variance > 0 else 0.
    return {'sigma_q': sigma, 'sigma_m': sigma_m, 'rho': rho_eff}


def mismatched(p):
    """Deliberately wrong model: doubled displacement std, rho flipped."""
    return {'sigma_q': 2*p['sigma_q'], 'sigma_m': p['sigma_m'], 'rho': 0. if p['rho'] >= .45 else .90}


def decoder_factory(name, params, matched):
    if name in ('bayes_matched', 'bayes_mismatched'):
        p = matched if name == 'bayes_matched' else mismatched(matched)
        def make(b):
            d = BayesGridDecoder(p['sigma_q'], p['sigma_m'], p['rho'], n_x=96, device=torch.device('cpu'))
            d.reset(b);return d
        return make, p
    return (lambda b: named_decoder(name, params, b)), None


def per_cycle_error(f):
    """Per-cycle logical error from decay of 2F-1 relative to cycle 0."""
    f = np.asarray(f);t = np.arange(len(f))
    ratio = np.clip((2*f[1:]-1)/(2*f[0]-1), 1e-12, None)
    return [None]+(.5*(1-ratio**(1/t[1:]))).tolist()


def condition_name(loss, deph, disp):
    return f'loss-{loss}_deph-{deph}_disp-{disp}'


def run(config, out, device, dtype):
    rows = []
    sm = config['sigma_m_over_L']*L
    for n in config['cutoffs']:
        tick = time.monotonic()
        osc = Oscillator(n, config['data_delta'], logical_bins=config['logical_bins'])
        tosc = tr.TorchOscillator(osc, device, dtype)
        setup = time.monotonic()-tick
        for loss, deph in config['conditions']:
            for disp in config['displacement']:
                sq, rho = DISPLACEMENT[disp]
                params = (sq, config['sigma_m_over_L'], rho)
                physics = Physics(loss_rate=LOSS[loss], dephasing_rate=DEPHASING[deph])
                matched = bayes_parameters(LOSS[loss], DEPHASING[deph], sq*L, rho, sm, config['data_delta'])
                name = condition_name(loss, deph, disp)
                raws, timing, assumed = {}, {}, {}
                for dec in config['decoders']:
                    tick = time.monotonic()
                    factory, assumed[dec] = decoder_factory(dec, params, matched)
                    raws[dec] = tr.simulate(tosc, ContinuousAncilla(sm), params, factory, config['per_state'],
                                            config['rounds'], config['seed'], physics=physics)
                    timing[dec] = time.monotonic()-tick
                    keep = {k: raws[dec][k] for k in ('fidelity', 'energy', 'edge', 'syndromes', 'corrections',
                                                       'stage_edge', 'stage_norm_error', 'environment_loss_counts')}
                    np.savez_compressed(out/f'N{n}_{name}_{dec}.npz', **keep)
                ps = config['per_state']
                row = {'cutoff': n, 'condition': name, 'loss_per_cycle': LOSS[loss], 'eta': math.exp(-LOSS[loss]),
                       'dephasing_per_cycle': DEPHASING[deph], 'displacement_sigma_q_over_L': sq, 'displacement_rho': rho,
                       'labels': {'loss': loss, 'dephasing': deph, 'displacement': disp},
                       'bayes_assumed': assumed, 'oscillator_setup_seconds': setup, 'seconds': timing,
                       'extraction_trace_error': tosc.extraction_trace_error, 'decoders': {}}
                for dec, raw in raws.items():
                    f = estimate(raw['fidelity'], ps)
                    gate = stage_gates(raw, Gates())
                    row['decoders'][dec] = {
                        'fidelity': f, 'per_cycle_error_from_mean': per_cycle_error(f['mean']),
                        'stage_gates': {k: gate[k] for k in ('pass', 'valid_through_cycle', 'max_edge', 'max_mean_edge', 'max_norm_error')},
                        'max_inverse_cdf_residual': raw['max_inverse_cdf_residual'],
                        'mean_energy_final': float(raw['energy'][:, -1].mean()),
                        'minus_nearest': estimate(raw['fidelity']-raws['nearest']['fidelity'], ps) if 'nearest' in raws and dec != 'nearest' else None}
                rows.append(row)
                save(out/'result.json', {'config': config, 'rows': rows, 'complete': False})
                print(json.dumps({'cutoff': n, 'condition': name, 'final_mean_fidelity':
                                  {d: round(v['fidelity']['mean'][-1], 6) for d, v in row['decoders'].items()},
                                  'gates_pass': {d: v['stage_gates']['pass'] for d, v in row['decoders'].items()},
                                  'seconds': {d: round(s, 2) for d, s in timing.items()}}), flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--smoke', action='store_true', help='Tiny CPU-feasible configuration (infrastructure check only)')
    ap.add_argument('--device', default='cpu', help='cpu, cuda, cuda:0 or auto')
    ap.add_argument('--cutoffs', type=int, nargs='+')
    ap.add_argument('--per-state', type=int)
    ap.add_argument('--rounds', type=int)
    ap.add_argument('--seed', type=int, default=26113001)
    ap.add_argument('--sigma-m', type=float, default=.05, help='Ancilla resource width sigma_m/L (existing nominal .05)')
    ap.add_argument('--logical-bins', type=int, default=192)
    ap.add_argument('--conditions', nargs='+', help='loss:dephasing labels, e.g. hw_sivak:off stress:stress')
    ap.add_argument('--displacement', nargs='+', choices=list(DISPLACEMENT), default=list(DISPLACEMENT))
    ap.add_argument('--decoders', nargs='+', choices=DECODERS, default=DECODERS)
    args = ap.parse_args()
    device = tr.resolve_device(args.device)
    dtype = torch.complex128
    decoders = list(args.decoders)
    if 'lstm_256x3_s0' in decoders and not CHECKPOINT.exists():
        print('LSTM checkpoint missing; skipping', CHECKPOINT);decoders.remove('lstm_256x3_s0')
    if 'nearest' not in decoders:
        decoders.insert(0, 'nearest')
    conditions = CONDITIONS
    if args.conditions:
        conditions = [tuple(c.split(':')) for c in args.conditions]
        for l, d in conditions:
            if l not in LOSS or d not in DEPHASING:
                ap.error(f'Unknown condition {l}:{d}; loss {list(LOSS)}, dephasing {list(DEPHASING)}')
    source = ['experiments/open_system_decoders.py', 'quantum/torch_reference.py', 'quantum/qutip_reference.py',
              'quantum/continuous_ancilla.py', 'quantum/reference_noise.py', 'quantum/quality.py',
              'experiments/qutip_reference.py', 'decoders/bayesian/grid_filter.py', 'simulator/sim.py']
    config = {'schema': 1, 'profile': 'smoke' if args.smoke else 'production', 'status': 'PARTIALLY_VALIDATED_CPU',
              'seed': args.seed, 'data_delta': .30, 'logical_bins': args.logical_bins,
              'per_state': args.per_state or (4 if args.smoke else 64),
              'rounds': args.rounds or (2 if args.smoke else 8),
              'cutoffs': args.cutoffs or ([96] if args.smoke else [4096, 5120]),
              'sigma_m_over_L': args.sigma_m, 'conditions': conditions, 'displacement': args.displacement,
              'decoders': decoders, 'measurement_resource': 'smooth', 'gate_backend': 'lumped',
              'time_unit': 'one QEC cycle (cycle_time=1)', 'loss_values': LOSS, 'dephasing_values': DEPHASING,
              'displacement_values': {k: list(v) for k, v in DISPLACEMENT.items()},
              'source_hashes': {s: sha(ROOT/s) for s in source},
              'checkpoint_sha256': sha(CHECKPOINT) if 'lstm_256x3_s0' in decoders else None,
              'device': str(device), 'device_name': torch.cuda.get_device_name(device) if device.type == 'cuda' else platform.processor(),
              'dtype': 'complex128', 'python': platform.python_version(), 'numpy': np.__version__,
              'scipy': scipy.__version__, 'qutip': qutip.__version__, 'torch': torch.__version__}
    if config['per_state'] < 2 or config['rounds'] < 1 or min(config['cutoffs']) < 16:
        ap.error('Invalid sample sizes or cutoffs')
    digest = hashlib.sha256(json.dumps({k: v for k, v in config.items() if k not in ('device', 'device_name')},
                                       sort_keys=True).encode()).hexdigest()[:16]
    out = ROOT/'results/open_system_decoders'/config['profile']/digest
    out.mkdir(parents=True, exist_ok=True)
    print('RUN', out, 'device', device, flush=True)
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '1')))
    rows = run(config, out, device, dtype)
    save(out/'result.json', {'config': config, 'rows': rows, 'complete': True,
                             'scope': 'CPU port/channel checks passed in results/torch_open_system_validation/20261130; noisy two-cycle cutoff convergence remains inconclusive, CUDA and eight-cycle production accuracy remain unvalidated. This grid requires its own numerical gates and convergence checks; completion records execution, not physical validity.'})
    print('RESULT', out/'result.json', flush=True)


if __name__ == '__main__':
    main()
