"""Registered noise conditions (docs/llm_rl_decoder_experiment.md, Conditions table).

All sigmas are in units of L = sqrt(pi). sigma_m = 0.05 everywhere. Stationary
conditions use the default noise path; nonstationary ones pass a schedule spec
through simulate(noise_extension=...), whose values sample_noise multiplies by L.
"""
from dataclasses import dataclass, field

from experiments.open_system_decoders import SIVAK_LOSS_PER_CYCLE

SIGMA_M = .05


@dataclass(frozen=True)
class Condition:
    id: str
    split: str                       # 'train' or 'heldout'
    family: str
    sigma_q: float                   # base stationary sigma_q / L (reference Bayes model)
    rho: float                       # base stationary rho (reference Bayes model)
    schedule: dict = None            # nonstationary spec in L units, or None
    physics: dict = field(default_factory=dict)
    disclosed: str = ''              # parameter text for the disclosed prompt variant

    @property
    def params(self):
        """(sigma_q/L, sigma_m/L, rho) as simulate() and the named decoders expect."""
        return (self.sigma_q, SIGMA_M, self.rho)

    @property
    def noise_extension(self):
        if self.schedule is None:
            return None
        spec = {'family': self.family, 'sigma_q': self.sigma_q, 'sigma_m': SIGMA_M, 'rho': self.rho}
        spec.update(self.schedule)
        return {'schedule': spec}


def _stationary(cid, split, sq, rho, physics=None, extra=''):
    text = (f'Stationary AR(1) displacement noise on each quadrature: per-round displacement standard '
            f'deviation sigma_q = {sq:g} L, lag-1 correlation rho = {rho:g}.{extra}')
    return Condition(cid, split, 'stationary', sq, rho, None, physics or {}, text)


CONDITIONS = {c.id: c for c in [
    _stationary('S1', 'train', .15, .90),
    _stationary('S2', 'train', .20, .90),
    _stationary('S3', 'train', .25, .90),
    _stationary('S4', 'train', .15, .50),
    _stationary('S5', 'train', .20, .50),
    _stationary('S6', 'train', .25, .50),
    Condition('N1', 'train', 'step', .20, .90,
              {'target': 'sigma_q', 'before': .15, 'after': .25, 'tau': (.25, .75)}, {},
              'AR(1) displacement noise with rho = 0.9 whose sigma_q jumps from 0.15 L to 0.25 L at one '
              'unannounced round between 25% and 75% of the run.'),
    Condition('N2', 'train', 'telegraph', .20, .90,
              {'target': 'sigma_q', 'levels': (.15, .25), 'p_switch': .20}, {},
              'AR(1) displacement noise with rho = 0.9 whose sigma_q switches between 0.15 L and 0.25 L '
              'with probability 0.2 per round (random telegraph).'),
    Condition('N3', 'train', 'ramp', .20, .90,
              {'target': 'rho', 'start': .50, 'end': .95}, {},
              'AR(1) displacement noise with sigma_q = 0.2 L whose correlation rho ramps linearly from 0.5 '
              'to 0.95 over the run.'),
    Condition('N4', 'train', 'sinusoid', .20, .90,
              {'target': 'sigma_q', 'amp': .30, 'period': 8, 'phase': 'random'}, {},
              'AR(1) displacement noise with rho = 0.9 whose sigma_q oscillates as 0.2 L (1 + 0.3 sin(2 pi t/8 '
              '+ phase)) with an unknown phase.'),
    _stationary('H1', 'heldout', .22, .75),
    _stationary('H2', 'heldout', .30, .90),
    Condition('H3', 'heldout', 'telegraph', .20, .90,
              {'target': 'rho', 'levels': (.50, .95), 'p_switch': .20}, {},
              'AR(1) displacement noise with sigma_q = 0.2 L whose correlation switches between 0.5 and 0.95 '
              'with probability 0.2 per round.'),
    Condition('H4', 'heldout', 'burst', .20, .90,
              {'kick': .50, 'duration': 1}, {},
              'AR(1) displacement noise (sigma_q = 0.2 L, rho = 0.9) plus one extra displacement of standard '
              'deviation 0.5 L at one unannounced round.'),
    _stationary('H5', 'heldout', .20, .90, {'loss_rate': SIVAK_LOSS_PER_CYCLE},
                ' The oscillator also suffers photon loss at 1.6% per cycle.'),
]}

BLIND_TEXT = ('Time-correlated displacement noise on each quadrature. Its strength and correlation are not '
              'given and may change during the run; any change is unannounced.')


def condition(cid):
    try:
        return CONDITIONS[cid]
    except KeyError:
        raise KeyError(f'Unknown condition {cid!r}; registered: {sorted(CONDITIONS)}') from None
