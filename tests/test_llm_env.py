"""LLM-RL environment harness (docs/llm_rl_decoder_experiment.md).

Infrastructure tests at a smoke cutoff; they assert software behavior only,
never decoder performance.
"""
import numpy as np
import pytest

from quantum.reference_noise import sample_noise
from rl.llm_env.conditions import CONDITIONS
from rl.llm_env.prompts import build
from rl.llm_env.reward import INVALID, Scorer, normalized
from rl.llm_env.sandbox import CandidateError, CandidateProcess, check_code, extract_code
from rl.llm_env.simulation import run_task

NL = """```python
import numpy as np

class Decoder:
    def reset(self, trials):
        self.trials = trials

    def decode(self, s):
        return np.array(s, dtype=float)
```"""

# Gates fail at cutoff 64, so the infrastructure config does not enforce them.
SMOKE = {'cutoff': 64, 'per_state': 2, 'rounds': 2, 'workers': 1, 'log_dir': None, 'enforce_gates': False,
         'limits': {'call_timeout': 5., 'cpu_seconds': 60, 'memory_mb': 1024}}
ZERO = NL.replace('np.array(s, dtype=float)', 'np.zeros_like(s)')


def body(code):
    return f'```python\nimport numpy as np\n\nclass Decoder:\n    def reset(self, trials):\n        self.n = trials\n\n    def decode(self, s):\n{code}\n```'


def test_extract_takes_last_decoder_block():
    text = 'thinking\n```python\nx = 1\n```\n' + NL + '\n```python\nclass Decoder:\n    pass\n```'
    assert extract_code(text).startswith('class Decoder')
    with pytest.raises(CandidateError):
        extract_code('no code here')


@pytest.mark.parametrize('src', [
    'import os\nclass Decoder: pass',
    'from subprocess import run\nclass Decoder: pass',
    'class Decoder:\n    def f(self): return open("x")',
    'class Decoder:\n    def f(self): return ().__class__.__mro__',
    'import numpy as np\nclass Decoder:\n    def f(self): return np.load("x")',
    'class Decoder:\n    def f(self): return eval("1")',
    'from . import x\nclass Decoder: pass',
    'def Decoder(): pass',
])
def test_static_policy_rejects(src):
    with pytest.raises(CandidateError):
        check_code(src)


def test_static_policy_accepts_ordinary_numpy():
    check_code(extract_code(body('        return np.where(np.abs(s) > 0.5, s - np.sign(s) * math.sqrt(math.pi), s)')))
    check_code('import math\nclass Decoder(object):\n    def __init__(self):\n        super().__init__()\n')


def test_sandbox_round_trip_and_isolation():
    with CandidateProcess(extract_code(NL), call_timeout=5.) as cand:
        d = cand.factory(3)
        s = np.array([.1, -.2, .3])
        assert np.array_equal(d.decode(s), s)
    # the child-side import guard holds even if the static check is bypassed
    with pytest.raises(CandidateError, match='not allowed'):
        with CandidateProcess('import os\nclass Decoder: pass\n', call_timeout=5.):
            pass


@pytest.mark.parametrize('line, match', [
    ('        while True: pass', 'timeout'),
    ('        return s * np.nan', 'non-finite'),
    ('        return s[:-1]', 'shape'),
    ('        raise RuntimeError("boom")', 'boom'),
    ('        return __import__("os").getcwd()', 'not allowed'),
])
def test_sandbox_rejects_bad_runtime_behavior(line, match):
    with pytest.raises(CandidateError, match=match):
        with CandidateProcess(extract_code(body(line)), call_timeout=1.) as cand:
            cand.factory(4).decode(np.zeros(4))


def test_nonstationary_conditions_sample():
    for cid, c in CONDITIONS.items():
        if c.noise_extension:
            dq = sample_noise(c.params, 12, 8, 1, c.noise_extension)[0]
            assert dq.shape == (12, 8) and np.isfinite(dq).all(), cid


def test_candidate_nearest_matches_reference_exactly():
    task = {'cid': 'S2', 'cutoff': 64, 'per_state': 2, 'rounds': 2, 'seed': 5,
            'limits': {'call_timeout': 5.}}
    ref = run_task({**task, 'kind': 'reference', 'name': 'nearest'})
    cand = run_task({**task, 'kind': 'candidate', 'code': extract_code(NL)})
    assert cand['final_fidelity'] == ref['final_fidelity']
    assert cand['calls'] == 2+2*2  # two 'new' plus one decode per quadrature per round


def test_reward_scoring_cache_and_shared_seed():
    sc = Scorer(SMOKE)
    prompts = ['p1', 'p1', 'p1', 'p1', 'p2']
    completions = [NL, NL, 'no code', ZERO, NL]
    r = sc.score(prompts, completions, ['S2']*4+['S5'])
    assert r[0] == r[1] == 0.0 and r[4] == 0.0   # candidate NL equals the NL reference exactly
    assert r[2] == INVALID
    assert r[3] != 0.0 and -1. <= r[3] <= 2.      # no correction is scored, and differs from NL
    assert len(sc.candidate) == 3  # one per (code, condition, seed); duplicates not re-simulated
    assert {k[2] for k in sc.candidate} == {26120710}  # first call: every prompt starts at the first seed
    sc.score(['p1'], [NL], ['S2'])
    assert {k[2] for k in sc.candidate} == {26120710, 26120711}
    with pytest.raises(ValueError):
        Scorer({**SMOKE, 'conditions': ['S1']}).score(['p'], [NL], ['S2'])


def test_reward_reference_failure_never_masks_invalid_programs():
    # With gates enforced at a cutoff where references fail them, valid programs get the
    # registered no-signal 0 and invalid programs still get the invalid penalty.
    r = Scorer({**SMOKE, 'enforce_gates': True}).score(['p']*3, [NL, ZERO, 'no code'], ['S2']*3)
    assert r == [0.0, 0.0, INVALID]


def test_normalized_reward():
    assert normalized(.9, .8, .9) == 1.
    assert normalized(.8, .8, .9) == 0.
    assert normalized(.81, .8, .8) == pytest.approx(.5)   # floor 0.02 on the gap
    assert normalized(0., .8, .9) == -1.
    assert normalized(1., .5, .6) == 2.


def test_prompts_cover_both_variants_and_never_contain_answers():
    rows = build()
    assert len(rows) == 2*len(CONDITIONS)
    assert {r['variant'] for r in rows} == {'disclosed', 'blind'}
    for r in rows:
        if r['variant'] == 'blind':
            assert 'sigma_q =' not in r['prompt']
