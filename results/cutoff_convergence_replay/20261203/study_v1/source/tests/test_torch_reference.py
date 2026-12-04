"""Interface checks for the torch open-system backend.

These are NOT numerical validation. Separate numerical checks and their
remaining coverage limits are recorded in docs/open_system_gpu.md and run by
experiments/validate_torch_reference.py.
"""
import numpy as np
import pytest
import torch

from quantum.continuous_ancilla import ContinuousAncilla
from quantum.qutip_reference import Oscillator, L
from quantum import torch_reference as tr
from simulator.sim import NearestLattice, wrap


@pytest.fixture(scope="module")
def osc():
    return Oscillator(48, .30, logical_bins=96)


class Spy(NearestLattice):
    def __init__(self, log):
        super().__init__();self.log = log

    def decode(self, *args, **kwargs):
        self.log.append((args, kwargs))
        return super().decode(*args)


def run(osc, physics, device="cpu", log=None):
    log = [] if log is None else log
    def factory(b):
        d = Spy(log);d.reset(b);return d
    raw = tr.simulate(osc, ContinuousAncilla(.05*L), (.05, .05, .9), factory, 2, 2, 7,
                      physics=physics, device=device)
    return raw, log


def test_decoder_receives_only_wrapped_reported_syndrome(osc):
    raw, log = run(osc, {"loss_rate": .1, "dephasing_rate": .01})
    assert len(log) == 2*2  # two quadratures x two rounds
    for args, kwargs in log:
        assert not kwargs and len(args) == 1
        assert args[0].shape == (12,) and np.all(np.abs(args[0]) <= L/2+1e-12)
    received = np.stack([a[0][0] for a in log]).reshape(2, 2, 12)  # (round, axis, b)
    np.testing.assert_array_equal(received.transpose(1, 2, 0), raw["syndromes"])
    np.testing.assert_array_equal(raw["syndromes"], wrap(raw["reported_outcomes"]))
    # Loss happened but no decoder input equals the hidden loss counts.
    assert raw["environment_loss_counts"].sum() > 0


@pytest.mark.parametrize("physics", [{}, {"loss_rate": .1}, {"dephasing_rate": .01}])
def test_switches_run_independently(osc, physics):
    raw, _ = run(osc, physics)
    assert raw["fidelity"].shape == (12, 3)
    assert (raw["environment_loss_counts"].sum() > 0) == ("loss_rate" in physics)


def test_host_randomness_streams_match_reference_runner_names():
    r = tr.HostRandomness((.05, .05, .9), 12, 2, 7)
    expected = np.random.default_rng(np.random.SeedSequence([7, 7351])).random(3)
    np.testing.assert_array_equal(r.loss_uniforms(3), expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_path_executes(osc):
    raw, _ = run(osc, {"loss_rate": .1, "dephasing_rate": .01}, device="cuda")
    assert raw["backend"].startswith("torch:cuda")


def test_loss_log_probability_matches_binomial_mixture():
    ket = np.zeros(12, complex);ket[[0, 1, 3, 6]] = [1, .4j, -.6, .3+.2j];ket /= np.linalg.norm(ket)
    eta, ks = .7, np.arange(7)
    psi = torch.tensor(np.repeat(ket[:, None], len(ks), 1))
    _, lost, logp = tr.pure_loss(psi, eta, np.full(len(ks), .5), lambda aux: ks.copy(), log_probability=True)
    from math import comb
    expected = [sum(abs(ket[m])**2*comb(m, k)*(1-eta)**k*eta**(m-k) for m in range(12) if m >= k) for k in ks]
    assert np.array_equal(lost, ks)
    assert np.allclose(np.exp(logp), expected, rtol=1e-12, atol=0)


def test_self_replay_is_exact(osc):
    from quantum.quality import Physics
    ph = Physics(loss_rate=.1, dephasing_rate=.01)
    args = (ContinuousAncilla(.05*L), (.05, .05, .9), "nearest", 2, 2, 5)
    a = tr.simulate(osc, *args, physics=ph)
    r = tr.simulate(osc, *args, physics=ph, replay=a)
    assert r["replayed"] and not a["replayed"]
    for key in ("fidelity", "corrections", "outcomes", "log_outcome_density", "loss_log_probability",
                "environment_loss_counts"):
        assert np.array_equal(np.asarray(a[key]), np.asarray(r[key])), key


def test_replay_rejects_mismatched_record(osc):
    a = tr.simulate(osc, ContinuousAncilla(.05*L), (.05, .05, .9), "nearest", 2, 2, 5)
    with pytest.raises(ValueError):
        tr.simulate(osc, ContinuousAncilla(.05*L), (.05, .05, .9), "nearest", 2, 3, 5, replay=a)
