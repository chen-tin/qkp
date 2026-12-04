"""Checks for the transmon-ancilla jump channels (docs/transmon_jumps_2026-12-04.md)."""
import numpy as np
import pytest
import torch

from quantum.continuous_ancilla import ContinuousAncilla
from quantum.qutip_reference import Oscillator, L
from quantum.quality import Physics
from quantum.transmon_jumps import JumpStreams
from quantum import reference_runner as rr
from quantum import torch_reference as tr
from simulator.sim import wrap

FLIP = {"ancilla_flip_probability": .3, "ancilla_flip_length": 2.}
MIS = {"misassign_probability": .3, "misassign_angle": .68}


@pytest.fixture(scope="module")
def osc():
    return Oscillator(48, .30, logical_bins=96)


def torch_run(osc, physics, rounds=2, per_state=2, params=(.05, .05, .9), seed=7, **kw):
    return tr.simulate(osc, ContinuousAncilla(.05*L), params, "nearest", per_state, rounds, seed,
                       physics=physics, **kw)


def test_disabled_channels_leave_output_unchanged(osc):
    base = torch_run(osc, {"loss_rate": .1, "dephasing_rate": .01})
    same = torch_run(osc, {"loss_rate": .1, "dephasing_rate": .01, "ancilla_flip_length": 3.})
    assert set(base) == set(same) and "ancilla_flip_kicks" not in base and "misassign_angles" not in base
    for key, value in base.items():
        if isinstance(value, np.ndarray) and value.dtype.kind in "fciu":
            assert np.array_equal(value, same[key], equal_nan=True), key
    assert list(base["stage_names"]) == list(same["stage_names"])


def test_flip_sampler_matches_step0_law():
    n, p, J = 200_000, .3, 2*L
    kicks = JumpStreams(11, Physics(ancilla_flip_probability=p)).flip_kicks(n, J)
    hit = kicks != 0
    assert abs(hit.mean()-p) < 5*np.sqrt(p*(1-p)/n)
    v = kicks[hit]/J
    # +(1-f) for f<1/2, -(1-f) for f>=1/2, f uniform: support (1/2,1] and (-1/2,0].
    assert v.max() <= 1 and v.min() > -.5 and not np.any((v > 0) & (v < .5))
    assert abs(v.mean()-.25) < 5*v.std()/np.sqrt(v.size)
    assert abs((v > 0).mean()-.5) < .01


def test_misassignment_sampler_range_and_symmetry():
    n = 200_000
    th = JumpStreams(3, Physics(**MIS)).misassign_angles(n)
    hit = th != 0
    assert abs(hit.mean()-.3) < 5*np.sqrt(.21/n)
    assert np.abs(th).max() <= .68 and abs(th[hit].mean()) < .01
    assert abs(np.abs(th[hit]).mean()-.34) < .01


def test_enabling_one_channel_does_not_perturb_the_other():
    a = JumpStreams(5, Physics(**FLIP)).flip_kicks(1000, 1.)
    b = JumpStreams(5, Physics(**FLIP, **MIS)).flip_kicks(1000, 1.)
    assert np.array_equal(a, b)


def test_flip_kick_shifts_next_conjugate_outcome(osc):
    # Same seed with and without the kick: the q round is untouched, and the p
    # outcome that follows comes from the same quantile of a distribution
    # translated by the kick. The sampler picks a discrete data eigenvalue, so
    # the shift equals the kick in expectation, not per trajectory.
    on = torch_run(osc, {"ancilla_flip_probability": 1., "ancilla_flip_length": .2}, rounds=1, per_state=40)
    off = torch_run(osc, {}, rounds=1, per_state=40)
    kick = on["ancilla_flip_kicks"][0, :, 0]
    assert np.all(kick != 0)
    assert np.array_equal(on["outcomes"][0], off["outcomes"][0])
    shift = on["outcomes"][1, :, 0]-off["outcomes"][1, :, 0]
    residual = shift-kick
    assert abs(residual.mean()) < 5*residual.std()/np.sqrt(residual.size)
    assert np.corrcoef(shift, kick)[0, 1] > .5


@pytest.mark.parametrize("physics", [FLIP, MIS, {**FLIP, **MIS, "loss_rate": .1, "dephasing_rate": .01}])
def test_torch_matches_numpy_runner(osc, physics):
    t = torch_run(osc, physics, rounds=3)
    n = rr.simulate(osc, ContinuousAncilla(.05*L), (.05, .05, .9), "nearest", 2, 3, 7, "finite_ancilla",
                    physics=physics)
    for key in ("ancilla_flip_kicks", "misassign_angles"):
        assert (key in t) == (key in n)
        if key in t:
            assert np.array_equal(t[key], n[key])
    assert list(t["stage_names"]) == list(n["stage_names"])
    np.testing.assert_allclose(t["fidelity"], n["fidelity"], atol=1e-10)
    np.testing.assert_allclose(t["corrections"], n["corrections"], atol=1e-10)


def test_self_replay_with_jumps_is_exact(osc):
    ph = Physics(loss_rate=.1, dephasing_rate=.01, **FLIP, **MIS)
    a = torch_run(osc, ph)
    r = torch_run(osc, ph, replay=a)
    for key in ("fidelity", "outcomes", "ancilla_flip_kicks", "misassign_angles", "loss_log_probability"):
        assert np.array_equal(a[key], r[key]), key


@pytest.mark.parametrize("bad", [{"ancilla_flip_probability": 1.5}, {"misassign_probability": .1},
                                 {"ancilla_flip_length": 0.},
                                 {"ancilla_flip_probability": .1, "gate_backend": "qutip"}])
def test_invalid_settings_are_rejected(bad):
    with pytest.raises(ValueError):
        Physics(**bad)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_matches_cpu_with_jumps(osc):
    physics = {**FLIP, **MIS, "loss_rate": .1}
    c = torch_run(osc, physics)
    g = torch_run(osc, physics, device="cuda")
    assert np.array_equal(c["ancilla_flip_kicks"], g["ancilla_flip_kicks"])
    np.testing.assert_allclose(c["fidelity"], g["fidelity"], atol=1e-10)
