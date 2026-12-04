"""P3 checks for experiments/hardware_grid.py against docs/hardware_anchored_grid_2026-12-04.md."""
import math

import numpy as np
import pytest

from experiments import hardware_grid as hg
from quantum.quality import Physics

# Literal transcription of the protocol tables (independent of the runner's construction).
S = dict(loss_rate=.0163, dephasing_rate=.0039, gate_duration=.162, feedback_delay=.287,
         ancilla_flip_probability=1.26e-3, misassign_probability=1.1e-3, misassign_angle=.68)
N = dict(sigma_q=0., sigma_m=.10, rho=0.)
EXPECTED = {
    "sivak": (S, N),
    "sivak_nojump": ({**S, "ancilla_flip_probability": 0., "misassign_probability": 0., "misassign_angle": 0.}, N),
    "brock": (dict(loss_rate=.0222, dephasing_rate=.0050, gate_duration=.114, feedback_delay=.202,
                   ancilla_flip_probability=1.20e-3, misassign_probability=1.1e-3, misassign_angle=.68), N),
    "campagne_ibarcq": (dict(loss_rate=.020, dephasing_rate=.0019, gate_duration=.224, feedback_delay=.276,
                             ancilla_flip_probability=1.1e-2, misassign_probability=0., misassign_angle=0.), N),
    "future": ({**S, "loss_rate": .0020, "dephasing_rate": .00026}, N),
    "sweep_loss_0.001": ({**S, "loss_rate": .001}, N),
    "sweep_loss_0.005": ({**S, "loss_rate": .005}, N),
    "sweep_loss_0.03": ({**S, "loss_rate": .03}, N),
    "sweep_loss_0.05": ({**S, "loss_rate": .05}, N),
    "sweep_dephasing_0.0001": ({**S, "dephasing_rate": 1e-4}, N),
    "sweep_dephasing_0.001": ({**S, "dephasing_rate": .001}, N),
    "sweep_dephasing_0.01": ({**S, "dephasing_rate": .01}, N),
    "sweep_dephasing_0.03": ({**S, "dephasing_rate": .03}, N),
    "sweep_sigma_m_0.08": (S, {**N, "sigma_m": .08}),
    "sweep_sigma_m_0.136": (S, {**N, "sigma_m": .136}),
    "sweep_flip_0": ({**S, "ancilla_flip_probability": 0.}, N),
    "sweep_flip_0.005": ({**S, "ancilla_flip_probability": 5e-3}, N),
    "sweep_flip_0.01": ({**S, "ancilla_flip_probability": 1e-2}, N),
    "sweep_misassign_0": ({**S, "misassign_probability": 0., "misassign_angle": 0.}, N),
    "sweep_misassign_0.005": ({**S, "misassign_probability": 5e-3}, N),
    "sweep_disp_white": (S, {**N, "sigma_q": .02, "rho": 0.}),
    "sweep_disp_drift": (S, {**N, "sigma_q": .02, "rho": .99}),
}


def test_conditions_match_protocol_table():
    conds = hg.conditions()
    assert set(conds) == set(EXPECTED) and len(conds) == 22
    for name, (physics, noise) in EXPECTED.items():
        assert conds[name]["physics"] == physics, name
        assert conds[name]["noise"] == noise, name


def test_every_condition_builds_valid_physics_with_nonnegative_idle():
    for name, c in hg.conditions().items():
        ph = Physics(**c["physics"])
        assert ph.idle_time >= -1e-12, name


def test_stark_condition_only_scales_sivak_flip():
    conds = hg.conditions(stark_factor=4.)
    assert len(conds) == 23
    stark = conds["sivak_stark"]
    assert stark["physics"] == {**S, "ancilla_flip_probability": 4*1.26e-3} and stark["noise"] == N


def test_gammas_recover_planted_decay():
    rounds, g = 24, np.array([.004, .007, .004])
    f0 = np.ones(6)
    f1 = np.empty(6)
    for i, c in enumerate(hg.CARDINAL):
        f1[i] = (1+math.exp(-g[c[2]]*rounds))/2
    out = hg.gammas(f0, f1, rounds)
    np.testing.assert_allclose(out[:3], g, rtol=1e-12)
    assert out[3] == pytest.approx(g.mean())


def test_holm_uses_fixed_family_size():
    p = {"a": .0005, "b": .02}  # .05/66 = 7.6e-4
    assert hg.holm(p, m=2) == {"a": True, "b": True}
    assert hg.holm(p, m=66) == {"a": True, "b": False}


def test_analysis_detects_planted_difference_and_respects_gates():
    per_state, rounds = 64, 24
    rng = np.random.default_rng(0)
    def fid(rate):
        f = np.ones((6*per_state, rounds+1))
        f[:, rounds] = np.clip((1+math.exp(-rate*rounds))/2 + rng.normal(0, .01, 6*per_state), 0, 1)
        return f
    config = {"per_state": per_state, "rounds": rounds, "bootstrap": 1000, "seed": 1,
              "conditions": {"c1": {}, "c2": {}}, "decoders": ["nearest", "better"]}
    fids = {("c1", "nearest"): fid(.02), ("c1", "better"): fid(.01),
            ("c2", "nearest"): fid(.02), ("c2", "better"): fid(.01)}
    valid = {k: True for k in fids}
    valid[("c2", "better")] = False
    s = hg.analyse(fids, valid, config)
    assert s["family_size"] == 2
    assert s["comparisons"]["c1|better"]["verdict"] == "better"
    assert s["comparisons"]["c2|better"]["verdict"] == "excluded (gate failure)"


def test_preconditions_are_enforced(tmp_path):
    study, cal = tmp_path/"study.json", tmp_path/"cal.json"
    study.write_text("{}");cal.write_text("{}")
    base = {"cutoff_study": str(study), "cutoff_decision": "all equivalent", "calibration": str(cal)}
    def write(d):
        p = tmp_path/"pre.json";p.write_text(__import__("json").dumps(d));return p
    assert hg.load_preconditions(write({**base, "calibration_decision": "explains"}))["sha256"]
    with pytest.raises(SystemExit):
        hg.load_preconditions(write({**base, "calibration_decision": "explains", "stark_factor": 3.,
                                     "amendment": str(cal)}))
    with pytest.raises(SystemExit):
        hg.load_preconditions(write({**base, "calibration_decision": "shortfall", "stark_factor": 3.}))
    with pytest.raises(SystemExit):
        hg.load_preconditions(write({**base, "calibration": str(tmp_path/"missing.json"),
                                     "calibration_decision": "explains"}))
    amended = hg.load_preconditions(write({**base, "calibration_decision": "explains", "cutoff_amendment": str(study)}))
    assert "cutoff_amendment" in amended["sha256"]
    with pytest.raises(SystemExit):
        hg.load_preconditions(write({**base, "calibration_decision": "explains",
                                     "cutoff_amendment": str(tmp_path/"missing.md")}))


def test_analysis_reads_the_configured_gamma_cycle():
    # Planted difference only at cycle 4; cycle 24 is saturated noise. The estimator must use gamma_cycle.
    per_state, rounds, t = 64, 24, 4
    rng = np.random.default_rng(1)
    def fid(rate):
        f = np.full((6*per_state, rounds+1), .5) + rng.normal(0, .01, (6*per_state, rounds+1))
        f[:, 0] = 1
        f[:, t] = np.clip((1+math.exp(-rate*t))/2 + rng.normal(0, .01, 6*per_state), 0, 1)
        return f
    config = {"per_state": per_state, "rounds": rounds, "bootstrap": 1000, "seed": 1, "gamma_cycle": t,
              "conditions": {"c1": {}}, "decoders": ["nearest", "better"]}
    fids = {("c1", "nearest"): fid(.2), ("c1", "better"): fid(.1)}
    s = hg.analyse(fids, {k: True for k in fids}, config)
    assert s["comparisons"]["c1|better"]["verdict"] == "better"
    assert hg.make_config(False, None, gamma_cycle=4)["gamma_cycle"] == 4
    assert hg.make_config(False, None)["gamma_cycle"] is None
