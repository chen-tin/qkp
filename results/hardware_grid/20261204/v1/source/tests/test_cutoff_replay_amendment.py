import experiments.cutoff_replay_amendment as a


def obs(cell, n, w, wse, diff=0., se=1e-4, gates=True):
    o = {"cell": cell, "cutoff": n, "ok": True, "stage_gates_pass": gates}
    if n != 5120:
        o["comparison"] = {"mean_diff": [0.] + [diff] * 8, "se": [0.] + [se] * 8,
                           "mean_weight_final": w, "mean_weight_se_final": wse}
    return o


def cells(w, wse, **kw):
    c = "loss-off_deph-off_disp-off_nearest"
    return [obs(c, 5120, 1, 0), obs(c, 4096, w, wse, **kw), obs(c, 6144, w, wse, **kw)]


def test_tiny_significant_deviation_is_not_a_violation():
    r = a.decide(cells(1 - 3e-12, 1e-13))[0]["N6144"]
    assert not r["registered_support"] and r["status"] == "equivalent"


def test_large_significant_deviation_is_still_a_violation():
    assert a.decide(cells(1 - 1e-3, 1e-5))[0]["N6144"]["status"] == "support_violation"


def test_large_insignificant_deviation_is_supported():
    assert a.decide(cells(1 - 1e-3, 1e-2))[0]["N6144"]["status"] == "equivalent"


def test_gate_and_band_rules_unchanged():
    assert a.decide(cells(1, 1e-3, gates=False))[0]["N6144"]["status"] == "gate_failure"
    assert a.decide(cells(1, 1e-3, diff=.05, se=1e-4))[0]["N6144"]["status"] == "outside_band"


def test_p1_selection():
    assert a.in_p1("loss-hw_sivak_deph-stress_low_disp-ar1_stress_bayes_matched")
    assert not a.in_p1("loss-stress_deph-off_disp-off_nearest")
    assert not a.in_p1("loss-off_deph-stress_disp-off_nearest")
