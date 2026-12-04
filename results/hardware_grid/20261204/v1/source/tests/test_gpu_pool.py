"""Concurrency and fast-path checks: results must not depend on worker count."""
import numpy as np
import pytest
import torch

from experiments.gpu_pool import run_parallel
from experiments import hardware_grid as hg
from quantum.continuous_ancilla import ContinuousAncilla
from quantum.qutip_reference import Oscillator, L
from quantum import torch_reference as tr


def test_run_parallel_keeps_order_and_captures_errors():
    def f(x):
        if x == 3:
            raise ValueError("boom")
        return x * x
    seen = []
    out = run_parallel(f, range(6), 3, on_result=lambda i, x, r: seen.append(i))
    assert out[:3] == [0, 1, 4] and isinstance(out[3], ValueError) and out[4:] == [16, 25]
    assert sorted(seen) == list(range(6))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_grid_cells_identical_for_any_worker_count():
    osc = Oscillator(64, .30, logical_bins=96)
    tosc = tr.TorchOscillator(osc, "cuda")
    config = {"delta": .30, "per_state": 3, "rounds": 3, "seed": 9, "skip_zero_displacement": False}
    conds = hg.conditions()
    tasks = [(c, d) for c in ("sivak", "campagne_ibarcq", "sweep_disp_drift") for d in hg.DECODERS]
    run = lambda t: hg.run_cell(tosc, conds[t[0]], t[1], config)
    one = run_parallel(run, tasks, 1)
    many = run_parallel(run, tasks, 4)
    for t, a, b in zip(tasks, one, many):
        for key in ("fidelity", "corrections", "outcomes", "syndromes", "stage_energy"):
            assert np.array_equal(a[key], b[key]), (t, key)


@pytest.mark.parametrize("params,exact", [((0., .10, 0.), False), ((.02, .10, .99), True)])
def test_zero_displacement_fast_path(params, exact):
    osc = Oscillator(48, .30, logical_bins=96)
    run = lambda fast: tr.simulate(osc, ContinuousAncilla(.10*L), params, "nearest", 2, 3, 4,
                                   physics={"loss_rate": .0163, "dephasing_rate": .0039},
                                   skip_zero_displacement=fast)
    a, b = run(False), run(True)
    assert list(a["stage_names"]) == list(b["stage_names"])
    if exact:   # nonzero displacements: nothing is skipped
        assert np.array_equal(a["fidelity"], b["fidelity"])
    else:       # skipped identity transforms: rounding-level difference only
        assert np.array_equal(a["corrections"], b["corrections"])
        np.testing.assert_allclose(a["fidelity"], b["fidelity"], atol=1e-12, rtol=0)
