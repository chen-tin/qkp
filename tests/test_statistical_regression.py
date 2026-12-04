"""Regression tests for causal, train-only statistical decoder inference."""

import numpy as np
import pytest

from decoders.statistical_regression import CircularLogisticDecoder
from simulator.fast import syndromes_and_nl
from simulator.noise import L, NoiseModel


def _training(seed=12, n=120, rounds=16):
    d, noise = NoiseModel(0.26 * L, 0.05 * L, 0.9).sample(
        np.random.default_rng(seed), n, rounds)
    return syndromes_and_nl(d, noise)


@pytest.mark.parametrize("target", ["parity", "jump"])
def test_predictions_are_causal_and_batch_independent(target):
    s, labels = _training()
    model = CircularLogisticDecoder(window=5, target=target, max_iter=80).fit(s, labels)
    full = model.predict_proba(s[:7])
    assert np.isfinite(full).all() and np.all((full >= 0) & (full <= 1))
    for stop in (1, 4, 9):
        prefix = model.predict_proba(s[:7, :stop])
        assert np.allclose(prefix, full[:, :stop], rtol=0, atol=2e-15)
    assert np.allclose(model.predict_proba(s[3:4]), full[3:4], rtol=0, atol=2e-15)
    changed_future = s[:7].copy()
    changed_future[:, 8:] *= -1
    assert np.allclose(model.predict_proba(changed_future)[:, :8], full[:, :8],
                       rtol=0, atol=2e-15)


@pytest.mark.parametrize("target", ["parity", "jump"])
def test_serialization_and_seed_reproducibility(tmp_path, target):
    s, labels = _training()
    config = dict(seed=7, target=target, window=4, max_train_rows=500, max_iter=80)
    model = CircularLogisticDecoder(**config).fit(s, labels)
    again = CircularLogisticDecoder(**config).fit(s, labels)
    assert np.array_equal(model.coef_, again.coef_)
    assert model.fit_info_["training_rows_used"] == 500
    path = tmp_path / "model.npz"
    model.save(path)
    loaded = CircularLogisticDecoder.load(path)
    assert loaded.config() == config | dict(l2=1e-3, prediction_chunk=32768)
    assert loaded.fit_info_ == model.fit_info_
    assert np.array_equal(loaded.predict_proba(s), model.predict_proba(s))


def test_constant_zero_noise_labels_are_finite_and_do_not_trigger_corrections():
    s, labels = syndromes_and_nl(np.zeros((20, 10)), np.zeros((20, 10)))
    for target in ("parity", "jump"):
        model = CircularLogisticDecoder(target=target).fit(s, labels)
        probabilities = model.predict_proba(s)
        assert np.isfinite(probabilities).all()
        assert not (probabilities > 0.5).any()
        assert model.fit_info_["converged"]


def test_jump_probabilities_compose_parity_and_do_not_use_labels_at_inference():
    s, labels = _training()
    model = CircularLogisticDecoder(window=3, target="jump", max_iter=60).fit(s, labels)
    local = model.predict_local_proba(s[:3])
    expected = np.zeros(3)
    actual = model.predict_proba(s[:3])
    for t in range(s.shape[1]):
        expected = expected * (1 - local[:, t]) + (1 - expected) * local[:, t]
        assert np.allclose(actual[:, t], expected, rtol=0, atol=2e-15)


def test_train_scaling_is_not_modified_by_evaluation():
    s, labels = _training()
    model = CircularLogisticDecoder(window=3, max_iter=60).fit(s, labels)
    mean, scale, coef = model.mean_.copy(), model.scale_.copy(), model.coef_.copy()
    model.predict_proba(np.full((5, 25), 0.49 * L))
    assert np.array_equal(model.mean_, mean)
    assert np.array_equal(model.scale_, scale)
    assert np.array_equal(model.coef_, coef)


def test_invalid_input_and_unfitted_prediction_are_explicit():
    with pytest.raises(ValueError):
        CircularLogisticDecoder(target="unknown")
    with pytest.raises(RuntimeError):
        CircularLogisticDecoder().predict_proba(np.zeros((2, 4)))
    with pytest.raises(ValueError):
        CircularLogisticDecoder().fit(np.full((2, 4), L), np.zeros((2, 4)))
    with pytest.raises(ValueError):
        CircularLogisticDecoder().fit(np.zeros((2, 4)), np.zeros((2, 3)))
