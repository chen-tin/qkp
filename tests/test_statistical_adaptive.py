"""Small causal/numerical controls for independent-expert aggregation."""

import numpy as np
import pytest

from decoders.statistical_adaptive import (
    ChangePointDecoder, DiscountedLikelihoodDecoder, ExpertCache,
    LearnedMarkovDecoder, extract_expert_cache,
)
from simulator.fast import syndromes_and_nl
from simulator.noise import L, NoiseModel


MODELS = [dict(sigma_q=0.14 * L, sigma_m=0.05 * L, rho=0.3),
          dict(sigma_q=0.28 * L, sigma_m=0.05 * L, rho=0.9)]


def synthetic_cache(seed=7, n=40, t=35):
    rng = np.random.default_rng(seed)
    regime = np.zeros((n, t), dtype=np.int64)
    regime[:, 0] = rng.integers(0, 2, size=n)
    for k in range(1, t):
        regime[:, k] = regime[:, k - 1] ^ (rng.random(n) < 0.12)
    y = 2 * regime - 1 + rng.normal(scale=0.35, size=(n, t))
    emissions = -0.5 * ((y[:, :, None] - np.array([-1, 1])) / 0.35) ** 2
    probabilities = rng.uniform(size=emissions.shape)
    return ExpertCache(emissions, probabilities, MODELS)


def prefix(cache, t):
    return ExpertCache(cache.log_emissions[:, :t], cache.probabilities[:, :t], cache.models)


def test_em_transition_fit_is_stochastic_and_non_decreasing():
    cache = synthetic_cache()
    decoder = LearnedMarkovDecoder(MODELS, max_iter=20).fit_cache(cache)
    assert np.allclose(decoder.transition_.sum(axis=1), 1)
    assert np.all(decoder.transition_ >= 0)
    assert np.isclose(decoder.initial_.sum(), 1)
    assert np.all(np.diff(decoder.log_likelihood_history_) >= -1e-7)
    assert len(decoder.log_likelihood_history_) > 1
    # The learned transition rate should move towards the generated signal,
    # rather than staying fixed at the .02 initialization.
    assert decoder.transition_[0, 1] > 0.05


@pytest.mark.parametrize("cls", [LearnedMarkovDecoder, DiscountedLikelihoodDecoder,
                                  ChangePointDecoder])
def test_aggregators_use_no_future_data(cls):
    train, test = synthetic_cache(7), synthetic_cache(11)
    decoder = cls(MODELS).fit_cache(train)
    full = decoder.predict_from_cache(test)
    assert np.array_equal(full[:, :13], decoder.predict_from_cache(prefix(test, 13)))
    assert np.isfinite(full).all()
    assert np.all((full >= 0) & (full <= 1))


def test_cusum_alarm_preserves_physical_probabilities_and_cache():
    cache = synthetic_cache()
    cache.probabilities[:] = 0.37
    decoder = ChangePointDecoder(MODELS).fit_cache(cache)
    decoder.centre_, decoder.drift_, decoder.threshold_ = -100, 0, 0.01
    before_e, before_p = cache.log_emissions.copy(), cache.probabilities.copy()
    result = decoder.predict_from_cache(cache)
    assert np.allclose(result, 0.37)
    assert decoder.last_diagnostics_["parameter_weight_resets"] > 0
    assert decoder.last_diagnostics_["physical_state_resets"] == 0
    assert np.array_equal(cache.log_emissions, before_e)
    assert np.array_equal(cache.probabilities, before_p)


def test_single_expert_reduces_to_that_expert():
    cache = synthetic_cache()
    one = ExpertCache(cache.log_emissions[:, :, :1], cache.probabilities[:, :, :1], MODELS[:1])
    for cls in (LearnedMarkovDecoder, DiscountedLikelihoodDecoder, ChangePointDecoder):
        decoder = cls(MODELS[:1]).fit_cache(one)
        assert np.allclose(decoder.predict_from_cache(one), one.probabilities[:, :, 0])


def test_extraction_prefix_and_blocks_are_equivalent():
    rng = np.random.default_rng(102)
    d, noise = NoiseModel().sample(rng, 5, 8)
    s, _ = syndromes_and_nl(d, noise)
    full = extract_expert_cache(s, MODELS, n_x=24, block=3)
    small = extract_expert_cache(s[:, :4], MODELS, n_x=24, block=3)
    all_at_once = extract_expert_cache(s, MODELS, n_x=24, block=5)
    assert np.allclose(full.log_emissions[:, :4], small.log_emissions, atol=1e-7)
    assert np.allclose(full.probabilities[:, :4], small.probabilities, atol=1e-7)
    assert np.allclose(full.probabilities, all_at_once.probabilities, atol=2e-6)
    assert full.diagnostics["numerical_resets"] == 0


def test_cached_parity_target_matches_closed_loop_reference():
    from decoders.bayesian.grid_filter import BayesGridDecoder
    from simulator.sim import Simulator

    model = dict(sigma_q=0.20 * L, sigma_m=0.05 * L, rho=0.9)
    rng = np.random.default_rng(103)
    d, noise = NoiseModel(**model).sample(rng, 12, 15)
    s, k = syndromes_and_nl(d, noise)
    cache = extract_expert_cache(s, [model], n_x=32, block=12)
    reference = Simulator(trials=12, rounds=15).run(
        BayesGridDecoder(**model, n_x=32, device="cpu"), d, noise)
    errors = k ^ (cache.probabilities[:, :, 0] > 0.5)
    assert np.array_equal(errors, reference.logical_errors)


def test_label_argument_cannot_change_unsupervised_training():
    # Use synthetic cache for cheap exact fit; the public API explicitly never
    # passes labels through to extraction or fit_cache.
    cache = synthetic_cache()
    decoder = LearnedMarkovDecoder(MODELS)
    decoder._cache = lambda s: cache
    a = decoder.fit(np.zeros((1, 1)), labels=np.array([[0]])).to_dict()
    other = LearnedMarkovDecoder(MODELS)
    other._cache = lambda s: cache
    b = other.fit(np.zeros((1, 1)), labels=np.array([[1]])).to_dict()
    assert a == b


def test_reject_invalid_cache_and_model_mismatch():
    cache = synthetic_cache()
    with pytest.raises(ValueError):
        LearnedMarkovDecoder(MODELS[:1]).fit_cache(cache)
    with pytest.raises(FloatingPointError):
        ExpertCache(np.full((1, 1, 2), np.nan), np.zeros((1, 1, 2)), MODELS)
