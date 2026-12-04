"""Causality and probability controls for the bounded Gaussian-sum decoder."""

import numpy as np
import pytest
from scipy.special import logsumexp

from decoders.statistical_mixture import FixedGaussianSumDecoder, odd_cell_probability
from simulator.fast import syndromes_and_nl
from simulator.noise import L, NoiseModel


def test_noiseless_one_round_matches_lattice_posterior():
    s = np.linspace(-0.49, 0.49, 11)[:, None] * L
    sq = 0.32 * L
    model = FixedGaussianSumDecoder(sigma_q=sq, sigma_m=0, rho=0,
                                   max_components=20, image_radius=6)
    actual = model.predict_proba(s)[:, 0]
    k = np.arange(-20, 21)
    lw = -0.5 * ((s[:, 0, None] + k * L) / sq) ** 2
    expected = np.exp(logsumexp(lw[:, k % 2 == 1], axis=1) - logsumexp(lw, axis=1))
    np.testing.assert_allclose(actual, expected, atol=2e-14)


def test_noiseless_independent_rounds_compose_parity():
    rng = np.random.default_rng(19)
    s = rng.uniform(-0.49, 0.49, (4, 4)) * L
    sq = 0.20 * L
    model = FixedGaussianSumDecoder(sigma_q=sq, sigma_m=0, rho=0,
                                   max_components=1024, image_radius=2)
    actual = model.predict_proba(s)
    k = np.arange(-8, 9)
    lw = -0.5 * ((s[:, :, None] + k * L) / sq) ** 2
    local_p = np.exp(logsumexp(lw[:, :, k % 2 == 1], axis=2) - logsumexp(lw, axis=2))
    expected = (1 - np.cumprod(1 - 2 * local_p, axis=1)) / 2
    np.testing.assert_allclose(actual, expected, atol=5e-13)


@pytest.mark.parametrize("contamination", [0, 0.02])
def test_predictions_are_prefix_causal_and_batch_independent(contamination):
    rng = np.random.default_rng(12)
    d, n = NoiseModel().sample(rng, 7, 12)
    s, _ = syndromes_and_nl(d, n)
    model = FixedGaussianSumDecoder(max_components=12, outlier_probability=contamination)
    full = model.predict_proba(s)
    np.testing.assert_array_equal(full[:, :5], model.predict_proba(s[:, :5]))
    np.testing.assert_allclose(full[:3], model.predict_proba(s[:3]), atol=0, rtol=0)
    assert np.isfinite(full).all()
    assert ((full >= 0) & (full <= 1)).all()


def test_probability_integrates_across_cells_instead_of_rounding_mean():
    assert odd_cell_probability(0.49 * L, (0.10 * L) ** 2) > 0.4
    np.testing.assert_allclose(odd_cell_probability([0, L, 2 * L], 0), [0, 1, 0])
    assert abs(odd_cell_probability(0.2 * L, (3 * L) ** 2) - 0.5) < 1e-12


def test_small_beam_reports_pruned_posterior_mass():
    s = np.full((2, 8), 0.45 * L)
    model = FixedGaussianSumDecoder(max_components=2)
    model.predict_proba(s)
    assert model.diagnostics_["max_single_update_discarded_mass"] > 0
    assert max(model.diagnostics_["components_by_round"]) == 2
    assert model.diagnostics_["resets"] == 0


def test_matches_refined_grid_on_short_moderate_noise_history():
    import torch
    from decoders.bayesian.grid_filter import GridFilter

    rng = np.random.default_rng(44)
    noise = NoiseModel(sigma_q=0.2 * L, sigma_m=0.08 * L, rho=0.7)
    d, n = noise.sample(rng, 3, 4)
    s, _ = syndromes_and_nl(d, n)
    mixture = FixedGaussianSumDecoder(noise.sigma_q, noise.sigma_m, noise.rho,
                                     max_components=256, image_radius=3)
    actual = mixture.predict_proba(s)
    grid = GridFilter(noise.sigma_q, noise.sigma_m, [noise.rho], n_x=192,
                      device=torch.device("cpu"))
    grid.reset(len(s))
    correction = torch.zeros(len(s), dtype=torch.float64)
    expected = []
    for t in range(s.shape[1]):
        st = torch.tensor(s[:, t], dtype=torch.float64)
        expected.append(grid.step(st, correction).numpy())
        correction += st
    # The grid includes a finite-bin observation broadening and logical-cell
    # boundary discretization, so this is a bounded numerical comparison.
    np.testing.assert_allclose(actual, np.stack(expected, axis=1), atol=0.008, rtol=0)


@pytest.mark.parametrize("kwargs", [dict(sigma_q=0), dict(rho=1), dict(sigma_m=-1),
                                    dict(max_components=1), dict(outlier_probability=1)])
def test_invalid_configuration_is_rejected(kwargs):
    with pytest.raises(ValueError):
        FixedGaussianSumDecoder(**kwargs)


def test_invalid_or_empty_observations():
    model = FixedGaussianSumDecoder()
    for s in (np.zeros(3), [[np.nan]], [[L]]):
        with pytest.raises(ValueError):
            model.predict_proba(s)
    assert model.predict_proba(np.empty((0, 3))).shape == (0, 3)
    assert model.predict_proba(np.empty((2, 0))).shape == (2, 0)
