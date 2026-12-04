import numpy as np
from decoders.statistical_particle import ParticleParityDecoder
from simulator.noise import L


def test_particle_prefix_and_block_invariance():
    s = np.random.default_rng(2).uniform(-.5 * L, .5 * L, (5, 8))
    a = ParticleParityDecoder(particles=128, block=2, seed=17).predict_proba(s)
    b = ParticleParityDecoder(particles=128, block=3, seed=17).predict_proba(s[:, :4])
    np.testing.assert_allclose(a[:, :4], b, atol=1e-14)
    assert np.isfinite(a).all() and np.all((a >= 0) & (a <= 1))


def test_particle_one_round_matches_gaussian_lattice_sum():
    # At y=.45L the competing lifts .45L and -.55L have appreciable mass.
    sq, sm, y = .3 * L, .08 * L, .45 * L
    k = np.arange(-8, 9)
    v = sq**2 + sm**2
    weights = np.exp(-.5 * (y + k * L)**2 / v)
    # Posterior within a lift is concentrated enough that its class is its
    # lift parity here; integrate exactly to account for its finite width.
    from scipy.special import ndtr
    means = sq**2 / v * (y + k * L)
    sd = np.sqrt(sq**2 * sm**2 / v)
    oddmass = np.zeros(len(k))
    for j in range(-7, 8, 2):
        oddmass += ndtr((y + (j + .5)*L - means)/sd) - ndtr((y + (j - .5)*L - means)/sd)
    expected = np.dot(weights, oddmass) / weights.sum()
    p = ParticleParityDecoder(sigma_q=sq, sigma_m=sm, rho=0,
                              particles=60000, seed=4).predict_proba(np.array([[y]]))[0, 0]
    assert abs(p - expected) < .015
