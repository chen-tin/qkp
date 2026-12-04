"""Bootstrap particle approximation to the classical wrapped-displacement HMM.

Input is the canonical nearest-lattice syndrome history; output is the posterior
probability of the NL logical parity, not a correction or a forecast of eps.
Finite particle populations can lose rare logical classes. This implementation
is a convergence diagnostic/candidate, not a certified Bayes reference.
"""

import numpy as np
from scipy.special import logsumexp

from simulator.noise import L


class ParticleParityDecoder:
    def __init__(self, sigma_q=.20 * L, sigma_m=.05 * L, rho=.90,
                 particles=512, seed=0, block=32, ess_fraction=.5):
        if sigma_q <= 0 or sigma_m <= 0 or abs(rho) >= 1:
            raise ValueError("positive noise SDs and |rho|<1 required")
        if particles < 2 or block < 1 or not 0 < ess_fraction <= 1:
            raise ValueError("invalid particle population/block/ESS threshold")
        self.sigma_q, self.sigma_m, self.rho = sigma_q, sigma_m, rho
        self.particles, self.seed, self.block = particles, seed, block
        self.ess_fraction = ess_fraction

    def fit(self, syndromes, labels=None):
        return self

    def predict_proba(self, syndromes):
        s = np.asarray(syndromes, dtype=float)
        if s.ndim != 2 or not np.isfinite(s).all():
            raise ValueError("finite (trials, rounds) syndromes required")
        out = np.empty(s.shape)
        min_ess, resampled = float(self.particles), 0
        innovation = self.sigma_q * np.sqrt(1 - self.rho ** 2)
        for start in range(0, len(s), self.block):
            stop = min(start + self.block, len(s))
            # Independent per-episode streams also make results invariant to
            # evaluation blocking and to appending other episodes.
            rngs = [np.random.default_rng(np.random.SeedSequence(
                self.seed, spawn_key=(i,))) for i in range(start, stop)]
            b = stop - start
            eps = np.stack([r.normal(0, self.sigma_q, self.particles) for r in rngs])
            x = np.zeros((b, self.particles))
            logw = np.full_like(x, -np.log(self.particles))
            C = np.zeros(b)
            for t in range(s.shape[1]):
                if t:
                    z = np.stack([r.normal(size=self.particles) for r in rngs])
                    eps = self.rho * eps + innovation * z
                x = np.remainder(x + eps, 2 * L)
                observed = s[start:stop, t] + C
                delta = np.remainder(observed[:, None] - x + L / 2, L) - L / 2
                # Five periodic Gaussian images; adequate for registered .05L
                # assumed readout SD. Keep likelihood normalized in log-space.
                images = np.stack([-.5 * ((delta + k * L) / self.sigma_m) ** 2
                                   for k in (-2, -1, 0, 1, 2)])
                logw += logsumexp(images, axis=0)
                Z = logsumexp(logw, axis=1)
                if not np.isfinite(Z).all():
                    raise FloatingPointError("particle likelihood normalization failed")
                logw -= Z[:, None]
                w = np.exp(logw)
                C = np.remainder(C + s[start:stop, t], 2 * L)
                odd = (np.rint((x - C[:, None]) / L).astype(np.int64) % 2) == 1
                out[start:stop, t] = np.sum(w * odd, axis=1)
                ess = 1 / np.sum(w * w, axis=1)
                min_ess = min(min_ess, float(ess.min()))
                for row in np.flatnonzero(ess < self.ess_fraction * self.particles):
                    cdf = np.cumsum(w[row]); cdf[-1] = 1.
                    u = (rngs[row].random() + np.arange(self.particles)) / self.particles
                    index = np.searchsorted(cdf, u)
                    x[row] = x[row, index]
                    eps[row] = eps[row, index]
                    logw[row] = -np.log(self.particles)
                    resampled += 1
        self.diagnostics_ = dict(min_ess=min_ess, resampling_events=resampled,
                                 particles=self.particles, invalid_normalizations=0,
                                 rare_parity_extinction_possible=True)
        return out
