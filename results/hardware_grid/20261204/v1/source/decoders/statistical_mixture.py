"""Causal lattice-aware Gaussian-sum filtering for the classical shift model.

This is a numerical approximation, not a new physical measurement model.  The
state is (r, epsilon): displacement after *nearest-lattice* correction and the
current correlated increment.  Each measurement has competing real lifts
``s + k*L``.  Conditional on a lift the update is linear Gaussian; the filter
retains a bounded beam of these hypotheses and integrates their probability
over the odd logical cells.  It never observes the true increments or parity.

Beam pruning and a finite lift range are explicit approximations.  Diagnostics
report discarded posterior mass and mass at the lift-range boundary; neither
is a rigorous accumulated error bound.  A parity reserve protects rare logical
branches but does not establish convergence.  The optional contamination
mixture models *readout* outliers, not displacement bursts or Student-t noise.
"""

from dataclasses import asdict, dataclass

import numpy as np
from scipy.special import logsumexp, ndtr

from simulator.noise import L


def _observations(syndromes):
    s = np.asarray(syndromes, dtype=np.float64)
    if s.ndim != 2 or not np.all(np.isfinite(s)):
        raise ValueError("syndromes must be a finite (trials, rounds) array")
    if np.any(np.abs(s) > L / 2 + 1e-12):
        raise ValueError("expected canonical nearest-lattice syndromes")
    return s


def odd_cell_probability(mean, variance):
    """Mass of N(mean, variance) in cells with odd round(r/L).

    The means are reduced modulo 2L; ten standard deviations beyond this
    fundamental domain determine the finite interval sum.  Zero variance
    follows numpy's round convention, as does the simulator.
    """
    mean, variance = np.broadcast_arrays(np.asarray(mean, float), np.asarray(variance, float))
    if not np.all(np.isfinite(mean)) or not np.all(np.isfinite(variance)) or np.any(variance < 0):
        raise ValueError("finite means and nonnegative finite variances required")
    m = np.remainder(mean + L, 2 * L) - L
    sd = np.sqrt(variance)
    nonzero = sd > 0
    safe_sd = np.where(nonzero, sd, 1.0)
    tiles = max(2, int(np.ceil((L + 10 * np.max(sd, initial=0.0)) / (2 * L))) + 1)
    mass = np.zeros_like(m)
    for k in range(-tiles, tiles + 1):
        lo, hi = (2 * k + 0.5) * L, (2 * k + 1.5) * L
        mass += ndtr((hi - m) / safe_sd) - ndtr((lo - m) / safe_sd)
    deterministic = (np.rint(m / L).astype(np.int64) % 2).astype(float)
    return np.clip(np.where(nonzero, mass, deterministic), 0.0, 1.0)


@dataclass
class FixedGaussianSumDecoder:
    """Fixed-noise Gaussian-sum approximation to P(K_t=1 | s_1:t).

    ``sigma_q`` is the *marginal* stationary increment SD; process innovation
    variance is sigma_q**2*(1-rho**2).  Parameters are absolute q units.
    ``outlier_probability`` mixes sigma_m with outlier_scale*sigma_m at each
    readout.  Set zero for the Gaussian observation model.  No parameters are
    learned by ``fit``; it is present for the benchmark's common interface.
    """

    sigma_q: float = 0.20 * L
    sigma_m: float = 0.05 * L
    rho: float = 0.90
    max_components: int = 24
    image_radius: int = 2
    parity_reserve: int = 1
    outlier_probability: float = 0.0
    outlier_scale: float = 6.0

    def __post_init__(self):
        if not np.isfinite(self.sigma_q) or self.sigma_q <= 0:
            raise ValueError("sigma_q must be positive and finite")
        if not np.isfinite(self.sigma_m) or self.sigma_m < 0:
            raise ValueError("sigma_m must be finite and nonnegative")
        if not np.isfinite(self.rho) or abs(self.rho) >= 1:
            raise ValueError("rho must lie strictly between -1 and 1")
        for name, minimum in (("max_components", 2), ("image_radius", 1), ("parity_reserve", 0)):
            value = getattr(self, name)
            if not isinstance(value, (int, np.integer)) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if 2 * self.parity_reserve > self.max_components:
            raise ValueError("parity reserve cannot exceed half the beam")
        if not np.isfinite(self.outlier_probability) or not 0 <= self.outlier_probability < 1:
            raise ValueError("outlier_probability must be in [0, 1)")
        if not np.isfinite(self.outlier_scale) or self.outlier_scale < 1:
            raise ValueError("outlier_scale must be finite and >= 1")
        self.diagnostics_ = {}

    @property
    def name(self):
        return "Gaussian-sum readout-mixture" if self.outlier_probability else "Gaussian-sum"

    def get_config(self):
        return asdict(self)

    def fit(self, syndromes, labels=None):
        _observations(syndromes)
        return self

    def _keep(self, logw, means):
        """Highest-weight beam with a small reserve per mean logical class."""
        keep = min(self.max_components, logw.shape[1])
        order = np.argsort(-logw, axis=1, kind="stable")
        if self.parity_reserve == 0 or keep == logw.shape[1]:
            return order[:, :keep]
        parity = np.rint(means / L).astype(np.int64) % 2
        ordered_parity = np.take_along_axis(parity, order, axis=1)
        rank0 = np.cumsum(ordered_parity == 0, axis=1)
        rank1 = np.cumsum(ordered_parity == 1, axis=1)
        protected_ordered = ((ordered_parity == 0) & (rank0 <= self.parity_reserve)
                             | (ordered_parity == 1) & (rank1 <= self.parity_reserve))
        protected = np.zeros_like(parity, dtype=np.int8)
        np.put_along_axis(protected, order, protected_ordered.astype(np.int8), axis=1)
        # Lexicographic ordering avoids a numeric score bonus with an arbitrary
        # log-likelihood scale.  Retained probabilities always use true weights.
        return np.lexsort((-logw, -protected), axis=1)[:, :keep]

    def predict_proba(self, syndromes):
        s = _observations(syndromes)
        n, rounds = s.shape
        output = np.empty_like(s)
        if n == 0 or rounds == 0:
            self.diagnostics_ = {"rounds": rounds, "trials": n}
            return output

        # Scalars per hypothesis: means r/e, variances rr/ee, covariance re.
        mr = np.zeros((n, 1))
        me = np.zeros((n, 1))
        rr = np.full((n, 1), self.sigma_q ** 2)
        re = rr.copy()
        ee = rr.copy()
        logw = np.zeros((n, 1))
        q = self.sigma_q ** 2 * (1 - self.rho ** 2)
        offsets = np.arange(-self.image_radius, self.image_radius + 1)
        obs_var = [self.sigma_m ** 2]
        obs_weight = [1.0]
        if self.outlier_probability:
            obs_var.append((self.outlier_scale * self.sigma_m) ** 2)
            obs_weight = [1 - self.outlier_probability, self.outlier_probability]
        obs_var = np.asarray(obs_var)[None, None, None, :]
        log_obs_weight = np.log(obs_weight)[None, None, None, :]
        evidence = np.zeros(n)
        max_discarded = 0.0
        mean_discarded = []
        mean_edge_mass = []
        mean_component_count = []

        for t in range(rounds):
            if t:
                mr = mr + self.rho * me
                me = self.rho * me
                rr, re, ee = (rr + 2 * self.rho * re + self.rho ** 2 * ee + q,
                              self.rho * re + self.rho ** 2 * ee + q,
                              self.rho ** 2 * ee + q)
            # Centre each finite lift set around the component prediction.
            centre = np.rint((mr - s[:, t, None]) / L)
            lift = s[:, t, None, None, None] + (centre[:, :, None, None]
                    + offsets[None, None, :, None]) * L
            innovation = lift - mr[:, :, None, None]
            total_var = rr[:, :, None, None] + obs_var
            new_logw = (logw[:, :, None, None] + log_obs_weight
                        - 0.5 * (np.log(2 * np.pi * total_var)
                                 + innovation ** 2 / total_var))
            shape = new_logw.shape
            flat_logw = new_logw.reshape(n, -1)
            logz = logsumexp(flat_logw, axis=1)
            if not np.all(np.isfinite(logz)):
                raise FloatingPointError("Gaussian-sum update lost finite support")
            flat_logw = flat_logw - logz[:, None]
            evidence += logz

            kr = rr[:, :, None, None] / total_var
            ke = re[:, :, None, None] / total_var
            new_mr = mr[:, :, None, None] + kr * innovation - s[:, t, None, None, None]
            new_mr = np.remainder(new_mr + L, 2 * L) - L
            new_me = me[:, :, None, None] + ke * innovation
            new_rr = np.maximum(0.0, rr[:, :, None, None] * (1 - kr))
            new_re = re[:, :, None, None] * (1 - kr)
            new_ee = np.maximum(0.0, ee[:, :, None, None] - ke * re[:, :, None, None])

            mass = np.exp(new_logw - logz[:, None, None, None])
            mean_edge_mass.append(float(np.mean(mass[:, :, [0, -1], :].sum(axis=(1, 2, 3)))))
            indices = self._keep(flat_logw, new_mr.reshape(n, -1))
            kept_logw = np.take_along_axis(flat_logw, indices, axis=1)
            retained_logz = logsumexp(kept_logw, axis=1)
            discarded = np.clip(-np.expm1(retained_logz), 0, 1)
            max_discarded = max(max_discarded, float(discarded.max()))
            mean_discarded.append(float(discarded.mean()))
            mean_component_count.append(indices.shape[1])
            logw = kept_logw - retained_logz[:, None]

            def select(array):
                return np.take_along_axis(np.broadcast_to(array, shape).reshape(n, -1), indices, axis=1)

            mr, me = select(new_mr), select(new_me)
            rr, re, ee = select(new_rr), select(new_re), select(new_ee)
            output[:, t] = np.sum(np.exp(logw) * odd_cell_probability(mr, rr), axis=1)

        self.diagnostics_ = {
            "rounds": rounds, "trials": n,
            "max_single_update_discarded_mass": max_discarded,
            "mean_discarded_mass_by_round": mean_discarded,
            "mean_lift_boundary_mass_by_round": mean_edge_mass,
            "components_by_round": mean_component_count,
            "log_evidence_sum": float(evidence.sum()),
            "approximation": "finite-lift Gaussian beam; per-step discarded mass is not a global error bound",
            "resets": 0,
        }
        if not np.all(np.isfinite(output)):
            raise FloatingPointError("Gaussian-sum decoder produced nonfinite probabilities")
        return np.clip(output, 0.0, 1.0)
