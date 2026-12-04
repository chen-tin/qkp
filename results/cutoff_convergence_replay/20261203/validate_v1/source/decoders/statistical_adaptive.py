"""Causal likelihood aggregation of wrapped-observation Bayesian experts.

The physical experts are the existing independent ``decoders.fast.Bank``
filters, run with the *known nearest-lattice correction history*.  Their
per-round likelihoods and parity probabilities can be cached once and reused.
The aggregators never receive noise increments, schedules or logical labels.

These are switching/discounted mixtures of fixed full-history experts.  They
are NOT an exact switching physical HMM (which would transfer continuous
state between regimes), a GARCH estimator, or exact Bayesian change-point
inference.  Expert physical/parity histories are never reset by an alarm.
Grid accuracy and the finite candidate model set remain approximations.
"""

from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp
import torch

from decoders.fast import Bank
from simulator.noise import L


def default_models():
    """Six candidate regimes; scales are standard deviations in q units."""
    return [dict(sigma_q=sq * L, sigma_m=0.05 * L, rho=rho)
            for sq in (0.14, 0.20, 0.28) for rho in (0.3, 0.9)]


def _models(models):
    result = [dict(sigma_q=float(m["sigma_q"]), sigma_m=float(m["sigma_m"]),
                   rho=float(m["rho"])) for m in models]
    if not result:
        raise ValueError("at least one model is required")
    if any(m["sigma_q"] <= 0 or m["sigma_m"] < 0 or abs(m["rho"]) >= 1
           or not np.isfinite(list(m.values())).all() for m in result):
        raise ValueError("invalid candidate noise parameters")
    return result


@dataclass
class ExpertCache:
    """Causal expert output, arrays indexed (episode, round, model)."""

    log_emissions: np.ndarray
    probabilities: np.ndarray
    models: list
    diagnostics: dict = None

    def __post_init__(self):
        self.log_emissions = np.asarray(self.log_emissions, dtype=np.float64)
        self.probabilities = np.asarray(self.probabilities, dtype=np.float64)
        self.models = _models(self.models)
        shape = self.log_emissions.shape
        if (len(shape) != 3 or min(shape) < 1 or shape[-1] != len(self.models)
                or self.probabilities.shape != shape):
            raise ValueError("expert arrays must have matching nonempty (N,T,M) shapes")
        if not np.isfinite(self.log_emissions).all():
            raise FloatingPointError("expert log likelihoods must be finite")
        if (not np.isfinite(self.probabilities).all()
                or np.any(self.probabilities < -1e-6)
                or np.any(self.probabilities > 1 + 1e-6)):
            raise FloatingPointError("invalid expert parity probabilities")
        self.probabilities = self.probabilities.clip(0, 1)
        self.diagnostics = {} if self.diagnostics is None else dict(self.diagnostics)


def extract_expert_cache(syndromes, models=None, n_x=48, block=32, device="cpu"):
    """Run each physical expert exactly once, without labels or schedules.

    A syndrome at round t is evaluated with C_NL(t-1)=sum(s[:t]), known
    causally.  The returned parity is relative to C_NL(t), i.e. the K target
    returned by ``simulator.fast.syndromes_and_nl``.  Any lost support fails
    the extraction rather than silently treating a reset as valid evidence.
    """
    s = np.asarray(syndromes, dtype=np.float64)
    if s.ndim != 2 or min(s.shape) < 1 or not np.isfinite(s).all():
        raise ValueError("syndromes must be a finite nonempty (N,T) array")
    if block < 1 or n_x < 8 or n_x % 2:
        raise ValueError("positive block and even n_x >= 8 required")
    ms = _models(default_models() if models is None else models)
    dev = torch.device(device)
    loge = np.empty((*s.shape, len(ms)), dtype=np.float64)
    prob = np.empty_like(loge)
    with torch.inference_mode():
        bank = Bank(ms, n_x=n_x, device=dev, joint=False, tf32=False)
        for start in range(0, len(s), block):
            stop = min(start + block, len(s))
            b = stop - start
            bank.reset(b)
            C = torch.zeros(b, device=dev, dtype=torch.float64)
            for t in range(s.shape[1]):
                st = torch.as_tensor(s[start:stop, t], device=dev, dtype=torch.float64)
                previous = bank.evidence.clone()
                pt = bank.step(st, C)
                if bool(bank.bad.any()):
                    raise FloatingPointError(
                        f"expert bank lost support at block={start}, round={t}")
                loge[start:stop, t] = (bank.evidence - previous).T.cpu().numpy()
                prob[start:stop, t] = pt.T.cpu().numpy()
                C = torch.remainder(C + st, 2 * L)
    return ExpertCache(loge, prob, ms, dict(
        n_x=int(n_x), block=int(block), device=str(dev), numerical_resets=0,
        physical_experts="independent full-history wrapped Gaussian grid filters",
        transition_approximation="fixed expert states; aggregate regime weights only",
        grid_convergence="not certified by cache extraction"))


def _initial_transition(m, hazard):
    if not 0 <= hazard < 1:
        raise ValueError("hazard must be in [0,1)")
    if m == 1:
        return np.ones((1, 1))
    matrix = np.full((m, m), hazard / (m - 1))
    np.fill_diagonal(matrix, 1 - hazard)
    return matrix


def _forward(loge, transition, initial, backward=False):
    """Scaled log-space HMM recursion for predictable expert emissions."""
    n, tmax, m = loge.shape
    lt = np.log(np.maximum(transition, 1e-300))
    alpha = np.empty_like(loge)
    scales = np.empty((n, tmax))
    alpha[:, 0] = np.log(np.maximum(initial, 1e-300)) + loge[:, 0]
    scales[:, 0] = logsumexp(alpha[:, 0], axis=1)
    alpha[:, 0] -= scales[:, 0, None]
    for t in range(1, tmax):
        alpha[:, t] = loge[:, t] + logsumexp(
            alpha[:, t - 1, :, None] + lt[None], axis=1)
        scales[:, t] = logsumexp(alpha[:, t], axis=1)
        alpha[:, t] -= scales[:, t, None]
    if not backward:
        return np.exp(alpha), float(scales.sum())
    beta = np.zeros_like(loge)
    counts = np.zeros((m, m))
    for t in range(tmax - 2, -1, -1):
        next_term = loge[:, t + 1] + beta[:, t + 1]
        beta[:, t] = logsumexp(lt[None] + next_term[:, None, :], axis=2)
        beta[:, t] -= scales[:, t + 1, None]
        lx = alpha[:, t, :, None] + lt[None] + next_term[:, None, :]
        lx -= logsumexp(lx, axis=(1, 2))[:, None, None]
        counts += np.exp(lx).sum(axis=0)
    lgamma = alpha + beta
    lgamma -= logsumexp(lgamma, axis=2)[:, :, None]
    return np.exp(lgamma), counts, float(scales.sum())


class _CachedDecoder:
    def __init__(self, models=None, n_x=48, block=32, device="cpu"):
        self.models = _models(default_models() if models is None else models)
        self.n_x, self.block, self.device = int(n_x), int(block), str(device)

    def _cache(self, s):
        return extract_expert_cache(s, self.models, self.n_x, self.block, self.device)

    def _check(self, cache):
        if cache.models != self.models:
            raise ValueError("cache models do not match fitted decoder models")

    def fit(self, syndromes, labels=None):
        """Unsupervised fit: labels, if supplied for a common API, are unused."""
        return self.fit_cache(self._cache(syndromes))

    def predict_proba(self, syndromes):
        return self.predict_from_cache(self._cache(syndromes))

    def to_dict(self):
        return dict(class_name=type(self).__name__, models=self.models,
                    n_x=self.n_x, block=self.block, device=self.device,
                    approximation="switching weights over independent fixed-model filters")


class LearnedMarkovDecoder(_CachedDecoder):
    """EM-fitted transition matrix; forward filtering only at inference.

    EM uses training likelihoods only.  It fits regime aggregation, not
    candidate physical noise parameters, and is not exact joint-state IMM.
    """

    name = "Learned Markov expert mixture"

    def __init__(self, models=None, n_x=48, block=32, device="cpu", hazard=0.02,
                 max_iter=30, tolerance=1e-6):
        super().__init__(models, n_x, block, device)
        self.transition_ = _initial_transition(len(self.models), hazard)
        self.initial_ = np.full(len(self.models), 1 / len(self.models))
        self.max_iter, self.tolerance = int(max_iter), float(tolerance)
        self.log_likelihood_history_ = []

    def fit_cache(self, cache):
        self._check(cache)
        e = cache.log_emissions
        _, old_ll = _forward(e, self.transition_, self.initial_)
        self.log_likelihood_history_ = [old_ll]
        for _ in range(self.max_iter):
            gamma, counts, _ = _forward(e, self.transition_, self.initial_, backward=True)
            candidate_initial = gamma[:, 0].mean(axis=0)
            denominator = counts.sum(axis=1, keepdims=True)
            candidate_transition = np.divide(
                counts, denominator, out=self.transition_.copy(), where=denominator > 0)
            _, ll = _forward(e, candidate_transition, candidate_initial)
            # Roundoff or an ill-conditioned update must never silently lower
            # the retained objective.  Keep the previous parameters instead.
            if ll < old_ll - 1e-8 * max(1, abs(old_ll)):
                break
            self.transition_, self.initial_ = candidate_transition, candidate_initial
            self.log_likelihood_history_.append(ll)
            improvement = ll - old_ll
            old_ll = ll
            if improvement <= self.tolerance * max(1, abs(ll)):
                break
        return self

    def predict_from_cache(self, cache):
        self._check(cache)
        weights, ll = _forward(cache.log_emissions, self.transition_, self.initial_)
        self.last_diagnostics_ = dict(log_likelihood=ll, numerical_resets=0)
        return np.sum(weights * cache.probabilities, axis=2).clip(0, 1)

    def to_dict(self):
        return dict(super().to_dict(), transition=self.transition_.tolist(),
                    initial=self.initial_.tolist(), max_iter=self.max_iter,
                    tolerance=self.tolerance,
                    train_log_likelihood_history=self.log_likelihood_history_)


def _discount_filter(cache, discount, alarms=None):
    n, tmax, m = cache.log_emissions.shape
    logw = np.full((n, m), -np.log(m))
    probs = np.empty((n, tmax))
    surprises = np.empty_like(probs)
    reset_counts = np.zeros(n, dtype=np.int64)
    accumulator = np.zeros(n)
    for t in range(tmax):
        logw *= discount
        logw -= logsumexp(logw, axis=1)[:, None]
        updated = logw + cache.log_emissions[:, t]
        predictive = logsumexp(updated, axis=1)
        logw = updated - predictive[:, None]
        probs[:, t] = np.sum(np.exp(logw) * cache.probabilities[:, t], axis=1)
        surprises[:, t] = -predictive
        if alarms is not None:
            centre, drift, threshold = alarms
            accumulator = np.maximum(0, accumulator + surprises[:, t] - centre - drift)
            triggered = accumulator > threshold
            reset_counts += triggered
            # Alarm affects NEXT prediction.  Expert likelihood/parity arrays
            # are immutable; there is no physical belief reset or data reuse.
            logw[triggered] = -np.log(m)
            accumulator[triggered] = 0
    return probs.clip(0, 1), surprises, reset_counts


class DiscountedLikelihoodDecoder(_CachedDecoder):
    """Causal discounted model likelihoods, a finite-regime volatility proxy.

    This is not GARCH or continuous latent stochastic-volatility inference.
    The forgetting factor is chosen by TRAIN predictive likelihood only.
    """

    name = "Discounted likelihood adaptation"

    def __init__(self, models=None, n_x=48, block=32, device="cpu", discount=0.95,
                 candidates=(0.8, 0.95, 0.995, 1.0)):
        super().__init__(models, n_x, block, device)
        self.discount = float(discount)
        self.candidates = tuple(float(x) for x in candidates)
        if not 0 < self.discount <= 1 or any(not 0 < x <= 1 for x in self.candidates):
            raise ValueError("discount factors must be in (0,1]")
        self.training_scores_ = {}

    def fit_cache(self, cache):
        self._check(cache)
        self.training_scores_ = {}
        for candidate in self.candidates:
            _, surprise, _ = _discount_filter(cache, candidate)
            self.training_scores_[str(candidate)] = -float(surprise.sum())
        if self.training_scores_:
            self.discount = float(max(self.training_scores_, key=self.training_scores_.get))
        return self

    def predict_from_cache(self, cache):
        self._check(cache)
        p, surprise, _ = _discount_filter(cache, self.discount)
        self.last_diagnostics_ = dict(log_likelihood=-float(surprise.sum()),
                                      numerical_resets=0)
        return p

    def to_dict(self):
        return dict(super().to_dict(), discount=self.discount,
                    train_predictive_log_likelihoods=self.training_scores_,
                    candidates=list(self.candidates))


class ChangePointDecoder(_CachedDecoder):
    """CUSUM surprise alarm resetting only next-round parameter weights.

    Threshold, centring and drift are calibrated on TRAIN episodes.  This
    heuristic is not the Adams--MacKay run-length-posterior algorithm.
    """

    name = "CUSUM likelihood adaptation"

    def __init__(self, models=None, n_x=48, block=32, device="cpu", discount=0.99,
                 false_alarm_quantile=0.99):
        super().__init__(models, n_x, block, device)
        if not 0 < discount <= 1 or not 0 < false_alarm_quantile < 1:
            raise ValueError("invalid discount or false-alarm quantile")
        self.discount = float(discount)
        self.false_alarm_quantile = float(false_alarm_quantile)
        self.centre_ = None
        self.drift_ = None
        self.threshold_ = None

    def fit_cache(self, cache):
        self._check(cache)
        _, surprise, _ = _discount_filter(cache, self.discount)
        self.centre_ = float(surprise.mean())
        sd = float(surprise.std())
        self.drift_ = 0.5 * max(sd, 1e-9)
        g = np.zeros(len(surprise))
        maximum = np.zeros_like(g)
        for t in range(surprise.shape[1]):
            g = np.maximum(0, g + surprise[:, t] - self.centre_ - self.drift_)
            maximum = np.maximum(maximum, g)
        self.threshold_ = max(float(np.quantile(maximum, self.false_alarm_quantile)),
                              3 * max(sd, 1e-9))
        return self

    def predict_from_cache(self, cache):
        self._check(cache)
        if self.threshold_ is None:
            raise RuntimeError("fit the training calibration before prediction")
        p, surprise, resets = _discount_filter(
            cache, self.discount, (self.centre_, self.drift_, self.threshold_))
        self.last_diagnostics_ = dict(log_likelihood=-float(surprise.sum()),
                                      parameter_weight_resets=int(resets.sum()),
                                      episodes_with_alarm=int((resets > 0).sum()),
                                      physical_state_resets=0, numerical_resets=0)
        return p

    def to_dict(self):
        return dict(super().to_dict(), discount=self.discount,
                    false_alarm_quantile=self.false_alarm_quantile,
                    train_surprise_centre=self.centre_, train_surprise_drift=self.drift_,
                    train_cusum_threshold=self.threshold_)
