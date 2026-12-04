"""Small causal logistic baselines for the scalar GKP displacement model.

Inputs are *canonical nearest-lattice* syndrome arrays, not observations from
an arbitrary continuous controller. Labels are the corresponding cumulative
nearest-lattice logical parity K from simulator.fast.syndromes_and_nl.

``target='parity'`` directly estimates K_t from a fixed syndrome window,
elapsed time, and the known cumulative nearest-lattice correction phase. This
is a limited feature model, not an exact sufficient statistic of AR(1) noise.
``target='jump'`` estimates K_t XOR K_(t-1), then composes those probabilities
assuming conditional independence. That assumption need not hold, so the
second model is a deliberately simple recurrent baseline, not exact Bayes.
Both variants fit on synthetic labels, but use syndromes alone at inference.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from simulator.noise import L


def _syndromes(values):
    result = np.asarray(values, dtype=np.float64)
    if result.ndim != 2 or min(result.shape) < 1:
        raise ValueError("syndromes must have nonempty (trials, rounds) shape")
    if not np.isfinite(result).all():
        raise ValueError("syndromes must be finite")
    if np.any(np.abs(result) > L * (0.5 + 1e-10)):
        raise ValueError("expected canonical syndromes within one lattice cell")
    return result


class CircularLogisticDecoder:
    """Regularized logistic classification with train-only feature scaling.

    ``l2`` multiplies one half the coefficient squared norm in the *mean*
    cross-entropy objective. The intercept is unpenalized. Uniform row sampling
    is independent of the labels, preserving class prevalence. Neither the
    training seed nor a prediction call accesses hidden noise or labels.
    """

    def __init__(self, seed=0, window=8, target="parity", l2=1e-3,
                 max_train_rows=100_000, max_iter=120, prediction_chunk=32_768):
        if window < 1 or int(window) != window:
            raise ValueError("window must be a positive integer")
        if target not in ("parity", "jump"):
            raise ValueError("target must be parity or jump")
        if not np.isfinite(l2) or l2 <= 0:
            raise ValueError("l2 must be finite and positive")
        if min(max_train_rows, max_iter, prediction_chunk) < 1:
            raise ValueError("row, iteration and chunk limits must be positive")
        self.seed = int(seed)
        self.window = int(window)
        self.target = target
        self.l2 = float(l2)
        self.max_train_rows = int(max_train_rows)
        self.max_iter = int(max_iter)
        self.prediction_chunk = int(prediction_chunk)
        self.name = f"Logistic ({'direct parity' if target == 'parity' else 'jump composition'})"

    def config(self):
        return {key: getattr(self, key) for key in
                ("seed", "window", "target", "l2", "max_train_rows", "max_iter",
                 "prediction_chunk")}

    def _features(self, s, indices, cumulative):
        """Build selected causal rows without materializing the full dataset."""
        n, t = np.divmod(np.asarray(indices), s.shape[1])
        lag = np.arange(self.window)
        past = t[:, None] - lag[None, :]
        valid = past >= 0
        raw = s[n[:, None], np.maximum(past, 0)] / L
        raw = np.where(valid, raw, 0.0)
        sine = np.sin(2 * np.pi * raw) * valid
        cosine = np.cos(2 * np.pi * raw) * valid
        pieces = [raw, sine, cosine, raw ** 2, valid.astype(np.float64)]
        # Even interactions can capture correlated same/opposite-sign patterns
        # under the model's displacement-inversion symmetry.
        if self.window > 1:
            pair_valid = valid[:, 1:]
            pieces.extend([
                raw[:, :1] * raw[:, 1:],
                sine[:, :1] * sine[:, 1:],
                cosine[:, :1] * cosine[:, 1:],
                np.cos(2 * np.pi * (raw[:, :1] - raw[:, 1:])) * pair_valid,
            ])
        correction = cumulative[n, t] / L
        pieces.extend([
            np.log1p(t)[:, None] / np.log(101.0),
            np.cos(np.pi * correction)[:, None],
            np.sin(np.pi * correction)[:, None],
        ])
        return np.concatenate(pieces, axis=1)

    def fit(self, syndromes, labels):
        """Fit on one training split; hyperparameters are fixed by the caller."""
        s = _syndromes(syndromes)
        y = np.asarray(labels)
        if y.shape != s.shape or not np.isin(y, (0, 1)).all():
            raise ValueError("labels must be binary with the syndrome shape")
        y = y.astype(np.float64)
        if self.target == "jump":
            y = np.not_equal(y, np.pad(y[:, :-1], ((0, 0), (1, 0)))).astype(float)
        count = min(s.size, self.max_train_rows)
        rng = np.random.default_rng(self.seed)
        indices = (np.arange(s.size) if count == s.size else
                   np.sort(rng.choice(s.size, count, replace=False)))
        features = self._features(s, indices, np.cumsum(s, axis=1))
        y = y.ravel()[indices]
        self.mean_ = features.mean(axis=0)
        self.scale_ = features.std(axis=0)
        self.scale_[self.scale_ < 1e-10] = 1.0
        features -= self.mean_
        features /= self.scale_
        features = np.ascontiguousarray(features)
        initial = np.zeros(features.shape[1] + 1)
        prevalence = (y.sum() + 0.5) / (count + 1)
        initial[-1] = np.log(prevalence) - np.log1p(-prevalence)

        def objective(parameters):
            logits = features @ parameters[:-1] + parameters[-1]
            residual = expit(logits) - y
            loss = (np.logaddexp(0, logits) - y * logits).mean()
            loss += 0.5 * self.l2 * np.dot(parameters[:-1], parameters[:-1])
            gradient = np.empty_like(parameters)
            gradient[:-1] = features.T @ residual / count + self.l2 * parameters[:-1]
            gradient[-1] = residual.mean()
            return loss, gradient

        # Constant-label fits remain finite, with an explicitly smoothed prior.
        constant = bool(np.all(y == y[0]))
        if constant:
            parameters = initial
            success, iterations, message = True, 0, "constant labels: Jeffreys-smoothed prior"
        else:
            result = minimize(objective, initial, method="L-BFGS-B", jac=True,
                              options={"maxiter": self.max_iter, "ftol": 1e-10,
                                       "gtol": 1e-6, "maxls": 30})
            parameters = result.x
            success, iterations, message = bool(result.success), int(result.nit), str(result.message)
        if not np.isfinite(parameters).all():
            raise FloatingPointError("non-finite fitted logistic coefficients")
        self.coef_ = parameters[:-1].copy()
        self.intercept_ = float(parameters[-1])
        self.fit_info_ = {
            "converged": success, "iterations": iterations, "message": message,
            "training_rows_available": int(s.size), "training_rows_used": count,
            "sampled_positive_count": int(y.sum()), "n_features": len(self.coef_),
            "objective": float(objective(parameters)[0]),
            "feature_version": "causal-circular-lags-interactions-prefix-v1",
            "jump_composition_independence_approximation": self.target == "jump",
        }
        return self

    def predict_local_proba(self, syndromes):
        """Return the fitted head's parity or local-jump probabilities."""
        if not hasattr(self, "coef_"):
            raise RuntimeError("fit or load the decoder before prediction")
        s = _syndromes(syndromes)
        cumulative = np.cumsum(s, axis=1)
        output = np.empty(s.size)
        for start in range(0, s.size, self.prediction_chunk):
            stop = min(start + self.prediction_chunk, s.size)
            features = self._features(s, np.arange(start, stop), cumulative)
            features -= self.mean_
            features /= self.scale_
            output[start:stop] = expit(features @ self.coef_ + self.intercept_)
        return output.reshape(s.shape)

    def predict_proba(self, syndromes):
        """Estimate P(K_t=1 | s_1:t); all returned columns are causal."""
        probability = self.predict_local_proba(syndromes)
        if self.target == "jump":
            # E[(-1)^K_t] = product E[(-1)^jump_t] under independence.
            probability = (1 - np.cumprod(1 - 2 * probability, axis=1)) * 0.5
        return probability

    def save(self, path):
        """Save coefficients/config without pickle or executable objects."""
        if not hasattr(self, "coef_"):
            raise RuntimeError("cannot save an unfitted decoder")
        payload = {"format": "circular-logistic-v1", "config": self.config(),
                   "fit_info": self.fit_info_}
        with Path(path).open("wb") as handle:
            np.savez_compressed(handle, metadata=np.array(json.dumps(payload)),
                                mean=self.mean_, scale=self.scale_, coef=self.coef_,
                                intercept=np.array(self.intercept_))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as saved:
            metadata = json.loads(str(saved["metadata"]))
            if metadata.get("format") != "circular-logistic-v1":
                raise ValueError("unsupported logistic checkpoint format")
            decoder = cls(**metadata["config"])
            decoder.mean_ = saved["mean"].copy()
            decoder.scale_ = saved["scale"].copy()
            decoder.coef_ = saved["coef"].copy()
            decoder.intercept_ = float(saved["intercept"])
            decoder.fit_info_ = metadata["fit_info"]
        arrays = (decoder.mean_, decoder.scale_, decoder.coef_)
        if not all(np.isfinite(x).all() for x in arrays) or not np.isfinite(decoder.intercept_):
            raise ValueError("non-finite logistic checkpoint")
        if (not decoder.mean_.shape == decoder.scale_.shape == decoder.coef_.shape or
                decoder.coef_.ndim != 1 or np.any(decoder.scale_ <= 0)):
            raise ValueError("invalid logistic checkpoint shapes or scales")
        return decoder
