"""CPU-only lookahead. The output is advice, not a replacement for native top-k."""

from dataclasses import dataclass

import numpy as np


def top(scores, count=10):
    idx = np.argpartition(-scores, count - 1, axis=-1)[..., :count]
    order = np.argsort(-np.take_along_axis(scores, idx, axis=-1), axis=-1)
    return np.take_along_axis(idx, order, axis=-1)


def score(logits, bias):
    return 1 / (1 + np.exp(-np.clip(logits, -80, 80))) + bias


@dataclass
class Transport:
    # View axis: source stream reads with their RMS gains removed.
    mean: np.ndarray
    coeff: np.ndarray
    offset: np.ndarray
    gate: np.ndarray
    bias: np.ndarray
    down: np.ndarray | None = None
    up: np.ndarray | None = None

    def logits(self, x):
        u = x - self.mean
        z = (u * self.coeff).sum(axis=-2) @ self.gate + self.offset
        if self.down is not None and self.up is not None:
            z += (u.reshape(*u.shape[:-2], -1) @ self.down) @ self.up
        return z

    def predict(self, x):
        return score(self.logits(x), self.bias)


def fit(x, y, gate, bias, rank=0):
    """Project target read onto the span of causal source reads, independently per channel."""
    mean = x.mean(axis=0)
    u = x - mean
    center = y.mean(axis=0)
    v = y - center
    gram = np.einsum('nid,njd->dij', u, u)
    rhs = np.einsum('nid,nd->di', u, v)
    gram += np.eye(x.shape[1], dtype=np.float32) * (len(x) * 0.001)
    coeff = np.linalg.solve(gram, rhs[..., None]).squeeze(-1).T.copy()
    model = Transport(mean, coeff, center @ gate, gate, bias)
    if rank:
        # Correct only the part of the error visible to the future gate.
        error = (v - (u * coeff).sum(axis=1)) @ gate
        a = u.reshape(len(u), -1)
        kernel = a @ a.T
        ridge = np.trace(kernel) / len(a)
        kernel.flat[::len(a) + 1] += ridge
        dual = np.linalg.solve(kernel, error)
        if rank >= error.shape[1]:
            model.down = a.T @ dual
            model.up = np.eye(error.shape[1], dtype=np.float32)
        else:
            # Range finder on the fitted corrections, not on the large frozen gate.
            fitted = error - ridge * dual
            omega = np.random.default_rng(17).standard_normal((error.shape[1], rank), dtype=np.float32)
            q = np.linalg.qr(fitted.T @ (fitted @ omega), mode='reduced')[0]
            model.down = a.T @ (dual @ q)
            model.up = q.T.copy()
    return model


def contenders(logits, bias, spread):
    """Return top-10 and the per-expert distance to exclusion in logit error units."""
    values = score(logits, bias)
    ids = top(values, 11)
    threshold = np.take_along_axis(values, ids[..., -1:], axis=-1)
    ids = ids[..., :10]
    prob = np.clip(threshold - bias[ids], 1e-7, 1 - 1e-7)
    margin = np.take_along_axis(logits, ids, axis=-1) - np.log(prob / (1 - prob))
    return ids, margin / np.maximum(1e-4, spread[ids])
