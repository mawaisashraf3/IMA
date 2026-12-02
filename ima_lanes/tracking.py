"""Vectorised independent row filters with measurement uncertainty and expiry."""

import numpy as np


class RowTracker:
    def __init__(self, shape):
        self.state = np.zeros((*shape, 2))
        self.cov = np.broadcast_to(np.diag([0.01, 0.04]), (*shape, 2, 2)).copy()
        self.age = np.full(shape, 3, dtype=int)
        self.eye = np.eye(2)

    def step(self, x, prob, scale, dt, eligible=None):
        if not (0 < dt <= 1):
            raise ValueError("Tracker expects 0 < dt <= 1 second; reset at clip boundaries")
        a = np.array([[1, dt], [0, 1]])
        q = 0.01 * np.array([[dt**3 / 3, dt**2 / 2], [dt**2 / 2, dt]])
        existing = self.age <= 2
        if eligible is None:
            eligible = prob >= 0.5
        measured = eligible & np.isfinite(x) & np.isfinite(scale)
        self.state = self.state @ a.T
        self.cov = a @ self.cov @ a.T + q
        innovation = np.where(measured, x - self.state[..., 0], 0.0)
        variance = np.maximum(2 * np.where(measured, scale, 0.04)**2, 1e-5)
        s = self.cov[..., 0, 0] + variance
        accepted = existing & measured & (innovation**2 <= 6.635 * s)
        gain = self.cov[..., :, 0] / s[..., None]
        k = gain[accepted]
        self.state[accepted] += k * innovation[accepted, None]
        m = self.eye - k[..., :, None] * np.array([1, 0])
        self.cov[accepted] = (m @ self.cov[accepted] @ m.swapaxes(-1, -2)
                              + variance[accepted, None, None] * k[..., :, None] * k[..., None, :])
        new = measured & ~existing
        self.state[new] = np.stack((x[new], np.zeros(new.sum())), -1)
        self.cov[new] = np.diag([0.01, 0.04])
        updated = accepted | new
        self.age = np.where(updated, 0, np.minimum(self.age + 1, 3))
        return np.where(self.age <= 2, self.state[..., 0].clip(0, 1), np.nan), updated


def reliability(prob, scale, fresh):
    """Dimensionless witness score. No support gives zero; not a probability."""
    support = np.where(fresh, prob * np.exp(-scale / 0.04), 0.0).mean(axis=1)
    strongest = np.sort(np.append(support, 0.0))[-2:]
    return float(strongest.mean())
