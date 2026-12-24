import math

import numpy as np


def quadratic_expectation(directions, weights, gradient, hessian, step_size):
    """Compare direct averaging with a mean/covariance decomposition.

    Each row is a possible projected direction at the same fixed state.
    The finite distribution may be a quadrature rule. The identity checks
    the decomposition, not the approximation error of that rule.
    """
    d, w, g, h = (np.asarray(x, dtype=np.float64)
                  for x in (directions, weights, gradient, hessian))
    if d.ndim != 2 or not d.size:
        raise ValueError("Expected a nonempty matrix of direction vectors.")
    n, p = d.shape
    if w.shape != (n,) or g.shape != (p,) or h.shape != (p, p):
        raise ValueError("Inconsistent dimensions.")
    if not all(np.isfinite(x).all() for x in (d, w, g, h)):
        raise ValueError("Expected finite inputs.")
    if not math.isfinite(step_size) or step_size <= 0:
        raise ValueError("Expected a positive step size.")
    if np.any(w < 0) or not math.isclose(float(w.sum()), 1.0):
        raise ValueError("Weights must form a probability distribution.")

    mu = w @ d
    centered = d - mu
    cov = centered.T @ (w[:, None] * centered)
    factor = 0.5 * step_size**2
    direct = w @ (-step_size * (d @ g) + factor * np.einsum("ni,ij,nj->n", d, h, d))
    alignment = -step_size * (g @ mu)
    mean_term = factor * (mu @ h @ mu)
    variance_term = factor * np.trace(h @ cov)
    return {
        "direct": float(direct),
        "alignment": float(alignment),
        "mean_curvature": float(mean_term),
        "covariance_curvature": float(variance_term),
        "decomposed": float(alignment + mean_term + variance_term),
    }
