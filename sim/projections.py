"""Continuous block projections in squared-amplitude coordinates."""

from sim.backend import xp as np


def project_euclidean(v, k, x_min, x_max):
    """Project v (n,) onto bounded block levels; return float64 shape (n,).

    Assume finite real v, integer 1 <= k <= n, and 0 < x_min <= x_max.
    """
    v = np.asarray(v, dtype=np.float64)
    blocks = np.array_split(v, k)  # Same contiguous partition as data.py.
    sizes = [block.size for block in blocks]
    means = np.stack([block.mean() for block in blocks])
    levels = np.clip(means, x_min**2, x_max**2)
    return np.repeat(levels, sizes)


def project_g(v, k, x_min, x_max, m):
    """Project v (n,) in G = I + 11.T/(m+1); return float64 shape (n,).

    Assume finite real v, integer 1 <= k <= n, positive integer m,
    and 0 < x_min <= x_max. Bisection uses absolute shift tolerance 1e-12
    (bracket half-width), with at most 100 iterations.
    """
    v = np.asarray(v, dtype=np.float64)
    blocks = np.array_split(v, k)
    sizes = [block.size for block in blocks]
    weights = np.asarray(sizes)
    means = np.stack([block.mean() for block in blocks])
    lower, upper = x_min**2, x_max**2
    total = v.sum()
    shift_lo = (v.size * lower - total) / (m + 1)
    shift_hi = (v.size * upper - total) / (m + 1)

    for _ in range(100):
        shift = shift_lo + 0.5 * (shift_hi - shift_lo)
        levels = np.clip(means - shift, lower, upper)
        residual = (m + 1) * shift - weights @ levels + total
        if residual == 0.0 or 0.5 * (shift_hi - shift_lo) <= 1e-12:
            return np.repeat(levels, sizes)
        if residual < 0.0:
            shift_lo = shift
        else:
            shift_hi = shift

    raise RuntimeError("G-projection bisection did not reach the shift tolerance")
