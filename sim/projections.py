"""Exact continuous and binary block projections in squared-amplitude coordinates."""

from sim.backend import xp as np


def project_binary_euclidean(v, k, x_min, x_max):
    """Nearest endpoint to each block mean; ties choose the lower level."""
    v = np.asarray(v, dtype=np.float64)
    blocks = np.array_split(v, k)
    sizes = [block.size for block in blocks]
    means = np.stack([block.mean() for block in blocks])
    lower, upper = x_min**2, x_max**2
    levels = np.where(means > (lower + upper) / 2, upper, lower)
    return np.repeat(levels, sizes)


def project_binary_g(v, k, x_min, x_max, m):
    """Exact binary projection in G = I + 11.T/(m+1), without truth labels.

    At fixed high-block counts, the sum penalty is fixed, so the largest
    block means must be high. array_split has at most two block sizes:
    sort within each size and compare all pairs of counts via prefix sums.
    Equal blocks cost O(k log k) time/O(k) space; unequal blocks O(k**2).
    """
    v = np.asarray(v, dtype=np.float64)
    blocks = np.array_split(v, k)
    sizes = [block.size for block in blocks]
    means = np.stack([block.mean() for block in blocks])
    lower, upper = x_min**2, x_max**2
    delta = upper - lower
    q, r = divmod(v.size, k)
    # The first r blocks have q+1 entries; all remaining blocks have q.
    large_order = np.argsort(-means[:r])
    small_order = r + np.argsort(-means[r:])
    large_cost = (q + 1) * delta * (lower + upper - 2 * means[large_order])
    small_cost = q * delta * (lower + upper - 2 * means[small_order])
    large_prefix = np.concatenate((np.zeros(1), np.cumsum(large_cost)))
    small_prefix = np.concatenate((np.zeros(1), np.cumsum(small_cost)))
    high_coordinates = ((q + 1) * np.arange(r + 1)[:, None]
                        + q * np.arange(k - r + 1)[None, :])
    residual_sum = v.size * lower + delta * high_coordinates - v.sum()
    costs = large_prefix[:, None] + small_prefix[None, :] + residual_sum**2 / (m + 1)
    best = int(np.argmin(costs))
    large_count, small_count = divmod(best, k - r + 1)
    levels = np.full(k, lower, dtype=np.float64)
    levels[large_order[:large_count]] = upper
    levels[small_order[:small_count]] = upper
    return np.repeat(levels, sizes)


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
