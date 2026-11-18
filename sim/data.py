"""Real coherent-imaging data with Gaussian, Rademacher, or SORS sensing."""

import numpy as np


SORS_WITHOUT_REPLACEMENT = ("sors_dct_wor", "sors_dct_scaled_wor")
SORS_ENSEMBLES = ("sors_dct", "sors_dct_scaled", *SORS_WITHOUT_REPLACEMENT)


def sample_sensing(n, m, L, rng, *, sensing_mode="varying", ensemble="gaussian"):
    """Draw Gaussian, iid unscaled Rademacher, or signed DCT-II sensing.

    Rademacher entries independently take -1 or +1 with equal probability,
    with no dimension normalization, matching unit-variance Gaussian A.

    SORS uses the orthonormal DCT-II (Delta=sqrt(2)), sampling rows with
    replacement, including when m>n. sors_dct is unscaled; sors_dct_scaled
    uses sqrt(n) HD, giving E[A.T A] = m I, as for unit-variance Gaussian A.
    The *_wor variants instead use a q=max(m,n) DCT: choose m distinct
    rows and, when m>n, n distinct random columns. Scaled *_wor uses
    sqrt(q), preserving E[A.T A]=m I (exactly m I for m>=n).
    Each varying look independently draws the indices and column signs.
    """
    if sensing_mode not in ("fixed", "varying"):
        raise ValueError("sensing_mode must be fixed or varying")
    shape = (m, n) if sensing_mode == "fixed" else (L, m, n)
    if ensemble == "gaussian":
        return rng.standard_normal(shape, dtype=np.float64)
    if ensemble == "rademacher":
        return (2 * rng.integers(2, size=shape) - 1).astype(np.float64)
    if ensemble not in SORS_ENSEMBLES:
        raise ValueError(f"ensemble must be gaussian, rademacher, or one of {SORS_ENSEMBLES}")
    from scipy.fft import dct
    without_replacement = ensemble in SORS_WITHOUT_REPLACEMENT
    q = max(m, n) if without_replacement else n
    F = dct(np.eye(q), type=2, norm="ortho", axis=0)
    if ensemble in ("sors_dct_scaled", "sors_dct_scaled_wor"):
        F *= np.sqrt(q)
    A = np.empty(shape, dtype=np.float64)
    for matrix in ([A] if sensing_mode == "fixed" else A):
        if without_replacement:
            rows = rng.permutation(q)[:m]
            columns = rng.choice(q, size=n, replace=False) if m > n else np.arange(n)
        else:
            rows, columns = rng.integers(n, size=m), np.arange(n)
        signs = 2 * rng.integers(2, size=n) - 1
        matrix[:] = F[np.ix_(rows, columns)] * signs
    return A


def sample_signal(x_min, x_max, n, k, rng, *, signal_model="continuous"):
    """Return float64 x_star (n,) with k contiguous amplitude blocks.

    Assume integer 1 <= k <= n and finite bounds 0 < x_min <= x_max.
    continuous draws uniform amplitudes; binary independently chooses the
    upper amplitude with probability 0.2 (no constraint on the realized count).
    """
    if signal_model == "continuous":
        amplitudes = rng.uniform(x_min, x_max, size=k)
    elif signal_model == "binary":
        amplitudes = np.where(rng.random(k) < 0.2, x_max, x_min)
    else:
        raise ValueError("signal_model must be continuous or binary")
    x_star = np.empty(n, dtype=np.float64)
    # array_split gives the first n % k blocks one extra coordinate.
    for block, amplitude in zip(np.array_split(np.arange(n), k), amplitudes):
        x_star[block] = amplitude
    return x_star


def generate_observations(
    x_star, m, L, sigma_z2, sensing_rng, speckle_rng, noise_rng,
    *, sensing_mode="varying", ensemble="gaussian", return_latents=False,
):
    """Return float64 A (L,m,n), y (L,m) for a supplied truth x_star (n,).

    Fixed sensing returns one A (m,n); varying sensing returns A (L,m,n).
    return_latents also returns the speckle w and additive noise z for reuse.
    Assume positive integer m, L, a finite positive truth of shape (n,),
    and finite sigma_z2 > 0. Pass three independent NumPy generators.
    """
    x_star = np.asarray(x_star, dtype=np.float64)
    n = x_star.size
    A = sample_sensing(n, m, L, sensing_rng, sensing_mode=sensing_mode, ensemble=ensemble)
    w = speckle_rng.standard_normal((L, n), dtype=np.float64)
    z = np.sqrt(sigma_z2) * noise_rng.standard_normal((L, m), dtype=np.float64)
    if sensing_mode == "fixed":
        y = (w * x_star) @ A.T + z
    else:
        y = np.empty((L, m), dtype=np.float64)
        for ell in range(L):
            y[ell] = A[ell] @ (x_star * w[ell]) + z[ell]
    return (A, y, w, z) if return_latents else (A, y)


def generate_dataset(x_min, x_max, n, m, L, k, sigma_z2, seed, repeat_index=0,
                     *, sensing_mode="varying", ensemble="gaussian", return_latents=False,
                     signal_model="continuous"):
    """Return float64 x_star (n,), A (L,m,n), y (L,m) for one repeat.

    seed and repeat_index are nonnegative integers. Four separate streams
    sample the signal, sensing, speckle, and additive noise in that order.
    return_latents=True appends w and z without changing any random draws.
    """
    streams = np.random.SeedSequence([seed, repeat_index]).spawn(4)
    signal_rng, sensing_rng, speckle_rng, noise_rng = (
        np.random.default_rng(stream) for stream in streams
    )
    x_star = sample_signal(x_min, x_max, n, k, signal_rng, signal_model=signal_model)
    observations = generate_observations(
        x_star, m, L, sigma_z2, sensing_rng, speckle_rng, noise_rng,
        sensing_mode=sensing_mode, ensemble=ensemble, return_latents=return_latents,
    )
    return (x_star, *observations)
