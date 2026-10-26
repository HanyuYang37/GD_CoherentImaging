"""Paper-normalized Gaussian likelihood and its squared-amplitude gradient."""

import numpy as np
from scipy.linalg import solve_triangular


def loss_and_grad(s, A, y, sigma_z2):
    """Return float64 scalar F and full s-gradient (n,).

    Inputs are s (n,), A (L,m,n), y (L,m), and noise variance sigma_z2.
    Assume compatible real inputs, positive s, and sigma_z2 > 0.
    F averages log(det(Sigma)) + y.T @ solve(Sigma, y) over looks,
    with Sigma = sigma_z2 * I + A @ diag(s) @ A.T and no factor 1/2.
    """
    s = np.asarray(s, dtype=np.float64)
    A = np.asarray(A, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    L, m, n = A.shape
    noise_covariance = sigma_z2 * np.eye(m, dtype=np.float64)
    loss = np.float64(0.0)
    gradient = np.zeros(n, dtype=np.float64)

    for sensing, observation in zip(A, y):
        covariance = (sensing * s) @ sensing.T + noise_covariance
        chol = np.linalg.cholesky(covariance)
        whitened_A = solve_triangular(chol, sensing, lower=True)       # B: (m,n)
        whitened_y = solve_triangular(chol, observation, lower=True)   # b: (m,)

        loss += 2.0 * np.log(np.diag(chol)).sum() + whitened_y @ whitened_y
        gradient += np.sum(whitened_A**2, axis=0) - (whitened_A.T @ whitened_y)**2

    return loss / L, gradient / L
