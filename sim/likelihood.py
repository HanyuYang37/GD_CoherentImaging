"""Paper-normalized Gaussian likelihood and its squared-amplitude gradient."""

from sim.backend import xp as np, solve_triangular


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
    loss = np.zeros((), dtype=np.float64)
    gradient = np.zeros(n, dtype=np.float64)

    for sensing, observation in zip(A, y):
        covariance = (sensing * s) @ sensing.T + noise_covariance
        chol = np.linalg.cholesky(covariance)
        whitened_A = solve_triangular(chol, sensing, lower=True)       # B: (m,n)
        whitened_y = solve_triangular(chol, observation, lower=True)   # b: (m,)

        loss += 2.0 * np.log(np.diag(chol)).sum() + whitened_y @ whitened_y
        gradient += np.sum(whitened_A**2, axis=0) - (whitened_A.T @ whitened_y)**2

    return loss / L, gradient / L


def prepare_tall_likelihood(A, y, sigma_z2):
    """Prepare (u, B, constant) once for fixed tall data, using thin QR.

    Assume float64-compatible A (L,m,n), y (L,m), m >= n, full column
    rank for each look, and sigma_z2 > 0. Return float64 u (L,n),
    B (L,n,n), and a scalar constant; no truth or candidate s is used.
    Reuse this tuple across iterations, starts, and stepsizes for this dataset.

    Proof of the exact reduction: with A = U R, U.T U = I, and
    C = diag(s) + sigma_z2 R^{-1} R^{-T},
      Sigma = U (R C R.T) U.T + sigma_z2 (I - U U.T).
    The two orthogonal subspaces give
      logdet(Sigma) = logdet(C) + 2 sum(log(abs(diag(R))))
                     + (m-n) log(sigma_z2),
      y.T Sigma^{-1} y = u.T C^{-1} u + ||y - U U.T y||^2 / sigma_z2,
    where u = R^{-1} U.T y. Averaging the s-independent terms gives
    constant, restoring the original likelihood with no factor of 1/2.
    """
    A = np.asarray(A, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    L, m, n = A.shape
    if m < n:
        raise ValueError("tall likelihood preparation requires m >= n")

    u = np.empty((L, n), dtype=np.float64)
    B = np.empty((L, n, n), dtype=np.float64)
    identity = np.eye(n, dtype=np.float64)
    constant = np.zeros((), dtype=np.float64)
    for ell, (sensing, observation) in enumerate(zip(A, y)):
        U, R = np.linalg.qr(sensing, mode="reduced")  # U: (m,n), R: (n,n).
        projected_y = U.T @ observation                # (n,).
        u[ell] = solve_triangular(R, projected_y, lower=False)
        inverse_R = solve_triangular(R, identity, lower=False)
        B[ell] = sigma_z2 * (inverse_R @ inverse_R.T)
        residual = observation - U @ projected_y       # (m,), no complement needed.
        constant += (2.0 * np.log(np.abs(np.diag(R))).sum()
                     + (m - n) * np.log(sigma_z2)
                     + residual @ residual / sigma_z2)

    return u, B, constant / L


def tall_loss_and_grad(s, prepared):
    """Return the original likelihood and exact gradient from prepared tall data.

    s is (n,); prepared is (u (L,n), B (L,n,n), scalar constant) returned
    by prepare_tall_likelihood for the same fixed A, y, sigma_z2.
    Assume positive s. Each C = diag(s) + B is factored as H H.T.
    For Q = C^{-1} = H^{-T} H^{-1}, diag(Q) is the squared column norm
    of H^{-1}; this uses all columns, not a diagonal approximation.
    Differentiating logdet(C) + u.T Q u gives diag(Q) - (Q u)**2.
    Average over looks only. Copy B per look before adding s so the
    prepared matrices remain unchanged across evaluations/trajectories.
    """
    s = np.asarray(s, dtype=np.float64)
    u, B, constant = prepared
    L, n = u.shape
    identity = np.eye(n, dtype=np.float64)
    diagonal = np.diag_indices(n)
    loss = np.zeros((), dtype=np.float64)
    gradient = np.zeros(n, dtype=np.float64)
    for observation, noise in zip(u, B):
        covariance = noise.copy()                     # C: (n,n).
        covariance[diagonal] += s
        chol = np.linalg.cholesky(covariance)
        inverse_chol = solve_triangular(chol, identity, lower=True)
        whitened_u = solve_triangular(chol, observation, lower=True)
        solved_u = solve_triangular(chol.T, whitened_u, lower=False)  # Q u: (n,).
        loss += 2.0 * np.log(np.diag(chol)).sum() + whitened_u @ whitened_u
        gradient += np.sum(inverse_chol**2, axis=0) - solved_u**2

    return loss / L + constant, gradient / L
