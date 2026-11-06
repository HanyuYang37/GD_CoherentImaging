"""Paper-normalized Gaussian likelihood and its squared-amplitude gradient."""

from functools import partial

from sim.backend import xp as np, solve_triangular


def prepare_projected_design(A):
    """Thin QR without inverting R; valid for repeated SORS rows and any rank."""
    matrices = A[None] if A.ndim == 2 else A
    return [np.linalg.qr(matrix, mode="reduced") for matrix in matrices]


def projected_prefix_likelihoods(A, y, sigma_z2, k, looks, *, design=None):
    """Exact noise-regularized QR likelihood, including rank-deficient A.

    With A=UR, retain v=U.T y and covariance R diag(s) R.T + sigma_z2 I.
    The omitted orthogonal complement contributes only an s-independent
    log determinant and residual norm. No singular-value threshold or jitter.
    Fixed sensing uses block kernels and cumulative observation moments.
    """
    matrices = A[None] if A.ndim == 2 else A
    # Stream QRs for large look sweeps: retaining every U duplicates the
    # entire sensing tensor. Explicit designs are reused only for k/noise.
    if design is None:
        design = (np.linalg.qr(matrix, mode="reduced") for matrix in matrices)
    factors, samples, offsets = [], [], []
    for ell, ((U, R), matrix) in enumerate(zip(design, matrices)):
        observations = y if A.ndim == 2 else y[ell:ell + 1]
        projected = observations @ U
        residual = observations - projected @ U.T
        offsets.append((matrix.shape[0] - R.shape[0]) * np.log(sigma_z2)
                       + np.sum(residual**2, axis=1) / sigma_z2)
        factors.append(R)
        samples.append(projected)
    if A.ndim == 2:
        R, samples = factors[0], samples[0]
        blocks = np.array_split(R, k, axis=1)
        sizes = [block.shape[1] for block in blocks]
        starts = np.asarray([sum(sizes[:j]) for j in range(k)])
        evaluate = partial(fixed_fat_loss_and_grad,
                           kernels=np.stack([block @ block.T for block in blocks]),
                           sizes=sizes, starts=starts, sigma_z2=sigma_z2)
        moment_sum = np.zeros((R.shape[0], R.shape[0]), dtype=np.float64)
        offset_sum = np.cumsum(offsets[0])
        previous = 0
        for L in looks:
            chunk = samples[previous:L]
            moment_sum += chunk.T @ chunk
            yield L, partial(evaluate, moment=moment_sum / L,
                             constant=offset_sum[L - 1] / L)
            previous = L
    else:
        factors, samples = np.stack(factors), np.concatenate(samples)
        offset_sum = np.cumsum(np.concatenate(offsets))
        for L in looks:
            yield L, partial(projected_loss_and_grad, A=factors[:L], y=samples[:L],
                             sigma_z2=sigma_z2, constant=offset_sum[L - 1] / L)


def projected_loss_and_grad(s, *, A, y, sigma_z2, constant):
    loss, gradient = loss_and_grad(s, A, y, sigma_z2)
    return loss + constant, gradient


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


def prepare_tall_design(A, sigma_z2):
    """Cache the tall sensing reduction when observations change across k."""
    _, m, n = A.shape
    design = []
    for sensing in A:
        U, R = np.linalg.qr(sensing, mode="reduced")
        inverse_R = solve_triangular(R, np.eye(n), lower=False)
        noise = sigma_z2 * (inverse_R @ inverse_R.T)
        offset = 2 * np.log(np.abs(np.diag(R))).sum() + (m - n) * np.log(sigma_z2)
        design.append((U, R, noise, offset))
    return design


def prepare_tall_likelihood(A, y, sigma_z2, *, return_offsets=False, design=None):
    """Prepare (u, B, constant) once for fixed tall data, using thin QR.

    Assume float64-compatible A (L,m,n), y (L,m), m >= n, full column
    rank for each look, and sigma_z2 > 0. Return float64 u (L,n),
    B (L,n,n), and a scalar constant; no truth or candidate s is used.
    Reuse this tuple across iterations, starts, and stepsizes for this dataset.
    With return_offsets=True, return the per-look constants instead of their
    average, allowing exact prefix likelihoods without repeating QR work.
    Optional design comes from prepare_tall_design for the same A and noise.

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
    offsets = np.empty(L, dtype=np.float64)
    for ell, (sensing, observation) in enumerate(zip(A, y)):
        if design is None:
            U, R = np.linalg.qr(sensing, mode="reduced")
            inverse_R = solve_triangular(R, identity, lower=False)
            noise = sigma_z2 * (inverse_R @ inverse_R.T)
            offset = 2 * np.log(np.abs(np.diag(R))).sum() + (m - n) * np.log(sigma_z2)
        else:
            U, R, noise, offset = design[ell]
        projected_y = U.T @ observation                # (n,).
        u[ell] = solve_triangular(R, projected_y, lower=False)
        B[ell] = noise
        residual = observation - U @ projected_y       # (m,), no complement needed.
        offsets[ell] = offset + residual @ residual / sigma_z2

    return u, B, offsets if return_offsets else offsets.mean()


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


def covariance_terms(covariance, moment):
    """Return F, Q, Q S from one Cholesky factorization; Q = covariance^{-1}."""
    chol = np.linalg.cholesky(covariance)
    inverse_chol = solve_triangular(chol, np.eye(len(chol)), lower=True)
    precision = inverse_chol.T @ inverse_chol
    loss = 2 * np.log(np.diag(chol)).sum() + np.sum(precision * moment.T)
    return loss, precision, precision @ moment


def fixed_tall_loss_and_grad(s, *, noise, moment, constant):
    covariance = noise.copy()
    covariance[np.diag_indices(s.size)] += s
    loss, precision, product = covariance_terms(covariance, moment)
    # Only the diagonal of Q S Q is needed, avoiding a second dense product.
    gradient = np.diag(precision) - np.sum(product * precision.T, axis=1)
    return loss + constant, gradient


def fixed_fat_loss_and_grad(s, *, kernels, sizes, starts, sigma_z2, moment, constant):
    """Return F and block-averaged ambient gradient for feasible block states.

    Block derivatives are traces against cached A_j A_j.T. Dividing by block
    sizes preserves all four projected updates and their PG residuals exactly.
    """
    covariance = np.tensordot(s[starts], kernels, axes=1)
    covariance[np.diag_indices(covariance.shape[0])] += sigma_z2
    loss, precision, product = covariance_terms(covariance, moment)
    score = precision - product @ precision
    block_gradient = np.einsum("ij,kji->k", score, kernels) / np.asarray(sizes)
    return loss + constant, np.repeat(block_gradient, sizes)


def prepare_fixed_likelihood(A, y, sigma_z2, k):
    """Prepare shared A once; return samples, per-look offsets and evaluator."""
    m, n = A.shape
    if m >= n:
        U, R = np.linalg.qr(A, mode="reduced")
        projected = y @ U
        samples = solve_triangular(R, projected.T, lower=False).T
        inverse_R = solve_triangular(R, np.eye(n), lower=False)
        noise = sigma_z2 * (inverse_R @ inverse_R.T)
        residual = y - projected @ U.T
        offsets = (2 * np.log(np.abs(np.diag(R))).sum()
                   + (m - n) * np.log(sigma_z2)
                   + np.sum(residual**2, axis=1) / sigma_z2)
        return samples, offsets, partial(fixed_tall_loss_and_grad, noise=noise)

    blocks = np.array_split(A, k, axis=1)
    sizes = [block.shape[1] for block in blocks]
    starts = np.asarray([sum(sizes[:j]) for j in range(k)])
    kernels = np.stack([block @ block.T for block in blocks])
    evaluate = partial(fixed_fat_loss_and_grad, kernels=kernels, sizes=sizes,
                       starts=starts, sigma_z2=sigma_z2)
    return y, np.zeros(len(y), dtype=np.float64), evaluate


def prefix_likelihoods(A, y, sigma_z2, k, looks):
    """Yield (L, loss_grad) for ascending nested prefixes, sharing preparation.

    Fixed A has shape (m,n); varying A has shape (L_max,m,n). In fixed mode,
    update the uncentered second moment only with newly added observations.
    """
    if A.ndim == 2:
        samples, offsets, evaluate = prepare_fixed_likelihood(A, y, sigma_z2, k)
        moment_sum = np.zeros((samples.shape[1], samples.shape[1]), dtype=np.float64)
        offset_sum = np.cumsum(offsets)
        previous = 0
        for L in looks:
            chunk = samples[previous:L]
            moment_sum += chunk.T @ chunk
            yield L, partial(evaluate, moment=moment_sum / L, constant=offset_sum[L - 1] / L)
            previous = L
        return

    if A.shape[1] >= A.shape[2]:
        u, noise, offsets = prepare_tall_likelihood(A, y, sigma_z2, return_offsets=True)
        offset_sum = np.cumsum(offsets)
        for L in looks:
            prepared = (u[:L], noise[:L], offset_sum[L - 1] / L)
            yield L, partial(tall_loss_and_grad, prepared=prepared)
    else:
        for L in looks:
            yield L, partial(loss_and_grad, A=A[:L], y=y[:L], sigma_z2=sigma_z2)
