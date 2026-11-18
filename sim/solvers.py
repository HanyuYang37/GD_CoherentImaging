"""Paper updates and fixed-step baselines for the block signal class."""

from sim.backend import xp as np

from sim.likelihood import loss_and_grad, tall_loss_and_grad
from sim.projections import (project_euclidean, project_g,
                             project_binary_euclidean, project_binary_g)


def run_pgd(s0, A, y, sigma_z2, k, x_min, x_max, T, method, alpha=None,
            *, prepared_tall=None, loss_grad=None, stop_rtol=None, stop_patience=5,
            signal_model="continuous"):
    """Run T updates from supplied s0 (n,) with fixed A (L,m,n), y (L,m).

    Assume valid model parameters and integer T >= 0. Baselines pgd and
    pgd_g require fixed alpha > 0; alg1 and alg2 ignore alpha.
    Optional prepared_tall is the tuple from prepare_tall_likelihood for
    these same A, y, sigma_z2. Prepare it once outside all trajectory calls
    and pass it to tall alg1/pgd; omitted means the original full likelihood.
    No QR is computed here. Fat methods retain the original likelihood.
    Return float64 histories: s (T+1,n), loss and pg_residual (T+1,).
    A supplied loss_grad(s) overrides likelihood evaluation. With stop_rtol,
    stop after stop_patience consecutive relative amplitude changes below
    the tolerance; histories then contain only the recorded states.
    signal_model selects the feasible class for both projection geometries
    and the residual. Binary experiments retain the original starts at t=0;
    all subsequent states are binary. No signal labels enter this function.
    """
    if method not in ("alg1", "alg2", "pgd", "pgd_g"):
        raise ValueError("method must be alg1, alg2, pgd, or pgd_g")
    if method in ("pgd", "pgd_g") and (alpha is None or not alpha > 0):
        raise ValueError("the baselines require a fixed positive alpha")
    if signal_model == "continuous":
        euclidean, g_projection = project_euclidean, project_g
    elif signal_model == "binary":
        euclidean, g_projection = project_binary_euclidean, project_binary_g
    else:
        raise ValueError("signal_model must be continuous or binary")

    s = np.array(s0, dtype=np.float64, copy=True)
    n = s.size
    m = A.shape[-2]
    if prepared_tall is not None and (m < n or method not in ("alg1", "pgd")):
        raise ValueError("prepared_tall requires m >= n and method alg1 or pgd")
    s_history = np.empty((T + 1, n), dtype=np.float64)
    loss_history = np.empty(T + 1, dtype=np.float64)
    residual_history = np.empty(T + 1, dtype=np.float64)
    if loss_grad is not None:
        evaluate = loss_grad
    elif prepared_tall is None:
        evaluate = lambda state: loss_and_grad(state, A, y, sigma_z2)
    else:
        evaluate = lambda state: tall_loss_and_grad(state, prepared_tall)
    stable = 0

    for t in range(T + 1):
        loss, gradient = evaluate(s)
        s_history[t] = s
        loss_history[t] = loss
        reference = euclidean(s - gradient, k, x_min, x_max)
        residual_history[t] = np.linalg.norm(s - reference) / np.sqrt(n)
        if stop_rtol is not None and t > 0:
            previous = np.sqrt(s_history[t - 1])
            relative_change = np.linalg.norm(np.sqrt(s) - previous) / np.linalg.norm(previous)
            stable = stable + 1 if relative_change <= stop_rtol else 0
            if stable >= stop_patience:
                break
        if t == T:
            break  # Record the final state without taking another update.

        if method == "alg1":
            diagonal_scale = (s + sigma_z2 / m)**2
            s = euclidean(s - diagonal_scale * gradient, k, x_min, x_max)
        elif method == "alg2":
            eta = (s.sum() + sigma_z2)**2 / (m * (m + 1))
            corrected_gradient = gradient - gradient.sum() / (m + n + 1)
            s = g_projection(s - eta * corrected_gradient, k, x_min, x_max, m)
        elif method == "pgd":
            s = euclidean(s - alpha * gradient, k, x_min, x_max)
        else:  # pgd_g: change only the projection, using the supplied alpha.
            s = g_projection(s - alpha * gradient, k, x_min, x_max, m)

    return {"s": s_history[:t + 1], "loss": loss_history[:t + 1],
            "pg_residual": residual_history[:t + 1]}
