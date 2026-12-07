"""Conventional system identification: multi-start nonlinear least squares.

The ODE is integrated for a candidate (c, k, beta) and the simulated displacement
is matched to the noisy measurements of every training trajectory.
"""
import numpy as np
from scipy.optimize import least_squares

from simulate_system import PARAM_NAMES, TRUE_PARAMS, simulate


def nls_identify(df_train, n_starts=6, seed=0, bounds=((1e-3, 0.1, 0.0), (5.0, 10.0, 5.0))):
    """Return (params, standard_errors, cost) of the best multi-start fit."""
    groups = list(df_train.groupby("condition"))
    conds = [(g.A.iloc[0], g.omega.iloc[0]) for _, g in groups]
    t = groups[0][1].t.to_numpy()
    y = np.stack([g.x_meas.to_numpy() for _, g in groups])

    def residuals(theta):
        x, _ = simulate(theta, conds, t=t, rtol=1e-7, atol=1e-9)
        return (x - y).ravel()

    rng = np.random.default_rng(seed)
    lo, hi = np.array(bounds[0]), np.array(bounds[1])
    # Deterministic first start (same deliberately wrong guess the PINN uses), then random starts.
    starts = [np.array([0.1, 1.0, 0.1])] + [rng.uniform([0.05, 0.5, 0.0], [1.0, 4.0, 2.0])
                                            for _ in range(n_starts - 1)]
    best = None
    for theta0 in starts:
        res = least_squares(residuals, theta0, bounds=(lo, hi), x_scale="jac", method="trf")
        if best is None or res.cost < best.cost:
            best = res

    # Gauss-Newton covariance: s^2 (J^T J)^-1
    dof = max(best.fun.size - best.x.size, 1)
    s2 = 2 * best.cost / dof
    cov = s2 * np.linalg.pinv(best.jac.T @ best.jac)
    return best.x, np.sqrt(np.diag(cov)), best.cost


def relative_errors(params):
    return {n: abs(p - p0) / p0 for n, p, p0 in zip(PARAM_NAMES, params, TRUE_PARAMS)}
