"""Forced Duffing oscillator: ground-truth simulation and synthetic sensor data.

    m x'' + c x' + k x + beta x^3 = A cos(omega t),   x(0) = x'(0) = 0

m = 1 and the excitation (A, omega) are known; c, k, beta are the unknowns.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp

M = 1.0
TRUE_PARAMS = (0.3, 2.0, 0.5)  # (c, k, beta), hardening cubic spring
PARAM_NAMES = ("c", "k", "beta")

T_END, DT = 20.0, 0.05
T = np.round(np.arange(0.0, T_END + DT / 2, DT), 10)
X0 = (0.0, 0.0)

# Excitation conditions (A, omega). Linear natural frequency sqrt(k/m) ~ 1.41 rad/s.
TRAIN_CONDITIONS = [(A, w) for A in (0.5, 1.0) for w in (0.8, 1.2, 1.6)]
TEST_CONDITIONS = {
    "interp": [(0.75, 1.0), (0.75, 1.4)],  # inside the training (A, omega) hull
    "extrap": [(1.5, 1.2), (1.0, 2.2)],  # larger amplitude / higher frequency
}
NOISE_LEVELS = (0.0, 0.02, 0.05, 0.10)  # sensor noise std as a fraction of signal std

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def simulate(params, conditions, t=T, rtol=1e-9, atol=1e-11):
    """Integrate all (A, omega) conditions in one vectorised ODE call.

    Returns displacement and velocity arrays of shape (n_conditions, len(t)).
    """
    c, k, beta = params
    A = np.array([a for a, _ in conditions], dtype=float)
    w = np.array([o for _, o in conditions], dtype=float)
    n = len(conditions)

    def rhs(time, y):
        x, v = y[:n], y[n:]
        return np.concatenate([v, (A * np.cos(w * time) - c * v - k * x - beta * x**3) / M])

    y0 = np.concatenate([np.full(n, X0[0]), np.full(n, X0[1])])
    sol = solve_ivp(rhs, (t[0], t[-1]), y0, t_eval=t, method="RK45", rtol=rtol, atol=atol)
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.y[:n], sol.y[n:]


def all_conditions():
    """List of (split, A, omega) for every condition."""
    rows = [("train", A, w) for A, w in TRAIN_CONDITIONS]
    for split, conds in TEST_CONDITIONS.items():
        rows += [(split, A, w) for A, w in conds]
    return rows


def make_dataset(noise_level, seed):
    """Long-format table of clean states and noisy displacement measurements."""
    rng = np.random.default_rng(seed)
    conds = all_conditions()
    x, v = simulate(TRUE_PARAMS, [(A, w) for _, A, w in conds])
    frames = []
    for i, (split, A, w) in enumerate(conds):
        sigma = noise_level * x[i].std()
        frames.append(pd.DataFrame({
            "condition": i, "split": split, "A": A, "omega": w, "t": T,
            "x_true": x[i], "v_true": v[i],
            "x_meas": x[i] + sigma * rng.standard_normal(len(T)),
            "noise_level": noise_level, "seed": seed,
        }))
    return pd.concat(frames, ignore_index=True)


def main():
    DATA_DIR.mkdir(exist_ok=True)
    for eta in NOISE_LEVELS:
        path = DATA_DIR / f"duffing_noise{int(round(eta * 100)):02d}_seed0.csv"
        make_dataset(eta, seed=0).to_csv(path, index=False, float_format="%.6g")
        print("wrote", path)


if __name__ == "__main__":
    main()
