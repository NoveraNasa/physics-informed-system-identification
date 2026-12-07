"""Run the full study: every method x noise level x seed, then metrics, tables and figures.

    python src/evaluate.py            # full study (~1.5 h on 4 CPU cores)
    python src/evaluate.py --quick    # smoke test with short training (~2 min)
"""
import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

import baseline_nn
import physics_informed_nn as pinn_mod
from parameter_estimation import nls_identify
from simulate_system import (NOISE_LEVELS, PARAM_NAMES, TEST_CONDITIONS, TRAIN_CONDITIONS,
                             TRUE_PARAMS, make_dataset, simulate)

ROOT = Path(__file__).resolve().parents[1]
RESULTS, FIGURES = ROOT / "results", ROOT / "figures"
SEEDS = (0, 1, 2)
METHODS = ("NLS", "NN", "PINN", "PINN-ODE", "PINN-ext", "PINN-ext-ODE")
PARAM_METHODS = ("NLS", "PINN", "PINN-ext")
COLORS = {"NLS": "#2a6fbb", "NN": "#d1495b", "PINN": "#2e9e6a", "PINN-ODE": "#2e9e6a",
          "PINN-ext": "#e08a1e", "PINN-ext-ODE": "#e08a1e", "truth": "#222222"}


def rollout(params, df):
    """Simulate the identified ODE on every condition in df (aligned with df rows)."""
    groups = list(df.groupby("condition", sort=True))
    x, _ = simulate(params, [(g.A.iloc[0], g.omega.iloc[0]) for _, g in groups],
                    t=groups[0][1].t.to_numpy())
    return np.concatenate(x)


def run_one(job):
    noise, seed, quick = job
    torch.set_num_threads(1)
    df = make_dataset(noise, seed).sort_values(["condition", "t"]).reset_index(drop=True)
    train = df[df.split == "train"]

    p_nls, se_nls, _ = nls_identify(train, seed=seed)
    nn_model, _ = baseline_nn.train_baseline(train, steps=300 if quick else 8000, seed=seed)
    steps = 300 if quick else 12000
    pinn, hist = pinn_mod.train_pinn(train, steps=steps, box=pinn_mod.HULL_BOX, seed=seed)
    pinn_x, _ = pinn_mod.train_pinn(train, steps=steps, box=pinn_mod.EXTENDED_BOX, seed=seed)
    p_pinn = pinn.params.detach().numpy().astype(float)
    p_pinn_x = pinn_x.params.detach().numpy().astype(float)

    pred = df[["condition", "split", "A", "omega", "t", "x_true", "x_meas"]].copy()
    pred["NLS"] = rollout(p_nls, df)
    pred["NN"] = baseline_nn.predict(nn_model, df)
    pred["PINN"] = baseline_nn.predict(pinn.net, df)
    pred["PINN-ODE"] = rollout(p_pinn, df)
    pred["PINN-ext"] = baseline_nn.predict(pinn_x.net, df)
    pred["PINN-ext-ODE"] = rollout(p_pinn_x, df)

    params = []
    for method, p, se in (("NLS", p_nls, se_nls), ("PINN", p_pinn, [np.nan] * 3),
                          ("PINN-ext", p_pinn_x, [np.nan] * 3)):
        for name, val, err, true in zip(PARAM_NAMES, p, se, TRUE_PARAMS):
            params.append({"noise": noise, "seed": seed, "method": method, "param": name,
                           "estimate": val, "std_error": err, "true": true,
                           "rel_error": abs(val - true) / true})

    metrics = []
    for (cond, split), g in pred.groupby(["condition", "split"]):
        scale = g.x_true.std()
        for m in METHODS:
            rmse = float(np.sqrt(np.mean((g[m] - g.x_true) ** 2)))
            metrics.append({"noise": noise, "seed": seed, "method": m, "condition": cond,
                            "split": split, "A": g.A.iloc[0], "omega": g.omega.iloc[0],
                            "rmse": rmse, "nrmse": rmse / scale})
    pred["noise"], pred["seed"] = noise, seed
    return params, metrics, (pred if seed == 0 else None), (hist if seed == 0 else None)


# ----------------------------------------------------------------------------- figures
def fig_dataset(path):
    df = make_dataset(0.10, 0)
    fig, axes = plt.subplots(2, 3, figsize=(12, 5.5), sharex=True)
    for ax, (cond, g) in zip(axes.flat, df[df.split == "train"].groupby("condition")):
        ax.plot(g.t, g.x_meas, ".", ms=2, color="#999999", label="measured (10% noise)")
        ax.plot(g.t, g.x_true, color=COLORS["truth"], lw=1.2, label="ground truth")
        ax.set_title(f"A = {g.A.iloc[0]}, ω = {g.omega.iloc[0]} rad/s", fontsize=10)
    for ax in axes[-1]:
        ax.set_xlabel("t [s]")
    for ax in axes[:, 0]:
        ax.set_ylabel("x")
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle("Training trajectories of the forced Duffing oscillator")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_conditions(path):
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for box, color, lab in ((pinn_mod.EXTENDED_BOX, COLORS["PINN-ext"], "PINN-ext collocation"),
                            (pinn_mod.HULL_BOX, COLORS["PINN"], "PINN collocation (hull)")):
        ax.add_patch(plt.Rectangle((box["omega"][0], box["A"][0]), np.ptp(box["omega"]),
                                   np.ptp(box["A"]), color=color, alpha=0.12, label=lab))
    ax.scatter(*zip(*[(w, A) for A, w in TRAIN_CONDITIONS]), c="#222222", s=50, label="train")
    ax.scatter(*zip(*[(w, A) for A, w in TEST_CONDITIONS["interp"]]), marker="s",
               facecolors="none", edgecolors="#2a6fbb", s=60, label="test: interpolation")
    ax.scatter(*zip(*[(w, A) for A, w in TEST_CONDITIONS["extrap"]]), marker="^",
               facecolors="none", edgecolors="#d1495b", s=70, label="test: extrapolation")
    ax.axvline(np.sqrt(TRUE_PARAMS[1]), ls=":", color="#888888", lw=1)
    ax.text(np.sqrt(TRUE_PARAMS[1]) + 0.02, 0.42, "√(k/m)", fontsize=8, color="#666666")
    ax.set(xlabel="excitation frequency ω [rad/s]", ylabel="excitation amplitude A",
           title="Excitation conditions")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_predictions(pred, path, noise=0.05):
    p = pred[(pred.noise == noise) & (pred.split != "train")]
    conds = list(p.groupby("condition"))
    fig, axes = plt.subplots(len(conds), 1, figsize=(10, 2.3 * len(conds)), sharex=True)
    for ax, (cond, g) in zip(axes, conds):
        ax.plot(g.t, g.x_true, color=COLORS["truth"], lw=2.2, alpha=0.35, label="ground truth")
        for m, ls in (("NLS", "-"), ("NN", "-"), ("PINN", "--"), ("PINN-ext", "--")):
            ax.plot(g.t, g[m], ls, color=COLORS[m], lw=1.1, label=m)
        ax.set_title(f"{g.split.iloc[0]}: A = {g.A.iloc[0]}, ω = {g.omega.iloc[0]} rad/s",
                     fontsize=10, loc="left")
        ax.set_ylabel("x")
    axes[0].legend(frameon=False, ncol=5, fontsize=8, loc="upper right")
    axes[-1].set_xlabel("t [s]")
    fig.suptitle(f"Predictions on unseen excitations ({int(noise * 100)}% training noise, seed 0)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_parameters(params, path):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, name, true in zip(axes, PARAM_NAMES, TRUE_PARAMS):
        ax.axhline(true, color="#888888", ls="--", lw=1, label="true")
        for i, m in enumerate(PARAM_METHODS):
            s = params[(params.param == name) & (params.method == m)].groupby("noise").estimate
            x = np.array(s.mean().index) * 100 + (i - 1) * 0.3
            ax.errorbar(x, s.mean(), yerr=s.std(), fmt="o-", color=COLORS[m], capsize=3,
                        ms=4, label=m)
        ax.set(title=name, xlabel="noise level [% of signal std]")
    axes[0].set_ylabel("estimate (mean ± std over seeds)")
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Physical parameter recovery")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_errors(metrics, path):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
    per_seed = metrics.groupby(["split", "method", "noise", "seed"]).nrmse.mean().reset_index()
    for ax, split in zip(axes, ("train", "interp", "extrap")):
        for m in METHODS:
            s = per_seed[(per_seed.split == split) & (per_seed.method == m)].groupby("noise").nrmse
            ax.errorbar(np.array(s.mean().index) * 100, s.mean(), yerr=s.std(), fmt="o",
                        color=COLORS[m], capsize=3, ms=4, label=m,
                        ls=":" if m.endswith("ODE") else "-")
        ax.set(title={"train": "training conditions", "interp": "unseen: interpolation",
                      "extrap": "unseen: extrapolation"}[split],
               xlabel="noise level [% of signal std]", yscale="log")
    axes[0].set_ylabel("NRMSE vs. clean truth")
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Trajectory prediction error")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_training(hist, path):
    h = pd.DataFrame(hist)
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.6))
    for col, lab in (("loss_data", "data"), ("loss_phys", "physics residual"),
                     ("loss_ic", "initial condition")):
        a.semilogy(h.step, h[col], label=lab)
    a.set(xlabel="Adam step", ylabel="loss", title="PINN loss terms")
    a.legend(frameon=False, fontsize=8)
    for name, true, color in zip(PARAM_NAMES, TRUE_PARAMS, ("#2a6fbb", "#d1495b", "#2e9e6a")):
        b.plot(h.step, h[name] / true, color=color, label=name)
    b.axhline(1, color="#888888", ls="--", lw=1)
    b.set(xlabel="Adam step", ylabel="estimate / true value", title="PINN parameter convergence")
    b.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------- main
def md_table(df):
    """Minimal DataFrame -> Markdown (avoids an extra dependency)."""
    df = df.reset_index()
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    rows = ["| " + " | ".join(map(str, r)) + " |" for r in df.itertuples(index=False)]
    return "\n".join([head, "|" + "---|" * len(df.columns)] + rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)

    jobs = [(n, s, args.quick) for n in NOISE_LEVELS for s in SEEDS]
    with Pool(args.workers) as pool:
        out = pool.map(run_one, jobs)

    params = pd.DataFrame([r for o in out for r in o[0]])
    metrics = pd.DataFrame([r for o in out for r in o[1]])
    pred = pd.concat([o[2] for o in out if o[2] is not None], ignore_index=True)
    hists = {f"noise{n}": o[3] for (n, s, _), o in zip(jobs, out) if o[3] is not None}

    params.to_csv(RESULTS / "parameters.csv", index=False, float_format="%.6g")
    metrics.to_csv(RESULTS / "metrics.csv", index=False, float_format="%.6g")
    pred.to_csv(RESULTS / "predictions_seed0.csv", index=False, float_format="%.5g")
    (RESULTS / "pinn_history_seed0.json").write_text(json.dumps(hists))

    # Summary tables (mean ± std over seeds)
    ptab = (params.groupby(["method", "param", "noise"]).estimate.agg(["mean", "std"])
            .apply(lambda r: f"{r['mean']:.4f} ± {r['std']:.4f}", axis=1).unstack("noise"))
    etab = (params.groupby(["method", "param", "noise"]).rel_error.mean().mul(100).round(2)
            .unstack("noise"))
    per_seed = metrics.groupby(["split", "method", "noise", "seed"]).nrmse.mean()
    mtab = (per_seed.groupby(["split", "method", "noise"]).agg(["mean", "std"])
            .apply(lambda r: f"{r['mean']:.4f} ± {r['std']:.4f}", axis=1).unstack("noise"))
    with open(RESULTS / "summary.md", "w") as f:
        f.write("## Parameter estimates (mean ± std over seeds)\n\n" + md_table(ptab) + "\n\n")
        f.write("## Mean relative parameter error [%]\n\n" + md_table(etab) + "\n\n")
        f.write("## Trajectory NRMSE vs clean truth (mean ± std over seeds)\n\n"
                + md_table(mtab) + "\n")
    print((RESULTS / "summary.md").read_text())

    fig_dataset(FIGURES / "fig1_dataset.png")
    fig_conditions(FIGURES / "fig2_conditions.png")
    fig_predictions(pred, FIGURES / "fig3_predictions_unseen.png")
    fig_parameters(params, FIGURES / "fig4_parameter_recovery.png")
    fig_errors(metrics, FIGURES / "fig5_trajectory_error.png")
    fig_training(hists["noise0.05"], FIGURES / "fig6_pinn_training.png")


if __name__ == "__main__":
    main()
