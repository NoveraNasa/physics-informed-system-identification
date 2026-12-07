"""Purely data-driven surrogate x_hat(t; A, omega) trained on measurements only."""
import numpy as np
import torch
import torch.nn as nn

from simulate_system import T_END


class ConditionedMLP(nn.Module):
    """MLP on [t, A, omega, cos(omega t), sin(omega t)] -> x.

    The known excitation phase is given as input features to both the baseline
    and the PINN, so the two networks differ only in their training objective.
    """

    def __init__(self, width=64, depth=4):
        super().__init__()
        layers, d_in = [], 5
        for _ in range(depth):
            layers += [nn.Linear(d_in, width), nn.Tanh()]
            d_in = width
        layers.append(nn.Linear(d_in, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, t, A, w):
        feats = torch.cat([2 * t / T_END - 1, A, w, torch.cos(w * t), torch.sin(w * t)], dim=1)
        return self.net(feats)


def to_tensors(df, column=None):
    cols = [torch.tensor(df[c].to_numpy(), dtype=torch.float32).unsqueeze(1)
            for c in ("t", "A", "omega")]
    if column is not None:
        cols.append(torch.tensor(df[column].to_numpy(), dtype=torch.float32).unsqueeze(1))
    return cols


def train_baseline(df_train, steps=8000, lr=2e-3, seed=0):
    torch.manual_seed(seed)
    t, A, w, y = to_tensors(df_train, "x_meas")
    model = ConditionedMLP()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=lr / 50)
    history = []
    for step in range(steps):
        opt.zero_grad()
        loss = torch.mean((model(t, A, w) - y) ** 2)
        loss.backward()
        opt.step()
        sched.step()
        if step % 100 == 0:
            history.append({"step": step, "loss_data": loss.item()})
    return model, history


@torch.no_grad()
def predict(model, df):
    t, A, w = to_tensors(df)
    return model(t, A, w).squeeze(1).numpy().astype(np.float64)
