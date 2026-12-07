"""Physics-informed neural network with trainable (c, k, beta).

Loss = data misfit on training measurements
     + lam_phys * mean ODE residual^2 at random collocation points
     + lam_ic   * initial-condition misfit.

Collocation points (t, A, omega) are drawn uniformly from a box. Two variants:
  HULL_BOX     - the hull of the training excitations (only where data exist);
  EXTENDED_BOX - also covers unseen excitations. The excitation is known there, so
                 the physics residual can be enforced without any measurements.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from baseline_nn import ConditionedMLP, to_tensors
from simulate_system import M, T_END, X0

INIT_PARAMS = (0.1, 1.0, 0.1)  # deliberately wrong initial guess
HULL_BOX = {"A": (0.5, 1.0), "omega": (0.8, 1.6)}
EXTENDED_BOX = {"A": (0.4, 1.6), "omega": (0.7, 2.3)}


def inv_softplus(x):
    return torch.log(torch.expm1(torch.as_tensor(x, dtype=torch.float32)))


class PINN(nn.Module):
    def __init__(self, init=INIT_PARAMS):
        super().__init__()
        self.net = ConditionedMLP()
        self.raw_params = nn.Parameter(inv_softplus(init))  # softplus keeps c, k, beta > 0

    @property
    def params(self):
        return F.softplus(self.raw_params)

    def forward(self, t, A, w):
        return self.net(t, A, w)

    def residual(self, t, A, w):
        t = t.requires_grad_(True)
        x = self.net(t, A, w)
        dx = torch.autograd.grad(x, t, torch.ones_like(x), create_graph=True)[0]
        ddx = torch.autograd.grad(dx, t, torch.ones_like(dx), create_graph=True)[0]
        c, k, beta = self.params
        return M * ddx + c * dx + k * x + beta * x**3 - A * torch.cos(w * t), x, dx


def sample_box(n, gen, box, t_max=T_END):
    u = torch.rand(n, 3, generator=gen)
    t = u[:, :1] * t_max
    A = box["A"][0] + u[:, 1:2] * (box["A"][1] - box["A"][0])
    w = box["omega"][0] + u[:, 2:3] * (box["omega"][1] - box["omega"][0])
    return t, A, w


def train_pinn(df_train, steps=12000, lr=2e-3, lr_params=1e-2, lam_phys=1.0, lam_ic=1.0,
               n_colloc=2048, n_ic=256, warmup=1000, box=HULL_BOX, seed=0):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    t, A, w, y = to_tensors(df_train, "x_meas")
    model = PINN()
    opt = torch.optim.Adam([
        {"params": model.net.parameters(), "lr": lr},
        {"params": [model.raw_params], "lr": lr_params},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=lr / 50)
    history = []
    for step in range(steps):
        opt.zero_grad()
        loss_data = torch.mean((model(t, A, w) - y) ** 2)
        tc, Ac, wc = sample_box(n_colloc, gen, box)
        res, _, _ = model.residual(tc, Ac, wc)
        loss_phys = torch.mean(res**2)
        _, Ai, wi = sample_box(n_ic, gen, box)
        _, x0, v0 = model.residual(torch.zeros_like(Ai), Ai, wi)
        loss_ic = torch.mean((x0 - X0[0]) ** 2 + (v0 - X0[1]) ** 2)
        ramp = min(1.0, step / warmup)  # fit the data first, then switch the physics on
        loss = loss_data + ramp * (lam_phys * loss_phys + lam_ic * loss_ic)
        loss.backward()
        opt.step()
        sched.step()
        if step % 100 == 0:
            c, k, beta = model.params.tolist()
            history.append({"step": step, "loss_data": loss_data.item(),
                            "loss_phys": loss_phys.item(), "loss_ic": loss_ic.item(),
                            "c": c, "k": k, "beta": beta})
    return model, history
