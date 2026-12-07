# Physics-Informed Neural Networks for System Identification of a Nonlinear Mass-Spring-Damper

> **Scope.** This is a simplified mechanical system identification benchmark *inspired by* MEMS gyroscope dynamics. It is **not** a complete MEMS gyroscope model. A single-degree-of-freedom Duffing resonator captures the main features of one gyroscope proof-mass axis: a lightly damped resonant mode, a stiffening (hardening) spring at large amplitudes, and harmonic drive excitation. A realistic gyroscope model would also need coupled drive and sense axes, Coriolis coupling from the input rotation rate, and typically quadrature and electrostatic effects.

This repo compares three ways to identify a **hardening Duffing oscillator** from noisy displacement measurements:

1. **Conventional nonlinear least squares (NLS)**, which fits an ODE simulation to the data.
2. A **purely data-driven neural network (NN)**.
3. A **physics-informed neural network (PINN)** with trainable physical parameters.

All three are evaluated on trajectory accuracy, physical parameter recovery, robustness to measurement noise, and generalisation to unseen excitation conditions.

## 1. Problem

$$m\ddot x + c\dot x + kx + \beta x^3 = A\cos(\omega t), \qquad x(0)=\dot x(0)=0$$

| quantity | value | status |
|---|---|---|
| mass $m$ | 1.0 | known, fixed |
| excitation $A, \omega$ | per experiment | known |
| damping $c$ | 0.3 | **unknown** |
| linear stiffness $k$ | 2.0 | **unknown** |
| cubic stiffness $\beta$ | 0.5 (hardening) | **unknown** |

**Data.** Each trajectory runs over $t \in [0, 20]$ s, sampled at $\Delta t = 0.05$ s (401 samples). The ground truth is integrated with RK45 at rtol = 1e-9. Only displacement is measured. Gaussian noise is added with standard deviation $\eta \cdot \mathrm{std}(x)$, using $\eta \in \{0, 2, 5, 10\}\%$. Each configuration is repeated with 3 noise seeds.

**Excitation conditions** (linear natural frequency $\sqrt{k/m} \approx 1.41$ rad/s):

| split | $(A, \omega)$ |
|---|---|
| train (6) | $A \in \{0.5, 1.0\}$ × $\omega \in \{0.8, 1.2, 1.6\}$ |
| test, interpolation | (0.75, 1.0), (0.75, 1.4) |
| test, extrapolation | (1.5, 1.2) larger amplitude, (1.0, 2.2) higher frequency |

The test trajectories are **never used for training**. All prediction errors are measured against the *clean* ground truth.

![dataset](figures/fig1_dataset.png)
![conditions](figures/fig2_conditions.png)

## 2. Methods

| method | what is learned | how predictions are made |
|---|---|---|
| **NLS** (`parameter_estimation.py`) | $(c, k, \beta)$ via `scipy.optimize.least_squares` (TRF, bounds). Uses 6 starts: the guess (0.1, 1.0, 0.1) plus 5 random starts. Standard errors come from the Gauss-Newton covariance $s^2(J^\top J)^{-1}$. | ODE simulation |
| **NN** (`baseline_nn.py`) | MLP $\hat x(t; A, \omega)$ with 4×64 tanh layers. Inputs are $[t, A, \omega, \cos\omega t, \sin\omega t]$. Trained with data MSE only (Adam, 8k steps, cosine LR). | network output |
| **PINN** (`physics_informed_nn.py`) | Same MLP, plus trainable $(c, k, \beta)$ (kept positive via softplus, initialised at the wrong guess 0.1, 1.0, 0.1). The loss is data MSE + 1.0 · ODE residual² at 2048 random collocation points per step + initial-condition loss. The physics terms are ramped in over the first 1k of 12k Adam steps. Collocation covers the **training hull** $A \in [0.5, 1.0]$, $\omega \in [0.8, 1.6]$. | network output (**PINN**), or ODE simulation with the identified parameters (**PINN-ODE**) |
| **PINN-ext** | Same as PINN, but collocation covers an **extended box** $A \in [0.4, 1.6]$, $\omega \in [0.7, 2.3]$ that includes the unseen conditions. The forcing is known there, so the physics can be enforced without any data. | network output / **PINN-ext-ODE** |

The NN and the PINN share the same architecture, inputs, optimiser and seed. They differ only in the loss.

## 3. Results

All values are mean ± std over 3 seeds. The full tables are in [`results/summary.md`](results/summary.md), and the raw per-run numbers are in `results/*.csv`.

### Parameter recovery (relative error, %)

| method | param | 0% | 2% | 5% | 10% |
|---|---|---|---|---|---|
| NLS | c | 0.00 | 0.06 | 0.15 | 0.30 |
| NLS | k | 0.00 | 0.03 | 0.07 | 0.15 |
| NLS | β | 0.00 | 0.17 | 0.44 | 0.88 |
| PINN | c | 4.28 | 4.14 | 4.05 | 4.72 |
| PINN | k | 0.26 | 0.29 | 0.32 | 0.38 |
| PINN | β | 1.34 | 1.26 | 1.44 | 1.99 |
| PINN-ext | c | 9.66 | 9.85 | 9.46 | 9.76 |
| PINN-ext | k | 2.68 | 2.60 | 2.56 | 2.54 |
| PINN-ext | β | 6.36 | 6.01 | 5.93 | 6.07 |

![parameters](figures/fig4_parameter_recovery.png)

### Trajectory NRMSE (RMSE / std of true signal)

| split | NLS | NN | PINN | PINN-ODE | PINN-ext | PINN-ext-ODE |
|---|---|---|---|---|---|---|
| train, 5% noise | 0.0013 | 0.0153 | 0.0205 | 0.0242 | 0.0275 | 0.0597 |
| interpolation, 5% | 0.0011 | 0.174 | 0.046 | 0.024 | 0.066 | 0.055 |
| extrapolation, 5% | 0.0012 | **1.60** | **1.11** | 0.016 | 0.157 | 0.043 |

![errors](figures/fig5_trajectory_error.png)
![predictions](figures/fig3_predictions_unseen.png)
![training](figures/fig6_pinn_training.png)

## 4. Discussion

**NLS is the reference when the model structure is exactly right.** It recovers all three parameters to within 1% even at 10% noise. Its error grows roughly linearly with noise, which is the expected behaviour of an unbiased estimator: there is no bias, only variance. Because it simulates the correct ODE, it generalises perfectly to unseen excitations. The near-zero error at 0% noise is an *inverse crime*: the data and the fitted model share the same equation and a similar integrator. This makes the comparison an upper bound on what NLS can achieve. Model-form error, such as an unmodelled nonlinearity, would remove this advantage.

**The data-driven NN fits the training data but does not generalise.** It has the lowest network error on training conditions at low noise, because it is free to fit anything, and that error grows with noise because it starts fitting the noise. Its error rises about 10× on interpolated excitations. It fails completely on extrapolation, with NRMSE ≈ 1.6 and 3.0 at ω = 2.2. It gives no physical parameters.

**The PINN identifies the physics and is insensitive to noise.** Starting from a guess that was off by 3–5×, it recovers k and β to within 0.4% and 2%. Damping c, the weakest parameter in displacement-only data, is recovered to within about 4–5%. The PINN's error changes very little between 0% and 10% noise. The physics residual acts as a strong regulariser, so the remaining error comes from the network's limited ability to approximate the solution, not from noise. This shows up as a small systematic bias, because the residual is not driven exactly to zero. As a surrogate, the PINN beats the NN by about 4× on interpolated excitations. Outside the collocation domain, though, it is no better constrained than the NN (NRMSE ≈ 1.1 on extrapolation).

**Using the identified physics fixes generalisation.** Simulating the ODE with the PINN's parameters (PINN-ODE) gives NRMSE ≤ 0.03 on *all* unseen conditions, including extrapolation, which is 50–100× better than the NN. The value of the PINN is the identified model, not the network itself.

**Trade-off: extending the collocation domain.** Enforcing the physics on unseen excitations (PINN-ext) cuts the surrogate's extrapolation error about 7× (1.11 → 0.16) without any extra data. But spreading a fixed network capacity over a larger domain raises the residual. That raises the parameter bias (c is off by about 10%) and so worsens PINN-ext-ODE. You can trade surrogate coverage against identification accuracy. Choose the collocation domain based on which of the two you need.

**Limitations.** As a MEMS-inspired benchmark, this study models only a single drive-like axis. It has no sense axis, Coriolis coupling, rotation-rate estimation, quadrature error or electrostatic nonlinearity, so the results say nothing directly about gyroscope rate sensing. It is a single, exactly specified model class with displacement-only data and known initial conditions. The study does not probe chaotic regimes, coexisting attractors or jump phenomena. Each configuration has 3 seeds. The PINN results depend on the network size, the residual weight λ, and the training budget. In tuning, a 4×128 network did not reduce the bias, while restricting collocation to the training hull did. Natural next steps are L-BFGS fine-tuning, residual-adaptive collocation, and model-form error (for example, fitting a cubic model to data that contains quadratic stiffness).

## 5. Reproduce

```bash
pip install -r requirements.txt
python src/simulate_system.py     # writes data/duffing_noise{00,02,05,10}_seed0.csv
python src/evaluate.py            # full study, about 1.5 h on 4 CPU cores (36 PINN trainings)
python src/evaluate.py --quick    # 2-minute smoke test
```

Everything is seeded: noise uses `numpy.random.default_rng(seed)`, and network initialisation and collocation sampling use `torch.manual_seed(seed)`. The results in this README were produced with numpy, scipy 1.18 and torch 2.15 on CPU.

## Repository layout

```
data/                     synthetic sensor datasets (seed 0, one CSV per noise level)
src/simulate_system.py    Duffing model, conditions, noisy data generation
src/parameter_estimation.py  multi-start nonlinear least squares + standard errors
src/baseline_nn.py        conditioned MLP and data-only training
src/physics_informed_nn.py   PINN with trainable (c, k, beta)
src/evaluate.py           experiment grid, metrics, tables, figures
results/                  parameters.csv, metrics.csv, predictions_seed0.csv, summary.md, PINN histories
figures/                  fig1-fig6
```
