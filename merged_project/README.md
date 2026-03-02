# PFS benchmark (Torlo–Ballarin–Rozza) with wPOD-ROM (SUPG)

This folder implements a **weighted POD (wPOD)** reduced-order model for the
**Propagation of a Front in a Square (PFS)** benchmark from:

> Torlo, Ballarin, Rozza — *Stabilized Weighted Reduced Basis Methods for Parametrized Advection Dominated Problems with Random Inputs*

We solve the steady **scalar advection–diffusion** equation on the unit square:
\[
-\kappa(\mu_1)\Delta u(\mu) + \beta(\mu_2)\cdot\nabla u(\mu) = f \quad \text{in }(0,1)^2
\]
with **mixed Dirichlet** boundary conditions (paper Fig.4):
- `u=1` on the bottom edge `y=0` and the left-lower segment `x=0, 0<=y<=1/4`
- `u=0` on the remaining boundary.

Here
- `kappa = 1/mu1`
- `beta(mu2) = (cos(mu2), sin(mu2))`
- default paper random setting: `mu1 = 1e5` (fixed), `mu2 = 0.5 + 3.5*X`, `X ~ Beta(4,2)`.

## What you can compare with the paper

The paper uses **weighted Greedy RB (wRB)**; this code uses **wPOD**.
However you can still compare on the **same benchmark**:
- error vs number of modes `N`
- offline truth solves and online assembly cost
- impact of **offline-only** vs **offline-online** SUPG stabilization.

## How to run

From the project root:
```bash
python main.py
```

Common overrides:
```bash
python main.py --n_train 200 --n_test 100 --N_max 80 --step 2
python main.py --mu1 1e5
python main.py --rom offline_online   # recommended for advection-dominated cases
python main.py --rom offline_only     # often degrades in high Pe regimes
```

Outputs are written to `results/<experiment.id>/` as CSV + PNG plot.

## Where to change the benchmark parameters

Edit: `src/experiment_config.py`

Key fields:
- `pfs.mu1` (fixed value or mapped range)
- `pfs.mu2.min/max` (angle interval)
- `pfs.y_split` (left boundary split)
- `random.distribution` (Beta parameters)
- `sampling.strategies[0].n` (training sample size)
- `validation.n_test` (test size)
- `stabilization.{fom,rom,tau}` (SUPG controls)



## OCP version (3 variables y/u/p) + hot-block POD/wPOD/AWPOD + hot-block plotting

This repo now also includes a **distributed optimal control** version of the PFS benchmark
(state `y`, control `u`, adjoint `p`) with the **3-block KKT system** and the same
SUPG stabilization options (*offline-only* vs *offline-online*).

Run:
```bash
python main_ocp.py --rom offline_online --methods pod,wpod,awpod
```

Key knobs:
- `src/experiment_config.py` → `ocp.alpha`, `ocp.y_d`, `ocp.obs`
- `stabilization.fom` and `stabilization.rom` (offline_only/offline_online)
- sampling strategies + distribution under `sampling` / `random`
