"""Error metrics.

This project compares ROMs using the paper's PFS "triple norm" (see Torlo–Ballarin–Rozza).

Important implementation notes
------------------------------
1) The paper's plots use a *mean of norms* (E[|||e|||_mu]), not an RMS
   (sqrt(E[|||e|||_mu^2])).
2) The norm is parameter-dependent:
      |||e|||_mu^2 = (1/mu1) * \int |∇e|^2  +  δ(mu2) * \int (β(mu2)·∇e)^2
   where δ(mu2) is the stabilization coefficient (paper eq. (24)).

All vectors here are assumed to live on the FREE-DOF subsystem
(Dirichlet DOFs eliminated), consistently with the rest of the codebase.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Tuple

import numpy as np

from mc_code.wpod_pfs_wpod_weight_no_sym_done.wpod_pfs_wpod.src.core.fom_solver import parse_mu, tau_supg


def energy_norm_sq(diff: np.ndarray, mu: np.ndarray, offline: Dict[str, Any], cfg: Dict[str, Any]) -> float:
    """Paper PFS stabilized norm squared on FREE DOFs."""
    mu1, mu2 = parse_mu(mu, cfg)
    kappa = 1.0 / float(mu1)
    c = float(np.cos(mu2))
    s = float(np.sin(mu2))

    # diffusion contribution
    val = kappa * float(diff.T @ (offline["A_diff"] @ diff))

    # stabilization contribution: δ(mu2) * ∫ (β·∇e)^2
    delta = float(tau_supg(offline["mesh"], kappa, mu2, cfg))
    A_supg = (c * c * offline["A_xx"] + c * s * offline["A_xy"] + s * c * offline["A_yx"] + s * s * offline["A_yy"])
    val += delta * float(diff.T @ (A_supg @ diff))
    return float(val)


def mean_energy_error(
    truth_vecs: Iterable[np.ndarray],
    recon_vecs: Iterable[np.ndarray],
    mus: Iterable[np.ndarray],
    offline: Dict[str, Any],
    cfg: Dict[str, Any],
) -> float:
    """Compute mean_i |||truth_i - recon_i|||_{mu_i}."""
    vals: List[float] = []
    for u_h, u_r, mu in zip(truth_vecs, recon_vecs, mus):
        diff = np.asarray(u_h) - np.asarray(u_r)
        en2 = energy_norm_sq(diff, np.asarray(mu), offline, cfg)
        vals.append(float(np.sqrt(max(en2, 0.0) + 1e-300)))
    return float(np.mean(vals)) if vals else float("nan")


def importance_weighted_mean(values: np.ndarray, weights: np.ndarray) -> float:
    """Compute sum_i weights_i * values_i with safe normalization."""
    w = np.asarray(weights, dtype=float)
    v = np.asarray(values, dtype=float)
    s = float(np.sum(w))
    if s <= 0:
        return float("nan")
    w = w / s
    return float(np.sum(w * v))
