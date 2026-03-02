"""
Truth (FOM) + affine offline assembly for the **PFS Optimal Control Problem** (OCP)
from Torlo–Ballarin–Rozza (stabilized advection-dominated distributed control).

We solve the *steady* distributed control problem on Ω=(0,1)^2:

  minimize  J(y,u) = 1/2 ∫_{Ω_obs} (y - y_d)^2 dx  +  α/2 ∫_{Ω} u^2 dx
  subject to
      -(1/mu1) Δy + beta(mu2)·∇y = u   in Ω
      y = 1 on Γ1∪Γ2,  y = 0 on Γ3∪Γ4∪Γ5   (PFS mixed Dirichlet)

The optimality system is the (y,u,p) 3-block KKT system (paper eq. (15)-(16)),
with **SUPG stabilization** applied to state+adjoint (not to gradient), and
two ROM stabilization modes:
  - offline_only   : ROM is assembled *without* SUPG (POD from stabilized truth)
  - offline_online : ROM is assembled *with* SUPG (recommended in high-Pe regimes)

Implementation notes
--------------------
- Non-homogeneous Dirichlet data for y is handled by elimination on the full FE system.
  All operators are assembled without bc.apply, and we work on FREE DOFs only.
- We use the same FE space for y,u,p (P1 Lagrange), following the paper.
- Ω_obs is configurable; default matches the paper figure (top-right region).
"""
from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
from scipy.sparse import csr_matrix, bmat
from scipy.sparse.linalg import spsolve

try:
    import dolfin as df
except Exception as e:  # pragma: no cover
    raise RuntimeError("This code requires FEniCS (dolfin). Install in your fenics env.") from e

from .fom_solver import (
    _assemble_mat,
    _assemble_vec,
    _pfs_dirichlet_bcs,
    parse_mu,
    coefficients_from_mu,
    tau_supg,
)


def _mark_obs_subdomain(mesh: df.Mesh, cfg: Dict[str, Any]) -> Tuple[df.MeshFunction, df.Measure]:
    """Create cell markers and dx_obs measure for Ω_obs."""
    ocp = cfg.get("ocp", {})
    obs = ocp.get("obs", {"type": "corner", "x_min": 0.25, "y_min": 0.75})
    typ = str(obs.get("type", "corner")).lower()

    subdomains = df.MeshFunction("size_t", mesh, mesh.topology().dim())
    subdomains.set_all(0)

    if typ == "corner":
        x0 = float(obs.get("x_min", 0.25))
        y0 = float(obs.get("y_min", 0.75))
        dom = df.CompiledSubDomain("x[0] >= x0 && x[1] >= y0", x0=x0, y0=y0)
        dom.mark(subdomains, 1)
    elif typ == "box":
        x0 = float(obs.get("x_min", 0.25))
        x1 = float(obs.get("x_max", 1.0))
        y0 = float(obs.get("y_min", 0.75))
        y1 = float(obs.get("y_max", 1.0))
        dom = df.CompiledSubDomain("x[0] >= x0 && x[0] <= x1 && x[1] >= y0 && x[1] <= y1", x0=x0, x1=x1, y0=y0, y1=y1)
        dom.mark(subdomains, 1)
    else:
        raise ValueError(f"Unsupported Ω_obs type: {typ}")

    dx_obs = df.Measure("dx", domain=mesh, subdomain_data=subdomains)(1)
    return subdomains, dx_obs


def assemble_offline_ocp(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """
    Assemble parameter-independent FE operators for the PFS-OCP, and precompute
    elimination (free/fixed dofs) structures.

    Returned operators live on FREE DOFs.
    """
    nx = int(cfg.get("mesh", {}).get("nx", 80))
    ny = int(cfg.get("mesh", {}).get("ny", 80))
    degree = int(cfg.get("mesh", {}).get("element_degree", 1))

    mesh = df.UnitSquareMesh(nx, ny)
    V = df.FunctionSpace(mesh, "Lagrange", degree)

    y = df.TrialFunction(V)
    v = df.TestFunction(V)

    # Dirichlet BCs for state y (non-homog)
    bcs = _pfs_dirichlet_bcs(V, cfg)
    bc0, bc1 = bcs[0], bcs[1]
    fixed = np.array(sorted(bc0.get_boundary_values().keys()), dtype=int)

    ndof = V.dim()
    g_y_full = np.zeros(ndof, dtype=float)
    for dof, val in bc1.get_boundary_values().items():
        g_y_full[int(dof)] = float(val)

    mask = np.ones(ndof, dtype=bool)
    mask[fixed] = False
    free = np.where(mask)[0].astype(int)

    # Observation region
    _, dx_obs = _mark_obs_subdomain(mesh, cfg)

    dx = df.dx

    # Base operators for state/adjoint
    a_diff = df.inner(df.grad(y), df.grad(v)) * dx
    a_cx = y.dx(0) * v * dx
    a_cy = y.dx(1) * v * dx

    # SUPG direction-dependent blocks (beta·∇y)(beta·∇v)
    a_xx = y.dx(0) * v.dx(0) * dx
    a_xy = y.dx(0) * v.dx(1) * dx
    a_yx = y.dx(1) * v.dx(0) * dx
    a_yy = y.dx(1) * v.dx(1) * dx

    # Control coupling terms for SUPG RHS:  ∫ u (beta·∇v)
    b_x = y * v.dx(0) * dx
    b_y = y * v.dx(1) * dx

    # Mass (for control penalty and gradient equation)
    m_mass = y * v * dx

    # Observation term and its stabilized counterpart piece: ∫_{Ωobs} y v  and ∫_{Ωobs} y (beta·∇v)
    m_obs = y * v * dx_obs
    b_obs_x = y * v.dx(0) * dx_obs
    b_obs_y = y * v.dx(1) * dx_obs

    # Desired state vectors on Ωobs
    ocp = cfg.get("ocp", {})
    yd_val = float(ocp.get("y_d", 0.5))
    yd = df.Constant(yd_val)
    F_obs_yd = _assemble_vec(yd * v * dx_obs)
    F_obs_yd_x = _assemble_vec(yd * v.dx(0) * dx_obs)
    F_obs_yd_y = _assemble_vec(yd * v.dx(1) * dx_obs)

    # Metric for error norms and POD
    m_metric = (df.inner(df.grad(y), df.grad(v)) + y * v) * dx

    # Assemble full matrices (NO bc.apply!)
    A_diff_full = _assemble_mat(a_diff, keep_diagonal=True)
    A_cx_full = _assemble_mat(a_cx, keep_diagonal=True)
    A_cy_full = _assemble_mat(a_cy, keep_diagonal=True)

    A_xx_full = _assemble_mat(a_xx, keep_diagonal=True)
    A_xy_full = _assemble_mat(a_xy, keep_diagonal=True)
    A_yx_full = _assemble_mat(a_yx, keep_diagonal=True)
    A_yy_full = _assemble_mat(a_yy, keep_diagonal=True)

    Bx_full = _assemble_mat(b_x, keep_diagonal=True)
    By_full = _assemble_mat(b_y, keep_diagonal=True)

    M_full = _assemble_mat(m_mass, keep_diagonal=True)
    Mobs_full = _assemble_mat(m_obs, keep_diagonal=True)
    Bobs_x_full = _assemble_mat(b_obs_x, keep_diagonal=True)
    Bobs_y_full = _assemble_mat(b_obs_y, keep_diagonal=True)

    Mmetric_full = _assemble_mat(m_metric, keep_diagonal=True)

    # Restriction helpers
    def restrict_mat(A: csr_matrix) -> csr_matrix:
        return A[free, :][:, free].tocsr()

    def bc_rhs_from_mat(A: csr_matrix) -> np.ndarray:
        if fixed.size == 0:
            return np.zeros(free.size, dtype=float)
        A_fc = A[free, :][:, fixed]
        return -A_fc.dot(g_y_full[fixed])

    def coupling_from_fixed(A: csr_matrix) -> np.ndarray:
        """Compute A_fc * g_fixed (used in adjoint equation RHS shift)."""
        if fixed.size == 0:
            return np.zeros(free.size, dtype=float)
        A_fc = A[free, :][:, fixed]
        return A_fc.dot(g_y_full[fixed])

    # Precompute bc RHS contributions for state stiffness blocks (y has non-homog bc)
    bc_rhs = {
        "diff": bc_rhs_from_mat(A_diff_full),
        "cx": bc_rhs_from_mat(A_cx_full),
        "cy": bc_rhs_from_mat(A_cy_full),
        "xx": bc_rhs_from_mat(A_xx_full),
        "xy": bc_rhs_from_mat(A_xy_full),
        "yx": bc_rhs_from_mat(A_yx_full),
        "yy": bc_rhs_from_mat(A_yy_full),
    }

    # Precompute y_fixed contributions in the observation coupling terms
    obs_fixed = {
        "m": coupling_from_fixed(Mobs_full),
        "bx": coupling_from_fixed(Bobs_x_full),
        "by": coupling_from_fixed(Bobs_y_full),
        "yd": np.array(F_obs_yd[free], dtype=float),
        "yd_x": np.array(F_obs_yd_x[free], dtype=float),
        "yd_y": np.array(F_obs_yd_y[free], dtype=float),
    }

    out = {
        "mesh": mesh,
        "V": V,
        "ndof": ndof,
        "fixed_dofs": fixed,
        "free_dofs": free,
        "g_y_full": g_y_full,
        # Operators (free dofs)
        "A_diff": restrict_mat(A_diff_full),
        "A_cx": restrict_mat(A_cx_full),
        "A_cy": restrict_mat(A_cy_full),
        "A_xx": restrict_mat(A_xx_full),
        "A_xy": restrict_mat(A_xy_full),
        "A_yx": restrict_mat(A_yx_full),
        "A_yy": restrict_mat(A_yy_full),
        "Bx": restrict_mat(Bx_full),
        "By": restrict_mat(By_full),
        "M": restrict_mat(M_full),
        "M_obs": restrict_mat(Mobs_full),
        "B_obs_x": restrict_mat(Bobs_x_full),
        "B_obs_y": restrict_mat(Bobs_y_full),
        "M_metric": restrict_mat(Mmetric_full),
        # RHS helpers
        "bc_rhs": bc_rhs,
        "obs_fixed": obs_fixed,
    }
    return out


def _assemble_kkt(
    mu: np.ndarray,
    offline: Dict[str, Any],
    cfg: Dict[str, Any],
    use_supg: bool,
) -> Tuple[csr_matrix, np.ndarray]:
    """Assemble (free-DOF) sparse KKT matrix and RHS for a given mu."""
    mu1, mu2 = parse_mu(mu, cfg)
    kappa, c, s = coefficients_from_mu(mu, cfg)  # kappa=1/mu1, c=cos(mu2), s=sin(mu2)

    alpha = float(cfg.get("ocp", {}).get("alpha", 1e-2))

    # State stiffness K_s (and SUPG term)
    K = kappa * offline["A_diff"] + c * offline["A_cx"] + s * offline["A_cy"]
    rhs_state = kappa * offline["bc_rhs"]["diff"] + c * offline["bc_rhs"]["cx"] + s * offline["bc_rhs"]["cy"]

    # Control coupling C_s in state eq (C=-I):  K y + C u = rhs
    C = -offline["M"]

    # Adjoint equation uses the discrete adjoint of the (possibly stabilized) state operator:
    # in matrix form this is the **transpose** of K (optimize-then-discretize, strong consistency).
    # Observation term in adjoint equation: (y-yd, z)_Ωobs  (plus stabilized part)
    Mobs = offline["M_obs"]
    rhs1 = offline["obs_fixed"]["yd"].copy()  # ∫_{Ωobs} yd z

    # Shift due to y-fixed dofs in observation term: subtract Mobs_fc * y_fixed
    rhs1 = rhs1 - offline["obs_fixed"]["m"]

    A22 = alpha * M
    A23 = C_T
    A31 = K
    A32 = C

    Zyy = None  # use None in bmat for zero blocks
    Zyu = None
    Zuy = None
    Zup = None
    Zpy = None
    Zpu = None
    Zpp = None

    KKT = bmat(
        [
            [A11,      None,   A13],
            [None,     A22,    A23],
            [A31,      A32,    None],
        ],
        format="csr",
    )

    rhs = np.zeros(3 * n, dtype=float)
    rhs[:n] = rhs1
    # rhs[n:2n] = 0
    rhs[2*n:] = rhs_state

    return KKT, rhs


def solve_truth_ocp(mu: np.ndarray, offline: Dict[str, Any], cfg: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solve stabilized (or not) truth KKT system and return (y,u,p) on FREE DOFs."""
    use_supg = str(cfg.get("stabilization", {}).get("fom", "supg")).lower() == "supg"
    KKT, rhs = _assemble_kkt(mu, offline, cfg, use_supg=use_supg)
    sol = spsolve(KKT, rhs)
    n = offline["M"].shape[0]
    y = np.array(sol[:n], dtype=float)
    u = np.array(sol[n:2*n], dtype=float)
    p = np.array(sol[2*n:], dtype=float)
    return y, u, p


def assemble_reduced_ocp(
    mu: np.ndarray,
    V_y: np.ndarray,
    V_u: np.ndarray,
    V_p: np.ndarray,
    offline: Dict[str, Any],
    cfg: Dict[str, Any],
    use_supg: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    """Assemble reduced dense KKT system for a given mu and bases."""
    KKT, rhs = _assemble_kkt(mu, offline, cfg, use_supg=use_supg)

    n = offline["M"].shape[0]
    Ny = V_y.shape[1]
    Nu = V_u.shape[1]
    Np = V_p.shape[1]

    # Project blockwise for efficiency (avoid big dense V^T KKT V)
    # Extract blocks
    A11 = KKT[:n, :n]
    A13 = KKT[:n, 2*n:3*n]
    A22 = KKT[n:2*n, n:2*n]
    A23 = KKT[n:2*n, 2*n:3*n]
    A31 = KKT[2*n:3*n, :n]
    A32 = KKT[2*n:3*n, n:2*n]

    # Reduced blocks
    A11r = V_y.T @ (A11 @ V_y)
    A13r = V_y.T @ (A13 @ V_p)

    A22r = V_u.T @ (A22 @ V_u)
    A23r = V_u.T @ (A23 @ V_p)

    A31r = V_p.T @ (A31 @ V_y)
    A32r = V_p.T @ (A32 @ V_u)

    # Build reduced KKT
    KKT_r = np.block([
        [A11r,                     np.zeros((Ny, Nu)), A13r],
        [np.zeros((Nu, Ny)),       A22r,                A23r],
        [A31r,                     A32r,                np.zeros((Np, Np))],
    ])

    rhs_y = V_y.T @ rhs[:n]
    rhs_u = V_u.T @ rhs[n:2*n]
    rhs_p = V_p.T @ rhs[2*n:3*n]
    rhs_r = np.concatenate([rhs_y, rhs_u, rhs_p])

    return KKT_r, rhs_r


def solve_rom_ocp(
    mu: np.ndarray,
    V_y: np.ndarray,
    V_u: np.ndarray,
    V_p: np.ndarray,
    offline: Dict[str, Any],
    cfg: Dict[str, Any],
    rom_mode: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solve ROM KKT system and return (y,u,p) in FREE DOF space."""
    rom_mode = str(rom_mode).lower()
    use_supg = rom_mode == "offline_online"

    KKT_r, rhs_r = assemble_reduced_ocp(mu, V_y, V_u, V_p, offline, cfg, use_supg=use_supg)
    sol_r = np.linalg.solve(KKT_r, rhs_r)

    Ny = V_y.shape[1]
    Nu = V_u.shape[1]
    Np = V_p.shape[1]

    y_r = sol_r[:Ny]
    u_r = sol_r[Ny:Ny+Nu]
    p_r = sol_r[Ny+Nu:]

    y = V_y @ y_r
    u = V_u @ u_r
    p = V_p @ p_r
    return y, u, p
