"""
FOM (truth) solver + offline operator assembly for the PFS benchmark.

Benchmark: "Propagation of a Front in a Square" (PFS), as used in
Torlo–Ballarin–Rozza, "Stabilized weighted reduced basis methods for parametrized
advection dominated problems with random inputs".

PDE (steady, scalar) on Ω=(0,1)^2:
    -(1/mu1) Δu + beta(mu2)·∇u = f     in Ω
    u = 1 on Γ1∪Γ2, u = 0 on Γ3∪Γ4∪Γ5  (paper Fig.4)
where
    beta(mu2) = (cos(mu2), sin(mu2)),
    mu2 ∈ [0.5, 4],
and typically mu1 is large (e.g. 1e5) to enforce advection domination.

Stabilization:
    SUPG can be enabled for FOM and/or ROM. We assemble parameter-independent
    components to keep an affine online decomposition.

Offline operators assembled:
    A_diff    = ∫ ∇u·∇v
    A_cx      = ∫ (∂x u) v
    A_cy      = ∫ (∂y u) v
    A_xx      = ∫ (∂x u)(∂x v)
    A_xy      = ∫ (∂x u)(∂y v)
    A_yx      = ∫ (∂y u)(∂x v)
    A_yy      = ∫ (∂y u)(∂y v)
    F         = ∫ f v
    F_x, F_y  = ∫ f (∂x v), ∫ f (∂y v)  (for SUPG RHS)
    M         = ∫ (∇u·∇v + u v)         (metric for POD & errors)

Online assembly for a given (mu1, mu2):
    kappa = 1/mu1
    c = cos(mu2), s = sin(mu2)
    A = kappa*A_diff + c*A_cx + s*A_cy
    if SUPG:
        tau = c_tau*h/(2|beta|+eps) + c_diff*h^2/(4*kappa+eps), |beta|=1
        A += tau*(c^2*A_xx + c s*A_xy + s c*A_yx + s^2*A_yy)
        F += tau*(c*F_x + s*F_y)
"""
from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np

try:
    import dolfin as df
except Exception as e:  # pragma: no cover
    raise RuntimeError("This code requires FEniCS (dolfin). Install in your fenics env.") from e

from scipy.sparse import csr_matrix
from scipy.sparse.linalg import spsolve


def _to_csr(A: df.Matrix) -> csr_matrix:
    """Convert a DOLFIN Matrix to SciPy CSR.

    Notes
    -----
    In FEniCS 2019.1, `assemble(...)` often returns the generic base type
    `dolfin.cpp.la.Matrix` (even when PETSc is the backend). That object does
    *not* provide `.data()`. The robust way is to convert to the backend type
    and extract CSR from PETSc; otherwise fall back to dense conversion.

    This keeps the code working across PETSc / Eigen / uBLAS backends.
    """
    # Preferred path: PETSc backend (fast, sparse)
    try:
        A_petsc = df.as_backend_type(A).mat()
        indptr, indices, data = A_petsc.getValuesCSR()
        nrows = int(A.size(0))
        ncols = int(A.size(1))
        return csr_matrix((data, indices, indptr), shape=(nrows, ncols))
    except Exception:
        # Fallback: backend without CSR extraction -> dense -> CSR
        return csr_matrix(A.array())



def _map_unit_to_range(x: float, lo: float, hi: float, mode: str = "linear") -> float:
    """Map x in [0,1] to [lo,hi]."""
    x = float(np.clip(x, 0.0, 1.0))
    if mode == "linear":
        return lo + (hi - lo) * x
    if mode == "log":
        # log mapping on positive interval
        if lo <= 0 or hi <= 0:
            raise ValueError("log map requires lo,hi>0")
        return float(np.exp(np.log(lo) + (np.log(hi) - np.log(lo)) * x))
    raise ValueError(f"Unknown map mode: {mode}")


def parse_mu(mu: np.ndarray, cfg: Dict[str, Any]) -> Tuple[float, float]:
    """
    Map the unit-hypercube parameters to physical parameters (mu1, mu2).

    mu is always expected to have length 2:
        mu[0] -> mu1 (used only if pfs.mu1.mode != 'fixed')
        mu[1] -> mu2 (angle, always used)
    """
    pfs = cfg.get("pfs", {})
    mu1_cfg = pfs.get("mu1", {"mode": "fixed", "value": 1e5, "min": 1e1, "max": 1e6, "map": "log"})
    mu2_cfg = pfs.get("mu2", {"min": 0.5, "max": 4.0})

    x1 = float(mu[0])
    x2 = float(mu[1])

    if mu1_cfg.get("mode", "fixed") == "fixed":
        mu1 = float(mu1_cfg.get("value", 1e5))
    else:
        lo = float(mu1_cfg.get("min", 1e1))
        hi = float(mu1_cfg.get("max", 1e6))
        mp = str(mu1_cfg.get("map", "log")).lower()
        mu1 = _map_unit_to_range(x1, lo, hi, mode=mp)

    mu2 = _map_unit_to_range(x2, float(mu2_cfg.get("min", 0.5)), float(mu2_cfg.get("max", 4.0)), mode="linear")
    return mu1, mu2


def coefficients_from_mu(mu: np.ndarray, cfg: Dict[str, Any]) -> Tuple[float, float, float]:
    """
    Return (kappa, c, s) where:
        kappa = 1/mu1
        c = cos(mu2), s = sin(mu2)
    """
    mu1, mu2 = parse_mu(mu, cfg)
    kappa = 1.0 / float(mu1)
    c = float(np.cos(mu2))
    s = float(np.sin(mu2))
    return kappa, c, s


def tau_supg(mesh: df.Mesh, kappa: float, mu2: float, cfg: Dict[str, Any]) -> float:
    """
    Compute the stabilization parameter used in the paper PFS term (24).

    Paper term (24):  s(u,v;mu) = sum_K delta_K * ∫_K (beta·∇u)(beta·∇v) dx
    with delta_K manually tuned according to mu2. We implement:
      - mode='paper_mu2_interp': piecewise-linear interpolation of (mu2, delta) points
      - mode='h_over_2beta': delta = c_tau * h/(2|beta|) (fallback)
    """
    tau_cfg = cfg.get("stabilization", {}).get("tau", {})
    mode = str(tau_cfg.get("mode", "paper_mu2_interp")).lower()
    eps = float(tau_cfg.get("eps", 1e-12))

    h = float(mesh.hmax())
    beta_norm = 1.0  # |(cos,sin)| = 1

    if mode == "paper_mu2_interp":
        pts = tau_cfg.get("points", [[0.0, 2.1], [0.8, 1.4], [1.2, 0.7]])
        pts = sorted([(float(a), float(b)) for a, b in pts], key=lambda t: t[0])
        x = float(mu2)

        # clamp
        if x <= pts[0][0]:
            delta = pts[0][1]
        elif x >= pts[-1][0]:
            delta = pts[-1][1]
        else:
            delta = pts[0][1]
            for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
                if x0 <= x <= x1:
                    t = (x - x0) / (x1 - x0 + 1e-15)
                    delta = (1 - t) * y0 + t * y1
                    break
        delta_min = float(tau_cfg.get("delta_min", 0.0))
        delta_max = float(tau_cfg.get("delta_max", 1e9))
        c_tau = float(tau_cfg.get("c_tau", 1.0))
        delta = float(min(max(delta, delta_min), delta_max))
        scale = str(tau_cfg.get("scale", "h")).lower()
        if scale in ("none", "1", "const"):
            fac = 1.0
        elif scale in ("h_over_2", "h/2", "half_h"):
            fac = 0.5 * h
        else:
            fac = h
        return float(c_tau * delta * fac)

    if mode == "h_over_2beta":
        c_tau = float(tau_cfg.get("c_tau", 1.0))
        return float(c_tau * h / (2.0 * beta_norm + eps))

    # fallback: old formula
    c_tau = float(tau_cfg.get("c_tau", 1.0))
    return float(c_tau * h / (2.0 * beta_norm + eps))



def _pfs_dirichlet_bcs(V: df.FunctionSpace, cfg: Dict[str, Any]):
    """
    PFS boundary conditions:
        u = 1 on Γ2 (bottom y=0) and Γ1 (left x=0, 0<=y<=y_split)
        u = 0 on the remaining boundary
    """
    y_split = float(cfg.get("pfs", {}).get("y_split", 0.25))
    tol = 1e-14

    class Ones(df.SubDomain):
        def inside(self, x, on_boundary):
            if not on_boundary:
                return False
            # bottom boundary
            if df.near(x[1], 0.0, tol):
                return True
            # left boundary lower segment
            if df.near(x[0], 0.0, tol) and (x[1] <= y_split + tol):
                return True
            return False

    # apply 0 on all boundary first, then 1 on subset to override
    bc0 = df.DirichletBC(V, df.Constant(0.0), "on_boundary")
    bc1 = df.DirichletBC(V, df.Constant(1.0), Ones())
    return [bc0, bc1]


def _assemble_mat(form, keep_diagonal: bool = True) -> csr_matrix:
    """Assemble a bilinear form into SciPy CSR (no Dirichlet elimination here)."""
    A = df.assemble(form, keep_diagonal=keep_diagonal)
    return _to_csr(A)


def _assemble_vec(form) -> np.ndarray:
    """Assemble a linear form into a NumPy array (no Dirichlet elimination here)."""
    b = df.assemble(form)
    return np.array(b.get_local(), dtype=float)


def assemble_offline(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """
    Assemble parameter-independent operators for PFS **with non-homogeneous Dirichlet handled by elimination**.

    Key point:
      - We do NOT apply DirichletBC to the matrices before projection.
      - We eliminate constrained DOFs (boundary) and work on the free-DOF subsystem.
      - This makes POD/ROM stable and prevents "Dirichlet rows -> identity" artifacts from being destroyed by projection.

    Offline outputs live on the free DOFs:
      A_*_free, F_free, Fx_free, Fy_free, M_free,
      plus boundary info (fixed_dofs, free_dofs, g_full).
    """
    nx = int(cfg.get("mesh", {}).get("nx", 60))
    ny = int(cfg.get("mesh", {}).get("ny", 60))
    degree = int(cfg.get("mesh", {}).get("element_degree", 1))

    mesh = df.UnitSquareMesh(nx, ny)
    V = df.FunctionSpace(mesh, "Lagrange", degree)

    u = df.TrialFunction(V)
    v = df.TestFunction(V)
    dx = df.dx

    # Dirichlet BCs for PFS (non-homogeneous)
    bc_type = str(cfg.get("pde", {}).get("bc", "pfs_front_dirichlet")).lower()
    if bc_type != "pfs_front_dirichlet":
        raise ValueError("This code package is configured for PFS only (pde.bc must be pfs_front_dirichlet).")
    bcs = _pfs_dirichlet_bcs(V, cfg)

    # --- constrained dofs + boundary values vector g (full)
    # bc0 covers all boundary dofs (value=0), bc1 sets subset to 1
    bc0, bc1 = bcs[0], bcs[1]
    fixed = np.array(sorted(bc0.get_boundary_values().keys()), dtype=int)
    ndof = V.dim()
    g_full = np.zeros(ndof, dtype=float)
    # set ones on subset Γ1∪Γ2
    for dof, val in bc1.get_boundary_values().items():
        g_full[int(dof)] = float(val)

    mask = np.ones(ndof, dtype=bool)
    mask[fixed] = False
    free = np.where(mask)[0].astype(int)

    # helper: restrict matrices/vectors to free dofs and precompute boundary coupling
    def restrict_mat(A_full: csr_matrix) -> csr_matrix:
        return A_full[free, :][:, free].tocsr()

    def bc_rhs_from_mat(A_full: csr_matrix) -> np.ndarray:
        # -A_fc * g_c
        if fixed.size == 0:
            return np.zeros(free.size, dtype=float)
        A_fc = A_full[free, :][:, fixed]
        return -A_fc.dot(g_full[fixed])

    def restrict_vec(b_full: np.ndarray) -> np.ndarray:
        return np.array(b_full[free], dtype=float)

    # Base operators (no coefficients)
    a_diff = df.inner(df.grad(u), df.grad(v)) * dx
    a_cx = u.dx(0) * v * dx
    a_cy = u.dx(1) * v * dx

    # SUPG components (direction-dependent, assembled affinely)
    a_xx = u.dx(0) * v.dx(0) * dx
    a_xy = u.dx(0) * v.dx(1) * dx
    a_yx = u.dx(1) * v.dx(0) * dx
    a_yy = u.dx(1) * v.dx(1) * dx

    # forcing (often zero for PFS)
    f_val = float(cfg.get("pde", {}).get("f", 0.0))
    f = df.Constant(f_val)
    L = f * v * dx
    Lx = f * v.dx(0) * dx
    Ly = f * v.dx(1) * dx

    # metric for POD + error (H1 + L2)
    m_metric = (df.inner(df.grad(u), df.grad(v)) + u * v) * dx

    # Assemble full matrices/vectors (NO bc.apply!)
    A_diff_full = _assemble_mat(a_diff, keep_diagonal=True)
    A_cx_full = _assemble_mat(a_cx, keep_diagonal=True)
    A_cy_full = _assemble_mat(a_cy, keep_diagonal=True)

    A_xx_full = _assemble_mat(a_xx, keep_diagonal=True)
    A_xy_full = _assemble_mat(a_xy, keep_diagonal=True)
    A_yx_full = _assemble_mat(a_yx, keep_diagonal=True)
    A_yy_full = _assemble_mat(a_yy, keep_diagonal=True)

    F_full = _assemble_vec(L)
    Fx_full = _assemble_vec(Lx)
    Fy_full = _assemble_vec(Ly)

    M_full = _assemble_mat(m_metric, keep_diagonal=True)

    # Restrict to free dofs
    A_diff = restrict_mat(A_diff_full)
    A_cx = restrict_mat(A_cx_full)
    A_cy = restrict_mat(A_cy_full)

    A_xx = restrict_mat(A_xx_full)
    A_xy = restrict_mat(A_xy_full)
    A_yx = restrict_mat(A_yx_full)
    A_yy = restrict_mat(A_yy_full)

    F = restrict_vec(F_full)
    Fx = restrict_vec(Fx_full)
    Fy = restrict_vec(Fy_full)

    M = restrict_mat(M_full)

    # Precompute boundary forcing contributions for each operator component
    bc_rhs = {
        "diff": bc_rhs_from_mat(A_diff_full),
        "cx": bc_rhs_from_mat(A_cx_full),
        "cy": bc_rhs_from_mat(A_cy_full),
        "xx": bc_rhs_from_mat(A_xx_full),
        "xy": bc_rhs_from_mat(A_xy_full),
        "yx": bc_rhs_from_mat(A_yx_full),
        "yy": bc_rhs_from_mat(A_yy_full),
    }

    return {
        "mesh": mesh,
        "V": V,
        "ndof_full": ndof,
        "fixed_dofs": fixed,
        "free_dofs": free,
        "g_full": g_full,
        # operators on free dofs
        "A_diff": A_diff,
        "A_cx": A_cx,
        "A_cy": A_cy,
        "A_xx": A_xx,
        "A_xy": A_xy,
        "A_yx": A_yx,
        "A_yy": A_yy,
        "F": F,
        "F_x": Fx,
        "F_y": Fy,
        "M": M,
        # boundary contributions on free dofs
        "bc_rhs": bc_rhs,
    }

def build_system(mu: np.ndarray, offline: Dict[str, Any], cfg: Dict[str, Any], use_supg: bool) -> Tuple[csr_matrix, np.ndarray]:
    """
    Build the **free-DOF** linear system A_free u_free = rhs_free.

    Non-homogeneous Dirichlet values are enforced by elimination:
      rhs_free = F_free - A_fc * g_c   (implemented via precomputed bc_rhs terms).
    """
    mesh = offline["mesh"]
    bc_rhs = offline["bc_rhs"]

    kappa, c, s = coefficients_from_mu(mu, cfg)

    A = kappa * offline["A_diff"] + c * offline["A_cx"] + s * offline["A_cy"]
    rhs = np.array(offline["F"], dtype=float) + kappa * bc_rhs["diff"] + c * bc_rhs["cx"] + s * bc_rhs["cy"]

    if use_supg:
        mu1, mu2 = parse_mu(mu, cfg)
        tau = tau_supg(mesh, kappa, mu2, cfg)
        A_supg = (c * c * offline["A_xx"] + c * s * offline["A_xy"] + s * c * offline["A_yx"] + s * s * offline["A_yy"])
        A = A + tau * A_supg

        rhs = rhs + tau * (c * offline["F_x"] + s * offline["F_y"])
        rhs = rhs + tau * (c * c * bc_rhs["xx"] + c * s * bc_rhs["xy"] + s * c * bc_rhs["yx"] + s * s * bc_rhs["yy"])

    return A, rhs


def solve_truth(mu: np.ndarray, offline: Dict[str, Any], cfg: Dict[str, Any]) -> np.ndarray:
    """
    Solve the PFS truth problem and return the solution on FREE DOFs only.
    (Boundary DOFs are fixed by the Dirichlet data and are not part of the reduced space.)
    """
    use_supg = str(cfg.get("stabilization", {}).get("fom", "supg")).lower() == "supg"
    A, rhs = build_system(mu, offline, cfg, use_supg=use_supg)
    u_free = spsolve(A, rhs)
    return np.array(u_free, dtype=float)
