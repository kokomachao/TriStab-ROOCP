import csv
from typing import List, Tuple

import numpy as np
import dolfin as df

from mc_code.wpod_pfs_wpod_weight_no_sym_done.wpod_pfs_wpod.src.experiment_config import get_config
from mc_code.wpod_pfs_wpod_weight_no_sym_done.wpod_pfs_wpod.src.core.fom_solver import assemble_offline, solve_truth, parse_mu, tau_supg


# =========================
# ✅ 直接改这里就行（无需命令行）
# =========================
MESH_LIST = [30, 60,100, 120]          # ny 会自动等于 nx；最后一个作为 reference
N_MU = 12                          # 选几个参数点做网格收敛检查
PROPOSAL = "target"                # "target" or "uniform"
SEED = 0                           # 固定随机种子便于复现
TAU_SCALE_OVERRIDE = "h_over_2"          # None | "none" | "h" | "h_over_2"
OUT_CSV = "results/pfs_wpod/fom_mesh_convergence_h.csv"


def _set_quiet():
    try:
        df.set_log_level(40)  # ERROR
    except Exception:
        pass


def _sample_mu_unit(cfg, n: int, proposal: str, seed: int) -> np.ndarray:
    """
    Sample mu in UNIT hypercube [0,1]^2.
    proposal:
      - "uniform": uniform on [0,1]^2
      - "target":  Beta(3,4) x Beta(4,2) from cfg["random"]["distribution"]
    """
    rng = np.random.default_rng(seed)
    proposal = proposal.lower()

    if proposal == "uniform":
        return rng.random((n, 2))

    if proposal != "target":
        raise ValueError(f"proposal must be 'uniform' or 'target', got {proposal}")

    dist = cfg["random"]["distribution"]
    per = dist.get("per_dim", [])
    a1, b1 = float(per[0]["alpha"]), float(per[0]["beta"])
    a2, b2 = float(per[1]["alpha"]), float(per[1]["beta"])
    x1 = rng.beta(a1, b1, size=n)
    x2 = rng.beta(a2, b2, size=n)
    return np.column_stack([x1, x2])


def _free_to_function(u_free: np.ndarray, offline: dict) -> df.Function:
    """
    offline stores free dofs only; rebuild full Function on V with Dirichlet dofs filled by g_full.
    """
    V = offline["V"]
    u = df.Function(V)

    full = np.array(offline["g_full"], dtype=float)  # includes fixed dofs values (Dirichlet)
    full[np.array(offline["free_dofs"], dtype=int)] = u_free
    u.vector()[:] = full
    return u


def _project_to_ref(u_any: df.Function, V_ref: df.FunctionSpace) -> df.Function:
    """
    Project u_any (possibly on different mesh) onto V_ref.
    """
    return df.project(u_any, V_ref)


def _norm(u: df.Function, kind: str) -> float:
    kind = kind.upper()
    if kind == "L2":
        return df.norm(u, "L2")
    if kind == "H1":
        return df.norm(u, "H1")
    raise ValueError(f"Unknown norm: {kind}")


def _minmax(u: df.Function) -> Tuple[float, float]:
    v = u.vector().get_local()
    return float(np.min(v)), float(np.max(v))


def main():
    _set_quiet()

    meshes = sorted([int(x) for x in MESH_LIST])
    if len(meshes) < 2:
        raise ValueError("MESH_LIST must contain at least 2 entries (coarse,...,reference)")

    nx_ref = meshes[-1]

    # base cfg (for distribution + optional tau override)
    cfg0 = get_config()
    if TAU_SCALE_OVERRIDE is not None:
        cfg0["stabilization"]["tau"]["scale"] = str(TAU_SCALE_OVERRIDE)

    # sample params once
    mu_list = _sample_mu_unit(cfg0, N_MU, PROPOSAL, SEED)

    # assemble offlines
    offlines = {}
    for nx in meshes:
        cfg = get_config({"mesh.nx": nx, "mesh.ny": nx})
        if TAU_SCALE_OVERRIDE is not None:
            cfg["stabilization"]["tau"]["scale"] = str(TAU_SCALE_OVERRIDE)

        offline = assemble_offline(cfg)
        offlines[nx] = (cfg, offline)

        ndof_full = int(offline.get("ndof_full", -1))
        ndof_free = len(offline["free_dofs"])
        print(f"[Assemble] nx=ny={nx}, ndof_full={ndof_full}, ndof_free={ndof_free}")

    # solve reference mesh
    cfg_ref, off_ref = offlines[nx_ref]
    V_ref = off_ref["V"]

    u_ref_funcs: List[df.Function] = []
    print(f"\n[Reference] Solving FOM on nx={nx_ref} for {N_MU} mu samples (proposal={PROPOSAL}) ...")
    for i, mu_unit in enumerate(mu_list):
        u_free = solve_truth(mu_unit, off_ref, cfg_ref)
        u_fun = _free_to_function(u_free, off_ref)
        u_ref_funcs.append(u_fun)

    # prepare output
    rows = []
    header = [
        "mesh_nx",
        "mu_id",
        "mu_unit_x1",
        "mu_unit_x2",
        "mu1_physical",
        "mu2_physical",
        "tau_value_ref",
        "u_min_ref",
        "u_max_ref",
        "u_min_mesh",
        "u_max_mesh",
        "abs_err_L2",
        "rel_err_L2",
        "abs_err_H1",
        "rel_err_H1",
    ]

    print("\n[Compare] Projecting coarse FOM to reference mesh and computing errors ...")
    for nx in meshes[:-1]:
        cfg_m, off_m = offlines[nx]

        for i, mu_unit in enumerate(mu_list):
            # solve on mesh nx
            u_free_m = solve_truth(mu_unit, off_m, cfg_m)
            u_m = _free_to_function(u_free_m, off_m)

            # project to reference space
            u_m_on_ref = _project_to_ref(u_m, V_ref)
            u_ref = u_ref_funcs[i]

            # errors (computed on reference space)
            e_L2 = float(df.errornorm(u_ref, u_m_on_ref, norm_type="L2", degree_rise=2))
            e_H1 = float(df.errornorm(u_ref, u_m_on_ref, norm_type="H1", degree_rise=2))

            n_L2 = float(_norm(u_ref, "L2"))
            n_H1 = float(_norm(u_ref, "H1"))
            rel_L2 = e_L2 / (n_L2 + 1e-30)
            rel_H1 = e_H1 / (n_H1 + 1e-30)

            umin_ref, umax_ref = _minmax(u_ref)
            umin_m, umax_m = _minmax(u_m)

            # physical mu + tau on reference mesh
            mu1, mu2 = parse_mu(mu_unit, cfg_ref)
            tau_val = float(tau_supg(off_ref["mesh"], 1.0 / mu1, mu2, cfg_ref))

            rows.append([
                nx, i, float(mu_unit[0]), float(mu_unit[1]),
                float(mu1), float(mu2), tau_val,
                umin_ref, umax_ref, umin_m, umax_m,
                e_L2, rel_L2, e_H1, rel_H1
            ])

        print(f"  done mesh nx={nx} vs ref nx={nx_ref}")

    # write CSV
    import os
    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    with open(OUT_CSV, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)

    print(f"\n[Saved] {OUT_CSV}")
    print("\nHow to read results:")
    print("  1) For each mu_id: rel_err_L2/H1 should DECREASE when mesh_nx increases (convergence).")
    print("  2) u_min/u_max should be roughly within [0,1]. If not: oscillations or stabilization mismatch.")
    print(f"  3) reference mesh is nx={nx_ref}. If you suspect ref isn't enough, increase last entry of MESH_LIST.")


if __name__ == "__main__":
    main()
