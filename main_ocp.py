import argparse
import os
import time
from typing import Any, Dict, List, Tuple

import numpy as np
from tqdm import tqdm

from src.config import setup_experiment_env
from src.experiment_config import get_config

from src.core.fom_solver_ocp import (
    assemble_offline_ocp,
    solve_truth_ocp,
    solve_rom_ocp,
)

from src.algorithms.pod import WeightedPOD
from src.algorithms.adaptive_pod import AdaptiveWeightedPOD

from src.utils.sample_generation import SampleGenerator
from src.utils.io import save_errors_to_csv
from src.utils.visualation import Visualizer


# -----------------------------
# Linear algebra helpers
# -----------------------------
def _mgs_M(V: np.ndarray, M: Any, tol: float = 1e-14) -> np.ndarray:
    """Modified Gram-Schmidt with M-inner product: V^T M V ≈ I."""
    if V.size == 0:
        return V
    Q = np.zeros_like(V, dtype=float)
    k = 0
    for j in range(V.shape[1]):
        v = V[:, j].astype(float, copy=True)
        for i in range(k):
            qi = Q[:, i]
            rij = float(qi.T @ (M @ v))
            v -= qi * rij
        n2 = float(v.T @ (M @ v))
        if n2 <= tol:
            continue
        v /= float(np.sqrt(n2))
        Q[:, k] = v
        k += 1
    return Q[:, :k]


def _errors_for_one_mu(
    mu: np.ndarray,
    truth: Tuple[np.ndarray, np.ndarray, np.ndarray],
    offline: Dict[str, Any],
    cfg: Dict[str, Any],
    V_y_full: np.ndarray,
    V_u_full: np.ndarray,
    V_p_full: np.ndarray,
    Ns: List[int],
    rom_mode: str,
    eps: float = 1e-30,
):
    """Accumulate squared abs/rel errors for (y,u,p) across N values."""
    M = offline["M_metric"]
    y_t, u_t, p_t = truth
    y_norm2 = float(y_t.T @ (M @ y_t))
    u_norm2 = float(u_t.T @ (M @ u_t))
    p_norm2 = float(p_t.T @ (M @ p_t))

    out = {var: {"abs": {N: None for N in Ns}, "rel": {N: None for N in Ns}} for var in ["y", "u", "p"]}

    for N in Ns:
        # aggregated space: y and p share the same basis (2N) for stability
        Vy = V_y_full[:, : 2 * N] if V_y_full.shape[1] >= 2 * N else V_y_full
        Vp = Vy  # enforce GN ≡ Y_N ≡ Q*_N
        Vu = V_u_full[:, :N] if V_u_full.shape[1] >= N else V_u_full

        y_r, u_r, p_r = solve_rom_ocp(mu, Vy, Vu, Vp, offline, cfg, rom_mode)

        dy = y_t - y_r
        du = u_t - u_r
        dp = p_t - p_r

        ey2 = float(dy.T @ (M @ dy))
        eu2 = float(du.T @ (M @ du))
        ep2 = float(dp.T @ (M @ dp))

        out["y"]["abs"][N] = ey2
        out["u"]["abs"][N] = eu2
        out["p"]["abs"][N] = ep2

        out["y"]["rel"][N] = ey2 / (y_norm2 + eps)
        out["u"]["rel"][N] = eu2 / (u_norm2 + eps)
        out["p"]["rel"][N] = ep2 / (p_norm2 + eps)

    return out


def _mean_log10(err_list: List[float]) -> float:
    if not err_list:
        return float(np.log10(1e-16))
    return float(np.log10(float(np.mean(err_list)) + 1e-16))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_train", type=int, default=None, help="override training size for MC samplers")
    ap.add_argument("--n_test", type=int, default=None, help="override test size")
    ap.add_argument("--N_max", type=int, default=None, help="override per-variable POD max N")
    ap.add_argument("--step", type=int, default=None, help="step in N")
    ap.add_argument("--rom", type=str, default=None, choices=["offline_only", "offline_online"], help="ROM stabilization mode")
    ap.add_argument("--methods", type=str, default="pod,wpod,awpod", help="comma-separated: pod,wpod,awpod")
    args = ap.parse_args()

    cfg = get_config()
    if args.N_max is not None:
        cfg["pod"]["N_max"] = int(args.N_max)
    if args.step is not None:
        cfg["pod"]["step"] = int(args.step)
    if args.rom is not None:
        cfg["stabilization"]["rom"] = str(args.rom)

    # override validation n_test
    if args.n_test is not None:
        cfg["validation"]["n_test"] = int(args.n_test)

    # override MC n_train
    if args.n_train is not None:
        for st in cfg.get("sampling", {}).get("strategies", []):
            if "tensor" in str(st.get("type","")).lower() or "sparse" in str(st.get("type","")).lower():
                continue
            st["n"] = int(args.n_train)

    methods = [m.strip().lower() for m in str(args.methods).split(",") if m.strip()]
    method_on = lambda m: m in methods

    logger, exp_dir = setup_experiment_env(cfg["experiment"]["id"] + "_ocp")
    logger.info(f"🚀 STARTING OCP experiment: {cfg['experiment']['id']} (rom={cfg['stabilization']['rom']})")

    # 1) Offline assembly
    logger.info("  [Offline] Assembling FE operators for OCP...")
    offline = assemble_offline_ocp(cfg)

    # 2) Shared test set (always from target distribution by default)
    dim = 2
    dist_conf = cfg.get("random", {}).get("distribution", {"type": "uniform"})
    n_test = int(cfg.get("validation", {}).get("n_test", 100))
    test_conf = {"type": "mc", "n": n_test, "proposal": "target", "label": "TestTarget"}
    test_set = SampleGenerator.generate(test_conf, dim, dist_conf)
    test_mu = test_set.mu

    logger.info(f"  [Validation] Solving truth on test set (n_test={len(test_mu)})...")
    truth_test = [solve_truth_ocp(mu, offline, cfg) for mu in tqdm(test_mu, ncols=80, desc="Truth(Test)")]

    N_max = int(cfg["pod"]["N_max"])
    step = int(cfg["pod"].get("step", 2))
    Ns = list(range(1, N_max + 1, step))

    # Results containers: per variable and per error type
    plot_results = {var: {"abs": [], "rel": []} for var in ["y", "u", "p"]}

    # 3) Training strategies loop
    for samp_conf in cfg.get("sampling", {}).get("strategies", []):
        label = samp_conf.get("label", samp_conf.get("type", "sampling"))
        logger.info(f"\n=== Sampling strategy: {label} ===")

        train_set = SampleGenerator.generate(samp_conf, dim, dist_conf)
        mu_train, w_train = train_set.mu, train_set.w
        logger.info(f"[Sampling] {train_set.description}")

        logger.info(f"[Snapshots] Solving truth for n_train={len(mu_train)}...")
        snaps_y, snaps_u, snaps_p = [], [], []
        for mu in tqdm(mu_train, ncols=80, desc="Truth(Train)"):
            y, u, p = solve_truth_ocp(mu, offline, cfg)
            snaps_y.append(y); snaps_u.append(u); snaps_p.append(p)
        S_y = np.array(snaps_y).T
        S_u = np.array(snaps_u).T
        S_p = np.array(snaps_p).T

        M_metric = offline["M_metric"]

        # ---- Global POD / wPOD (hot-block WeightedPOD)
        global_models = {}
        if method_on("pod"):
            global_models["pod"] = {"weights": None, "label": "POD (global)"}
        if method_on("wpod"):
            global_models["wpod"] = {"weights": w_train, "label": "wPOD (global)"}

        for mid, info in global_models.items():
            logger.info(f"\n>>> Running {info['label']} | {label}")
            t0 = time.time()

            # Fit 3 partitioned bases
            pod_y = WeightedPOD(N_max=N_max * 2)  # y/p aggregated later => need up to 2N
            pod_u = WeightedPOD(N_max=N_max)
            pod_p = WeightedPOD(N_max=N_max * 2)

            pod_y.fit(S_y, weights=info["weights"], metric_matrix=M_metric)
            pod_u.fit(S_u, weights=info["weights"], metric_matrix=M_metric)
            pod_p.fit(S_p, weights=info["weights"], metric_matrix=M_metric)

            Vy_raw = pod_y.get_basis()
            Vu = pod_u.get_basis()
            Vp_raw = pod_p.get_basis()

            # Aggregate y & p spaces: GN = span{y-basis ∪ p-basis}, then M-orthonormalize
            Vg = _mgs_M(np.column_stack([Vy_raw[:, :N_max], Vp_raw[:, :N_max]]), M_metric)
            # keep at most 2N_max columns
            Vg = Vg[:, : min(Vg.shape[1], 2 * N_max)]

            # Error accumulation
            err_maps = {var: {"abs": {N: [] for N in Ns}, "rel": {N: [] for N in Ns}} for var in ["y", "u", "p"]}

            for mu, truth in tqdm(list(zip(test_mu, truth_test)), ncols=80, desc="ROM(Test)", leave=False):
                out = _errors_for_one_mu(mu, truth, offline, cfg, Vg, Vu, Vg, Ns, cfg["stabilization"]["rom"])
                for var in ["y", "u", "p"]:
                    for N in Ns:
                        err_maps[var]["abs"][N].append(out[var]["abs"][N])
                        err_maps[var]["rel"][N].append(out[var]["rel"][N])

            elapsed = time.time() - t0

            # Post-process and plot/save
            for var in ["y", "u", "p"]:
                abs_log = [_mean_log10(err_maps[var]["abs"][N]) for N in Ns]
                rel_log = [_mean_log10(err_maps[var]["rel"][N]) for N in Ns]

                tag = f"{var}_{mid}__{str(label).lower().replace(' ','_')}"
                save_errors_to_csv(os.path.join(exp_dir, f"error_abs_{tag}.csv"), Ns, [np.mean(err_maps[var]["abs"][N]) for N in Ns], abs_log, elapsed)
                save_errors_to_csv(os.path.join(exp_dir, f"error_rel_{tag}.csv"), Ns, [np.mean(err_maps[var]["rel"][N]) for N in Ns], rel_log, elapsed)

                plot_results[var]["abs"].append({"label": f"{info['label']} | {label}", "n": Ns, "err": abs_log})
                plot_results[var]["rel"].append({"label": f"{info['label']} | {label}", "n": Ns, "err": rel_log})

        # ---- Adaptive wPOD (per-query basis update)
        if method_on("awpod"):
            logger.info(f"\n>>> Running AWPOD (adaptive) | {label}")
            t0 = time.time()

            aw_y = AdaptiveWeightedPOD(N_max=N_max * 2, c_cutoff=0.8)
            aw_u = AdaptiveWeightedPOD(N_max=N_max, c_cutoff=0.8)
            aw_p = AdaptiveWeightedPOD(N_max=N_max * 2, c_cutoff=0.8)

            aw_y.fit_offline(S_y, mu_train)
            aw_u.fit_offline(S_u, mu_train)
            aw_p.fit_offline(S_p, mu_train)

            err_maps = {var: {"abs": {N: [] for N in Ns}, "rel": {N: [] for N in Ns}} for var in ["y", "u", "p"]}

            for mu, truth in tqdm(list(zip(test_mu, truth_test)), ncols=80, desc="AWPOD(Test)", leave=False):
                Vy = aw_y.update_basis(mu)
                Vu = aw_u.update_basis(mu)
                Vp = aw_p.update_basis(mu)

                # aggregate y/p for this query
                Vg = _mgs_M(np.column_stack([Vy[:, :N_max], Vp[:, :N_max]]), M_metric)
                Vg = Vg[:, : min(Vg.shape[1], 2 * N_max)]

                out = _errors_for_one_mu(mu, truth, offline, cfg, Vg, Vu, Vg, Ns, cfg["stabilization"]["rom"])
                for var in ["y", "u", "p"]:
                    for N in Ns:
                        err_maps[var]["abs"][N].append(out[var]["abs"][N])
                        err_maps[var]["rel"][N].append(out[var]["rel"][N])

            elapsed = time.time() - t0

            for var in ["y", "u", "p"]:
                abs_log = [_mean_log10(err_maps[var]["abs"][N]) for N in Ns]
                rel_log = [_mean_log10(err_maps[var]["rel"][N]) for N in Ns]

                tag = f"{var}_awpod__{str(label).lower().replace(' ','_')}"
                save_errors_to_csv(os.path.join(exp_dir, f"error_abs_{tag}.csv"), Ns, [np.mean(err_maps[var]["abs"][N]) for N in Ns], abs_log, elapsed)
                save_errors_to_csv(os.path.join(exp_dir, f"error_rel_{tag}.csv"), Ns, [np.mean(err_maps[var]["rel"][N]) for N in Ns], rel_log, elapsed)

                plot_results[var]["abs"].append({"label": f"AWPOD (adaptive) | {label}", "n": Ns, "err": abs_log})
                plot_results[var]["rel"].append({"label": f"AWPOD (adaptive) | {label}", "n": Ns, "err": rel_log})

    # 4) Plots (hot-block style)
    for var in ["y", "u", "p"]:
        Visualizer.plot_comparison(
            plot_results[var]["abs"], exp_dir, K=dim,
            filename=f"Comparison_AbsMSE_{var}.png",
            ylabel=f"Log10(Absolute MSE) — {var}",
            title=f"OCP Method Comparison (Abs MSE, var={var}, rom={cfg['stabilization']['rom']})",
        )
        Visualizer.plot_comparison(
            plot_results[var]["rel"], exp_dir, K=dim,
            filename=f"Comparison_RelMSE_{var}.png",
            ylabel=f"Log10(Relative MSE) — {var}",
            title=f"OCP Method Comparison (Rel MSE, var={var}, rom={cfg['stabilization']['rom']})",
        )

    logger.info("✅ DONE.")


if __name__ == "__main__":
    main()
