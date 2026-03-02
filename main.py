import argparse
import os
import time
from typing import Any, Dict, List, Tuple

import numpy as np
from tqdm import tqdm

from src.config import setup_experiment_env
from src.experiment_config import get_config
from src.core.fom_solver import (
    assemble_offline,
    solve_truth,
    coefficients_from_mu,
    parse_mu,
    tau_supg,
)
from src.algorithms.pod import WeightedPOD
from src.utils.sample_generation import SampleGenerator
from src.utils.io import save_errors_to_csv
from src.utils.visualation import Visualizer


# -----------------------------
# Linear algebra helpers
# -----------------------------
def _metric_mgs_append(V: np.ndarray, v: np.ndarray, metric_op) -> np.ndarray:
    """Append v to basis V using MGS w.r.t <x,y>=x^T metric_op y.
    metric_op: SciPy sparse matrix or dense ndarray.
    """
    if V.size == 0:
        w = v.copy()
    else:
        w = v.copy()
        for j in range(V.shape[1]):
            q = V[:, j]
            r = float(q.T @ (metric_op @ w))
            w -= q * r

    nrm2 = float(w.T @ (metric_op @ w))
    if nrm2 <= 1e-20:
        return V
    w /= float(np.sqrt(nrm2))
    return np.column_stack([V, w])


def _project(A: Any, V: np.ndarray) -> np.ndarray:
    """Project A to reduced space: V^T A V. Works for sparse/dense A."""
    return V.T @ (A @ V)


def _project_vec(f: np.ndarray, V: np.ndarray) -> np.ndarray:
    return V.T @ f


# -----------------------------
# Densities on unit cube
# -----------------------------
def _target_pdf_per_dim(dist_conf: Dict[str, Any], mu_unit: np.ndarray) -> np.ndarray:
    """Product pdf on [0,1]^dim for 'per_dim' beta/uniform configs."""
    from scipy.stats import beta as beta_dist

    dist_type = str(dist_conf.get("type", "uniform")).lower()
    if dist_type != "per_dim":
        per = [dist_conf for _ in range(mu_unit.shape[1])]
    else:
        per = dist_conf.get("per_dim", [])

    out = np.ones(mu_unit.shape[0], dtype=float)
    for j, c in enumerate(per):
        t = str(c.get("type", "uniform")).lower()
        if t == "uniform":
            pdf = np.ones(mu_unit.shape[0], dtype=float)
        elif t == "beta":
            a = float(c.get("alpha", 2.0))
            b = float(c.get("beta", 2.0))
            pdf = beta_dist.pdf(mu_unit[:, j], a, b)
        else:
            raise ValueError(f"Unsupported 1D distribution type: {t}")
        out *= pdf
    return out


def _proposal_pdf_from_strategy(dist_conf: Dict[str, Any], proposal: str, mu_unit: np.ndarray) -> np.ndarray:
    """Proposal pdf q(mu) on [0,1]^dim.
    - uniform: q=1
    - target : q=rho
    """
    p = str(proposal).lower()
    if p == "uniform":
        return np.ones(mu_unit.shape[0], dtype=float)
    return _target_pdf_per_dim(dist_conf, mu_unit)


# -----------------------------
# Error metric (paper |||·|||_mu)
# -----------------------------
def energy_norm_sq(diff: np.ndarray, mu: np.ndarray, offline: Dict[str, Any], cfg: Dict[str, Any]) -> float:
    """Paper PFS norm (symmetric part with stabilization):
       |||e|||_mu^2 = (1/mu1) ∫ |∇e|^2 + δ(mu2) ∫ (beta·∇e)^2
    Implemented via preassembled matrices (free DOFs).
    """
    mu1, mu2 = parse_mu(mu, cfg)
    kappa = 1.0 / float(mu1)  # diffusion coefficient

    c = float(np.cos(mu2))
    s = float(np.sin(mu2))

    # diffusion contribution
    val = kappa * float(diff.T @ (offline["A_diff"] @ diff))

    # stabilization contribution
    tau = tau_supg(offline["mesh"], kappa, mu2, cfg)
    A_supg = (c * c * offline["A_xx"] + c * s * offline["A_xy"] + s * c * offline["A_yx"] + s * s * offline["A_yy"])
    val += float(tau) * float(diff.T @ (A_supg @ diff))

    return float(val)


# -----------------------------
# ROM assembly / solve
# -----------------------------
def _assemble_rom_system(
    mu: np.ndarray,
    red: Dict[str, Any],
    offline: Dict[str, Any],
    cfg: Dict[str, Any],
    use_supg: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build reduced system A_N u_N = F_N for PFS."""
    kappa, c, s = coefficients_from_mu(mu, cfg)

    A = kappa * red["A_diff"] + c * red["A_cx"] + s * red["A_cy"]
    F = np.array(red["F"], dtype=float) + kappa * red["BC_diff"] + c * red["BC_cx"] + s * red["BC_cy"]

    if use_supg:
        _, mu2 = parse_mu(mu, cfg)
        tau = tau_supg(offline["mesh"], kappa, mu2, cfg)
        A = A + tau * (c * c * red["A_xx"] + c * s * red["A_xy"] + s * c * red["A_yx"] + s * s * red["A_yy"])
        F = F + tau * (c * red["F_x"] + s * red["F_y"])
        F = F + tau * (c * c * red["BC_xx"] + c * s * red["BC_xy"] + s * c * red["BC_yx"] + s * s * red["BC_yy"])

    return A, F


def _solve_rom_and_error(
    A: np.ndarray,
    F: np.ndarray,
    V: np.ndarray,
    truth: np.ndarray,
    mu: np.ndarray,
    offline: Dict[str, Any],
    cfg: Dict[str, Any],
    n_max: int,
    step: int,
    err_map: Dict[int, List[float]],
):
    """Solve ROM and record |||u_h - u_N|||_mu for each N."""
    for N in range(1, n_max + 1, step):
        try:
            uN = np.linalg.solve(A[:N, :N], F[:N])
            diff = truth - V[:, :N] @ uN
            en2 = energy_norm_sq(diff, mu, offline, cfg)
            err_map[N].append(float(np.sqrt(max(en2, 0.0) + 1e-300)))
        except Exception:
            err_map[N].append(float("inf"))


def _process_stats(err_map: Dict[int, List[float]]):
    """Probabilistic mean error (paper eq. (36)): mean over test parameters of |||e|||_mu."""
    n_list = sorted(err_map.keys())
    mean_errors = []
    for N in n_list:
        vals = [v for v in err_map[N] if np.isfinite(v)]
        if not vals:
            continue
        mean_errors.append(float(np.mean(vals)))
    return n_list, mean_errors


def _prepare_reduced_operators(V: np.ndarray, offline: Dict[str, Any]) -> Dict[str, Any]:
    """Project all operator components to reduced space.

    NOTE: keep sparse operators sparse; no .toarray() here (much faster/more memory-friendly).
    """
    return {
        "A_diff": _project(offline["A_diff"], V),
        "A_cx": _project(offline["A_cx"], V),
        "A_cy": _project(offline["A_cy"], V),
        "A_xx": _project(offline["A_xx"], V),
        "A_xy": _project(offline["A_xy"], V),
        "A_yx": _project(offline["A_yx"], V),
        "A_yy": _project(offline["A_yy"], V),

        "F": _project_vec(offline["F"], V),
        "F_x": _project_vec(offline["F_x"], V),
        "F_y": _project_vec(offline["F_y"], V),

        "BC_diff": V.T @ offline["bc_rhs"]["diff"],
        "BC_cx": V.T @ offline["bc_rhs"]["cx"],
        "BC_cy": V.T @ offline["bc_rhs"]["cy"],
        "BC_xx": V.T @ offline["bc_rhs"]["xx"],
        "BC_xy": V.T @ offline["bc_rhs"]["xy"],
        "BC_yx": V.T @ offline["bc_rhs"]["yx"],
        "BC_yy": V.T @ offline["bc_rhs"]["yy"],
    }


# -----------------------------
# Greedy basis (true error)
# -----------------------------
def build_weighted_greedy_basis(
    snapshots: np.ndarray,
    mus: np.ndarray,
    offline: Dict[str, Any],
    cfg: Dict[str, Any],
    n_max: int,
    weights_select: np.ndarray | None = None,
) -> np.ndarray:
    """Greedy RB basis using true paper energy-norm error; selection can be weighted."""
    ndof, n_snap = snapshots.shape

    if weights_select is None:
        weights_select = np.ones(n_snap, dtype=float)
    weights_select = np.asarray(weights_select, dtype=float).reshape(-1)
    if weights_select.shape[0] != n_snap:
        raise ValueError("weights_select length mismatch")

    use_supg_rom = str(cfg.get("stabilization", {}).get("rom", "offline_online")).lower() == "offline_online"

    metric_op = offline["A_diff"]  # SPD, sparse

    V = np.zeros((ndof, 0), dtype=float)
    selected = []

    for k in range(1, n_max + 1):
        if V.shape[1] == 0:
            errs = np.array([
                np.sqrt(energy_norm_sq(snapshots[:, i], mus[i], offline, cfg) + 1e-300)
                for i in range(n_snap)
            ])
        else:
            red = _prepare_reduced_operators(V, offline)
            errs = np.zeros(n_snap, dtype=float)
            for i in range(n_snap):
                A, F = _assemble_rom_system(mus[i], red, offline, cfg, use_supg=use_supg_rom)
                uN = np.linalg.solve(A, F)
                u_free = V @ uN
                diff = snapshots[:, i] - u_free
                errs[i] = float(np.sqrt(energy_norm_sq(diff, mus[i], offline, cfg) + 1e-300))

        scores = weights_select * errs
        if selected:
            scores[np.array(selected, dtype=int)] = -np.inf
        i_star = int(np.argmax(scores))
        selected.append(i_star)

        V = _metric_mgs_append(V, snapshots[:, i_star], metric_op)
        if V.shape[1] < k:
            break

    return V


# -----------------------------
# Diagnostics
# -----------------------------
def peclet_number(mesh, mu, cfg) -> float:
    """Global Pe ~ |beta| h / (2*kappa). For PFS, |beta|=1."""
    kappa, _, _ = coefficients_from_mu(mu, cfg)
    h = float(mesh.hmax())
    return float(h / (2.0 * kappa + 1e-16))


# -----------------------------
# Evaluation runners
# -----------------------------
def _run_with_basis(
    logger,
    exp_dir,
    label,
    strategy_tag,
    V: np.ndarray,
    offline,
    test_mu,
    truth_test,
    results_for_plot,
    cfg,
    save_fields: bool = True,
):
    """Evaluate a given basis (e.g. greedy RB) and store mean errors vs N."""
    t_start = time.time()

    n_max = V.shape[1]
    step = int(cfg["pod"].get("step", 1))
    red = _prepare_reduced_operators(V, offline)

    use_supg_rom = str(cfg.get("stabilization", {}).get("rom", "offline_online")).lower() == "offline_online"
    err_map = {N: [] for N in range(1, n_max + 1, step)}

    for i_t, mu in enumerate(tqdm(test_mu, desc="Val", ncols=80, leave=False)):
        A, F = _assemble_rom_system(mu, red, offline, cfg, use_supg=use_supg_rom)
        _solve_rom_and_error(A, F, V, truth_test[i_t], mu, offline, cfg, n_max, step, err_map)

    elapsed = time.time() - t_start
    n_list, mean_errors = _process_stats(err_map)
    logger.info(f"  [Result] {label} (Time: {elapsed:.1f}s) | Best mean error: {min(mean_errors):.4e}")

    save_errors_to_csv(
        os.path.join(exp_dir, f"error_{strategy_tag}.csv"),
        n_list=n_list,
        mean_list=mean_errors,
        time_elapsed=elapsed,
    )
    results_for_plot.append({"label": label, "n": n_list, "err": mean_errors})

    if save_fields and len(test_mu) > 0:
        mu_vis = test_mu[0]
        A, F = _assemble_rom_system(mu_vis, red, offline, cfg, use_supg=use_supg_rom)
        uN = np.linalg.solve(A, F)
        u_free_rom = V @ uN
        u_free_truth = solve_truth(mu_vis, offline, cfg)
        Visualizer.plot_flow_field_pair(
            offline,
            u_free_truth,
            u_free_rom,
            title_a=f"Truth (mu={mu_vis})",
            title_b=f"{label} (N={n_max})",
            save_path=os.path.join(exp_dir, f"field_{strategy_tag}.png"),
        )


def _run_global(
    logger,
    exp_dir,
    label,
    strategy_tag,
    S,
    weights_fit,
    offline,
    metric_dense,
    test_mu,
    truth_test,
    results_for_plot,
    cfg,
    save_fields: bool = True,
):
    logger.info(f"\n>>> Running: {label}")
    t_start = time.time()

    n_max = int(cfg["pod"]["N_max"])
    step = int(cfg["pod"].get("step", 1))

    model = WeightedPOD(N_max=n_max)
    # WeightedPOD.fit applies column scaling S_w = S @ diag(w_in).
    # To recover the *standard* quadrature-weighted POD (C = diag(sqrt(w)) S^T M S diag(sqrt(w))),
    # use pod.weight_power = 0.5 so that w_in = sqrt(w).
    model.fit(S, weights=weights_fit, metric_matrix=metric_dense)
    V = model.get_basis()

    red = _prepare_reduced_operators(V, offline)
    use_supg_rom = str(cfg.get("stabilization", {}).get("rom", "offline_online")).lower() == "offline_online"

    err_map = {N: [] for N in range(1, n_max + 1, step)}

    for i_t, mu in enumerate(tqdm(test_mu, desc="Val", ncols=80, leave=False)):
        A, F = _assemble_rom_system(mu, red, offline, cfg, use_supg=use_supg_rom)
        _solve_rom_and_error(A, F, V, truth_test[i_t], mu, offline, cfg, n_max, step, err_map)

    elapsed = time.time() - t_start
    n_list, mean_errors = _process_stats(err_map)
    logger.info(f"  [Result] {label} (Time: {elapsed:.1f}s) | Best mean error: {min(mean_errors):.4e}")
    if 20 in n_list:
        idx20 = n_list.index(20)
        logger.info(f"  [Paper metric] N=20 mean error (36): {mean_errors[idx20]:.6e}")

    save_errors_to_csv(
        os.path.join(exp_dir, f"error_{strategy_tag}.csv"),
        n_list=n_list,
        mean_list=mean_errors,
        time_elapsed=elapsed,
    )
    results_for_plot.append({"label": label, "n": n_list, "err": mean_errors})

    if save_fields and len(test_mu) > 0:
        mu_vis = test_mu[0]
        A_vis, F_vis = _assemble_rom_system(mu_vis, red, offline, cfg, use_supg=use_supg_rom)
        uN_vis = np.linalg.solve(A_vis, F_vis)
        u_free_rom = V @ uN_vis
        u_free_truth = solve_truth(mu_vis, offline, cfg)
        Visualizer.plot_flow_field_pair(
            offline,
            u_free_truth,
            u_free_rom,
            title_a=f"Truth (mu={mu_vis})",
            title_b=f"{label} (N={n_max})",
            save_path=os.path.join(exp_dir, f"field_{strategy_tag}.png"),
        )


# -----------------------------
# Main experiment
# -----------------------------
def run_from_config(cfg: Dict[str, Any]):
    exp_id = cfg.get("experiment", {}).get("id", "experiment")
    logger, exp_dir = setup_experiment_env(exp_id)
    logger.info(f"🚀 {exp_id}: {cfg.get('experiment', {}).get('description', '')}")

    logger.info("[Offline] assembling operators for PFS...")
    offline = assemble_offline(cfg)

    # Metric matrix for POD inner product: diffusion stiffness (dense)
    metric_dense = offline["M"].toarray()

    # ---- Run controls ----
    run_cfg = cfg.get("run", {})
    enabled_methods = set(run_cfg.get("methods", []))        # empty => all
    enabled_samplings = set(run_cfg.get("samplings", []))    # empty => all
    save_fields = bool(run_cfg.get("save_fields", True))
    skip_dup = bool(run_cfg.get("skip_duplicate_methods", True))

    def method_on(name: str) -> bool:
        return (len(enabled_methods) == 0) or (name in enabled_methods)

    # ---- Validation sets ----
    n_test = int(cfg["validation"]["n_test"])
    dim = int(cfg["derived"]["dim"])
    dist_conf = cfg.get("random", {}).get("distribution", {"type": "uniform"})
    eval_mode = str(cfg.get("validation", {}).get("eval_mode", "paper")).lower()  # 'paper' | 'target'

    test_cache: Dict[str, Tuple[np.ndarray, List[np.ndarray]]] = {}

    def _uniform_dist(dim_: int) -> Dict[str, Any]:
        return {"type": "per_dim", "per_dim": [{"type": "uniform"} for _ in range(dim_)]}

    def get_testset(proposal: str) -> Tuple[np.ndarray, List[np.ndarray]]:
        key = str(proposal).lower()
        if key not in ("uniform", "target"):
            key = "target"
        if key in test_cache:
            return test_cache[key]

        dc = dist_conf if key == "target" else _uniform_dist(dim)
        test_set = SampleGenerator.generate({"type": "mc", "n": n_test, "label": f"test_{key}", "proposal": key}, dim, dc)
        test_mu = test_set.mu
        logger.info(f"[Validation] building test set: proposal={key}, n_test={n_test}, dim={dim}")

        pe_vals = [peclet_number(offline["mesh"], mu, cfg) for mu in test_mu[: min(10, len(test_mu))]]
        logger.info(f"[Diagnostics] Example global Pe (first {len(pe_vals)} test samples): min={min(pe_vals):.2e}, max={max(pe_vals):.2e}")

        logger.info("[Validation] solving truth for this test set...")
        truth = [solve_truth(mu, offline, cfg) for mu in tqdm(test_mu, ncols=80, desc=f"Truth({key})")]
        test_cache[key] = (test_mu, truth)
        return test_mu, truth

    # Always cache target test set once
    _ = get_testset("target")

    results_for_plot = []

    # ---- Training loop ----
    for samp_conf in cfg.get("sampling", {}).get("strategies", []):
        label = samp_conf.get("label", samp_conf.get("type", "sampling"))

        # sampling filter
        if enabled_samplings and (label not in enabled_samplings):
            logger.info(f"[Skip] sampling '{label}' not in run.samplings")
            continue

        logger.info(f"\n=== Sampling strategy: {label} ===")

        train_proposal = str(samp_conf.get("proposal", "uniform")).lower()
        if eval_mode == "target":
            test_mu, truth_test = get_testset("target")
            eval_tag = "TargetEval"
        else:
            test_mu, truth_test = get_testset(train_proposal)
            eval_tag = "PaperEval"

        train_set = SampleGenerator.generate(samp_conf, dim, dist_conf)
        y_train, _w_train_unused = train_set.mu, train_set.w
        logger.info(f"[Sampling] {train_set.description}")

        logger.info(f"[Snapshots] solving truth for n_train={len(y_train)}...")
        snapshots_list = [solve_truth(mu, offline, cfg) for mu in tqdm(y_train, ncols=80, desc="Snapshots")]
        S = np.array(snapshots_list).T
        logger.info(f"[Snapshots] S shape = {S.shape}")

        w_uniform = np.ones(S.shape[1], dtype=float) / S.shape[1]
        tag_id = str(label).lower().replace(" ", "_")
        n_max = int(cfg["pod"]["N_max"])

        # ---- wPOD-uniform
        if method_on("wpod_uniform"):
            _run_global(
                logger, exp_dir,
                label=f"wPOD-uniform | {label} | {eval_tag}",
                strategy_tag=f"wpod_uniform_{tag_id}_{eval_tag.lower()}",
                S=S,
                weights_fit=w_uniform,
                offline=offline,
                metric_dense=metric_dense,
                test_mu=test_mu,
                truth_test=truth_test,
                results_for_plot=results_for_plot,
                cfg=cfg,
                save_fields=save_fields,
            )

        

        # ---- wPOD-rho (density weights: w_i ∝ rho(mu_i))
        # This corresponds to a "weighted POD" that emphasizes high-probability regions
        # regardless of how the training set was generated.
        if method_on("wpod_rho"):
            try:
                rho = _target_pdf_per_dim(dist_conf, y_train)
                w_rho = rho / (np.sum(rho) + 1e-300)
                same_as_uniform = np.allclose(w_rho, w_uniform, rtol=1e-10, atol=1e-12)
                if (not skip_dup) or (not same_as_uniform):
                    _run_global(
                        logger, exp_dir,
                        label=f"wPOD-ρ | {label} | {eval_tag}",
                        strategy_tag=f"wpod_rho_{tag_id}_{eval_tag.lower()}",
                        S=S,
                        weights_fit=w_rho,
                        offline=offline,
                        metric_dense=metric_dense,
                        test_mu=test_mu,
                        truth_test=truth_test,
                        results_for_plot=results_for_plot,
                        cfg=cfg,
                        save_fields=save_fields,
                    )
                else:
                    logger.info("[Skip] wpod_rho identical to wpod_uniform under this sampling.")
            except Exception as e:
                logger.info(f"[Skip] wpod_rho failed: {e}")
# ---- wPOD-importance (rho/q)
        if method_on("wpod_importance"):
            try:
                rho = _target_pdf_per_dim(dist_conf, y_train)
                q = _proposal_pdf_from_strategy(dist_conf, train_proposal, y_train)
                w_imp = rho / (q + 1e-300)
                w_imp = w_imp / (np.sum(w_imp) + 1e-300)

                same_as_uniform = np.allclose(w_imp, w_uniform, rtol=1e-10, atol=1e-12)
                if (not skip_dup) or (not same_as_uniform):
                    _run_global(
                        logger, exp_dir,
                        label=f"wPOD-importance(ρ/q) | {label} | {eval_tag}",
                        strategy_tag=f"wpod_importance_rho_over_q_{tag_id}_{eval_tag.lower()}",
                        S=S,
                        weights_fit=w_imp,
                        offline=offline,
                        metric_dense=metric_dense,
                        test_mu=test_mu,
                        truth_test=truth_test,
                        results_for_plot=results_for_plot,
                        cfg=cfg,
                        save_fields=save_fields,
                    )
                else:
                    logger.info("[Skip] wpod_importance identical to wpod_uniform under this sampling.")
            except Exception as e:
                logger.info(f"[Skip] wpod_importance failed: {e}")

        # ---- Greedy (unweighted)
        if method_on("greedy_unweighted"):
            V_greedy = build_weighted_greedy_basis(
                snapshots=S,
                mus=y_train,
                offline=offline,
                cfg=cfg,
                n_max=n_max,
                weights_select=np.ones(S.shape[1], dtype=float),
            )
            _run_with_basis(
                logger, exp_dir,
                label=f"GreedyRB (unweighted) | {label} | {eval_tag}",
                strategy_tag=f"greedy_unweighted_{tag_id}_{eval_tag.lower()}",
                V=V_greedy,
                offline=offline,
                test_mu=test_mu,
                truth_test=truth_test,
                results_for_plot=results_for_plot,
                cfg=cfg,
                save_fields=save_fields,
            )

        # ---- Greedy (weighted) with sqrt(rho/q)
        if method_on("greedy_weighted"):
            try:
                rho_vals = _target_pdf_per_dim(dist_conf, y_train)
                q_vals = _proposal_pdf_from_strategy(dist_conf, train_proposal, y_train)
                w_sel = np.sqrt(np.maximum(rho_vals, 0.0) + 1e-300)
            except Exception:
                w_sel = np.ones(S.shape[1], dtype=float)

            same_as_unweighted = np.allclose(w_sel, 1.0, rtol=1e-10, atol=1e-12)
            if (not skip_dup) or (not same_as_unweighted):
                V_wgreedy = build_weighted_greedy_basis(
                    snapshots=S,
                    mus=y_train,
                    offline=offline,
                    cfg=cfg,
                    n_max=n_max,
                    weights_select=w_sel,
                )
                _run_with_basis(
                    logger, exp_dir,
                    label=f"GreedyRB (weighted) | {label} | {eval_tag}",
                    strategy_tag=f"greedy_weighted_{tag_id}_{eval_tag.lower()}",
                    V=V_wgreedy,
                    offline=offline,
                    test_mu=test_mu,
                    truth_test=truth_test,
                    results_for_plot=results_for_plot,
                    cfg=cfg,
                    save_fields=save_fields,
                )
            else:
                logger.info("[Skip] greedy_weighted identical to greedy_unweighted under this sampling.")

    # Plot all collected curves
    Visualizer.plot_comparison(results_for_plot, exp_dir, K=cfg.get("derived", {}).get("K", 1))


def main():
    import src.core.fom_solver as fs
    print("[DEBUG] fom_solver loaded from:", fs.__file__)

    cfg = get_config()
    print("[DEBUG] tau cfg =", cfg["stabilization"]["tau"])

    parser = argparse.ArgumentParser(description="PFS benchmark (Torlo–Ballarin–Rozza) with wPOD-ROM (SUPG).")
    parser.add_argument("--nx", type=int, default=None, help="Mesh cells in x (override)")
    parser.add_argument("--ny", type=int, default=None, help="Mesh cells in y (override)")
    parser.add_argument("--n_train", type=int, default=None, help="Training sample size for first sampling strategy")
    parser.add_argument("--n_test", type=int, default=None, help="Validation sample size")
    parser.add_argument("--N_max", type=int, default=None, help="Max POD modes")
    parser.add_argument("--step", type=int, default=None, help="Step for mode sweep")
    parser.add_argument("--mu1", type=float, default=None, help="Fix mu1 value (overrides pfs.mu1.value)")
    parser.add_argument("--fom", type=str, default=None, choices=["galerkin", "supg"], help="FOM stabilization")
    parser.add_argument("--rom", type=str, default=None, choices=["offline_only", "offline_online"], help="ROM stabilization")
    parser.add_argument("--exp_id", type=str, default=None, help="Experiment id (results folder name)")

    parser.add_argument("--methods", type=str, default=None,
                        help="Comma-separated method keys to run (overrides config.run.methods).")
    parser.add_argument("--samplings", type=str, default=None,
                        help="Comma-separated sampling labels to run (overrides config.run.samplings).")
    parser.add_argument("--no_fields", action="store_true", help="Disable saving flow-field plots.")
    parser.add_argument("--eval_mode", type=str, default=None, choices=["paper", "target"],
                        help="Override validation.eval_mode.")
    parser.add_argument("--weight_power", type=float, default=None,
                        help="Override pod.weight_power (0.5 gives standard weighted POD).")
    parser.add_argument("--tau_scale", type=str, default=None, choices=["h", "h_over_2", "none"],
                        help="Override stabilization.tau.scale.")

    args = parser.parse_args()

    overrides = {}
    if args.nx is not None:
        overrides["mesh.nx"] = args.nx
    if args.ny is not None:
        overrides["mesh.ny"] = args.ny
    if args.n_test is not None:
        overrides["validation.n_test"] = args.n_test
    if args.N_max is not None:
        overrides["pod.N_max"] = args.N_max
    if args.step is not None:
        overrides["pod.step"] = args.step
    if args.mu1 is not None:
        overrides["pfs.mu1.mode"] = "fixed"
        overrides["pfs.mu1.value"] = float(args.mu1)
    if args.fom is not None:
        overrides["stabilization.fom"] = args.fom
    if args.rom is not None:
        overrides["stabilization.rom"] = args.rom
    if args.exp_id is not None:
        overrides["experiment.id"] = args.exp_id

    cfg = get_config(overrides=overrides)
    if args.n_train is not None and cfg["sampling"]["strategies"]:
        cfg["sampling"]["strategies"][0]["n"] = int(args.n_train)

    
    # Overrides for run controls (methods/samplings/fields) from CLI
    if args.methods is not None:
        cfg.setdefault("run", {})
        cfg["run"]["methods"] = [s.strip() for s in args.methods.split(",") if s.strip()]
    if args.samplings is not None:
        cfg.setdefault("run", {})
        cfg["run"]["samplings"] = [s.strip() for s in args.samplings.split(",") if s.strip()]
    if args.no_fields:
        cfg.setdefault("run", {})
        cfg["run"]["save_fields"] = False
    if args.eval_mode is not None:
        cfg.setdefault("validation", {})
        cfg["validation"]["eval_mode"] = args.eval_mode
    if args.weight_power is not None:
        cfg.setdefault("pod", {})
        cfg["pod"]["weight_power"] = float(args.weight_power)
    if args.tau_scale is not None:
        cfg.setdefault("stabilization", {}).setdefault("tau", {})
        cfg["stabilization"]["tau"]["scale"] = args.tau_scale
    run_from_config(cfg)


if __name__ == "__main__":
    main()
