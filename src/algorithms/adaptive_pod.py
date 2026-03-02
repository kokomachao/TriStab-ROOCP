# src/algorithms/adaptive_pod.py
import numpy as np
from scipy.linalg import svd


class AdaptiveWeightedPOD:
    """
    Adaptive (query-dependent) weighted POD in the spirit of the 2025 paper:
    - offline: SVD of snapshot matrix X
    - online: for each target_mu, compute distance-based weights (with cutoff),
              then compute SVD of D = Sigma * V^T * W^{1/2} (Algorithm 3.1 idea)
              and form basis U_new = U * U_D
    """

    def __init__(self, N_max, c_cutoff=0.8, r_offline=None, max_active=None):
        """
        Parameters
        ----------
        N_max : int
            Max ROM dimension (number of basis vectors).
        c_cutoff : float
            Cutoff coefficient c in d_hat = c*d_min + (1-c)*d_max.
        r_offline : int or None
            Optional truncation of offline SVD rank (e.g., 4*N_max). None keeps full.
        max_active : int or None
            Optional cap on number of active snapshots used online (keep top weights).
            None means use all weights>0.
        """
        self.N_max = int(N_max)
        self.c_cutoff = float(c_cutoff)
        self.r_offline = None if r_offline is None else int(r_offline)
        self.max_active = None if max_active is None else int(max_active)

        self.U_X = None
        self.Sigma_X = None
        self.V_X_T = None
        self.snapshots_params = None
        self.current_basis = None

    def fit_offline(self, snapshots, params):
        """
        snapshots: (N_dof, N_snap)
        params:    (N_snap, K)
        """
        self.snapshots_params = np.array(params)

        U, S, Vt = svd(snapshots, full_matrices=False)

        # Optional rank truncation to speed up online updates
        if self.r_offline is not None:
            r = min(self.r_offline, len(S))
            U, S, Vt = U[:, :r], S[:r], Vt[:r, :]

        self.U_X = U
        self.Sigma_X = S
        self.V_X_T = Vt

    def update_basis(self, target_mu):
        if self.U_X is None:
            raise ValueError("Run fit_offline() first!")

        weights = self._compute_weights(target_mu)

        # active subset: weights>0  (equivalent to keeping the masked neighborhood)
        active = np.flatnonzero(weights > 0.0)
        if active.size == 0:
            active = np.array([int(np.argmax(weights))])

        # optional cap: keep only the largest weights
        if self.max_active is not None and active.size > self.max_active:
            idx = np.argsort(weights[active])[::-1][: self.max_active]
            active = active[idx]

        w_active = weights[active]
        w_sum = float(np.sum(w_active))
        if w_sum <= 1e-16:
            w_active = np.ones_like(w_active) / len(w_active)
        else:
            w_active = w_active / w_sum

        sqrt_w = np.sqrt(w_active)

        # D = (Sigma[:,None] * Vt[:,active]) * sqrt_w[None,:]
        D = (self.Sigma_X[:, None] * self.V_X_T[:, active]) * sqrt_w[None, :]

        U_D, Sigma_D, _ = svd(D, full_matrices=False)
        n_use = min(self.N_max, len(Sigma_D))
        self.current_basis = self.U_X @ U_D[:, :n_use]
        return self.current_basis

    def _compute_weights(self, target_mu):
        diff = self.snapshots_params - target_mu
        dists = np.linalg.norm(diff, axis=1)

        d_min = float(np.min(dists))
        d_max = float(np.max(dists))

        if d_max - d_min < 1e-12:
            return np.ones_like(dists) / len(dists)

        d_hat = self.c_cutoff * d_min + (1.0 - self.c_cutoff) * d_max

        weights = np.zeros_like(dists)
        mask = dists < d_hat

        if np.sum(mask) == 0:
            weights[int(np.argmin(dists))] = 1.0
        else:
            d_active = dists[mask]
            denom = (d_hat - d_min)
            if denom < 1e-12:
                xi = np.zeros_like(d_active)
            else:
                xi = (d_active - d_min) / denom

            # cubic Hermite: f(0)=1, f'(0)=0, f(1)=0, f'(1)=0
            w_val = 2.0 * xi**3 - 3.0 * xi**2 + 1.0
            weights[mask] = w_val

        w_sum = float(np.sum(weights))
        if w_sum > 1e-16:
            weights /= w_sum
        else:
            weights[:] = 1.0 / len(weights)

        return weights

    def get_basis(self):
        return self.current_basis

    def project_operators(self, A_list, F_full):
        if self.current_basis is None:
            raise ValueError("Basis not updated! Call update_basis(mu) first.")
        V = self.current_basis
        A_N = [V.T @ A @ V for A in A_list]
        F_N = V.T @ F_full
        return A_N, F_N