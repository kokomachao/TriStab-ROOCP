import numpy as np
from .base import ROMBase


class WeightedPOD(ROMBase):
    def fit(self, snapshots, weights=None, metric_matrix=None):
        print(f"  [Algo] Fitting Weighted POD (N_max={self.N_max})...")

        S = snapshots
        M = metric_matrix if metric_matrix is not None else np.eye(S.shape[0])
        # 如果没有权重，默认为均匀权重
        W = weights if weights is not None else np.ones(S.shape[1]) / S.shape[1]

        # 1. Compute Correlation Matrix: D = S.T * M * S
        print("  [Algo] Computing correlation matrix...")
        MS = M @ S
        D = S.T @ MS

        # 2. Apply Quadrature Weights
        W_y = np.diag(W) @ D

        # 3. Eigen Decomposition
        try:
            vals, vecs = np.linalg.eig(W_y)
            vals, vecs = np.real(vals), np.real(vecs)
        except np.linalg.LinAlgError:
            print("  ⚠️ Eigenvalue decomposition failed.")
            return

        idx = np.argsort(vals)[::-1]
        vals = vals[idx]
        vecs = vecs[:, idx]

        # Filter small values
        valid_idx = vals > 1e-16
        vals = vals[valid_idx]
        vecs = vecs[:, valid_idx]

        n_use = min(len(vals), self.N_max)
        self.eigenvalues = vals[:n_use]

        # 4. Construct Basis
        print("  [Algo] Constructing basis...")
        self.basis = S @ vecs[:, :n_use] @ np.diag(1.0 / np.sqrt(vals[:n_use]))

        # M-Orthogonalize (Normalization)
        for i in range(n_use):
            norm = np.sqrt(self.basis[:, i].T @ M @ self.basis[:, i])
            self.basis[:, i] /= norm

        print(f"  [Algo] Basis generated. Shape: {self.basis.shape}")