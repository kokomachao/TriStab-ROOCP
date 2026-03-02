from abc import ABC, abstractmethod


class ROMBase(ABC):
    def __init__(self, N_max):
        self.N_max = N_max
        self.basis = None
        self.eigenvalues = None

    @abstractmethod
    def fit(self, snapshots, weights=None, metric_matrix=None):
        pass

    def get_basis(self):
        return self.basis

    def project_operators(self, A_list, F_full):
        if self.basis is None:
            raise ValueError("Model not fitted yet.")

        V = self.basis
        A_N = [V.T @ A @ V for A in A_list]
        F_N = V.T @ F_full
        return A_N, F_N