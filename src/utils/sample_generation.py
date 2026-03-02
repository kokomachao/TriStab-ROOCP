import numpy as np
from dataclasses import dataclass
from typing import Dict, Tuple

from scipy.stats import beta as beta_dist

from .quadrature import QuadratureGenerator


def _parse_per_dim(dist_conf: Dict, dim: int):
    """Return list of per-dimension dist configs of length dim."""
    dist_type = str(dist_conf.get("type", "uniform")).lower()
    if dist_type == "per_dim":
        per = dist_conf.get("per_dim", [])
        if len(per) != dim:
            raise ValueError(f"per_dim distribution expects length {dim}, got {len(per)}")
        return per
    # broadcast single distribution to all dims
    return [dist_conf for _ in range(dim)]


def _sample_1d(conf: Dict, n: int) -> np.ndarray:
    t = str(conf.get("type", "uniform")).lower()
    if t == "uniform":
        return np.random.rand(n)
    if t == "beta":
        a = float(conf.get("alpha", 2.0))
        b = float(conf.get("beta", 2.0))
        return beta_dist.rvs(a, b, size=n)
    raise ValueError(f"Unsupported 1D distribution: {t}")


def _pdf_1d(conf: Dict, x: np.ndarray) -> np.ndarray:
    t = str(conf.get("type", "uniform")).lower()
    if t == "uniform":
        return np.ones_like(x, dtype=float)
    if t == "beta":
        a = float(conf.get("alpha", 2.0))
        b = float(conf.get("beta", 2.0))
        return beta_dist.pdf(x, a, b)
    raise ValueError(f"Unsupported 1D distribution: {t}")


def _target_pdf(dist_conf: Dict, mu: np.ndarray) -> np.ndarray:
    """Product pdf on [0,1]^dim for the target distribution."""
    per = _parse_per_dim(dist_conf, mu.shape[1])
    out = np.ones(mu.shape[0], dtype=float)
    for j, c in enumerate(per):
        out *= _pdf_1d(c, mu[:, j])
    return out

@dataclass
class SampleSet:
    """Container for samples and weights."""

    mu: np.ndarray  # shape (n, dim)
    w: np.ndarray   # shape (n,)
    description: str


class SampleGenerator:
    """Generate training/test parameter samples (mu) and associated weights.

    Conventions
    -----------
    - mu always lives in [0, 1]^dim.
    - physical coefficients (kappa, beta magnitude, etc.) are obtained by
      mapping mu -> physical ranges inside the PDE operator builder.

    This makes *all* model settings configurable without touching PDE code.
    """

    @staticmethod
    def generate(strategy_conf: Dict, dim: int, dist_conf: Dict) -> SampleSet:
        """Generate (mu, weights).

        Parameters
        ----------
        strategy_conf:
            A dict describing sampling strategy. Supported keys:
            - type: 'mc'/'standard' (random), or includes 'tensor'/'sparse'/'quad'
            - n: number of random samples
            - pts: tensor points per dim
            - level: sparse grid level
            - rule: 'legendre'/'jacobi'/'clenshaw_curtis'
        dim:
            Parameter dimension.
        dist_conf:
            Distribution config, e.g.
            {'type':'beta','alpha':10,'beta':10} or {'type':'uniform'}.
        """
        st_type = str(strategy_conf.get("type", "mc")).lower()
        label = strategy_conf.get("label", st_type)

        is_quadrature = any(k in st_type for k in ["tensor", "sparse", "quad"])
        if is_quadrature:
            mu, w, desc = SampleGenerator._generate_quadrature(strategy_conf, dim, dist_conf)
        else:
            mu, w, desc = SampleGenerator._generate_random(strategy_conf, dim, dist_conf)

        return SampleSet(mu=mu, w=w, description=f"{label}: {desc}")

    @staticmethod
    def _generate_random(conf: Dict, dim: int, dist_conf: Dict) -> Tuple[np.ndarray, np.ndarray, str]:
        """
        Random sampling on [0,1]^dim.

        dist_conf describes the **target** distribution (used for weighting / BetaMC).
        conf may specify:
          - proposal: "uniform" (default) or "target"
          - importance_weighted: bool  (if proposal="uniform", use w ∝ target_pdf(mu))
        """
        n = int(conf.get("n", 200))
        proposal = str(conf.get("proposal", "uniform")).lower()
        importance = bool(conf.get("importance_weighted", False))

        if proposal == "target":
            # draw from target (BetaMC in the paper); weights are uniform
            per = _parse_per_dim(dist_conf, dim)
            mu = np.zeros((n, dim), dtype=float)
            for j, dc in enumerate(per):
                mu[:, j] = _sample_1d(dc, n)
            w = np.ones(n, dtype=float) / float(n)
            desc = f"MC TargetDist, n={n}"
            return mu, w, desc

        if proposal == "uniform":
            mu = np.random.rand(n, dim)
            if importance:
                pdf = _target_pdf(dist_conf, mu)
                w = pdf / (np.sum(pdf) + 1e-300)
                desc = f"MC Uniform + importance weights, n={n}"
            else:
                w = np.ones(n, dtype=float) / float(n)
                desc = f"MC Uniform, n={n}"
            return mu, w, desc

        raise ValueError(f"Unsupported proposal: {proposal}")

    @staticmethod
    def _generate_quadrature(conf: Dict, dim: int, dist_conf: Dict) -> Tuple[np.ndarray, np.ndarray, str]:
        st_type = str(conf.get("type", "tensor")).lower()
        rule = str(conf.get("rule", "jacobi")).lower()

        dist_type = str(dist_conf.get("type", "beta")).lower()
        if dist_type not in ("beta", "uniform"):
            raise ValueError("Quadrature sampling supports 'beta' or 'uniform' only.")

        # For beta distribution on [0,1], Gauss-Jacobi on [-1,1] with parameters (alpha-1, beta-1)
        # naturally matches the weight function; after mapping x=(t+1)/2 it corresponds to Beta.
        a = float(dist_conf.get("alpha", 2.0))
        b = float(dist_conf.get("beta", 2.0))

        if "sparse" in st_type:
            level = int(conf.get("level", 2))
            nodes, w_quad = QuadratureGenerator.smolyak_sparse_grid(rule, dim, level, a, b)
            desc = f"Sparse grid ({rule}), level={level}, total={len(nodes)}"
        else:
            pts = int(conf.get("pts", 2))
            nodes, w_quad = QuadratureGenerator.tensor_product_rule(rule, dim, pts, a, b)
            desc = f"Tensor ({rule}), pts={pts}, total={len(nodes)}"

        # nodes are in [-1,1] for legendre/jacobi/clenshaw_curtis. Map to [0,1].
        mu = (nodes + 1.0) / 2.0

        # If the quadrature rule does not already incorporate the pdf weight, multiply by pdf.
        # - jacobi: weights incorporate (1-x)^{a-1}(1+x)^{b-1}
        # - legendre: uniform weight on [-1,1]
        # - clenshaw_curtis: uniform weight on [-1,1] (needs pdf if beta)
        if dist_type == "uniform":
            weights = w_quad
        else:
            if rule == "jacobi":
                weights = w_quad
            elif rule in ("legendre", "clenshaw_curtis"):
                pdf_val = np.prod(beta_dist.pdf(mu, a, b), axis=1)
                weights = w_quad * pdf_val
            else:
                raise ValueError(f"Unknown rule: {rule}")

        weights = np.asarray(weights, dtype=float)
        s = float(np.sum(weights))
        if s <= 0:
            raise ValueError("Quadrature weights sum to non-positive.")
        weights /= s

        return mu, weights, desc
