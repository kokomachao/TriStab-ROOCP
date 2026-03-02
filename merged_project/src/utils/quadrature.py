import numpy as np
from scipy.special import roots_legendre, roots_jacobi
from itertools import product

class QuadratureGenerator:
    @staticmethod
    def clenshaw_curtis(n):
        if n == 1:
            return np.array([0.0]), np.array([2.0])
        else:
            n -= 1
            N = np.arange(0, n + 1, 1)
            x = np.cos(np.pi * N / n)
            w = np.zeros(n + 1)
            v = np.ones(n - 1)
            ii = np.arange(1, n)
            for k in range(1, n // 2 + 1):
                b = 2.0 * np.cos(2.0 * k * np.pi * ii / n)
                if 2 * k == n: b = np.cos(n * np.pi * ii / n)
                v += b / (1.0 - 4.0 * k * k)
            w[0] = 1.0 / (n * n - 1 + (n % 2))
            w[n] = w[0]
            w[1:-1] = 2.0 * v / n
            return x, w

    @staticmethod
    def get_1d_rule(rule_type, n, alpha, beta):
        if rule_type == "legendre":
            x, w = roots_legendre(n)
        elif rule_type == "jacobi":
            x, w = roots_jacobi(n, alpha - 1, beta - 1)
            w = w / np.sum(w)
        elif rule_type == "clenshaw_curtis":
            x, w = QuadratureGenerator.clenshaw_curtis(n)
            w = w / 2.0
        else:
            raise ValueError(f"Unknown rule type: {rule_type}")
        return x, w

    @staticmethod
    def tensor_product_rule(rule_type, k_dim, points_per_dim, alpha, beta):
        x_1d, w_1d = QuadratureGenerator.get_1d_rule(rule_type, points_per_dim, alpha, beta)
        nodes = np.array(list(product(x_1d, repeat=k_dim)))
        weights_prod = np.array(list(product(w_1d, repeat=k_dim)))
        weights = np.prod(weights_prod, axis=1)
        return nodes, weights

    @staticmethod
    def smolyak_sparse_grid(rule_type, k_dim, level, alpha, beta):
        rules_1d = {}
        max_1d_level = level + k_dim + 2

        for l in range(1, max_1d_level + 1):
            if rule_type == "clenshaw_curtis":
                n_points = 2 ** (l - 1) + 1 if l > 1 else 1
            else:
                n_points = l
            rules_1d[l] = QuadratureGenerator.get_1d_rule(rule_type, n_points, alpha, beta)

        q = k_dim + level

        def nCr(n, r):
            import math
            return math.factorial(n) // (math.factorial(r) * math.factorial(n - r))

        def get_valid_indices(dim, max_sum):
            if dim == 1:
                for i in range(1, max_sum + 1): yield (i,)
            else:
                for i in range(1, max_sum - dim + 2):
                    for tail in get_valid_indices(dim - 1, max_sum - i): yield (i,) + tail

        point_weight_map = {}

        for i_tuple in get_valid_indices(k_dim, q):
            current_sum = sum(i_tuple)
            if q - k_dim + 1 <= current_sum <= q:
                coeff = (-1) ** (q - current_sum) * int(nCr(k_dim - 1, q - current_sum))
                nodes_list = [rules_1d[idx][0] for idx in i_tuple]
                weights_list = [rules_1d[idx][1] for idx in i_tuple]

                for node, w in zip(product(*nodes_list), product(*weights_list)):
                    node_key = tuple(np.round(node, 10))
                    current_w = coeff * np.prod(w)
                    if node_key in point_weight_map:
                        point_weight_map[node_key] += current_w
                    else:
                        point_weight_map[node_key] = current_w

        final_nodes, final_weights = [], []
        for p, w in point_weight_map.items():
            if abs(w) > 1e-14:
                final_nodes.append(p)
                final_weights.append(w)
        return np.array(final_nodes), np.array(final_weights)