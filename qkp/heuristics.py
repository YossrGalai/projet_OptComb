"""Heuristiques constructives partagées par plusieurs méthodes."""
from __future__ import annotations

import numpy as np

from .evaluation import marginal_gains, update_gains
from .instance import Instance


def greedy_solution(inst: Instance) -> np.ndarray:
    """Glouton : ajoute à chaque étape l'objet réalisable de meilleur rapport g_k(x)/w_k (gain > 0)."""
    n, w, C = inst.n, inst.weights, inst.capacity
    x = np.zeros(n, dtype=np.int64)
    g = marginal_gains(inst, x)
    load = 0
    while True:
        best, best_ratio = -1, 0.0
        for k in range(n):
            if x[k] == 0 and load + w[k] <= C and g[k] > 0:
                r = g[k] / w[k]
                if r > best_ratio:
                    best, best_ratio = k, r
        if best < 0:
            return x
        x[best] = 1
        load += int(w[best])
        update_gains(inst, g, 1, best)