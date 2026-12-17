"""Énumération exhaustive avec élagage de capacité (n <= ~25).

Méthode de RÉFÉRENCE uniquement : elle sert à valider les 3 méthodes exactes
sur de très petites instances (tests). Elle ne fait pas partie des 3 méthodes
exactes du rapport.
"""
from __future__ import annotations

import time

import numpy as np

from ..instance import Instance
from ..result import Result, build_result


def solve(inst: Instance, seed: int = 0, time_limit: float | None = None, **params) -> Result:
    t0 = time.perf_counter()
    n, P, w, C = inst.n, inst.profits, inst.weights, inst.capacity
    best_val, best_x = 0, np.zeros(n, dtype=np.int64)
    x = np.zeros(n, dtype=np.int64)

    def rec(k: int, weight: int, value: int) -> None:
        nonlocal best_val, best_x
        if k == n:
            if value > best_val:
                best_val, best_x = value, x.copy()
            return
        # branche x_k = 1
        if weight + w[k] <= C:
            x[k] = 1
            gain = P[k, k] + int(P[k, :k] @ x[:k])
            rec(k + 1, weight + int(w[k]), value + int(gain))
            x[k] = 0
        # branche x_k = 0
        rec(k + 1, weight, value)

    rec(0, 0, 0)
    return build_result("bruteforce", inst, best_x, t0, seed, status="optimal")
