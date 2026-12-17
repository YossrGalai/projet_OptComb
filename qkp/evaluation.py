"""Évaluation d'une solution x ∈ {0,1}^n : objectif, faisabilité, gains marginaux.

Toutes les métaheuristiques doivent passer par ces fonctions : une seule
définition de l'objectif pour les 6 méthodes.
"""
from __future__ import annotations

import numpy as np

from .instance import Instance


def objective(inst: Instance, x: np.ndarray) -> int:
    """f(x) = sum_i p_i x_i + sum_{i<j} p_ij x_i x_j."""
    x = np.asarray(x, dtype=np.int64)
    P = inst.profits
    d = np.diagonal(P)
    return int(d @ x + (x @ P @ x - d @ x) // 2)


def total_weight(inst: Instance, x: np.ndarray) -> int:
    return int(inst.weights @ np.asarray(x, dtype=np.int64))


def is_feasible(inst: Instance, x: np.ndarray) -> bool:
    return total_weight(inst, x) <= inst.capacity


def marginal_gains(inst: Instance, x: np.ndarray) -> np.ndarray:
    """g_k(x) = p_k + sum_{j != k} p_kj x_j   (profit apporté par k si k est pris).

    Calculé en O(n^2) ; les métaheuristiques le maintiennent ensuite
    incrémentalement avec :func:`update_gains` (O(n) par mouvement).
    """
    P = inst.profits
    x = np.asarray(x, dtype=np.int64)
    return np.diagonal(P) + P @ x - np.diagonal(P) * x


def delta_flip(x: np.ndarray, gains: np.ndarray, k: int) -> int:
    """Variation de f si l'on inverse x_k, en O(1) à partir des gains g."""
    return int((1 - 2 * int(x[k])) * gains[k])


def update_gains(inst: Instance, gains: np.ndarray, x_k_new: int, k: int) -> None:
    """Met à jour ``gains`` en place après passage de x_k à ``x_k_new`` (O(n))."""
    sign = 1 if x_k_new == 1 else -1
    col = inst.profits[:, k].copy()
    col[k] = 0
    gains += sign * col
