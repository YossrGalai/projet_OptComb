"""Utilitaires partagés par les tests."""
import numpy as np

from qkp.instance import Instance


def mixed_sign_instance(n, seed):
    """Instance avec interactions de signe quelconque (cas général de l'énoncé)."""
    rng = np.random.default_rng(seed)
    P = np.triu(rng.integers(-60, 101, size=(n, n)), k=1)
    P = P + P.T
    P[np.diag_indices(n)] = rng.integers(0, 101, size=n)
    w = rng.integers(1, 51, size=n)
    return Instance(f"mixed_{n}_{seed}", n, int(w.sum() // 2), w.astype(np.int64), P.astype(np.int64), 100, seed)