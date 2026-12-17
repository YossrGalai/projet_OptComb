"""Instance du QKP : structure de données, générateur et (dé)sérialisation.

Convention : la matrice ``profits`` est symétrique de taille n x n.
  - ``profits[i, i]``  = profit individuel p_i
  - ``profits[i, j]``  = profit d'interaction p_ij (i != j), identique à ``profits[j, i]``
La fonction objectif est  f(x) = sum_i p_i x_i + sum_{i<j} p_ij x_i x_j.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Instance:
    name: str
    n: int
    capacity: int
    weights: np.ndarray   # (n,) entiers
    profits: np.ndarray   # (n, n) symétrique, diagonale = profits individuels
    density: int = 100    # en %, informatif
    seed: int | None = None

    def __post_init__(self):
        assert self.weights.shape == (self.n,)
        assert self.profits.shape == (self.n, self.n)
        assert np.array_equal(self.profits, self.profits.T), "profits doit être symétrique"

    # ------------------------------------------------------------------ I/O
    def to_dict(self) -> dict:
        return {
            "name": self.name, "n": self.n, "capacity": int(self.capacity),
            "density": self.density, "seed": self.seed,
            "weights": self.weights.tolist(), "profits": self.profits.tolist(),
        }

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict()), encoding="utf-8")

    @staticmethod
    def load(path: str | Path) -> "Instance":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return Instance(
            name=d["name"], n=d["n"], capacity=d["capacity"],
            weights=np.array(d["weights"], dtype=np.int64),
            profits=np.array(d["profits"], dtype=np.int64),
            density=d.get("density", 100), seed=d.get("seed"),
        )


def generate_instance(n: int, density: int, seed: int, name: str | None = None) -> Instance:
    """Générateur de type Gallo-Hammer-Simeone (1980).

    - chaque coefficient de profit (diagonal et hors-diagonal) est non nul avec
      probabilité ``density``/100, et alors tiré uniformément dans [1, 100] ;
    - poids w_i uniformes dans [1, 50] ;
    - capacité C tirée uniformément dans [50, sum_i w_i].
    """
    if not (1 <= density <= 100):
        raise ValueError("density doit être dans [1, 100]")
    rng = np.random.default_rng(seed)
    p = density / 100.0

    diag = rng.integers(1, 101, size=n) * (rng.random(n) < p)
    upper = np.triu(rng.integers(1, 101, size=(n, n)) * (rng.random((n, n)) < p), k=1)
    profits = upper + upper.T
    profits[np.diag_indices(n)] = diag

    weights = rng.integers(1, 51, size=n)
    capacity = int(rng.integers(50, max(51, int(weights.sum())) + 1))

    return Instance(
        name=name or f"qkp_n{n}_d{density}_s{seed}",
        n=n, capacity=capacity,
        weights=weights.astype(np.int64), profits=profits.astype(np.int64),
        density=density, seed=seed,
    )
