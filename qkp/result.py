"""Interface commune des 6 méthodes.

Chaque méthode est une fonction ::

    solve(inst: Instance, seed: int = 0, time_limit: float | None = None, **params) -> Result

Le script d'expériences les traite toutes de la même façon.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .evaluation import is_feasible, objective
from .instance import Instance


@dataclass
class Result:
    method: str
    instance: str
    x: np.ndarray
    value: int
    time_s: float
    seed: int | None = None
    status: str = "heuristic"      # "optimal" | "heuristic" | "timeout"
    extra: dict = field(default_factory=dict)   # nœuds explorés, historique de convergence, ...


def build_result(method: str, inst: Instance, x: np.ndarray, t0: float,
                 seed: int | None = None, status: str = "heuristic", **extra) -> Result:
    """Construit un Result en re-calculant la valeur et en vérifiant la faisabilité."""
    x = np.asarray(x, dtype=np.int64)
    if not is_feasible(inst, x):
        raise ValueError(f"[{method}] solution infaisable sur {inst.name}")
    return Result(method, inst.name, x, objective(inst, x),
                  time.perf_counter() - t0, seed, status, dict(extra))
