"""Méthode exacte 1 : PLNE linéarisée (variables y_ij), résolue par solveur (PuLP/CBC)."""
from __future__ import annotations

import time

import numpy as np

from ..instance import Instance
from ..result import Result, build_result


def solve(inst: Instance, seed: int = 0, time_limit: float | None = None, **params) -> Result:
    """Méthode exacte 1 : PLNE linéarisée (variables y_ij), résolue par solveur (PuLP/CBC).

    TODO : implémentation (voir le chapitre correspondant du rapport).
    """
    t0 = time.perf_counter()
    raise NotImplementedError("milp : pas encore implémenté")
