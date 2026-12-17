"""Métaheuristique 1 : recuit simulé (voisinage flip/swap, évaluation incrémentale)."""
from __future__ import annotations

import time

import numpy as np

from ..instance import Instance
from ..result import Result, build_result


def solve(inst: Instance, seed: int = 0, time_limit: float | None = None, **params) -> Result:
    """Métaheuristique 1 : recuit simulé (voisinage flip/swap, évaluation incrémentale).

    TODO : implémentation (voir le chapitre correspondant du rapport).
    """
    t0 = time.perf_counter()
    raise NotImplementedError("sa : pas encore implémenté")
