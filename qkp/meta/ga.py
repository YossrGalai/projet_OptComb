"""Métaheuristique 3 : algorithme génétique (codage binaire, réparation de la capacité)."""
from __future__ import annotations

import time

import numpy as np

from ..instance import Instance
from ..result import Result, build_result


def solve(inst: Instance, seed: int = 0, time_limit: float | None = None, **params) -> Result:
    """Métaheuristique 3 : algorithme génétique (codage binaire, réparation de la capacité).

    TODO : implémentation (voir le chapitre correspondant du rapport).
    """
    t0 = time.perf_counter()
    raise NotImplementedError("ga : pas encore implémenté")
