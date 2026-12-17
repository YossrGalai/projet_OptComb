"""Méthode exacte 3 : troisième approche exacte (à trancher : DP sur sous-ensembles, décomposition lagrangienne, ...)."""
from __future__ import annotations

import time

import numpy as np

from ..instance import Instance
from ..result import Result, build_result


def solve(inst: Instance, seed: int = 0, time_limit: float | None = None, **params) -> Result:
    """Méthode exacte 3 : troisième approche exacte (à trancher : DP sur sous-ensembles, décomposition lagrangienne, ...).

    TODO : implémentation (voir le chapitre correspondant du rapport).
    """
    t0 = time.perf_counter()
    raise NotImplementedError("exact3 : pas encore implémenté")
