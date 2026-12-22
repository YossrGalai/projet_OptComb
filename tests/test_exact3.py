"""Tests de la méthode exacte 3 (B&B avec borne par décomposition lagrangienne)."""
import itertools

import numpy as np
import pytest
from helpers import mixed_sign_instance

from qkp.evaluation import is_feasible, objective
from qkp.exact import exact3
from qkp.exact.exact3 import _Model, knapsack
from qkp.instance import generate_instance
from qkp.reference import brute_force


def test_knapsack_dp_matches_enumeration():
    rng = np.random.default_rng(0)
    for _ in range(40):
        m = int(rng.integers(1, 9))
        prof = rng.normal(0, 10, m)
        wt = rng.integers(1, 9, m)
        cap = int(rng.integers(0, int(wt.sum()) + 2))
        val, z = knapsack(prof, wt, cap)
        best = max(sum(prof[i] for i in range(m) if b[i]) for b in itertools.product([0, 1], repeat=m)
                   if sum(wt[i] for i in range(m) if b[i]) <= cap)
        assert abs(val - best) < 1e-9
        assert wt[z].sum() <= cap and abs(prof[z].sum() - val) < 1e-9


@pytest.mark.parametrize("seed", range(30))
def test_lagrangian_bound_valid_for_any_multipliers(seed):
    """L(lambda, mu) majore l'optimum du nœud pour N'IMPORTE quels multiplicateurs, variables fixées incluses."""
    rng = np.random.default_rng(seed)
    inst = mixed_sign_instance(10, seed) if seed % 2 else generate_instance(10, [25, 50, 75, 100][seed % 4], seed)
    n, model = inst.n, _Model(inst)
    state = np.full(n, -1, dtype=np.int8)
    for j in rng.choice(n, size=int(rng.integers(0, 4)), replace=False):
        state[j] = int(rng.integers(0, 2))
    lam, mu = rng.normal(0, 30, (n, n)), rng.normal(0, 30, n)
    L = model.evaluate(state, lam, mu)[0]
    best = None
    for bits in itertools.product([0, 1], repeat=n):
        x = np.array(bits)
        if np.any((state == 1) & (x == 0)) or np.any((state == 0) & (x == 1)) or not is_feasible(inst, x):
            continue
        v = objective(inst, x)
        best = v if best is None else max(best, v)
    if best is not None:
        assert L >= best - 1e-6


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("density", [25, 100])
def test_exact3_matches_bruteforce(seed, density):
    inst = generate_instance(13, density, seed)
    res = exact3.solve(inst)
    assert res.status == "optimal" and is_feasible(inst, res.x)
    assert res.value == brute_force.solve(inst).value


@pytest.mark.parametrize("seed", range(10))
def test_exact3_handles_negative_interactions(seed):
    inst = mixed_sign_instance(12, seed)
    assert exact3.solve(inst).value == brute_force.solve(inst).value


def test_root_bound_is_valid_upper_bound():
    for seed in range(6):
        inst = generate_instance(14, 75, seed)
        res = exact3.solve(inst)
        assert res.extra["root_bound"] >= res.value - 1e-6


def test_time_limit_flags_timeout_and_keeps_feasible_solution():
    inst = generate_instance(60, 100, 1)
    res = exact3.solve(inst, time_limit=0.5)
    assert is_feasible(inst, res.x)
    assert res.status in ("optimal", "timeout")