"""Tests spécifiques à la PLNE linéarisée (méthode exacte 1)."""
import numpy as np
import pytest

from qkp.evaluation import is_feasible
from qkp.exact import milp
from qkp.instance import Instance, generate_instance
from qkp.reference import brute_force


def mixed_sign_instance(n, seed):
    """Instance avec interactions de signe quelconque (cas général de l'énoncé)."""
    rng = np.random.default_rng(seed)
    P = np.triu(rng.integers(-60, 101, size=(n, n)), k=1)
    P = P + P.T
    P[np.diag_indices(n)] = rng.integers(0, 101, size=n)
    w = rng.integers(1, 51, size=n)
    return Instance(f"mixed_{n}_{seed}", n, int(w.sum() // 2), w.astype(np.int64), P.astype(np.int64), 100, seed)


@pytest.mark.parametrize("seed", range(4))
def test_milp_handles_negative_interactions(seed):
    inst = mixed_sign_instance(12, seed)
    res = milp.solve(inst)
    assert res.status == "optimal" and is_feasible(inst, res.x)
    assert res.value == brute_force.solve(inst).value


@pytest.mark.parametrize("n,density,seed", [(14, 40, 0), (16, 100, 1)])
def test_full_linking_equivalent_to_reduced_model(n, density, seed):
    inst = generate_instance(n, density, seed)
    a = milp.solve(inst, full_linking=False)
    b = milp.solve(inst, full_linking=True)
    assert a.value == b.value
    assert b.extra["n_constraints"] > a.extra["n_constraints"]


def test_warm_start_does_not_change_optimum():
    inst = generate_instance(16, 75, 3)
    assert milp.solve(inst, warm_start=True).value == milp.solve(inst, warm_start=False).value


def test_lp_relaxation_is_an_upper_bound():
    inst = generate_instance(18, 60, 2)
    opt = brute_force.solve(inst).value
    assert milp.lp_relaxation_bound(inst) >= opt - 1e-6


def test_time_limit_returns_feasible_solution_flagged_timeout():
    inst = generate_instance(60, 100, 0)
    res = milp.solve(inst, time_limit=1)
    assert is_feasible(inst, res.x)
    assert res.status in ("optimal", "timeout")


def test_dual_bound_is_reported_and_valid_on_timeout():
    inst = generate_instance(60, 100, 1)
    res = milp.solve(inst, time_limit=1)
    assert is_feasible(inst, res.x)
    assert res.extra["dual_bound"] >= res.value - 1e-6