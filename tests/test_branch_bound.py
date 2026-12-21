"""Tests spécifiques au Branch and Bound (méthode exacte 2)."""
import pytest
from helpers import mixed_sign_instance

from qkp.evaluation import is_feasible
from qkp.exact import branch_bound
from qkp.instance import generate_instance
from qkp.reference import brute_force


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("density", [25, 50, 100])
def test_bb_matches_bruteforce(seed, density):
    inst = generate_instance(14, density, seed)
    res = branch_bound.solve(inst)
    assert res.status == "optimal" and is_feasible(inst, res.x)
    assert res.value == brute_force.solve(inst).value


@pytest.mark.parametrize("seed", range(12))
def test_bb_handles_negative_interactions(seed):
    inst = mixed_sign_instance(13, seed)
    res = branch_bound.solve(inst)
    assert res.value == brute_force.solve(inst).value


def test_root_bound_is_valid_upper_bound():
    for seed in range(8):
        inst = generate_instance(15, 75, seed)
        res = branch_bound.solve(inst)
        assert res.extra["root_bound"] >= res.value - 1e-6


def test_time_limit_flags_timeout_and_keeps_feasible_solution():
    inst = generate_instance(60, 100, 1)
    res = branch_bound.solve(inst, time_limit=0.2)
    assert is_feasible(inst, res.x)
    assert res.status in ("optimal", "timeout")