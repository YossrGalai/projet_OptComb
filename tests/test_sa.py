"""Tests du recuit simulé."""
import pytest
from helpers import mixed_sign_instance

from qkp.evaluation import is_feasible
from qkp.instance import generate_instance
from qkp.meta import sa
from qkp.reference import brute_force


@pytest.mark.parametrize("init", ["greedy", "random"])
def test_sa_is_feasible_and_tracks_objective_exactly(init):
    """La valeur suivie incrémentalement doit coïncider avec la valeur recalculée (deltas corrects)."""
    for seed in range(4):
        inst = generate_instance(40, [25, 100][seed % 2], seed)
        res = sa.solve(inst, seed=seed, init=init, max_iters=20000)
        assert is_feasible(inst, res.x)
        assert res.extra["f_tracked"] == res.value


def test_sa_tracks_objective_with_negative_interactions():
    for seed in range(4):
        inst = mixed_sign_instance(25, seed)
        res = sa.solve(inst, seed=seed, max_iters=20000)
        assert is_feasible(inst, res.x) and res.extra["f_tracked"] == res.value


def test_sa_is_reproducible_for_a_fixed_seed():
    inst = generate_instance(30, 50, 1)
    a, b = sa.solve(inst, seed=5, max_iters=5000), sa.solve(inst, seed=5, max_iters=5000)
    assert a.value == b.value and (a.x == b.x).all()


@pytest.mark.parametrize("seed", range(4))
def test_sa_finds_near_optimal_solutions_on_small_instances(seed):
    inst = generate_instance(16, [25, 50, 75, 100][seed], seed)
    best = max(sa.solve(inst, seed=s).value for s in range(3))
    assert best >= 0.97 * brute_force.solve(inst).value


def test_sa_respects_time_limit():
    inst = generate_instance(100, 100, 0)
    res = sa.solve(inst, time_limit=0.3, max_iters=10**9)
    assert res.time_s < 2.0 and is_feasible(inst, res.x)