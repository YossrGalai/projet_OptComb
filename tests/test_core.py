import numpy as np
import pytest

from qkp.evaluation import (delta_flip, is_feasible, marginal_gains, objective,
                            update_gains)
from qkp.instance import Instance, generate_instance
from qkp.reference import brute_force


def naive_objective(inst, x):
    n = inst.n
    v = sum(inst.profits[i, i] * x[i] for i in range(n))
    v += sum(inst.profits[i, j] * x[i] * x[j] for i in range(n) for j in range(i + 1, n))
    return int(v)


def test_generation_is_reproducible():
    a = generate_instance(30, 50, seed=1)
    b = generate_instance(30, 50, seed=1)
    assert np.array_equal(a.profits, b.profits) and a.capacity == b.capacity


def test_instance_roundtrip(tmp_path):
    a = generate_instance(15, 75, seed=3)
    a.save(tmp_path / "i.json")
    b = Instance.load(tmp_path / "i.json")
    assert np.array_equal(a.profits, b.profits) and np.array_equal(a.weights, b.weights)
    assert a.capacity == b.capacity


@pytest.mark.parametrize("seed", range(5))
def test_objective_matches_naive(seed):
    inst = generate_instance(12, 60, seed)
    x = np.random.default_rng(seed).integers(0, 2, 12)
    assert objective(inst, x) == naive_objective(inst, x)


@pytest.mark.parametrize("seed", range(5))
def test_incremental_gains(seed):
    inst = generate_instance(15, 70, seed)
    rng = np.random.default_rng(seed)
    x = rng.integers(0, 2, inst.n)
    g = marginal_gains(inst, x)
    for _ in range(30):
        k = int(rng.integers(inst.n))
        before = objective(inst, x)
        d = delta_flip(x, g, k)
        x[k] = 1 - x[k]
        update_gains(inst, g, int(x[k]), k)
        assert objective(inst, x) - before == d
        assert np.array_equal(g, marginal_gains(inst, x))


@pytest.mark.parametrize("seed", range(3))
def test_bruteforce_is_feasible_and_optimal(seed):
    inst = generate_instance(10, 60, seed)
    res = brute_force.solve(inst)
    assert is_feasible(inst, res.x) and res.value == objective(inst, res.x)
    # comparaison avec l'énumération totale 2^n
    best = 0
    for mask in range(1 << inst.n):
        x = np.array([(mask >> i) & 1 for i in range(inst.n)])
        if is_feasible(inst, x):
            best = max(best, objective(inst, x))
    assert res.value == best
