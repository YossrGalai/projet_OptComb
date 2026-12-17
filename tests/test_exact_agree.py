"""Les 3 méthodes exactes doivent donner le même optimum que la référence.

Les tests sont ignorés (skip) tant qu'une méthode n'est pas implémentée.
"""
import pytest

from qkp.instance import generate_instance
from qkp.registry import get_solver
from qkp.reference import brute_force

EXACT = ["milp", "branch_bound", "exact3"]


@pytest.mark.parametrize("method", EXACT)
@pytest.mark.parametrize("n,density,seed", [(10, 50, 0), (15, 75, 1), (18, 100, 2), (18, 25, 3)])
def test_exact_matches_reference(method, n, density, seed):
    inst = generate_instance(n, density, seed)
    try:
        res = get_solver(method)(inst, seed=0)
    except NotImplementedError:
        pytest.skip(f"{method} non implémentée")
    assert res.value == brute_force.solve(inst).value
