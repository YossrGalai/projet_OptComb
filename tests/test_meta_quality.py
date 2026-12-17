"""Les métaheuristiques doivent rendre des solutions faisables, proches de l'optimum sur petites instances."""
import pytest

from qkp.evaluation import is_feasible
from qkp.instance import generate_instance
from qkp.registry import get_solver
from qkp.reference import brute_force

META = ["sa", "tabu", "ga"]


@pytest.mark.parametrize("method", META)
@pytest.mark.parametrize("n,density,seed", [(15, 50, 0), (18, 100, 1)])
def test_meta_feasible_and_close(method, n, density, seed):
    inst = generate_instance(n, density, seed)
    try:
        res = get_solver(method)(inst, seed=0)
    except NotImplementedError:
        pytest.skip(f"{method} non implémentée")
    assert is_feasible(inst, res.x)
    opt = brute_force.solve(inst).value
    assert res.value >= 0.95 * opt
