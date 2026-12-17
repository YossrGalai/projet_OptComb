"""Registre des méthodes : nom -> (module, stochastique ?, famille).

Pour ajouter une méthode : implémenter ``solve`` dans son module et la lister ici.
"""
from __future__ import annotations

from importlib import import_module
from typing import Callable

# nom : (module, stochastique, famille)
METHODS: dict[str, tuple[str, bool, str]] = {
    "milp":         ("qkp.exact.milp",          False, "exacte"),
    "branch_bound": ("qkp.exact.branch_bound",  False, "exacte"),
    "exact3":       ("qkp.exact.exact3",        False, "exacte"),
    "sa":           ("qkp.meta.sa",             True,  "meta"),
    "tabu":         ("qkp.meta.tabu",           True,  "meta"),
    "ga":           ("qkp.meta.ga",             True,  "meta"),
    # référence de validation (n <= 25), hors des 6 méthodes du rapport :
    "bruteforce":   ("qkp.reference.brute_force", False, "reference"),
}


def get_solver(name: str) -> Callable:
    return import_module(METHODS[name][0]).solve


def is_stochastic(name: str) -> bool:
    return METHODS[name][1]
