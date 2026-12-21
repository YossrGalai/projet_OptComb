"""Méthode exacte 2 : Branch and Bound (séparation et évaluation) avec borne « gain optimiste ».

Arbre binaire : à la profondeur k on décide de prendre ou non l'objet k (objets triés une fois pour toutes).
Pour un nœud (S = objets déjà pris, F = objets non encore décidés) :

    g_t(S) = p_t + sum_{j in S} p_tj                  (gain exact de t par rapport à S)
    h_t(F) = 1/2 * sum_{t' in F, t' != t} max(p_tt',0)  (part optimiste des interactions entre libres)
    u_t    = g_t(S) + h_t(F)

Pour toute complétion T de S (T inclus dans F, poids <= capacité résiduelle) :
    f(S u T) <= f(S) + sum_{t in T} u_t
et la borne supérieure est f(S) + (valeur du sac à dos *fractionnaire* sur les u_t > 0).
Elle est valide quel que soit le signe des p_ij.

Mise à jour incrémentale : g (+ colonne k si k est pris) et h (- moitié de la colonne k+ quand k quitte F), en O(n).
"""
from __future__ import annotations

import time

import numpy as np

from ..heuristics import greedy_solution
from ..instance import Instance
from ..evaluation import objective
from ..result import Result, build_result


def _fractional_bound(u: np.ndarray, w: np.ndarray, resid: int) -> float:
    """Valeur du sac à dos fractionnaire (borne de Dantzig) sur les objets de gain u > 0 et de poids <= resid."""
    keep = (u > 0) & (w <= resid)
    if not keep.any():
        return 0.0
    uu, ww = u[keep], w[keep].astype(np.float64)
    order = np.argsort(-uu / ww, kind="stable")
    uu, ww = uu[order], ww[order]
    cw = np.cumsum(ww)
    if cw[-1] <= resid:
        return float(uu.sum())
    idx = int(np.searchsorted(cw, resid, side="right"))      # nombre d'objets entièrement pris
    base = float(uu[:idx].sum())
    used = float(cw[idx - 1]) if idx > 0 else 0.0
    return base + float(uu[idx]) * (resid - used) / float(ww[idx])


def _prepare(inst: Instance):
    """Permute les objets (rapport optimiste initial décroissant) et prépare les tableaux de travail."""
    P0 = inst.profits
    Ppos0 = np.maximum(P0, 0).astype(np.float64)
    np.fill_diagonal(Ppos0, 0.0)
    score = (np.diagonal(P0) + 0.5 * Ppos0.sum(axis=1)) / inst.weights
    order = np.argsort(-score, kind="stable")
    P = P0[np.ix_(order, order)].astype(np.int64)
    Ppos = Ppos0[np.ix_(order, order)]
    w = inst.weights[order].astype(np.int64)
    minw = np.minimum.accumulate(w[::-1])[::-1]                # minw[k] = min(w[k:])
    g0 = np.diagonal(P).astype(np.int64).copy()
    h0 = 0.5 * Ppos.sum(axis=1)
    return order, P, Ppos, w, minw, g0, h0


def root_upper_bound(inst: Instance) -> float:
    """Borne supérieure calculée à la racine de l'arbre (nœud sans aucune décision)."""
    _, _, _, w, _, g0, h0 = _prepare(inst)
    return float(_fractional_bound(g0 + h0, w, int(inst.capacity)))


def solve(inst: Instance, seed: int = 0, time_limit: float | None = None, **params) -> Result:
    t0 = time.perf_counter()
    n, C = inst.n, int(inst.capacity)
    order, P, Ppos, w, minw, g0, h0 = _prepare(inst)

    # --- solution initiale (glouton) ---
    x0 = greedy_solution(inst)
    best_val = objective(inst, x0)
    best_set = tuple(int(i) for i in np.flatnonzero(x0[order]))   # indices dans l'ordre permuté

    stack = [(0, 0, 0, g0, h0, ())]       # (k, valeur V, poids W, g, h, objets pris)
    nodes, root_bound, timed_out = 0, None, False

    while stack:
        k, V, W, g, h, taken = stack.pop()
        nodes += 1
        if (nodes & 255) == 0 and time_limit is not None and time.perf_counter() - t0 > time_limit:
            timed_out = True
            break
        if V > best_val:                                   # S seul est une solution réalisable
            best_val, best_set = V, taken
        resid = C - W
        if k == n or minw[k] > resid:                      # plus aucun objet libre ne rentre
            continue
        ub = V + _fractional_bound(g[k:] + h[k:], w[k:], resid)
        if root_bound is None:
            root_bound = ub
        if ub < best_val + 1 - 1e-7:                       # profits entiers : f entier
            continue
        h2 = h - 0.5 * Ppos[k]                             # k quitte l'ensemble des objets libres
        stack.append((k + 1, V, W, g, h2, taken))          # branche « ne pas prendre k »  (explorée en second)
        if W + w[k] <= C:                                  # branche « prendre k »          (explorée en premier)
            stack.append((k + 1, V + int(g[k]), W + int(w[k]), g + P[k], h2, taken + (k,)))

    xs = np.zeros(n, dtype=np.int64)
    for k in best_set:
        xs[order[k]] = 1
    return build_result("branch_bound", inst, xs, t0, seed,
                        status="timeout" if timed_out else "optimal",
                        nodes=nodes, root_bound=float(root_bound if root_bound is not None else best_val))