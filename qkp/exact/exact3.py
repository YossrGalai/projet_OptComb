"""Méthode exacte 3 : Branch and Bound avec borne par décomposition lagrangienne.

Idée (cf. Billionnet & Soutif, 2004). Avec q_ij = p_ij (i != j) et x_i x_j = produit des deux copies :

    f(x) = sum_i [ p_i u_i + u_i * sum_{j>i} q_ij z^i_j ]       avec u_i = x_i  et  z^i_j = x_j.

On relâche les égalités z^i_j = x_j (multiplicateurs lambda_ij) et u_i = x_i (multiplicateurs mu_i).
Le problème se découple en
  * un bloc par objet i : choix de u_i in {0,1} et d'un vecteur z^i sous contrainte de capacité.
    Pour u_i fixé, c'est un sac à dos linéaire (résolu exactement par programmation dynamique) ;
  * un sac à dos global sur x, de profits mu_j + sum_{i<j} lambda_ij.
Pour TOUS multiplicateurs, la somme des optima est une borne supérieure L(lambda, mu) de l'optimum ;
on la minimise par sous-gradient. Elle sert de borne dans un arbre de recherche : x_j fixé à 0 ou 1
est pris en compte dans les blocs (les paires dont un objet est fixé n'ont plus de copie).
"""
from __future__ import annotations

import time

import numpy as np

from ..evaluation import marginal_gains, objective, update_gains
from ..heuristics import greedy_solution
from ..instance import Instance
from ..result import Result, build_result


def knapsack(profit: np.ndarray, weight: np.ndarray, cap: int):
    """Sac à dos 0-1 exact (programmation dynamique, profits réels). Retourne (valeur, masque des objets pris)."""
    m = profit.size
    z = np.zeros(m, dtype=bool)
    if m == 0 or cap <= 0:
        return 0.0, z
    pos = np.flatnonzero((profit > 0) & (weight <= cap))
    if pos.size == 0:
        return 0.0, z
    pw, pp = weight[pos], profit[pos]
    if pw.sum() <= cap:                       # tout rentre : pas de programmation dynamique
        z[pos] = True
        return float(pp.sum()), z
    f = np.zeros(cap + 1)
    take = np.zeros((pos.size, cap + 1), dtype=bool)
    for k in range(pos.size):
        wk = int(pw[k])
        cand = f[: cap + 1 - wk] + pp[k]
        better = cand > f[wk:]
        take[k, wk:] = better
        f[wk:] = np.where(better, cand, f[wk:])
    c = cap
    for k in range(pos.size - 1, -1, -1):
        if take[k, c]:
            z[pos[k]] = True
            c -= int(pw[k])
    return float(f[cap]), z


class _Model:
    """Données de l'instance préparées pour l'évaluation de la borne."""

    def __init__(self, inst: Instance):
        self.n = inst.n
        self.w = inst.weights.astype(np.int64)
        self.C = int(inst.capacity)
        P = inst.profits.astype(np.float64)
        self.p = np.diagonal(P).copy()
        self.Qup = np.triu(P, 1)                  # q_ij pour i < j : paire attribuée au bloc de plus petit indice

    def evaluate(self, state: np.ndarray, lam: np.ndarray, mu: np.ndarray):
        """Borne L(lam, mu) du nœud `state` (-1 libre, 0 fixé à 0, 1 fixé à 1) et sous-gradients.

        Retourne (L, x_global, glam, gmu, désaccord), x_global = solution du sac à dos global
        (objets fixés à 1 inclus), réalisable pour le QKP.
        """
        n, w, p, Qup = self.n, self.w, self.p, self.Qup
        S = np.flatnonzero(state == 1)
        free = np.flatnonzero(state == -1)
        act = np.flatnonzero(state != 0)                       # blocs : objets fixés à 1 ou libres
        R = self.C - int(w[S].sum())
        if R < 0:
            return -np.inf, None, None, None, None

        # sac à dos global sur les objets libres
        Lam = mu[free] + lam[np.ix_(act, free)].sum(axis=0)
        G, xg_free = knapsack(Lam, w[free], R)
        xg = np.zeros(n)
        xg[S] = 1.0
        xg[free[xg_free]] = 1.0

        Sq = Qup[:, S].sum(axis=1)                            # sum_{j in S, j>i} q_ij
        L = G
        glam = np.zeros((n, n))
        gmu = np.zeros(n)
        for i in act:
            cols = free[free > i]
            c_prof = Qup[i, cols] - lam[i, cols]
            if state[i] == 1:                                  # u_i = 1 imposé
                val, z = knapsack(c_prof, w[cols], R)
                L += p[i] + Sq[i] + val
                if cols.size:
                    glam[i, cols] = xg[cols] - z
                continue
            v0, z0 = knapsack(-lam[i, cols], w[cols], R)       # u_i = 0
            if w[i] <= R:
                v1, z1 = knapsack(c_prof, w[cols], R - int(w[i]))
                v1 += p[i] - mu[i] + Sq[i]
            else:
                v1, z1 = -np.inf, None
            if v1 > v0:
                L += v1
                z, u = z1, 1.0
            else:
                L += v0
                z, u = z0, 0.0
            if cols.size:
                glam[i, cols] = xg[cols] - z
            gmu[i] = xg[i] - u
        D = np.abs(glam).sum(axis=0) + np.abs(gmu)
        return L, xg, glam, gmu, D


def _complete(inst: Instance, x: np.ndarray) -> np.ndarray:
    """Complète une solution réalisable par ajout glouton d'objets de gain positif."""
    x = np.rint(x).astype(np.int64)
    w, C = inst.weights, int(inst.capacity)
    g = marginal_gains(inst, x)
    load = int(w @ x)
    while True:
        cand = (x == 0) & (w <= C - load) & (g > 0)
        if not cand.any():
            return x
        k = int(np.argmax(np.where(cand, g / w, -1.0)))
        x[k] = 1
        load += int(w[k])
        update_gains(inst, g, 1, k)


def solve(inst: Instance, seed: int = 0, time_limit: float | None = None,
          root_iters: int = 800, node_iters: int = 3, max_nodes: int | None = None,
          **params) -> Result:
    t0 = time.perf_counter()
    n = inst.n
    model = _Model(inst)

    best_x = greedy_solution(inst)
    best_val = objective(inst, best_x)

    stack = [(np.full(n, -1, dtype=np.int8), np.zeros((n, n)), np.zeros(n), True)]
    nodes = evals = 0
    root_bound, timed_out = None, False

    while stack:
        state, lam, mu, is_root = stack.pop()
        if max_nodes is not None and nodes >= max_nodes:
            timed_out = True
            break
        nodes += 1
        if time_limit is not None and time.perf_counter() - t0 > time_limit:
            timed_out = True
            break
        R = model.C - int(model.w[state == 1].sum())
        state = state.copy()
        state[(state == -1) & (model.w > R)] = 0               # objets libres qui ne rentrent plus

        theta, stall = (1.0 if is_root else 0.25), 0       # pas plus petit dans un nœud : multiplicateurs déjà réchauffés
        patience = 20 if is_root else 5
        best_L, best_lam, best_mu, best_D, best_xg = np.inf, lam, mu, None, None
        pruned = False
        for _ in range(root_iters if is_root else node_iters):
            L, xg, glam, gmu, D = model.evaluate(state, lam, mu)
            evals += 1
            if L == -np.inf:                                    # nœud infaisable
                pruned = True
                break
            cand = _complete(inst, xg)
            v = objective(inst, cand)
            if v > best_val:
                best_val, best_x = v, cand
            if L < best_L - 1e-9:
                best_L, best_lam, best_mu, best_D, best_xg = L, lam, mu, D, xg
                stall = 0
            else:
                stall += 1
                if stall >= patience:
                    theta, stall = theta / 2, 0
            if best_L < best_val + 1 - 1e-7:                    # profits entiers : élagage
                pruned = True
                break
            g2 = float((glam ** 2).sum() + (gmu ** 2).sum())
            if g2 == 0.0:                                       # copies cohérentes : xg est optimal pour le nœud
                pruned = True
                break
            step = theta * (L - (best_val + 0.5)) / g2
            lam, mu = lam - step * glam, mu - step * gmu
            if time_limit is not None and time.perf_counter() - t0 > time_limit:
                break
        if is_root:
            root_bound = best_L
        if pruned or best_D is None:
            continue

        free = np.flatnonzero(state == -1)
        if free.size == 0:
            continue
        j = int(free[np.argmax(best_D[free])])                  # objet dont les copies sont les plus incohérentes
        first = int(round(best_xg[j]))
        for val in (1 - first, first):                          # la valeur « suggérée » est explorée en premier
            child = state.copy()
            child[j] = val
            stack.append((child, best_lam, best_mu, False))

    status = "timeout" if (timed_out or stack) else "optimal"
    return build_result("exact3", inst, best_x, t0, seed, status=status,
                        nodes=nodes, evaluations=evals,
                        root_bound=float(root_bound if root_bound is not None else best_val))