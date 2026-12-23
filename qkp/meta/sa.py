"""Métaheuristique 1 : recuit simulé.

Représentation : vecteur binaire x, toujours RÉALISABLE (les mouvements qui dépassent la capacité sont refusés).
Voisinage : inversion d'un objet (ajout / retrait) ou échange (un objet retiré, un objet ajouté).
Évaluation incrémentale (cf. rapport, prop. « gain marginal ») :
    inversion de k      : delta = (1 - 2 x_k) g_k
    échange (i sort, j entre) : delta = -g_i + g_j - p_ij
Acceptation de Metropolis : toujours si delta >= 0, sinon avec probabilité exp(delta / T).
Refroidissement géométrique de T0 à T0 * t_ratio sur ``max_iters`` itérations, par paliers de n mouvements.
T0 est calibrée automatiquement : probabilité ``p_accept0`` d'accepter un mouvement dégradant « moyen ».
Valeurs par défaut = configuration retenue par scripts/calibrate_sa.py (p_accept0=0.2, t_ratio=1e-2, p_swap=0.3,
max_iters = 2000 n).
"""
from __future__ import annotations

import math
import random
import time

import numpy as np

from ..evaluation import marginal_gains, objective, update_gains
from ..heuristics import greedy_solution
from ..instance import Instance
from ..result import Result, build_result


def _random_feasible(inst: Instance, rng: random.Random) -> np.ndarray:
    """Solution réalisable aléatoire : objets ajoutés dans un ordre aléatoire tant qu'ils rentrent."""
    x = np.zeros(inst.n, dtype=np.int64)
    load = 0
    order = list(range(inst.n))
    rng.shuffle(order)
    for k in order:
        if load + int(inst.weights[k]) <= inst.capacity:
            x[k] = 1
            load += int(inst.weights[k])
    return x


def solve(inst: Instance, seed: int = 0, time_limit: float | None = None,
          max_iters: int | None = None, p_accept0: float = 0.2, t_ratio: float = 1e-2,
          p_swap: float = 0.3, init: str = "greedy", **params) -> Result:
    t_start = time.perf_counter()
    rng = random.Random(seed)
    n, C = inst.n, int(inst.capacity)
    w = [int(v) for v in inst.weights]
    P = inst.profits
    if max_iters is None:
        max_iters = 2000 * n

    x = greedy_solution(inst) if init == "greedy" else _random_feasible(inst, rng)
    g = marginal_gains(inst, x)
    W = int(inst.weights @ x)
    f = objective(inst, x)
    best_f, best_x = f, x.copy()

    # --- ensembles « dans le sac » / « hors du sac » avec tirage uniforme en O(1) ---
    inside = [k for k in range(n) if x[k] == 1]
    outside = [k for k in range(n) if x[k] == 0]
    pos = [0] * n
    for idx, k in enumerate(inside):
        pos[k] = idx
    for idx, k in enumerate(outside):
        pos[k] = idx

    def move_to_inside(k):                      # k passe de outside à inside
        last = outside[-1]
        outside[pos[k]] = last
        pos[last] = pos[k]
        outside.pop()
        pos[k] = len(inside)
        inside.append(k)

    def move_to_outside(k):
        last = inside[-1]
        inside[pos[k]] = last
        pos[last] = pos[k]
        inside.pop()
        pos[k] = len(outside)
        outside.append(k)

    def draw_move():
        """Tire un mouvement réalisable : retourne (type, i, j, delta) ou None."""
        if inside and outside and rng.random() < p_swap:
            i, j = inside[rng.randrange(len(inside))], outside[rng.randrange(len(outside))]
            if W - w[i] + w[j] > C:
                return None
            return ("swap", i, j, int(-g[i] + g[j] - P[i, j]))
        k = rng.randrange(n)
        if x[k] == 0:
            return ("flip", k, -1, int(g[k])) if W + w[k] <= C else None
        return ("flip", k, -1, int(-g[k]))

    # --- température initiale : probabilité p_accept0 d'accepter un mouvement dégradant moyen ---
    neg = []
    for _ in range(400):
        mv = draw_move()
        if mv is not None and mv[3] < 0:
            neg.append(-mv[3])
    mean_neg = (sum(neg) / len(neg)) if neg else max(1.0, float(abs(g).mean()))
    T0 = -mean_neg / math.log(p_accept0)

    palier = n
    steps = max(1, max_iters // palier)
    alpha = t_ratio ** (1.0 / steps)
    T = T0

    accepted = 0
    history = []
    log_every = max(1, max_iters // 100)
    it = 0
    while it < max_iters:
        if (it % 1024) == 0 and time_limit is not None and time.perf_counter() - t_start > time_limit:
            break
        if it % log_every == 0:
            history.append((it, int(best_f)))
        if it > 0 and it % palier == 0:
            T *= alpha
        it += 1
        mv = draw_move()
        if mv is None:
            continue
        kind, i, j, delta = mv
        if delta < 0 and rng.random() >= math.exp(delta / T):
            continue
        # --- mouvement accepté ---
        accepted += 1
        if kind == "flip":
            if x[i] == 0:
                x[i] = 1; W += w[i]; move_to_inside(i); update_gains(inst, g, 1, i)
            else:
                x[i] = 0; W -= w[i]; move_to_outside(i); update_gains(inst, g, 0, i)
        else:
            x[i] = 0; W -= w[i]; move_to_outside(i); update_gains(inst, g, 0, i)
            x[j] = 1; W += w[j]; move_to_inside(j); update_gains(inst, g, 1, j)
        f += delta
        if f > best_f:
            best_f, best_x = f, x.copy()
    history.append((it, int(best_f)))

    return build_result("sa", inst, best_x, t_start, seed, status="heuristic",
                        iterations=it, accepted=accepted, T0=T0, f_tracked=int(best_f), history=history)