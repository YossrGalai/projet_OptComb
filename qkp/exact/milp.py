"""Méthode exacte 1 : PLNE linéarisée résolue par un solveur (HiGHS, via highspy).

Modèle (cf. rapport, section « Linéarisation ») :
    max  sum_i p_i x_i + sum_{i<j} p_ij y_ij
    s.c. sum_i w_i x_i <= C
         y_ij <= x_i,  y_ij <= x_j          (utiles si p_ij > 0)
         y_ij >= x_i + x_j - 1              (utile si p_ij < 0)
         x_i in {0,1},  y_ij in [0,1]       (y_ij est entier dès que x l'est)

Choix d'implémentation :
  * HiGHS s'exécute dans le processus Python (pas de sous-processus externe) ;
  * y_ij n'est créée que pour les paires avec p_ij != 0 (instances peu denses) ;
  * par défaut, on n'écrit pour chaque paire que les contraintes utiles à l'optimum
    (selon le signe de p_ij) ; ``full_linking=True`` écrit les trois familles pour toutes
    les paires, comme dans le rapport (modèle équivalent, plus gros) ;
  * départ à chaud (``warm_start``) : solution gloutonne fournie comme solution initiale ;
  * en cas d'arrêt sur limite de temps, la meilleure borne supérieure et le gap sont enregistrés ;
  * ``seed`` est transmis au solveur (``random_seed``).
"""
from __future__ import annotations

import time

import highspy
import numpy as np

from ..evaluation import marginal_gains, update_gains
from ..instance import Instance
from ..result import Result, build_result

INF = highspy.kHighsInf


def greedy_solution(inst: Instance) -> np.ndarray:
    """Glouton : ajoute à chaque étape l'objet réalisable de meilleur rapport g_k(x)/w_k (gain > 0)."""
    n, w, C = inst.n, inst.weights, inst.capacity
    x = np.zeros(n, dtype=np.int64)
    g = marginal_gains(inst, x)
    load = 0
    while True:
        best, best_ratio = -1, 0.0
        for k in range(n):
            if x[k] == 0 and load + w[k] <= C and g[k] > 0:
                r = g[k] / w[k]
                if r > best_ratio:
                    best, best_ratio = k, r
        if best < 0:
            return x
        x[best] = 1
        load += int(w[best])
        update_gains(inst, g, 1, best)


def build_model(inst: Instance, relax: bool = False, full_linking: bool = False):
    """Construit le modèle HiGHS. Colonnes : x_0..x_{n-1}, puis les y_ij (ordre de ``pairs``).

    ``relax=True`` : x continues dans [0,1] (relaxation linéaire).
    Retourne (lp, pairs, n_rows).
    """
    n, P, w = inst.n, inst.profits, inst.weights
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n) if P[i, j] != 0]
    n_cols = n + len(pairs)

    cost = np.array([float(P[i, i]) for i in range(n)] + [float(P[i, j]) for i, j in pairs])

    rows = []   # (borne inf, borne sup, {colonne: coefficient})
    rows.append((-INF, float(inst.capacity), {i: float(w[i]) for i in range(n)}))
    for k, (i, j) in enumerate(pairs):
        col = n + k
        if full_linking or P[i, j] > 0:
            rows.append((-INF, 0.0, {col: 1.0, i: -1.0}))       # y - x_i <= 0
            rows.append((-INF, 0.0, {col: 1.0, j: -1.0}))       # y - x_j <= 0
        if full_linking or P[i, j] < 0:
            rows.append((-1.0, INF, {col: 1.0, i: -1.0, j: -1.0}))   # y - x_i - x_j >= -1

    start, index, value = [0], [], []
    for _, _, coef in rows:
        for c, v in coef.items():
            index.append(c)
            value.append(v)
        start.append(len(index))

    lp = highspy.HighsLp()
    lp.num_col_ = n_cols
    lp.num_row_ = len(rows)
    lp.col_cost_ = cost
    lp.col_lower_ = np.zeros(n_cols)
    lp.col_upper_ = np.ones(n_cols)
    lp.row_lower_ = np.array([r[0] for r in rows])
    lp.row_upper_ = np.array([r[1] for r in rows])
    lp.a_matrix_.format_ = highspy.MatrixFormat.kRowwise
    lp.a_matrix_.start_ = np.array(start, dtype=np.int32)
    lp.a_matrix_.index_ = np.array(index, dtype=np.int32)
    lp.a_matrix_.value_ = np.array(value)
    lp.sense_ = highspy.ObjSense.kMaximize
    if not relax:
        lp.integrality_ = [highspy.HighsVarType.kInteger] * n + [highspy.HighsVarType.kContinuous] * len(pairs)
    return lp, pairs, len(rows)


def _new_solver(time_limit, gap_rel, threads, seed) -> "highspy.Highs":
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("threads", int(threads))
    h.setOptionValue("mip_rel_gap", float(gap_rel))
    h.setOptionValue("mip_abs_gap", 1e-9)
    h.setOptionValue("random_seed", int(seed))
    if time_limit is not None:
        h.setOptionValue("time_limit", float(time_limit))
    return h


def lp_relaxation_bound(inst: Instance, full_linking: bool = False) -> float:
    """Valeur de la relaxation linéaire (borne supérieure) du modèle linéarisé."""
    lp, _, _ = build_model(inst, relax=True, full_linking=full_linking)
    h = _new_solver(None, 0.0, 1, 0)
    h.passModel(lp)
    h.run()
    return float(h.getInfo().objective_function_value)


def solve(inst: Instance, seed: int = 0, time_limit: float | None = None,
          gap_rel: float = 0.0, threads: int = 1, warm_start: bool = True,
          full_linking: bool = False, **params) -> Result:
    t0 = time.perf_counter()
    lp, pairs, n_rows = build_model(inst, relax=False, full_linking=full_linking)
    n = inst.n

    h = _new_solver(time_limit, gap_rel, threads, seed)
    h.passModel(lp)
    if warm_start:
        x0 = greedy_solution(inst)
        start = highspy.HighsSolution()
        start.col_value = [float(v) for v in x0] + [float(x0[i] * x0[j]) for i, j in pairs]
        h.setSolution(start)
    t_build = time.perf_counter() - t0

    h.run()
    t_solve = time.perf_counter() - t0 - t_build

    info = h.getInfo()
    model_status = h.getModelStatus()
    proven = model_status == highspy.HighsModelStatus.kOptimal
    status = "optimal" if proven else "timeout"

    if info.primal_solution_status == 2:            # une solution réalisable existe
        col = np.array(h.getSolution().col_value)
        xs = np.rint(col[:n]).astype(np.int64)
    else:                                           # aucune solution trouvée dans le temps imparti
        xs = greedy_solution(inst)
        status = "timeout"

    return build_result("milp", inst, xs, t0, seed, status=status,
                        build_time_s=t_build, solve_time_s=t_solve,
                        n_x=n, n_y=len(pairs), n_constraints=n_rows,
                        dual_bound=float(info.mip_dual_bound), mip_gap=float(info.mip_gap),
                        nodes=int(info.mip_node_count),
                        model_status=h.modelStatusToString(model_status))