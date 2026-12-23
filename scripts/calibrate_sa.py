"""Calibration du recuit simulé, en trois étapes sur des instances DISTINCTES des instances de test.

    python scripts/calibrate_sa.py --stage 1     # grille p_accept0 x t_ratio (p_swap et budget par défaut)
    python scripts/calibrate_sa.py --stage 2     # influence de p_swap (meilleur couple de l'étape 1)
    python scripts/calibrate_sa.py --stage 3     # influence du budget d'itérations
    python scripts/calibrate_sa.py --report      # tableaux LaTeX + configuration retenue

Instances de calibration : graine de base 777 (les instances de test utilisent 2026), n in {50,100,200}.
Référence par instance : meilleure valeur connue = max(PLNE avec limite de temps, toutes les exécutions SA).
Écart d'une exécution : 100 * (meilleure valeur connue - valeur) / meilleure valeur connue.
Résultats bruts : results/calibration_sa.csv (une ligne par exécution).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # permet `python scripts/xxx.py` sans installation

import argparse
import json

import pandas as pd

from qkp.exact import milp
from qkp.instance import generate_instance
from qkp.meta import sa

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results" / "calibration_sa.csv"
REF = ROOT / "results" / "calibration_reference.csv"
SIZES_DENS = [(50, 25), (50, 100), (100, 25), (100, 50), (100, 100), (200, 25), (200, 50), (200, 100)]
P_ACCEPT0 = [0.2, 0.5, 0.8]
T_RATIO = [1e-2, 1e-3, 1e-4]
P_SWAP = [0.0, 0.3, 0.6]
BUDGETS = [500, 2000, 8000]            # nombre d'itérations = facteur x n
DEFAULT = {"p_accept0": 0.5, "t_ratio": 1e-3, "p_swap": 0.3, "iters_factor": 2000}


def fr(x: float, nd: int = 2) -> str:
    return f"{x:.{nd}f}".replace(".", "{,}")


def instances():
    return [generate_instance(n, d, 777 + 1000 * n + 10 * d, name=f"cal_n{n}_d{d}") for n, d in SIZES_DENS]


def ensure_reference(ref_time: float) -> pd.DataFrame:
    if REF.exists():
        return pd.read_csv(REF)
    rows = []
    for inst in instances():
        r = milp.solve(inst, time_limit=ref_time)
        rows.append({"instance": inst.name, "plne": r.value, "plne_status": r.status})
        print(f"référence {inst.name}: {r.value} ({r.status})", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(REF, index=False)
    return df


def run_config(stage: int, cfg: dict, runs: int) -> None:
    rows = []
    for inst in instances():
        for s in range(runs):
            res = sa.solve(inst, seed=s, p_accept0=cfg["p_accept0"], t_ratio=cfg["t_ratio"],
                           p_swap=cfg["p_swap"], max_iters=cfg["iters_factor"] * inst.n)
            rows.append({"stage": stage, **cfg, "instance": inst.name, "run": s,
                         "value": res.value, "time_s": res.time_s})
    df = pd.DataFrame(rows)
    df.to_csv(RAW, mode="a", header=not RAW.exists(), index=False)
    print(f"  stage {stage} {cfg} -> ok", flush=True)


def load_with_gaps() -> pd.DataFrame:
    df = pd.read_csv(RAW)
    ref = pd.read_csv(REF).set_index("instance")["plne"]
    best = df.groupby("instance")["value"].max().combine(ref, max)
    df["best_known"] = df.instance.map(best)
    df["gap"] = 100.0 * (df.best_known - df.value) / df.best_known
    return df


def mean_gap(df: pd.DataFrame) -> float:
    """Écart moyen : moyenne par instance (sur les runs), puis moyenne sur les instances (poids égaux)."""
    return df.groupby("instance").gap.mean().mean()


def select(df: pd.DataFrame, **cfg) -> pd.DataFrame:
    m = pd.Series(True, index=df.index)
    for k, v in cfg.items():
        m &= (df[k] - v).abs() < 1e-12
    return df[m]


def best_of(df: pd.DataFrame, keys: list[str]) -> dict:
    scores = {tuple(g[k].iloc[0] for k in keys): mean_gap(g) for _, g in df.groupby(keys)}
    best = min(scores, key=scores.get)
    return dict(zip(keys, best))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--stage", type=int, choices=[1, 2, 3])
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--ref-time", type=float, default=15.0)
    args = ap.parse_args()
    RAW.parent.mkdir(exist_ok=True)

    if args.stage:
        ensure_reference(args.ref_time)
    if args.stage == 1:
        for p0 in P_ACCEPT0:
            for tr in T_RATIO:
                run_config(1, {**DEFAULT, "p_accept0": p0, "t_ratio": tr}, args.runs)
    elif args.stage == 2:
        b = best_of(load_with_gaps().query("stage == 1"), ["p_accept0", "t_ratio"])
        print("meilleur couple (étape 1) :", b)
        for ps in P_SWAP:
            if abs(ps - DEFAULT["p_swap"]) > 1e-12:         # p_swap=0.3 déjà mesuré à l'étape 1
                run_config(2, {**DEFAULT, **b, "p_swap": ps}, args.runs)
    elif args.stage == 3:
        df = load_with_gaps()
        b = best_of(df.query("stage <= 2"), ["p_accept0", "t_ratio", "p_swap"])
        print("meilleure configuration (étapes 1-2) :", b)
        for bf in BUDGETS:
            if bf != DEFAULT["iters_factor"]:
                run_config(3, {**DEFAULT, **b, "iters_factor": bf}, args.runs)
    elif args.report:
        report()
    else:
        ap.print_help()


def report() -> None:
    df = load_with_gaps()
    out = ROOT / "report" / "tables"
    out.mkdir(parents=True, exist_ok=True)

    # étape 1 : grille température initiale x refroidissement
    d1 = df.query("stage == 1")
    best1 = best_of(d1, ["p_accept0", "t_ratio"])
    lines = [r"\begin{tabular}{rrrr}", r"\toprule",
             r"$p_0$ \textbackslash\ $\rho$ & $10^{-2}$ & $10^{-3}$ & $10^{-4}$ \\", r"\midrule"]
    for p0 in P_ACCEPT0:
        cells = []
        for tr in T_RATIO:
            v = mean_gap(select(d1, p_accept0=p0, t_ratio=tr))
            c = fr(v)
            if abs(p0 - best1["p_accept0"]) < 1e-12 and abs(tr - best1["t_ratio"]) < 1e-12:
                c = r"\textbf{" + c + "}"
            cells.append(c)
        lines.append(f"{fr(p0, 1)} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (out / "sa_calib_grille.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # étape 2 : p_swap
    d12 = df.query("stage <= 2")
    d2 = select(select(d12, p_accept0=best1["p_accept0"]), t_ratio=best1["t_ratio"])
    lines = [r"\begin{tabular}{rr}", r"\toprule", r"$p_{\mathrm{swap}}$ & Écart moyen (\%) \\", r"\midrule"]
    scores2 = {}
    for ps in P_SWAP:
        v = mean_gap(select(d2, p_swap=ps))
        scores2[ps] = v
        lines.append(f"{fr(ps, 1)} & {fr(v)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (out / "sa_calib_swap.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    best_ps = min(scores2, key=scores2.get)

    # étape 3 : budget
    d3 = df.query("stage >= 2 or (stage == 1)")
    d3 = select(select(select(d3, p_accept0=best1["p_accept0"]), t_ratio=best1["t_ratio"]), p_swap=best_ps)
    lines = [r"\begin{tabular}{rrr}", r"\toprule", r"Itérations ($\times n$) & Écart moyen (\%) & Temps moyen (s) \\", r"\midrule"]
    for bf in BUDGETS:
        g = select(d3, iters_factor=bf)
        if len(g):
            lines.append(f"{bf} & {fr(mean_gap(g))} & {fr(g.time_s.mean())} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (out / "sa_calib_budget.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    retained = {"p_accept0": best1["p_accept0"], "t_ratio": best1["t_ratio"], "p_swap": best_ps,
                "iters_factor": DEFAULT["iters_factor"]}
    (ROOT / "results" / "sa_params.json").write_text(json.dumps(retained, indent=2), encoding="utf-8")
    print("Configuration retenue :", retained)
    print("Tableaux écrits dans", out)


if __name__ == "__main__":
    main()