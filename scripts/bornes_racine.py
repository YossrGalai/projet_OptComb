"""Compare les bornes de racine des trois méthodes exactes à l'optimum.

    python scripts/plne_relaxation.py      # d'abord (produit results/plne_relaxation.csv)
    python scripts/bornes_racine.py

Bornes comparées (écart relatif à l'optimum : 100 * (UB - opt) / opt) :
  * relaxation linéaire de la PLNE (méthode 1) ;
  * borne par gains optimistes du Branch and Bound (méthode 2) ;
  * borne lagrangienne après optimisation des multiplicateurs à la racine (méthode 3).
Écrit results/bornes_racine.csv et report/tables/bornes_racine.tex (moyennes par taille n).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # permet `python scripts/xxx.py` sans installation

import pandas as pd

from qkp.exact import exact3
from qkp.exact.branch_bound import root_upper_bound
from qkp.instance import Instance

ROOT = Path(__file__).resolve().parents[1]


def fr(x: float, nd: int = 1) -> str:
    """Nombre au format français pour LaTeX (virgule décimale)."""
    return f"{x:.{nd}f}".replace(".", "{,}")


def main() -> None:
    df = pd.read_csv(ROOT / "results" / "plne_relaxation.csv")
    df = df[df.status == "optimal"].copy()
    bb, lag, t_lag = [], [], []
    for name, opt in zip(df.instance, df.opt):
        inst = Instance.load(ROOT / "instances" / f"{name}.json")
        bb.append(100.0 * (root_upper_bound(inst) - opt) / opt)
        r = exact3.solve(inst, max_nodes=1)                 # racine seule : optimisation des multiplicateurs
        lag.append(100.0 * (r.extra["root_bound"] - opt) / opt)
        t_lag.append(r.time_s)
        print(f"{name:18s} LP={df.gap_relax_pct[df.instance == name].iloc[0]:6.2f}%  "
              f"B&B={bb[-1]:6.2f}%  lagrangien={lag[-1]:6.2f}%", flush=True)
    df["gap_racine_bb_pct"], df["gap_racine_lag_pct"], df["time_racine_lag_s"] = bb, lag, t_lag
    df.to_csv(ROOT / "results" / "bornes_racine.csv", index=False)

    agg = (df.groupby("n").agg(nb=("instance", "count"), lp=("gap_relax_pct", "mean"),
                               bb=("gap_racine_bb_pct", "mean"), lag=("gap_racine_lag_pct", "mean"))
             .reset_index())
    lines = [r"\small", r"\begin{tabular}{rrrrr}", r"\toprule",
             r"$n$ & Instances & Relaxation linéaire (\%) & \BB\ (\%) & Lagrangien (\%) \\", r"\midrule"]
    for r in agg.itertuples():
        lines.append(f"{r.n} & {r.nb} & {fr(r.lp)} & {fr(r.bb)} & {fr(r.lag)} \\\\")
    lines += [r"\midrule",
              f"Toutes & {len(df)} & {fr(df.gap_relax_pct.mean())} & {fr(df.gap_racine_bb_pct.mean())} "
              f"& {fr(df.gap_racine_lag_pct.mean())} \\\\",
              r"\bottomrule", r"\end{tabular}"]
    out = ROOT / "report" / "tables" / "bornes_racine.tex"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print()
    print(agg.round(1).to_string(index=False))
    print(f"\nlagrangien plus serrée que la relaxation linéaire sur "
          f"{int((df.gap_racine_lag_pct < df.gap_relax_pct).sum())} instances sur {len(df)}")
    print(f"lagrangien plus serrée que la borne du B&B sur "
          f"{int((df.gap_racine_lag_pct < df.gap_racine_bb_pct).sum())} instances sur {len(df)}")
    print("Tableau :", out)


if __name__ == "__main__":
    main()