"""Compare la borne de racine du Branch and Bound à la relaxation linéaire de la PLNE.

    python scripts/plne_relaxation.py      # d'abord (produit results/plne_relaxation.csv)
    python scripts/bornes_racine.py

Écrit results/bornes_racine.csv et report/tables/bornes_racine.tex (moyennes par taille n).
Écart relatif d'une borne UB à l'optimum : 100 * (UB - opt) / opt.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # permet `python scripts/xxx.py` sans installation

import pandas as pd

from qkp.exact.branch_bound import root_upper_bound
from qkp.instance import Instance

ROOT = Path(__file__).resolve().parents[1]


def fr(x: float, nd: int = 1) -> str:
    """Nombre au format français pour LaTeX (virgule décimale)."""
    return f"{x:.{nd}f}".replace(".", "{,}")


def main() -> None:
    df = pd.read_csv(ROOT / "results" / "plne_relaxation.csv")
    df = df[df.status == "optimal"].copy()
    df["gap_racine_bb_pct"] = [
        100.0 * (root_upper_bound(Instance.load(ROOT / "instances" / f"{name}.json")) - opt) / opt
        for name, opt in zip(df.instance, df.opt)]
    df.to_csv(ROOT / "results" / "bornes_racine.csv", index=False)

    agg = (df.groupby("n").agg(nb=("instance", "count"), lp=("gap_relax_pct", "mean"),
                               bb=("gap_racine_bb_pct", "mean")).reset_index())
    lines = [r"\small", r"\begin{tabular}{rrrr}", r"\toprule",
             r"$n$ & Instances & Relaxation linéaire (\%) & Borne de racine du \BB\ (\%) \\", r"\midrule"]
    for r in agg.itertuples():
        lines.append(f"{r.n} & {r.nb} & {fr(r.lp)} & {fr(r.bb)} \\\\")
    lines += [r"\midrule",
              f"Toutes & {len(df)} & {fr(df.gap_relax_pct.mean())} & {fr(df.gap_racine_bb_pct.mean())} \\\\",
              r"\bottomrule", r"\end{tabular}"]
    out = ROOT / "report" / "tables" / "bornes_racine.tex"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(agg.round(1).to_string(index=False))
    print(f"\nborne B&B plus serrée que la relaxation linéaire sur "
          f"{int((df.gap_racine_bb_pct < df.gap_relax_pct).sum())} instances sur {len(df)}")
    print("Tableau :", out)


if __name__ == "__main__":
    main()