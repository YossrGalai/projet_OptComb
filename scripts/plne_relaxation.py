"""Qualité de la relaxation linéaire de la PLNE : écart relatif à l'optimum.

    python scripts/plne_relaxation.py                      # instances/*.json avec n <= 50
    python scripts/plne_relaxation.py --max-n 50 --time-limit 600

Pour chaque instance : optimum (PLNE), valeur de la relaxation linéaire et écart
    gap_relaxation = 100 * (LP - opt) / opt.
Écrit results/plne_relaxation.csv et le tableau LaTeX report/tables/plne_relaxation.tex
(agrégé par taille n et densité), inclus par la section 3.1 du rapport.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # permet `python scripts/xxx.py` sans installation

import argparse
import glob

import pandas as pd

from qkp.exact import milp
from qkp.instance import Instance

ROOT = Path(__file__).resolve().parents[1]


def fr(x: float, nd: int = 1) -> str:
    """Nombre au format français pour LaTeX (virgule décimale)."""
    return f"{x:.{nd}f}".replace(".", "{,}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--instances", default=str(ROOT / "instances" / "*.json"))
    ap.add_argument("--max-n", type=int, default=50)
    ap.add_argument("--time-limit", type=float, default=600.0)
    args = ap.parse_args()

    rows = []
    for path in sorted(glob.glob(args.instances)):
        inst = Instance.load(path)
        if inst.n > args.max_n:
            continue
        res = milp.solve(inst, time_limit=args.time_limit)
        lp = milp.lp_relaxation_bound(inst)
        rows.append({"instance": inst.name, "n": inst.n, "density": inst.density,
                     "opt": res.value, "status": res.status, "lp_bound": lp,
                     "gap_relax_pct": 100.0 * (lp - res.value) / res.value,
                     "time_s": res.time_s})
        print(f"{inst.name:20s} opt={res.value:<8} LP={lp:<10.1f} gap={rows[-1]['gap_relax_pct']:.2f}% ({res.status})")
    if not rows:
        raise SystemExit("Aucune instance : lancer d'abord scripts/generate_instances.py")

    df = pd.DataFrame(rows)
    (ROOT / "results").mkdir(exist_ok=True)
    df.to_csv(ROOT / "results" / "plne_relaxation.csv", index=False)

    agg = (df.groupby(["n", "density"])
             .agg(nb=("instance", "count"), moy=("gap_relax_pct", "mean"),
                  maxi=("gap_relax_pct", "max"), non_opt=("status", lambda s: int((s != "optimal").sum())))
             .reset_index())
    lines = [r"\begin{tabular}{rrrrr}", r"\toprule",
             r"$n$ & Densité (\%) & Instances & Écart moyen (\%) & Écart max (\%) \\", r"\midrule"]
    prev = None
    for r in agg.itertuples():
        if prev is not None and r.n != prev:
            lines.append(r"\midrule")
        prev = r.n
        lines.append(f"{r.n} & {r.density} & {r.nb} & {fr(r.moy)} & {fr(r.maxi)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    out = ROOT / "report" / "tables" / "plne_relaxation.tex"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n{len(df)} instances ; non résolues à l'optimum : {int((df.status != 'optimal').sum())}")
    print(f"écart moyen global : {df.gap_relax_pct.mean():.2f}% ; max : {df.gap_relax_pct.max():.2f}%")
    print("Tableau :", out)


if __name__ == "__main__":
    main()