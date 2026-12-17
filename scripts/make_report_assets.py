"""Transforme results/raw.csv en tableaux .tex et figures utilisés par le rapport.

    python scripts/make_report_assets.py [--csv results/raw.csv]

Sorties :
    report/tables/resume.tex  moyenne, meilleur, écart-type, gap (%) et temps par (méthode, n, densité)
    report/figures/boxplot_n<N>.pdf  dispersion des valeurs des méthodes stochastiques
Le rapport les inclut avec \\input{tables/resume} et \\includegraphics.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # permet `python scripts/xxx.py` sans installation

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "report"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, default=ROOT / "results" / "raw.csv")
    args = ap.parse_args()
    df = pd.read_csv(args.csv)

    # Meilleure valeur connue par instance (référence pour le gap)
    df["best_known"] = df.groupby("instance")["value"].transform("max")
    df["gap_pct"] = 100.0 * (df["best_known"] - df["value"]) / df["best_known"]

    summary = (df.groupby(["n", "density", "method"])
                 .agg(moyenne=("value", "mean"), meilleur=("value", "max"),
                      ecart_type=("value", "std"), gap_pct=("gap_pct", "mean"),
                      temps_s=("time_s", "mean"))
                 .reset_index().fillna(0))

    (REPORT / "tables").mkdir(exist_ok=True)
    lines = [r"\begin{tabular}{rrlrrrrr}", r"\toprule",
             r"$n$ & $d$ (\%) & Méthode & Moyenne & Meilleur & Éc.-type & Gap (\%) & Temps (s) \\",
             r"\midrule"]
    for r in summary.itertuples():
        m = r.method.replace("_", r"\_")
        lines.append(f"{r.n} & {r.density} & {m} & {r.moyenne:.1f} & {r.meilleur} & "
                     f"{r.ecart_type:.1f} & {r.gap_pct:.2f} & {r.temps_s:.3f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (REPORT / "tables" / "resume.tex").write_text("\n".join(lines), encoding="utf-8")

    (REPORT / "figures").mkdir(exist_ok=True)
    for n, sub in df[df["family"] == "meta"].groupby("n"):
        sub = sub.copy()
        sub["gap_pct"] = sub["gap_pct"].astype(float)
        methods = sorted(sub["method"].unique())
        plt.figure(figsize=(5, 3.5))
        plt.boxplot([sub[sub.method == m]["gap_pct"] for m in methods], tick_labels=methods)
        plt.ylabel("gap (%)")
        plt.title(f"n = {n}")
        plt.tight_layout()
        plt.savefig(REPORT / "figures" / f"boxplot_n{n}.pdf")
        plt.close()
    print("report/tables/resume.tex et report/figures/boxplot_n*.pdf générés")


if __name__ == "__main__":
    main()
