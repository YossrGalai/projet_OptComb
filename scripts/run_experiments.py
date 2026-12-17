"""Lance les méthodes sur les instances et écrit un CSV de résultats bruts.

Exemples :
    python scripts/run_experiments.py --methods bruteforce --max-n 20
    python scripts/run_experiments.py --methods sa tabu ga --runs 20 --time-limit 10
    python scripts/run_experiments.py --methods milp branch_bound exact3 --max-n 50 --time-limit 600

Une ligne par (méthode, instance, run) : valeur, temps, statut, graine.
Les méthodes non implémentées sont ignorées avec un message.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # permet `python scripts/xxx.py` sans installation

import argparse
import csv
import glob
from pathlib import Path

from qkp.instance import Instance
from qkp.registry import METHODS, get_solver, is_stochastic

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ["method", "family", "instance", "n", "density", "run", "seed",
          "value", "time_s", "status"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--methods", nargs="+", default=[m for m in METHODS if m != "bruteforce"])
    ap.add_argument("--instances", default=str(ROOT / "instances" / "*.json"), help="motif glob")
    ap.add_argument("--runs", type=int, default=10, help="exécutions par instance (méthodes stochastiques)")
    ap.add_argument("--time-limit", type=float, default=None, help="secondes, par exécution")
    ap.add_argument("--min-n", type=int, default=0)
    ap.add_argument("--max-n", type=int, default=10**9)
    ap.add_argument("--base-seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "raw.csv")
    args = ap.parse_args()

    insts = [Instance.load(p) for p in sorted(glob.glob(args.instances))]
    insts = [i for i in insts if args.min_n <= i.n <= args.max_n]
    if not insts:
        raise SystemExit("Aucune instance trouvée : lancer d'abord scripts/generate_instances.py")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for name in args.methods:
            solve = get_solver(name)
            n_runs = args.runs if is_stochastic(name) else 1
            for inst in insts:
                for r in range(n_runs):
                    seed = args.base_seed + r
                    try:
                        res = solve(inst, seed=seed, time_limit=args.time_limit)
                    except NotImplementedError as e:
                        print(f"[skip] {e}")
                        break
                    writer.writerow({
                        "method": name, "family": METHODS[name][2], "instance": inst.name,
                        "n": inst.n, "density": inst.density, "run": r, "seed": seed,
                        "value": res.value, "time_s": round(res.time_s, 6), "status": res.status,
                    })
                    f.flush()
                else:
                    continue
                break   # méthode non implémentée : passer à la suivante
            print(f"[ok] {name}")
    print(f"Résultats : {args.out}")


if __name__ == "__main__":
    main()
