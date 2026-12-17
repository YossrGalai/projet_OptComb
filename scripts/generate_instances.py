"""Génère le jeu d'instances (reproductible : graines fixées).

Exemple :
    python scripts/generate_instances.py                       # jeu complet du rapport
    python scripts/generate_instances.py --sizes 10 20 --densities 50 --per-class 2
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # permet `python scripts/xxx.py` sans installation

import argparse
from pathlib import Path

from qkp.instance import generate_instance

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--sizes", type=int, nargs="+", default=[10, 20, 30, 50, 100, 200, 300])
    ap.add_argument("--densities", type=int, nargs="+", default=[25, 50, 75, 100])
    ap.add_argument("--per-class", type=int, default=3, help="instances par couple (n, densité)")
    ap.add_argument("--base-seed", type=int, default=2026)
    ap.add_argument("--out", type=Path, default=ROOT / "instances")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    count = 0
    for n in args.sizes:
        for d in args.densities:
            for k in range(args.per_class):
                seed = args.base_seed + 1000 * n + 10 * d + k   # déterministe
                inst = generate_instance(n, d, seed, name=f"qkp_n{n}_d{d}_{k}")
                inst.save(args.out / f"{inst.name}.json")
                count += 1
    print(f"{count} instances écrites dans {args.out}")


if __name__ == "__main__":
    main()
