"""Diagnostic de la PLNE (PuLP/CBC) : détecte un blocage et affiche OÙ il se produit.

    python scripts/diag_milp.py

Chaque variante tourne dans un sous-processus. S'il se fige, `faulthandler` imprime après
25 s la pile d'appels de l'endroit exact du blocage (aucune action de ta part).
"""
import platform
import subprocess
import sys
from pathlib import Path

import numpy
import pulp

ROOT = Path(__file__).resolve().parents[1]

print("Python :", sys.version.split()[0], "|", platform.platform())
print("numpy  :", numpy.__version__, "| pulp :", pulp.__version__)
cbc_path = None
try:
    cbc_path = pulp.PULP_CBC_CMD(msg=False).path
    print("CBC    :", cbc_path)
except Exception as e:  # noqa: BLE001
    print("CBC    : problème ->", e)

# 1) L'exécutable CBC se lance-t-il seul ?
if cbc_path:
    try:
        out = subprocess.run([cbc_path, "-quit"], capture_output=True, text=True, timeout=20, stdin=subprocess.DEVNULL)
        first = (out.stdout.strip().splitlines() or ["(aucune sortie)"])[0]
        print("cbc.exe -quit ->", first)
    except subprocess.TimeoutExpired:
        print("cbc.exe -quit -> BLOQUÉ (antivirus ? exécutable corrompu ?)")
    except Exception as e:  # noqa: BLE001
        print("cbc.exe -quit -> erreur :", e)
print()

CHILD = r'''
import faulthandler, sys, time
faulthandler.dump_traceback_later(25, exit=True)
sys.path.insert(0, ".")
sys.path.insert(0, "tests")
kind, warm, tl = sys.argv[1], sys.argv[2] == "1", sys.argv[3]
tl = None if tl == "none" else float(tl)
print("  [1] imports...", flush=True)
from qkp.instance import generate_instance
from qkp.exact import milp
from test_milp import mixed_sign_instance
print("  [2] instance...", flush=True)
inst = mixed_sign_instance(12, 0) if kind == "negatif" else generate_instance(12, 50, 0)
print("  [3] resolution (CBC)...", flush=True)
t = time.time()
r = milp.solve(inst, warm_start=warm, time_limit=tl)
print(f"  -> valeur={r.value} statut={r.status} temps={time.time()-t:.2f}s", flush=True)
'''
child_file = ROOT / "scripts" / "_diag_child.py"
child_file.write_text(CHILD, encoding="utf-8")

VARIANTS = [  # (profits, départ à chaud, limite de temps)
    ("positif", "1", "none"),
    ("positif", "1", "20"),
    ("positif", "0", "20"),
    ("negatif", "0", "none"),
    ("negatif", "1", "none"),
]
try:
    for kind, warm, tl in VARIANTS:
        print(f"profits {kind} | départ à chaud={'oui' if warm == '1' else 'non'} | limite={tl}")
        try:
            out = subprocess.run([sys.executable, "-u", str(child_file), kind, warm, tl], cwd=ROOT,
                                 capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL)
            print(out.stdout.rstrip())
            if out.returncode != 0:
                print("  >>> ÉCHEC / BLOCAGE, pile d'appels :")
                print("\n".join("      " + l for l in out.stderr.rstrip().splitlines()[-25:]))
        except subprocess.TimeoutExpired:
            print("  >>> BLOQUÉ au-delà de 60 s (sans pile d'appels)")
        print()
finally:
    child_file.unlink(missing_ok=True)