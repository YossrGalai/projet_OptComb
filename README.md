# QKP — Quadratic Knapsack Problem : méthodes exactes et métaheuristiques

Projet individuel du module **Optimisation combinatoire** (énoncé du 26 février 2026).
Ce dépôt contient le code (3 méthodes exactes, 3 métaheuristiques), les scripts d'expériences
et le rapport LaTeX (`report/`).

## Problème
Maximiser `f(x) = Σ p_i x_i + Σ_{i<j} p_ij x_i x_j` sous `Σ w_i x_i ≤ C`, `x ∈ {0,1}^n`.

## Installation
    python -m venv .venv && source .venv/bin/activate     # Windows : .venv\Scripts\activate
    pip install -r requirements.txt
    pytest                                                 # vérifie le socle et les méthodes déjà codées

## Reproduire les résultats du rapport
    python scripts/generate_instances.py                   # instances/*.json (graines fixées)
    python scripts/run_experiments.py --methods milp branch_bound exact3 --max-n 50 --time-limit 600
    python scripts/run_experiments.py --methods sa tabu ga --runs 20 --time-limit 10
    python scripts/plne_relaxation.py                      # -> results/plne_relaxation.csv et report/tables/plne_relaxation.tex
    python scripts/bornes_racine.py                        # -> report/tables/bornes_racine.tex (bornes de racine des 3 méthodes exactes)
    python scripts/calibrate_sa.py --stage 1               # puis --stage 2, --stage 3, --report (calibration du recuit simulé)
    python scripts/make_report_assets.py                   # -> report/tables/ et report/figures/
    cd report && make                                      # -> report/main.pdf

Les options de chaque script : `python scripts/<script>.py --help`.

## Organisation
    qkp/
      instance.py        Instance, générateur (type Gallo-Hammer-Simeone), lecture/écriture JSON
      evaluation.py      objectif f(x), faisabilité, gains marginaux et mise à jour incrémentale
      result.py          interface commune : solve(inst, seed, time_limit, **params) -> Result
      registry.py        liste des méthodes (nom -> module, stochastique ?, famille)
      exact/             milp.py · branch_bound.py · exact3.py
      meta/              sa.py · tabu.py · ga.py
      heuristics.py      glouton partagé (départ à chaud PLNE, solution initiale B&B)
      reference/         brute_force.py (validation uniquement, n <= 25)
    scripts/             generate_instances · run_experiments · make_report_assets
    tests/               socle, accord des 3 exactes avec la référence, qualité des métaheuristiques
    instances/           générées (non versionnées)    results/  CSV bruts
    report/              rapport LaTeX (voir report/README.md)

## État d'avancement
| Composant | Fichier | État |
|---|---|---|
| Instances, évaluation, interface | `qkp/instance.py`, `evaluation.py`, `result.py` | fait, testé |
| Référence (énumération) | `qkp/reference/brute_force.py` | fait |
| Exacte 1 : PLNE | `qkp/exact/milp.py` | fait, testé (HiGHS via highspy, départ à chaud, p_ij de signe quelconque) |
| Exacte 2 : Branch and Bound | `qkp/exact/branch_bound.py` | fait, testé (borne gain optimiste + sac à dos fractionnaire, p_ij de signe quelconque) |
| Exacte 3 : B&B + décomposition lagrangienne | `qkp/exact/exact3.py` | fait, testé (sous-gradient, sacs à dos par programmation dynamique, p_ij de signe quelconque) |
| Recuit simulé | `qkp/meta/sa.py` | fait, testé, calibré (`scripts/calibrate_sa.py`) |
| Recherche tabou | `qkp/meta/tabu.py` | à faire |
| Algorithme génétique | `qkp/meta/ga.py` | à faire |

## Conventions
- Toute méthode expose `solve(inst, seed=0, time_limit=None, **params) -> Result` et construit son résultat avec `build_result`, qui revérifie la faisabilité et recalcule la valeur.
- Les métaheuristiques utilisent `evaluation.py` (gains marginaux incrémentaux) : une seule définition de l'objectif pour les 6 méthodes.
- Aléa : générateur d'instances = `np.random.default_rng(seed)` ; métaheuristiques = `random.Random(seed)` ; la graine est enregistrée dans le CSV.
- Branches : `main` stable ; une branche par méthode (`feat/milp`, `feat/sa`, ...), fusion une fois les tests au vert.
- Commits : `feat:`, `fix:`, `test:`, `docs:`, `exp:` (expériences), `report:`.