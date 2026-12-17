# Rapport LaTeX

    make          # compile main.pdf (latexmk + BibTeX)
    make clean

- `main.tex` : page de garde, résumé, tables, inclusion des chapitres
- `preamble.tex` : packages et macros (`\QKP`, `\gap`, `\todo{...}`)
- `chapters/` : un fichier par chapitre ; tout ce qui reste à écrire est marqué `\todo{...}`
- `tables/`, `figures/` : générés par `python scripts/make_report_assets.py` (depuis la racine du dépôt)
  puis inclus avec `\input{tables/resume}` ou `\includegraphics{figures/boxplot_n100.pdf}`
- `biblio.bib` : références (natbib / plainnat)

Recherche des parties à rédiger : `grep -rn "todo{" chapters/`
