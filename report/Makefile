# Compilation du rapport : `make` | `make clean`
all: main.pdf

main.pdf: main.tex preamble.tex biblio.bib $(wildcard chapters/*.tex)
	latexmk -pdf -interaction=nonstopmode main.tex

clean:
	latexmk -C
	rm -f chapters/*.aux
