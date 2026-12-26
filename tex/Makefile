all: main.pdf

main.pdf: main.tex tables/*.tex ../figures/*.pdf
	pdflatex -interaction=nonstopmode main.tex
	pdflatex -interaction=nonstopmode main.tex

clean:
	rm -f *.aux *.log *.out *.toc *.bbl *.blg *.fls *.fdb_latexmk

.PHONY: all clean
