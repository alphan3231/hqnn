# Requires a TeX distribution (pdflatex + booktabs + algorithm/algpseudocode).
# Generated fragments come from tools/manuscript.py and must never be edited by hand.
all: fragments pdf

fragments:
	python3 ../tools/manuscript.py

pdf:
	pdflatex -interaction=nonstopmode lahqnn.tex
	pdflatex -interaction=nonstopmode lahqnn.tex

clean:
	rm -f *.aux *.log *.out *.pdf
