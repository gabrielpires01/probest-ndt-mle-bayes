# Build do relatório com tectonic (baixa pacotes sob demanda; sem TeX Live local).
MAIN := main
FIGSRC := ../outputs/figures

.PHONY: all figs open clean distclean zip

all: figs
	tectonic --synctex $(MAIN).tex
	@pdfinfo $(MAIN).pdf | grep Pages

# copia as figuras vetoriais geradas por ../run_all.sh
figs:
	@mkdir -p figures
	@cp $(FIGSRC)/*.pdf figures/

open:
	xdg-open $(MAIN).pdf >/dev/null 2>&1 &

clean:
	rm -f *.aux *.log *.out *.toc *.synctex.gz *.bbl *.blg

distclean: clean
	rm -f $(MAIN).pdf

# pacote para Overleaf (Compiler: XeLaTeX; Main document: main.tex)
zip: figs clean
	rm -f $(MAIN).zip
	zip -r $(MAIN).zip sections figures references.bib main.tex -x '*.aux' '*.log'
