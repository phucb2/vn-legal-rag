# Build the combined report PDF from report.tex and Content/.
# Use: make | make clean | make distclean
# Intermediate logs and auxiliary files are stored in logs/
# Final documents are placed in output/

MAIN = report
LOGS_DIR = logs
OUTPUT_DIR = output

PDFLATEX = pdflatex -interaction=nonstopmode -halt-on-error -file-line-error -synctex=1 -output-directory=$(LOGS_DIR)

TEX_FILES := $(MAIN).tex $(shell find Content -type f -name '*.tex' 2>/dev/null | tr ' ' '?') hcmut-report.cls codespace.sty
GRAPHICS_FILES := $(shell find graphics -type f \( -name '*.png' -o -name '*.jpeg' -o -name '*.jpg' \) 2>/dev/null | tr ' ' '?')

.PHONY: all clean distclean view

all: $(OUTPUT_DIR)/$(MAIN).pdf

$(OUTPUT_DIR)/$(MAIN).pdf: $(TEX_FILES) $(GRAPHICS_FILES)
	@mkdir -p $(LOGS_DIR) $(OUTPUT_DIR)
	@find Content -type d -exec mkdir -p $(LOGS_DIR)/{} \;
	$(PDFLATEX) $(MAIN).tex
	@if [ -f $(LOGS_DIR)/$(MAIN).aux ] && grep -q '\\citation' $(LOGS_DIR)/$(MAIN).aux; then \
		bibtex $(LOGS_DIR)/$(MAIN); \
		$(PDFLATEX) $(MAIN).tex; \
	fi
	$(PDFLATEX) $(MAIN).tex
	@mv -f $(LOGS_DIR)/$(MAIN).pdf $(OUTPUT_DIR)/$(MAIN).pdf
	@if [ -f $(LOGS_DIR)/$(MAIN).synctex.gz ]; then \
		cp -f $(LOGS_DIR)/$(MAIN).synctex.gz $(OUTPUT_DIR)/$(MAIN).synctex.gz; \
	fi
	@echo "Build successful: $(OUTPUT_DIR)/$(MAIN).pdf"

view: $(OUTPUT_DIR)/$(MAIN).pdf
	open $(OUTPUT_DIR)/$(MAIN).pdf

clean:
	rm -rf $(LOGS_DIR)
	rm -f $(MAIN).aux $(MAIN).log $(MAIN).out $(MAIN).toc $(MAIN).lof $(MAIN).lot \
		$(MAIN).bbl $(MAIN).blg $(MAIN).synctex.gz
	rm -f Content/*.aux

distclean: clean
	rm -rf $(OUTPUT_DIR)
	rm -f $(MAIN).pdf

