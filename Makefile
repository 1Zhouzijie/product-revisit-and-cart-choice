PYTHON ?= python3
DRAWS ?= 5000

.PHONY: help test prepare train score verify reproduce

help:
	@echo "Install dependencies with $(PYTHON) -m pip install -r requirements.txt"
	@echo "Place the five original archives at the paths in data/sources.json."
	@echo "make test       Run synthetic and reference checks without raw data"
	@echo "make reproduce  Prepare cohorts, fit models, resample and compare results"
	@echo "make score      Regenerate work/results from fitted predictions"
	@echo "make verify     Compare work/results with results/ (5,000 draws)"

test:
	$(PYTHON) -m unittest discover -s tests -v

prepare:
	$(PYTHON) -m revisit.cohort

train:
	$(PYTHON) -m revisit.train

score:
	$(PYTHON) -m revisit.score --draws $(DRAWS)

verify:
	$(PYTHON) -m revisit.verify

reproduce:
	$(MAKE) test
	$(MAKE) prepare
	$(MAKE) train
	$(MAKE) score DRAWS=5000
	$(MAKE) verify
