PYTHON ?= python

.PHONY: help setup test check status data-status fetch subgraph build verify pull publish \
        baselines symbolic temporal audit mechanism datasheet figures paper paper-numbers paper-lint slides clean

help:            ## list targets
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | sed 's/:.*##/\t/'

setup:           ## install the package with all extras
	$(PYTHON) -m pip install -r requirements.txt

test:            ## unit tests (CPU only)
	$(PYTHON) -m pytest -q

check: test      ## tests + generated status pages are current
	$(PYTHON) -m polarity.tracking.render --check

status:          ## regenerate docs/status/ from plan/ (edit plan/*.yaml, never the pages)
	$(PYTHON) -m polarity.tracking.render

# ---- data (see data/README.md)
data-status:     ## what is on disk and whether it verifies
	$(PYTHON) -m polarity.data.hub status
fetch:           ## download all external sources
	$(PYTHON) -m polarity.data.hub fetch all
subgraph:        ## build the drug-centric subgraph from OptimusKG
	$(PYTHON) -m polarity.data.hub subgraph
build:           ## build the active benchmark release (immutable; use --force via the CLI to rebuild)
	$(PYTHON) -m polarity.data.hub build
verify:          ## re-hash the release against its manifest and the locked inputs
	$(PYTHON) -m polarity.data.hub verify
pull:            ## download the hosted release and verify it
	$(PYTHON) -m polarity.data.hub pull
publish:         ## package and upload the release (asks for --yes on the CLI)
	$(PYTHON) -m polarity.data.hub publish

# ---- CPU experiments (results/<release>/...)
baselines:       ## disease-blind priors and the tabular check
	$(PYTHON) -m polarity.experiments.baselines_cpu
symbolic:        ## KEGG signed-path baseline
	$(PYTHON) -m polarity.experiments.symbolic_cpu
temporal:        ## Open Targets temporal test for the CPU models
	$(PYTHON) -m polarity.experiments.prospective_cpu
audit:           ## label provenance and agreement audit
	$(PYTHON) -m polarity.data.label_audit
mechanism:       ## synthetic polarity-blindness world
	$(PYTHON) -m polarity.experiments.mechanism
datasheet:       ## datasheet generated from the release manifest
	$(PYTHON) -m polarity.data.datasheet
figures:         ## figures from result files
	$(PYTHON) -m polarity.reporting
paper-numbers:   ## write paper/numbers.json from results/ (every number in the paper)
	$(PYTHON) -m polarity.paper_numbers
paper-lint:      ## fail on a stale numbers file, a typed number or an unknown key in paper.typ and slides.typ
	$(PYTHON) -m polarity.paper_numbers --check
	$(PYTHON) -m polarity.paper_numbers --lint paper/paper.typ paper/slides.typ
paper:           ## compile paper/paper.typ (after paper-lint)
	$(PYTHON) -m polarity.paper_numbers --check
	$(PYTHON) -m polarity.paper_numbers --lint
	$(PYTHON) -c "import typst; typst.compile('paper/paper.typ', root='.', output='paper/paper.pdf')"

clean:
	$(PYTHON) -c "import pathlib, shutil; [shutil.rmtree(p, ignore_errors=True) for pat in ('.pytest_cache', '**/__pycache__', '*.egg-info') for p in pathlib.Path('.').glob(pat)]"
slides:          ## compile paper/slides.typ to paper/slides.pdf (after paper-lint)
	$(PYTHON) -m polarity.paper_numbers --check
	$(PYTHON) -m polarity.paper_numbers --lint paper/slides.typ
	$(PYTHON) -c "import typst; typst.compile('paper/slides.typ', root='.', output='paper/slides.pdf')"
