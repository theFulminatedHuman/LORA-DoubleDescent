.PHONY: help setup test test-fast lint typecheck figures theory sweep real all clean

PY ?= python3

help:
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

setup:  ## install the package with dev + torch extras
	$(PY) -m pip install -e ".[dev,nn]"

test:  ## run the full test suite
	$(PY) -m pytest tests/ -q

test-fast:  ## skip the slow Monte-Carlo and torch tests
	$(PY) -m pytest tests/ -q -m "not slow and not torch"

lint:  ## ruff check + format check
	$(PY) -m ruff check src tests
	$(PY) -m ruff format --check src tests

typecheck:  ## mypy on the package
	$(PY) -m mypy src/ldd

theory:  ## print rank-selection predictions for the default configuration
	$(PY) -m ldd.cli theory --n 800 --d 200 --m 100

sweep:  ## synthetic rank sweep, theory vs measurement
	$(PY) -m ldd.cli sweep --n 800 --d 200 --m 100 --seeds 6 --plot

real:  ## gradient-trained LoRA rank sweep (needs torch; a few minutes on CPU)
	$(PY) -m ldd.cli real --plot

figures:  ## regenerate every figure from cached results
	$(PY) -m ldd.cli figures

all: lint test figures  ## lint, test, and rebuild figures

clean:  ## remove caches and generated artifacts
	rm -rf results docs/figures .pytest_cache .ruff_cache .mypy_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
