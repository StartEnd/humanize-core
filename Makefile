.PHONY: help install test test-fast lint fmt typecheck cov build clean

PY := .venv/bin/python
UV := uv

help:  ## Show this help.
	@awk 'BEGIN {FS = ":.*?## "} /^[a-zA-Z_-]+:.*?## / {printf "  %-14s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

install:  ## Sync deps + dev/ui extras via uv.
	$(UV) sync --extra dev --extra ui --extra openai --extra anthropic

test:  ## Run the full test suite with coverage (matches CI).
	HUMANIZE_CORE_NO_DOTENV=1 $(PY) -m pytest --no-header

test-fast:  ## Run tests without coverage (faster local loop).
	HUMANIZE_CORE_NO_DOTENV=1 $(PY) -m pytest --no-header -q --no-cov

lint:  ## ruff check (no auto-fix).
	$(PY) -m ruff check humanize_core tests

fmt:  ## ruff check --fix + format.
	$(PY) -m ruff check --fix humanize_core tests
	$(PY) -m ruff format humanize_core tests

typecheck:  ## mypy on the package (CI-equivalent).
	$(PY) -m mypy humanize_core

cov:  ## Detailed coverage report by module.
	HUMANIZE_CORE_NO_DOTENV=1 $(PY) -m pytest --no-header --cov-report=term-missing

build:  ## Build sdist + wheel into dist/.
	$(UV) build

clean:  ## Remove caches and build artifacts.
	rm -rf build dist *.egg-info .pytest_cache .ruff_cache .mypy_cache coverage.xml
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
