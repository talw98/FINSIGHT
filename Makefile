.PHONY: lint format typecheck test check build-data

PYTHON ?= .venv/bin/python
PYTEST ?= .venv/bin/pytest
RUFF ?= .venv/bin/ruff
MYPY ?= .venv/bin/mypy

lint:
	$(RUFF) check src backend frontend scripts tests

format:
	$(RUFF) format src backend frontend scripts tests

typecheck:
	$(MYPY) src backend

test:
	$(PYTEST) -v

check: lint typecheck test

build-data:
	$(PYTHON) scripts/build_dataset.py --config configs/default.yaml
