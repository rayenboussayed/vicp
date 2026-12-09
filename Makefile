# vicp - developer commands as make targets.
#
# Every target wraps a command already documented in README.md, AGENTS.md,
# pyproject.toml or docker-compose.yaml; nothing here is a new workflow.
# Activate the project's virtual environment first (`source .venv/bin/activate`)
# so ruff, mypy, vulture, deptry, lint-imports, pytest and vicp resolve to it.

SHELL := /bin/sh
.SHELLFLAGS := -eu -c
.DEFAULT_GOAL := help

.PHONY: help install lint format typecheck deadcode deps imports test test-unit test-integration test-e2e test-perf cov build serve docker docker-up api-doc check

help:
	@echo "Usage: make <target>"
	@echo ""
	@echo "  help              show this help"
	@echo "  install           install the package and the dev tools (pip install -e '.[dev]', or uv pip)"
	@echo "  lint              ruff check vicp tests"
	@echo "  format            ruff format vicp tests"
	@echo "  typecheck         mypy vicp tests (strict)"
	@echo "  deadcode          vulture vicp tests"
	@echo "  deps              deptry . (dependency hygiene)"
	@echo "  imports           lint-imports (the import-linter contracts)"
	@echo "  test              pytest -m 'not models' (skips the ~215 MB model download)"
	@echo "  test-unit         pytest tests/unit"
	@echo "  test-integration  pytest tests/integration"
	@echo "  test-e2e          pytest tests/e2e (real HTTP server)"
	@echo "  test-perf         pytest -m perf (performance budgets, idle machine)"
	@echo "  cov               pytest --cov (100% line and branch coverage)"
	@echo "  build             python -m build (wheel and sdist in dist/)"
	@echo "  serve             vicp serve (dashboard and MCP on 127.0.0.1:8765)"
	@echo "  docker            docker build -t vicp:check ."
	@echo "  docker-up         docker compose up -d"
	@echo "  api-doc           regenerate docs/API.md (python scripts/gen_api_doc.py)"
	@echo "  check             lint + typecheck + deadcode + deps + imports + test-unit"
	@echo ""
	@echo "Run 'make check' before opening a pull request (same gates as CI)."

install:
	pip install -e ".[dev]"

lint:
	ruff check vicp tests

format:
	ruff format vicp tests

typecheck:
	mypy vicp tests

deadcode:
	vulture vicp tests

deps:
	deptry .

imports:
	lint-imports

test:
	pytest -m "not models"

test-unit:
	pytest tests/unit

test-integration:
	pytest tests/integration

test-e2e:
	pytest tests/e2e

test-perf:
	pytest -m perf

cov:
	pytest --cov

build:
	python -m build

serve:
	vicp serve

docker:
	docker build -t vicp:check .

docker-up:
	docker compose up -d

api-doc:
	python scripts/gen_api_doc.py

check: lint typecheck deadcode deps imports test-unit
