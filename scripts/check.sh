#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

uv sync --locked --group bench

uvx ruff@latest --version
uvx ty@latest --version

uvx ruff@latest check .
uvx ruff@latest format --check .
uvx ty@latest check --python .venv
uv run --locked --group bench pytest
