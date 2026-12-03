#!/usr/bin/env bash
# Remote setup, idempotent: uv (project-local) -> Python env -> allow-listed model weights.
# Usage (on the GPU server, from anywhere): bash scripts/bootstrap.sh [--skip-models]
set -euo pipefail

# shellcheck source=env.sh
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$SHADOWGEN_ROOT"

# Pinned uv release; override with SHADOWGEN_UV_VERSION if needed.
UV_VERSION="${SHADOWGEN_UV_VERSION:-0.11.17}"
UV_INSTALLER_URL="https://astral.sh/uv/${UV_VERSION}/install.sh"

if ! command -v uv >/dev/null 2>&1 || [ "$(command -v uv)" != "$SHADOWGEN_ROOT/.tools/bin/uv" ]; then
  echo "[bootstrap] installing uv ${UV_VERSION} into .tools/bin (no profile edits)"
  mkdir -p "$SHADOWGEN_ROOT/.tools/bin"
  curl -LsSf "$UV_INSTALLER_URL" | env UV_UNMANAGED_INSTALL="$SHADOWGEN_ROOT/.tools/bin" sh
fi
uv --version

if [ -f uv.lock ]; then
  uv sync --frozen
else
  uv sync
fi

if [ "${1:-}" != "--skip-models" ]; then
  uv run --frozen python scripts/download_models.py
fi
echo "[bootstrap] done"
