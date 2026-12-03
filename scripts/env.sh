# shellcheck shell=bash
# Source this file (do not execute). It keeps every tool, cache and environment
# inside the project directory, which is derived from this file's location.

SHADOWGEN_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export SHADOWGEN_ROOT

export UV_CACHE_DIR="$SHADOWGEN_ROOT/.cache/uv"
export UV_PYTHON_INSTALL_DIR="$SHADOWGEN_ROOT/.tools/python"
export UV_PROJECT_ENVIRONMENT="$SHADOWGEN_ROOT/.venv"
# Never fall back to the system interpreter.
export UV_PYTHON_PREFERENCE=only-managed

export HF_HOME="$SHADOWGEN_ROOT/.cache/huggingface"
export HF_HUB_DISABLE_TELEMETRY=1
export TORCH_HOME="$SHADOWGEN_ROOT/.cache/torch"
export XDG_CACHE_HOME="$SHADOWGEN_ROOT/.cache"

case ":$PATH:" in
  *":$SHADOWGEN_ROOT/.tools/bin:"*) ;;
  *) export PATH="$SHADOWGEN_ROOT/.tools/bin:$PATH" ;;
esac
