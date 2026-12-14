#!/bin/zsh
set -eu
cd -- "$(dirname "$0")"
project="$(cd .. && pwd)"
export UV_CACHE_DIR="$project/.runtime/cache" TMPDIR="$project/.runtime/tmp"
mkdir -p "$TMPDIR"

venv_dir="$project/.runtime/venv"
py="$venv_dir/bin/python"

find_python312() {
  for cand in python3.14 python3.13 python3.12 /opt/homebrew/bin/python3 /usr/local/bin/python3 python3; do
    if command -v "$cand" >/dev/null 2>&1; then
      if "$cand" -c 'import sys; assert sys.version_info >= (3, 12)' 2>/dev/null; then
        command -v "$cand"
        return 0
      fi
    fi
  done
  return 1
}

if [[ ! -x "$py" ]]; then
  if command -v uv >/dev/null 2>&1; then
    uv venv --python '>=3.12' "$venv_dir"
  else
    sys_py="$(find_python312 || true)"
    if [[ -z "$sys_py" ]]; then
      echo "Error: Python 3.12+ or uv is required. Install via 'brew install uv' or 'brew install python@3.12'." >&2
      exit 1
    fi
    "$sys_py" -m venv "$venv_dir"
  fi
fi

if ! "$py" -c 'from importlib.metadata import version; assert version("google-colab-cli") == "0.8.1"' 2>/dev/null; then
  if command -v uv >/dev/null 2>&1; then
    uv pip install --python "$py" -r requirements.txt
  else
    "$py" -m pip install --upgrade pip >/dev/null 2>&1 || true
    "$py" -m pip install -r requirements.txt
  fi
fi

if [[ ! -d "pi-runtime/node_modules/@earendil-works/pi-coding-agent" && -f "pi-runtime/package.json" ]]; then
  npm_bin="$(command -v npm 2>/dev/null || true)"
  if [[ -z "$npm_bin" ]]; then
    for cand in "$HOME"/.nvm/versions/node/*/bin/npm /opt/homebrew/bin/npm /usr/local/bin/npm; do
      [[ -x "$cand" ]] && npm_bin="$cand"
    done
  fi
  if [[ -n "$npm_bin" ]]; then
    PATH="$(dirname "$npm_bin"):$PATH" "$npm_bin" --prefix pi-runtime install --no-audit --no-fund
  else
    echo "Warning: Node.js / npm not found. Install Node.js 20+ to enable the built-in Pi Agent." >&2
  fi
fi

exec "$py" start.py "$@"
