#!/usr/bin/env bash
set -Eeuo pipefail

BACKEND_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$BACKEND_DIR"

if [[ -n "${PYTHON:-}" ]]; then
  BACKEND_PYTHON="$PYTHON"
elif [[ -x "$BACKEND_DIR/.venv/Scripts/python.exe" ]]; then
  BACKEND_PYTHON="$BACKEND_DIR/.venv/Scripts/python.exe"
elif [[ -x "$BACKEND_DIR/.venv/bin/python" ]]; then
  BACKEND_PYTHON="$BACKEND_DIR/.venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
  BACKEND_PYTHON=python3
elif command -v python >/dev/null 2>&1; then
  BACKEND_PYTHON=python
else
  echo "Python was not found. Create backend/.venv and install requirements.txt first." >&2
  exit 1
fi

if ! CONFIG_VALUES="$("$BACKEND_PYTHON" - "$BACKEND_DIR/.env" <<'PY'
import os
import sys
from dotenv import dotenv_values

values = dotenv_values(sys.argv[1])
provider = os.environ.get("LLM_PROVIDER") or values.get("LLM_PROVIDER") or "ollama"
model = os.environ.get("OLLAMA_MODEL") or values.get("OLLAMA_MODEL") or "gemma4:e4b-ctx8192"
base_url = os.environ.get("OLLAMA_BASE_URL") or values.get("OLLAMA_BASE_URL") or "http://localhost:11435/v1"
keep_alive = os.environ.get("OLLAMA_KEEP_ALIVE") or values.get("OLLAMA_KEEP_ALIVE") or "10m"
print(f"{provider}\t{model}\t{base_url}\t{keep_alive}")
PY
)"; then
  echo "Could not read backend settings. Install backend/requirements.txt in its Python environment." >&2
  exit 1
fi

IFS=$'\t' read -r LLM_PROVIDER OLLAMA_MODEL OLLAMA_BASE_URL OLLAMA_KEEP_ALIVE <<< "$CONFIG_VALUES"

# Remote embedding requests use SOVEREIGNEG_API_KEY from the process environment
# or backend/.env; local embedding mode may use the Hugging Face cache instead.
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"

if [[ "${LLM_PROVIDER,,}" == "ollama" ]]; then
  export OLLAMA_KEEP_ALIVE

  # Do not inherit explicit CPU-only overrides from the calling shell. With
  # these unset, Ollama automatically selects CUDA when an NVIDIA GPU exists.
  CUDA_VISIBLE_DEVICES_VALUE="${CUDA_VISIBLE_DEVICES:-}"
  case "${CUDA_VISIBLE_DEVICES_VALUE,,}" in
    -1|none) unset CUDA_VISIBLE_DEVICES ;;
  esac
  OLLAMA_LLM_LIBRARY_VALUE="${OLLAMA_LLM_LIBRARY:-}"
  case "${OLLAMA_LLM_LIBRARY_VALUE,,}" in
    cpu|cpu_*) unset OLLAMA_LLM_LIBRARY ;;
  esac
  unset CUDA_VISIBLE_DEVICES_VALUE OLLAMA_LLM_LIBRARY_VALUE

  case "${OSTYPE:-}" in
    msys*|cygwin*|mingw*)
      # Keep CUDA enabled; disable the Flash Attention kernel that crashes on Windows.
      export OLLAMA_FLASH_ATTENTION=0
      export OLLAMA_KV_CACHE_TYPE=f16
      ;;
    *)
      export OLLAMA_FLASH_ATTENTION=1
      export OLLAMA_KV_CACHE_TYPE=q4_0
      ;;
  esac

  OLLAMA_SOURCE_MODEL="gemma4:e4b"
  if [[ "$OLLAMA_MODEL" == "$OLLAMA_SOURCE_MODEL" ]]; then
    OLLAMA_MODEL="${OLLAMA_SOURCE_MODEL}-ctx8192"
  fi
  export OLLAMA_MODEL

  OLLAMA_SERVER="${OLLAMA_BASE_URL%/v1}"
  OLLAMA_SERVER="${OLLAMA_SERVER%/}"
  OLLAMA_HOST_FROM_URL="${OLLAMA_SERVER#*://}"
  OLLAMA_HOST_FROM_URL="${OLLAMA_HOST_FROM_URL%%/*}"

  if [[ -z "${OLLAMA_HOST:-}" ]]; then
    export OLLAMA_HOST="$OLLAMA_HOST_FROM_URL"
  fi

  case "$OLLAMA_HOST_FROM_URL" in
    localhost|localhost:*|127.*|127.*:*|\[::1\]|\[::1\]:*|::1|::1:*)
      LOCAL_OLLAMA=1
      ;;
    *)
      LOCAL_OLLAMA=0
      ;;
  esac

  if ! command -v curl >/dev/null 2>&1; then
    echo "curl is required by this launcher to check whether Ollama is ready." >&2
    exit 1
  fi

  ollama_ready() {
    curl --silent --show-error --fail --max-time 2 "$OLLAMA_SERVER/api/tags" >/dev/null 2>&1
  }

  if ! ollama_ready; then
    if [[ "$LOCAL_OLLAMA" != "1" ]]; then
      echo "The configured Ollama server is unavailable: $OLLAMA_SERVER" >&2
      echo "This launcher can start a local Ollama server only." >&2
      exit 1
    fi

    if command -v ollama >/dev/null 2>&1; then
      OLLAMA_BIN="$(command -v ollama)"
    elif command -v ollama.exe >/dev/null 2>&1; then
      OLLAMA_BIN="$(command -v ollama.exe)"
    else
      echo "Ollama was not found on PATH. Install Ollama, then run this script from Bash." >&2
      exit 1
    fi

    OLLAMA_LOG="$BACKEND_DIR/ollama.log"
    echo "Starting Ollama (log: $OLLAMA_LOG)..."
    nohup "$OLLAMA_BIN" serve >"$OLLAMA_LOG" 2>&1 </dev/null &

    for ((attempt = 0; attempt < 60; attempt++)); do
      if ollama_ready; then
        break
      fi
      sleep 1
    done

    if ! ollama_ready; then
      echo "Ollama did not become ready. Check $OLLAMA_LOG for details." >&2
      exit 1
    fi
  fi

  if command -v ollama >/dev/null 2>&1; then
    OLLAMA_BIN="$(command -v ollama)"
  elif command -v ollama.exe >/dev/null 2>&1; then
    OLLAMA_BIN="$(command -v ollama.exe)"
  else
    echo "Ollama is responding, but its CLI was not found on PATH." >&2
    exit 1
  fi

  has_ollama_model() {
    "$OLLAMA_BIN" list | awk 'NR > 1 { print $1 }' | grep -Fxq -- "$1"
  }

  if ! has_ollama_model "$OLLAMA_SOURCE_MODEL"; then
    echo "Pulling Ollama model $OLLAMA_SOURCE_MODEL (only needed once)..."
    "$OLLAMA_BIN" pull "$OLLAMA_SOURCE_MODEL"
  fi

  if ! has_ollama_model "$OLLAMA_MODEL"; then
    echo "Creating $OLLAMA_MODEL with an 8192-token context..."
    "$OLLAMA_BIN" create "$OLLAMA_MODEL" -f "$BACKEND_DIR/Modelfile"
  fi

  echo "Loading $OLLAMA_MODEL..."
  "$BACKEND_PYTHON" - "$OLLAMA_SERVER/api/generate" "$OLLAMA_MODEL" "$OLLAMA_KEEP_ALIVE" <<'PY'
import json
import sys
from urllib.request import Request, urlopen

url, model, keep_alive = sys.argv[1:]
body = json.dumps({
    "model": model,
    "prompt": "",
    "stream": True,
    "keep_alive": keep_alive,
    "options": {"num_ctx": 8192},
}).encode("utf-8")
request = Request(url, data=body, headers={"Content-Type": "application/json"})
try:
    with urlopen(request, timeout=300) as response:
        response.read()
except Exception as error:
    print(f"Could not load {model} in Ollama: {error}", file=sys.stderr)
    raise SystemExit(1)
PY
  echo "$OLLAMA_MODEL is ready. Starting the backend..."
fi

exec "$BACKEND_PYTHON" -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
