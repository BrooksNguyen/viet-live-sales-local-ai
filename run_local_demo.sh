#!/usr/bin/env bash
# ==============================================================================
# One-command local demo launcher (Option 1: run locally + optional public tunnel)
#   ./run_local_demo.sh            -> Ollama + FastAPI demo on http://127.0.0.1:8000
#   ./run_local_demo.sh --tunnel   -> also opens a temporary Cloudflare Quick Tunnel
# ==============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_ROOT"

PORT="${PORT:-8000}"
OLLAMA_MODEL="${OLLAMA_MODEL:-qwen2.5:3b}"
PY="$REPO_ROOT/.venv/bin/python"
UVICORN="$REPO_ROOT/.venv/bin/uvicorn"

echo "[1/5] Checking Python virtual environment..."
if [ ! -x "$PY" ]; then
  python3 -m venv .venv
  "$PY" -m pip install --upgrade pip -q
  "$PY" -m pip install -r requirements.txt
fi

echo "[2/5] Checking local model weights..."
mkdir -p weights/tts_onnx weights/lipsync_onnx
if [ ! -f weights/tts_onnx/vi_VN-vais1000-medium.onnx ]; then
  curl -fL -o weights/tts_onnx/vi_VN-vais1000-medium.onnx \
    https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/vi/vi_VN/vais1000/medium/vi_VN-vais1000-medium.onnx
  curl -fL -o weights/tts_onnx/vi_VN-vais1000-medium.onnx.json \
    https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/vi/vi_VN/vais1000/medium/vi_VN-vais1000-medium.onnx.json
fi
if [ ! -f weights/lipsync_onnx/wav2lip_96.onnx ]; then
  curl -fL -o weights/lipsync_onnx/wav2lip_96.onnx \
    https://huggingface.co/bluefoxcreation/Wav2lip-Onnx/resolve/main/wav2lip.onnx
fi

echo "[3/5] Preparing avatar Idle Loop video & ROI cache..."
PYTHONPATH=. "$PY" -m src.audio_visual.preprocess_face_roi \
  --video data/avatar_assets/sample_avatar.mp4 \
  --out data/avatar_assets/mouth_roi_256.npz \
  --generate-if-missing

echo "[4/5] Starting Ollama daemon (model: $OLLAMA_MODEL)..."
if ! command -v ollama >/dev/null 2>&1; then
  echo "❌ Ollama is not installed. Install it first (macOS: brew install ollama)."
  exit 1
fi
if ! curl -fs http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then
  OLLAMA_NUM_PARALLEL=1 OLLAMA_MAX_LOADED_MODELS=1 nohup ollama serve >/tmp/ollama_demo.log 2>&1 &
  for _ in $(seq 1 20); do
    curl -fs http://127.0.0.1:11434/api/tags >/dev/null 2>&1 && break
    sleep 0.5
  done
fi
ollama pull "$OLLAMA_MODEL"

echo "[5/5] Starting FastAPI demo on http://127.0.0.1:$PORT ..."
if [ "${1:-}" = "--tunnel" ]; then
  if ! command -v cloudflared >/dev/null 2>&1; then
    echo "❌ cloudflared is not installed. Install it first (macOS: brew install cloudflared)."
    exit 1
  fi
  PYTHONPATH=. "$UVICORN" src.app.local_demo_ui:app --host 127.0.0.1 --port "$PORT" &
  UVICORN_PID=$!
  trap 'kill $UVICORN_PID 2>/dev/null || true' EXIT
  sleep 3
  echo "🌐 Opening temporary public Cloudflare Quick Tunnel (look for https://*.trycloudflare.com below)..."
  cloudflared tunnel --url "http://127.0.0.1:$PORT"
else
  PYTHONPATH=. exec "$UVICORN" src.app.local_demo_ui:app --host 127.0.0.1 --port "$PORT"
fi
