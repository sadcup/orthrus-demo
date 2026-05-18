#!/usr/bin/env bash
set -euo pipefail

# Orthrus Cloud-Native Reproduction Script
# Builds Docker image, downloads model, runs benchmarks

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_DIR"

echo "============================================"
echo "  Orthrus 云原生复现"
echo "  Dual-View Diffusion for Qwen3 Inference"
echo "============================================"
echo ""

# Check GPU
echo "[1/5] Checking GPU..."
if ! command -v nvidia-smi &>/dev/null; then
    echo "ERROR: nvidia-smi not found. GPU required."
    exit 1
fi

GPU_MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
echo "  GPU Memory: ${GPU_MEM}MB"
echo ""

# Check Docker
echo "[2/5] Checking Docker..."
if ! docker info &>/dev/null; then
    echo "ERROR: Docker not running"
    exit 1
fi
echo "  Docker: $(docker --version)"
echo ""

# Create directories
echo "[3/5] Setting up directories..."
mkdir -p models scripts results src
echo "  models/ - Model files"
echo "  scripts/ - Benchmark scripts"
echo "  results/ - Benchmark output"
echo "  src/ - Orthrus source code"
echo ""

# Check if model exists
MODEL_CONFIG="models/config.json"
if [ ! -f "$MODEL_CONFIG" ]; then
    echo "[4/5] Downloading model..."
    echo "  This may take a while (model ~3.4GB)..."
    echo "  Download can be resumed if interrupted."
    echo ""

    python3 scripts/download_model.py || {
        echo ""
        echo "  Download incomplete. You can resume by running:"
        echo "  python3 scripts/download_model.py"
        echo ""
        echo "  Alternatively, copy model files manually to models/"
        exit 1
    }
else
    echo "[4/5] Model already present: $MODEL_CONFIG"
fi

echo ""
echo "[5/5] Building Docker image..."
docker build -t orthrus-benchmark:latest -f docker/Dockerfile . || {
    echo "Docker build failed. Falling back to direct execution..."
    echo ""

    # Fallback: run directly on host
    echo "=== Running benchmark directly (no Docker) ==="
    pip install -q torch transformers accelerate safetensors psutil 2>/dev/null || true

    python3 scripts/benchmark.py
    exit $?
}

echo ""
echo "=== Running benchmark in Docker ==="
docker run --rm --gpus all \
    -v "$PROJECT_DIR/results:/app/results" \
    -v "$PROJECT_DIR/models:/app/models:ro" \
    -v "$PROJECT_DIR/scripts:/app/scripts:ro" \
    -v "$PROJECT_DIR/src:/app/src:ro" \
    --shm-size=8g \
    orthrus-benchmark:latest

echo ""
echo "=== Benchmark complete! ==="
echo "Results saved to: $PROJECT_DIR/results/"
ls -la "$PROJECT_DIR/results/" 2>/dev/null || echo "(no results yet)"
