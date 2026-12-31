#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"

echo "=== [1/5] Configuring NVIDIA Vulkan ICD for Colab ==="
if [ -e /usr/lib64-nvidia/libEGL_nvidia.so.0 ]; then
    apt-get update -qq && apt-get install -y -qq libvulkan1 vulkan-tools >/dev/null
    mkdir -p /etc/vulkan/icd.d
    cat > /etc/vulkan/icd.d/nvidia_icd.json <<'EOF'
{
  "file_format_version": "1.0.0",
  "ICD": {
    "library_path": "/usr/lib64-nvidia/libEGL_nvidia.so.0",
    "api_version": "1.4.312"
  }
}
EOF
    vulkaninfo --summary 2>/dev/null | grep -E "deviceName|driverName|apiVersion" || true
else
    echo "WARNING: /usr/lib64-nvidia/libEGL_nvidia.so.0 not found; wgpu may fall back to CPU."
fi

echo "=== [2/5] Installing Rust toolchain ==="
export PATH="$HOME/.cargo/bin:$PATH"
if ! command -v cargo >/dev/null 2>&1; then
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y -q
    export PATH="$HOME/.cargo/bin:$PATH"
fi
rustc --version
cargo --version

echo "=== [3/5] Building axonr train_chat (--release --features wgpu) ==="
cargo build --release --features wgpu --example train_chat

echo "=== [4/5] Preparing UltraChat 200k dataset ==="
DRIVE_CORPUS="/content/drive/MyDrive/axonr_corpus"
mkdir -p "$REPO_DIR/data/corpus"
if [ -f "$DRIVE_CORPUS/stage_b_chat.txt" ] && [ -f "$DRIVE_CORPUS/eval_chat.txt" ]; then
    echo "Copying dataset from Google Drive ($DRIVE_CORPUS)..."
    cp -f "$DRIVE_CORPUS/eval_chat.txt" "$REPO_DIR/data/corpus/eval_chat.txt"
    cp -f "$DRIVE_CORPUS/stage_b_chat.txt" "$REPO_DIR/data/corpus/stage_b_chat.txt"
elif [ ! -f data/corpus/stage_b_chat.txt ] || [ ! -f data/corpus/eval_chat.txt ]; then
    python3 -m pip install -q datasets huggingface_hub
    python3 scripts/fetch_training_data.py
    if [ -d /content/drive/MyDrive ]; then
        echo "Caching dataset to Google Drive ($DRIVE_CORPUS)..."
        mkdir -p "$DRIVE_CORPUS"
        cp -f "$REPO_DIR/data/corpus/eval_chat.txt" "$DRIVE_CORPUS/eval_chat.txt"
        cp -f "$REPO_DIR/data/corpus/stage_b_chat.txt" "$DRIVE_CORPUS/stage_b_chat.txt"
    fi
else
    echo "Dataset already present in data/corpus/."
fi

echo "=== [5/5] Starting training ==="
if [ -d /content/drive/MyDrive ]; then
    OUT_DIR="/content/drive/MyDrive/axonr_runs/axonr-chat-0.3-128d-q16"
else
    OUT_DIR="$REPO_DIR/runs/axonr-chat-0.3-128d-q16"
fi
mkdir -p "$OUT_DIR"

export AXONR_OUT_DIR="$OUT_DIR"
export AXONR_CHEB="${AXONR_CHEB:-64}"
export AXONR_RANK="${AXONR_RANK:-32}"
export AXONR_LAYERS="${AXONR_LAYERS:-12}"
export AXONR_BATCH_SIZE="${AXONR_BATCH_SIZE:-32}"
export AXONR_STREAM_CHUNK="${AXONR_STREAM_CHUNK:-2048}"
export AXONR_EVAL_EVERY="${AXONR_EVAL_EVERY:-100}"
export AXONR_PATIENCE="${AXONR_PATIENCE:-50}"
export AXONR_LR="${AXONR_LR:-0.006}"
export AXONR_MIN_LR="${AXONR_MIN_LR:-0.001}"

if [ -z "${AXONR_RESUME_DIR:-}" ] && [ -d "$OUT_DIR/checkpoint_latest" ]; then
    export AXONR_RESUME_DIR="$OUT_DIR/checkpoint_latest"
    echo "Resuming from $AXONR_RESUME_DIR"
fi

echo "Output dir: $AXONR_OUT_DIR | cheb=$AXONR_CHEB (d=$((64 + AXONR_CHEB))) | rank=$AXONR_RANK | layers=$AXONR_LAYERS | batch=$AXONR_BATCH_SIZE | chunk=$AXONR_STREAM_CHUNK | eval_every=$AXONR_EVAL_EVERY | patience=$AXONR_PATIENCE | lr=$AXONR_LR"
exec "$REPO_DIR/target/release/examples/train_chat"
