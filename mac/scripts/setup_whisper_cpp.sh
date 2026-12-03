#!/bin/sh
# One-time setup for offline whisper.cpp STT (branch `whisper.cpp`).
# Builds native `whisper-cli` (CPU-only; safe on hackintosh / non-Apple-Silicon) + downloads a model.
# Requires: git, CMake, a C++ compiler. NO recurring cost; model fetched once.
set -eu

MAC_DIR=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
WHISPER_DIR="$MAC_DIR/whisper.cpp"
MODEL_DIR="$MAC_DIR/models"
MODEL_NAME="${WHISPER_CPP_MODEL_NAME:-small.en}"     # tiny.en | base.en | small.en | medium.en | large-v3-turbo
METAL="${WHISPER_CPP_METAL:-OFF}"                    # OFF = CPU-only; ON only on a working Apple-Metal Mac
REF="${WHISPER_CPP_REF:-}"                           # optional git tag/commit to pin

mkdir -p "$MODEL_DIR"

if [ ! -d "$WHISPER_DIR" ]; then
  git clone https://github.com/ggml-org/whisper.cpp "$WHISPER_DIR"
fi
if [ -n "$REF" ]; then
  git -C "$WHISPER_DIR" checkout "$REF"
fi

cmake -B "$WHISPER_DIR/build" -S "$WHISPER_DIR" -DGGML_METAL="$METAL" -DCMAKE_BUILD_TYPE=Release
cmake --build "$WHISPER_DIR/build" -j --config Release

# Download model once into mac/models/
( cd "$WHISPER_DIR" && sh ./models/download-ggml-model.sh "$MODEL_NAME" )
cp "$WHISPER_DIR/models/ggml-$MODEL_NAME.bin" "$MODEL_DIR/ggml-$MODEL_NAME.bin" 2>/dev/null || \
  find "$WHISPER_DIR/models" -maxdepth 1 -name "ggml-$MODEL_NAME*.bin" -exec cp {} "$MODEL_DIR/" \;

BIN="$WHISPER_DIR/build/bin/whisper-cli"
echo
echo "Built: $BIN"
echo "Model: $MODEL_DIR/ggml-$MODEL_NAME.bin"
echo
echo "Add to your environment:"
echo "  export WHISPER_CPP_BIN=\"$BIN\""
echo "  export WHISPER_CPP_MODEL=\"$MODEL_DIR/ggml-$MODEL_NAME.bin\""
