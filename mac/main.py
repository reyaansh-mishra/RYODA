"""RYODA mac entrypoint (thin).

The engine lives in the `ryoda` package; app policy in `ryoda.prompts`.
CLI contract preserved: `-t/--text`, `--fresh`, `RYODA_FRESH`, `RYODA_CONVO_FILE`,
`RYODA_CONVO_NAME`, `RAMDISK_*`, `RYODA_USE_UART`, `OLLAMA_*`, `STT_*`, `WHISPER_CPP_*`,
`SERIAL_PORT`, `BAUDRATE`, `WEBRTCVAD_MODE`, `VAD_*`, `RYODA_RING_SECONDS`, `RYODA_MAX_HISTORY`,
`RYODA_PERSIST_CONVO`.
Added: `--use-system-mic` (EXACT SAME route as UART mode, system mic instead of ESP32 serial;
env `RYODA_MIC_DEVICE`, `RYODA_MIC_FFMPEG`), `--prewarm` (pay the cold-start prefill, exit)."""
import sys

from ryoda.cli import main

if __name__ == "__main__":
    sys.exit(main())
