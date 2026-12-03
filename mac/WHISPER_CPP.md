# Offline STT on branch `whisper.cpp`

RYODA on this branch uses **whisper.cpp** for speech-to-text instead of ElevenLabs.
**No network, no `STT_TOKEN`, no per-minute cost.** Audio (16 kHz mono s16le) never leaves the machine.

## What you need (one-time setup)

1. A native **`whisper-cli`** binary (whisper.cpp). Either install it or build it.
2. A local **ggml model** file, e.g. `mac/models/ggml-small.en.bin`.

### Easy path

```sh
mac/scripts/setup_whisper_cpp.sh        # clones + builds whisper.cpp + downloads small.en
# then point RYODA at it:
export WHISPER_CPP_BIN="$(pwd)/mac/whisper.cpp/build/bin/whisper-cli"
export WHISPER_CPP_MODEL="$(pwd)/mac/models/ggml-small.en.bin"
```

### Manual

```sh
git clone https://github.com/ggml-org/whisper.cpp mac/whisper.cpp
cd mac/whisper.cpp
cmake -B build -DGGML_METAL=OFF          # CPU-only; safe on hackintosh / non-Apple-Silicon
cmake --build build -j --config Release   # binary: build/bin/whisper-cli (older builds: `main`)
sh ./models/download-ggml-model.sh small.en
```

> **Hackintosh / x86_64:** don't rely on Metal/CoreML/Apple Silicon. CPU-only (`-DGGML_METAL=OFF`)
> works. You need a C++ compiler + CMake. Pick a **small** model (`small.en`) on an Intel i5 and
> measure real-time factor; `medium`/`large-v3-turbo` need more CPU (16 GB RAM is plenty).

## Settings (env)

| Env | Default | Meaning |
|---|---|---|
| `WHISPER_CPP_BIN` | `whisper-cli` | native binary on PATH or absolute path |
| `WHISPER_CPP_MODEL` | `ggml-small.en.bin` | local ggml model file (name in `mac/models`, `models/...`, or abs) |
| `WHISPER_CPP_MODEL_DIR` | `mac/models` | base dir for relative model paths |
| `WHISPER_CPP_LANGUAGE` | `en` | ISO-639-1; `auto` to auto-detect |
| `WHISPER_CPP_THREADS` | `4` | `whisper-cli -t` (≈ physical cores) |
| `STT_LANGUAGE` | _(unset)_ | overrides `WHISPER_CPP_LANGUAGE` (optional ISO-639-1) |
| `STT_TIMEOUT` | `120` | whisper-cli wall-clock seconds |

**Removed on this branch:** `STT_URL`, `STT_TOKEN`, `STT_MODEL` (ElevenLabs cloud). `transcribe()`
still accepts `token`/`url` kwargs but ignores them.

## How it works

`ryoda/stt.py::transcribe(pcm, ...)` wraps raw s16le 16 kHz mono PCM in a temp WAV and runs:

```
whisper-cli -m <model> -f <tmp.wav> -l <lang> -t <threads> -nt -np -otxt -of <tmpbase>
```

reads `<tmpbase>.txt`, strips any timestamps, returns plain text. `STTError` on missing
binary/model, non-zero exit, timeout, or bad output. The `transcribe()` seam and your tests
(`transcribe_fn` injection) are unchanged. `STT_LANGUAGE`, `STT_TIMEOUT`, `STT_BACKEND` preserved.

## Truly offline?

- Model weights are local; whisper.cpp does **no** runtime download. `WHISPER_CPP_MODEL` must point
  at an existing file (model is fetched **once**, at setup).
- This branch's STT makes **no network calls**. The rest of RYODA stays local too: Ollama on
  `localhost`, macOS `say`, local VAD, local ffmpeg. Verify by running with networking disabled.
- **OS-level:** on a hackintosh, macOS itself may still phone home; that's outside this app.
  App-level offline ≠ OS-level guarantee, and offline STT ≠ medical/legal compliance.

## Verify

```sh
cd mac
python3 -m unittest discover -s tests -q      # or: python3 -m pytest
python3 main.py --use-system-mic               # speak; watch [STT] Recognized
```
