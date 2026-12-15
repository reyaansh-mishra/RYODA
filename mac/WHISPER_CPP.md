# STT on branch `whisper.cpp`

RYODA uses **whisper.cpp** for speech-to-text by default (replacing ElevenLabs).
**No network, no `STT_TOKEN`, no per-minute cost.** Audio (16 kHz mono s16le) never leaves the machine.

There is also an optional **Apple Speech Recognition** backend (`--use-apple-speech-recog`).
It is **off by default** and is **cloud-based**: audio is uploaded to Apple. See
[Apple Speech Recognition](#apple-speech-recognition-optional-cloud) below.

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
| `STT_TIMEOUT` | `120` | whisper-cli / whisper-server request timeout in seconds |
| `WHISPER_CPP_SERVER` | `1` | keep a persistent `whisper-server` running (model loaded once); `0` = one-shot `whisper-cli` per utterance |
| `WHISPER_CPP_SERVER_URL` | _(unset)_ | talk to an already-running server (e.g. `http://127.0.0.1:8081`) instead of spawning one |
| `WHISPER_CPP_SERVER_HOST` | `127.0.0.1` | bind host for the spawned server |
| `WHISPER_CPP_SERVER_PORT` | `8081` | bind port for the spawned server |
| `WHISPER_CPP_SERVER_START_TIMEOUT` | `60` | seconds to wait for the server to accept connections |

**Removed on this branch:** `STT_URL`, `STT_TOKEN`, `STT_MODEL` (ElevenLabs cloud). `transcribe()`
still accepts `token`/`url` kwargs but ignores them.

## How it works

By default `ryoda/stt.py::transcribe(pcm, ...)` keeps one `whisper-server` process alive for
the whole app run, started in a background thread at app startup from the binary next to
`whisper-cli`. Each utterance is one multipart `POST /inference` with the WAV and
`audio_ctx`, `language`, `prompt`, `temperature=0`. The model stays loaded, so short
utterances take ~0.6-0.8 s instead of ~1.5 s. On any startup/request failure it prints one
warning and falls back to `whisper-cli` automatically; set `WHISPER_CPP_SERVER=0` to force
the one-shot path. The server is terminated on exit.

The one-shot fallback wraps raw s16le 16 kHz mono PCM in a temp WAV and runs:

```
whisper-cli -m <model> -f <tmp.wav> -l <lang> -t <threads> -nt -np -otxt -of <tmpbase>
```

reads `<tmpbase>.txt`, strips any timestamps, returns plain text. `STTError` on missing
binary/model, non-zero exit, timeout, or bad output. The `transcribe()` seam and your tests
(`transcribe_fn` injection) are unchanged. `STT_LANGUAGE`, `STT_TIMEOUT`, `STT_BACKEND` preserved.

## Apple Speech Recognition (optional, CLOUD)

`--use-apple-speech-recog` swaps **only the recognizer**. The mic/UART source, VAD, ring
buffer, Ollama, and `say` are unchanged.

> **Privacy:** by default this backend uses Apple's **cloud** service. Every utterance is
> uploaded to Apple. It needs a network connection, and RYODA prints a one-time banner when
> the backend is selected. Use the default whisper.cpp backend (or `APPLE_STT_ON_DEVICE=1`)
> if audio must stay local.

### One-time build

```sh
mac/scripts/build_apple_stt.sh       # -> mac/bin/AppleSTT.app (macOS + Xcode CLT only)
```

The helper is a small Swift binary wrapped in an app bundle. The bundle matters: macOS TCC
only shows the Speech Recognition permission prompt for a bundled app launched through
LaunchServices, not for a bare CLI binary. The first run asks for permission; approve it.
Ad-hoc code signing means **rebuilding re-prompts**, by design.

### Run

```sh
python3 main.py --use-system-mic --use-apple-speech-recog
# or: STT_BACKEND=apple python3 main.py --use-system-mic
```

If the helper is missing, permission is denied, or the network drops, RYODA falls back to
offline whisper.cpp (set `APPLE_STT_FALLBACK=0` to make failures fatal instead).

| Env | Default | Meaning |
|---|---|---|
| `APPLE_STT_APP` | `mac/bin/AppleSTT.app` | helper bundle built by `build_apple_stt.sh` |
| `APPLE_STT_LOCALE` | `en-IN` | Apple locale; use a full locale (`en-US`, `en-GB`, ...) |
| `APPLE_STT_ON_DEVICE` | `0` | `1` = require local recognition (no cloud, if supported) |
| `APPLE_STT_FALLBACK` | `1` | fall back to whisper.cpp on any failure |
| `APPLE_STT_TIMEOUT` | `30` | per-request recognition budget (seconds) |
| `APPLE_STT_AUTH_TIMEOUT` | `90` | first-run TCC prompt wait (seconds) |

Implemented in `ryoda/stt_apple.py` + `mac/native/apple-stt/main.swift`. Audio longer than
45 s is split into multiple requests (live mic input is capped at `RYODA_RING_SECONDS`, 10 s).

## Truly offline?

- Model weights are local; whisper.cpp does **no** runtime download. `WHISPER_CPP_MODEL` must point
  at an existing file (model is fetched **once**, at setup).
- The **default** STT backend makes **no network calls**. The rest of RYODA stays local too:
  Ollama on `localhost`, macOS `say`, local VAD, local ffmpeg. Verify by running with
  networking disabled.
- The optional Apple backend is the exception: unless `APPLE_STT_ON_DEVICE=1`, it uploads
  audio to Apple. It is disabled unless you pass `--use-apple-speech-recog` (or set
  `STT_BACKEND=apple`).
- **OS-level:** on a hackintosh, macOS itself may still phone home; that's outside this app.
  App-level offline ≠ OS-level guarantee, and offline STT ≠ medical/legal compliance.

## Verify

```sh
cd mac
python3 -m unittest discover -s tests -q      # or: python3 -m pytest
python3 main.py --use-system-mic               # speak; watch [STT] Recognized
```
