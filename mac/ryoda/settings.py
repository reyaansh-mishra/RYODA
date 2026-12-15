"""Central settings for RYODA.

Single source of truth. Values come from the environment with safe defaults.
NO secrets are committed here. STT defaults to offline whisper.cpp (no STT_TOKEN); the
optional Apple Speech Recognition backend (`STT_BACKEND=apple`) is cloud-based.
"""
import os


def env_bool(name, default=False):
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def env_int(name, default):
    raw = os.environ.get(name)
    return int(raw) if raw not in (None, "") else int(default)


def env_float(name, default):
    raw = os.environ.get(name)
    return float(raw) if raw not in (None, "") else float(default)


# --- Audio / framing (must match ESP mic_test.c output contract) ---
SAMPLE_RATE = env_int("RYODA_SAMPLE_RATE", 16000)
SAMPLE_WIDTH = 2                                  # 16-bit PCM
CHANNELS = 1                                      # mono
FRAME_BYTES = env_int("RYODA_FRAME_BYTES", 640)   # 320 samples = 20 ms @16 kHz
FRAME_MS = FRAME_BYTES * 1000 // (SAMPLE_RATE * SAMPLE_WIDTH)
SYNC = 0xAA
PACKET_TYPE = 0x01
RECORD_SECONDS = env_int("RYODA_RECORD_SECONDS", 5)          # local audio.wav mode bound (informational)
RING_SECONDS = env_int("RYODA_RING_SECONDS", 10)
RING_CAPACITY_BYTES = SAMPLE_RATE * SAMPLE_WIDTH * RING_SECONDS

# --- Serial / ESP32 UART ---
SERIAL_PORT = os.environ.get("SERIAL_PORT") or None          # None -> auto-detect
BAUDRATE = env_int("BAUDRATE", 115200)
# Default was a hardcoded USE_UART=True; now an explicit env, still default on.
USE_UART = env_bool("RYODA_USE_UART", True)
# Silence still produces frames, so "no valid frame for N seconds" means the
# link is dead. Raise SerialError instead of blocking forever.
SERIAL_STALL_TIMEOUT = env_float("RYODA_SERIAL_STALL_TIMEOUT", 3.0)
SERIAL_MAX_STALLS = env_int("RYODA_SERIAL_MAX_STALLS", 3)     # consecutive stalls before giving up
# After TTS ends, discard this much freshly-buffered audio before VAD:
# the ESP's TX FIFO backlog and the room's reverb tail.
ECHO_GUARD_MS = env_int("RYODA_ECHO_GUARD_MS", 300)

# --- System-mic source (`--use-system-mic`; same route as UART, mic instead of serial) ---
# None -> system default input device. macOS avfoundation name/index; Linux PulseAudio source.
MIC_DEVICE = os.environ.get("RYODA_MIC_DEVICE") or None
MIC_FFMPEG_BIN = os.environ.get("RYODA_MIC_FFMPEG") or None   # None -> ffmpeg on PATH

# --- VAD (webrtcvad; 20 ms / 640 B frames @16 kHz) ---
WEBRTCVAD_MODE = env_int("WEBRTCVAD_MODE", 3)                # 0..3
VAD_START_FRAMES = env_int("VAD_START_FRAMES", 3)
VAD_END_SILENCE_MS = env_int("VAD_END_SILENCE_MS", 300)
VAD_MIN_SPEECH_MS = env_int("VAD_MIN_SPEECH_MS", 100)
VAD_PRE_ROLL_MS = env_int("VAD_PRE_ROLL_MS", 20)
PRE_ROLL_BYTES = SAMPLE_RATE * SAMPLE_WIDTH * VAD_PRE_ROLL_MS // 1000

# --- STT backend selection ---
# "whisper.cpp" (default): OFFLINE local native binary, no network, no API key.
# "apple": Apple Speech Recognition (macOS only). CLOUD by default -- see APPLE_STT_*.
# `--use-apple-speech-recog` overrides this for one run; it swaps ONLY the recognizer.
STT_BACKEND = os.environ.get("STT_BACKEND", "whisper.cpp").strip().lower()
_MAC_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# --- STT: Apple Speech Recognition (`--use-apple-speech-recog`) ---
# Implemented as a small Swift helper launched through LaunchServices (TCC only prompts
# for a bundled app). Build once with `mac/scripts/build_apple_stt.sh`.
#
# !! PRIVACY: with the default below, every utterance is uploaded to Apple's servers.
#    That is the opposite of whisper.cpp. Set APPLE_STT_ON_DEVICE=1 to stay local when
#    the locale has an on-device model, or leave STT_BACKEND=whisper.cpp for offline.
APPLE_STT_APP = os.environ.get("APPLE_STT_APP") or os.path.join(
    _MAC_ROOT, "bin", "AppleSTT.app")
APPLE_STT_LOCALE = os.environ.get("APPLE_STT_LOCALE", "en-IN")   # full locale, e.g. en-IN / en-US
APPLE_STT_ON_DEVICE = env_bool("APPLE_STT_ON_DEVICE", False)     # False = CLOUD (Apple servers)
APPLE_STT_FALLBACK = env_bool("APPLE_STT_FALLBACK", True)        # fall back to whisper.cpp on failure
APPLE_STT_TIMEOUT = env_float("APPLE_STT_TIMEOUT", 30.0)         # per-request recognition budget
APPLE_STT_AUTH_TIMEOUT = env_float("APPLE_STT_AUTH_TIMEOUT", 90.0)  # first-run TCC prompt wait

# --- STT: OFFLINE whisper.cpp (native `whisper-cli`). No network, no API key, no per-minute cost. ---
# `transcribe()` keeps the RYODA contract; backend = local native binary + local model file.
WHISPER_CPP_BIN = os.environ.get("WHISPER_CPP_BIN", "whisper-cli")   # native binary on PATH or absolute path
WHISPER_CPP_MODEL = os.environ.get("WHISPER_CPP_MODEL", "ggml-small.en.bin")  # local ggml model (name in WHISPER_CPP_MODEL_DIR, `models/...`, or abs)
WHISPER_CPP_MODEL_DIR = os.environ.get("WHISPER_CPP_MODEL_DIR") or os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
WHISPER_CPP_LANGUAGE = os.environ.get("WHISPER_CPP_LANGUAGE", "en")   # ISO-639-1; 'auto' to auto-detect
WHISPER_CPP_THREADS = env_int("WHISPER_CPP_THREADS", 4)               # whisper-cli -t; ~ your physical cores
# Optional initial prompt (`--prompt`): biases decoding toward your vocabulary and
# proper nouns (e.g. "Reyaansh", "YODA", "NOTTO", "cadaver"). Keep it SHORT; it is
# prepended to every decode and can bias silence/noise into those words, so it is
# off by default. Max ~half the text context.
WHISPER_CPP_PROMPT = os.environ.get("WHISPER_CPP_PROMPT") or ""
# Persistent `whisper-server` (model stays loaded -> no ~1s model load per utterance).
# ON by default on this branch: measured 0.6-0.8s per utterance vs 1.3-1.6s for the
# one-shot CLI. If the server cannot start or a request fails, transcribe() falls back
# to whisper-cli automatically. Set WHISPER_CPP_SERVER=0 to force the CLI path.
WHISPER_CPP_SERVER = env_bool("WHISPER_CPP_SERVER", True)
# Point at an already-running server to skip spawning one (e.g. a shared instance).
WHISPER_CPP_SERVER_URL = os.environ.get("WHISPER_CPP_SERVER_URL", "").strip().rstrip("/")
WHISPER_CPP_SERVER_HOST = os.environ.get("WHISPER_CPP_SERVER_HOST", "127.0.0.1")
WHISPER_CPP_SERVER_PORT = env_int("WHISPER_CPP_SERVER_PORT", 8081)
WHISPER_CPP_SERVER_START_TIMEOUT = env_float("WHISPER_CPP_SERVER_START_TIMEOUT", 60.0)
STT_LANGUAGE = os.environ.get("STT_LANGUAGE") or None         # optional ISO-639-1; overrides WHISPER_CPP_LANGUAGE
STT_TIMEOUT = env_float("STT_TIMEOUT", 120.0)                 # whisper-cli wall-clock seconds (local can be slower)
# Removed on this branch: STT_URL / STT_TOKEN / STT_MODEL (ElevenLabs cloud). Nothing is sent off-device.

# --- LLM: local Ollama, fully offline (no API keys) ---
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434/api/chat")
# Measured winner on this CPU-only box: Q4_K_M beats Q8_0 (2.4x faster prefill,
# ~25% faster decode) and 2B is the only size that leaves room for the 8k context.
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen3.5:2b-q4_K_M")
# First-byte/read timeout. Prefilling system + the stable reference block can take
# 60-90s on CPU under load, so 120s is too tight. Env override preserved.
OLLAMA_TIMEOUT = env_float("OLLAMA_TIMEOUT", 300.0)
# Startup model load + stable-prefix prefill gets its own budget. MUST be long enough
# for warmup to FINISH server-side: a short timeout abandons the request while Ollama
# keeps working on its single `-np 1` slot, and the first real turn then queues behind
# it AND re-prefills, inflating time-to-first-token. Defaults to OLLAMA_TIMEOUT.
# Env override preserved (`OLLAMA_WARMUP_TIMEOUT`).
OLLAMA_WARMUP_TIMEOUT = env_float("OLLAMA_WARMUP_TIMEOUT", OLLAMA_TIMEOUT)
OLLAMA_KEEP_ALIVE = os.environ.get("OLLAMA_KEEP_ALIVE", "24h")
# Prewarm the model AND the stable prompt prefix at startup, so the first real turn
# only has to process its new user message. `--no-preload` / RYODA_PRELOAD=0 skips it.
PRELOAD = env_bool("RYODA_PRELOAD", True)
# Cap generated tokens per reply. -1 = unlimited. On CPU generation is ~12.5 tok/s
# (measured, 2B Q4_K_M on a 4-core i5-10310U), so a verbose answer dominates
# wall-clock AND inflates next-turn prefill; 200 keeps ~16 s as the worst case and
# still fits a multi-part answer. (warmup always sends num_predict=1.)
OLLAMA_NUM_PREDICT = env_int("OLLAMA_NUM_PREDICT", 200)    # -1 = unlimited
# Context window (tokens) ALWAYS sent to Ollama. Ollama's own default is 4096, too
# small for system + injected extra_info + full retained history; too small silently
# truncates the EARLIEST prompt content -> conversational memory loss. Must exceed
# worst-case payload; model supports 131072. Env override preserved.
OLLAMA_NUM_CTX = env_int("OLLAMA_NUM_CTX", 8192)
# Prompt-processing batch size. Ollama re-evaluates the last `num_batch` prompt tokens
# even on a cache hit, so a smaller batch makes the first token after the startup
# prewarm much faster. Must stay identical between `warmup_llm` and `ask_ai`: changing
# it reloads the runner and drops the cached prefix. Trade-off: full re-prefills (first
# cold start, history-trim jumps) are slower with a small batch.
OLLAMA_NUM_BATCH = env_int("OLLAMA_NUM_BATCH", 32)
OLLAMA_TEMPERATURE = env_float("OLLAMA_TEMPERATURE", 0.2)
OLLAMA_SEED = env_int("OLLAMA_SEED", 42)
OLLAMA_TOP_P = env_float("OLLAMA_TOP_P", 0.1)
OLLAMA_TOP_K = env_int("OLLAMA_TOP_K", 5)
# env override; None -> use prompts.ORGAN_DONATION_SYSTEM_PROMPT
OLLAMA_SYSTEM = os.environ.get("OLLAMA_SYSTEM") or None

# --- Drop-in extra info (NOT system prompt; separate reference data; auto-source `.md`) ---
EXTRA_INFO_DIR = os.environ.get("RYODA_EXTRA_INFO_DIR") or None     # default: mac/extra_info
# `stable` (default) builds ONE fixed reference block for the whole conversation, so the
# prompt prefix never changes and Ollama can reuse its KV cache instead of re-prefilling
# ~1-2k tokens every turn. `auto` is the legacy per-query retrieval (faster first token on
# a cold, unrelated topic, but it changes the prefix each turn -> full re-prefill).
# Other modes: `catalog` (file names only), `all` (same as stable), `off`.
EXTRA_INFO_MODE = os.environ.get("RYODA_EXTRA_INFO_MODE", "stable").strip().lower()
EXTRA_INFO_ROLE = os.environ.get("RYODA_EXTRA_INFO_ROLE", "user")   # NOT `system`; separate message
EXTRA_INFO_TOP_K = env_int("RYODA_EXTRA_INFO_TOP_K", 4)             # legacy `auto` mode only
EXTRA_INFO_CHUNK_CHARS = env_int("RYODA_EXTRA_INFO_CHUNK_CHARS", 1600)
EXTRA_INFO_MAX_CHARS = env_int("RYODA_EXTRA_INFO_MAX_CHARS", 12000) # cap on the injected reference block

# --- Conversation ---
# Keep the whole session's history if it fits: a trim changes the prompt prefix, so
# Ollama must re-prefill the retained window (measured ~6-8s for 10 messages on the
# 4-core i5). 100 messages is ~2.5-4k tokens, still well inside num_ctx=8192 with the
# ~1.4k-token reference block. -1 = unlimited (do not exceed num_ctx).
MAX_HISTORY_MESSAGES = env_int("RYODA_MAX_HISTORY", 100)
# When MAX_HISTORY_MESSAGES is exceeded, drop this many messages at once (0 = half
# the cap). Larger jumps = fewer full re-prefills (better cache reuse), but more
# context dropped per jump. Kept in sync with llm._history_start.
HISTORY_TRIM_JUMP = env_int("RYODA_HISTORY_TRIM_JUMP", 0)
SPEECH_QUIT_WORDS = ("quit", "exit", "q")

# --- Streaming TTS: macOS `say`. NOT portable. Speaks AI output as it streams. ---
SPEAK = env_bool("RYODA_SPEAK", True)                        # AI reply -> spoken; still printed
SAY_BIN = os.environ.get("RYODA_SAY_BIN", "/usr/bin/say")
# NOTE: `say` exits 0 when the voice is MISSING and silently speaks in the system
# default voice, so tts.py warns at startup if the configured voice is not installed
# (`say -v '?'`). "Nicky (Enhanced)" is an intentional choice, but it must be downloaded
# on each machine (System Settings > Accessibility > Spoken Content > System Voice);
# fall back with RYODA_SAY_VOICE="Rishi" (en_IN, ships with macOS) if it is missing.
SAY_VOICE = os.environ.get("RYODA_SAY_VOICE") or "Nicky (Enhanced)"   # default say -v "Nicky (Enhanced)"
SAY_RATE = env_int("RYODA_SAY_RATE", 0) or None              # words/min; 0/None = system default
# Extra raw args appended after built-ins, before `-f -`. e.g. RYODA_SAY_ARGS='-v "Rishi" -r 200'
SAY_ARGS = os.environ.get("RYODA_SAY_ARGS", "").strip()
SAY_WORDS_PER_CHUNK = env_int("RYODA_SAY_WORDS_PER_CHUNK", 1)  # default 1; chunk size in WORDS (or NO. OF SENTENCES if sentence mode)
SAY_CHUNK_UNIT = os.environ.get("RYODA_SAY_CHUNK_UNIT", "words").strip().lower()  # "words" | "sentences"
SAY_USE_SENTENCES = env_bool("RYODA_SAY_USE_SENTENCES", True)     # default: SAY_WORDS_PER_CHUNK -> NO. OF SENTENCES

# --- Persistence: conversation saved on a macOS RAM disk (fallback: temp dir) ---
RAMDISK_MOUNT = os.environ.get("RAMDISK_MOUNT", "/Volumes/RYODA_RAM")
RAMDISK_SECTORS = env_int("RAMDISK_SECTORS", 8192)           # 512-byte sectors; 8192 = 4 MiB
CONVO_FILE = os.environ.get("RYODA_CONVO_FILE") or None      # explicit path overrides ramdisk
CONVO_NAME = os.environ.get("RYODA_CONVO_NAME", "convo.json")
RYODA_FRESH = env_bool("RYODA_FRESH", False)
# Load/save the conversation across runs. OFF by default: a long saved convo is what
# makes a cold start expensive (30 turns ≈ 900 extra prefill tokens, ~30s at ~30 tok/s),
# and a fresh prefix also matches Ollama's cache exactly on every launch. Within a run,
# history still grows normally. Set RYODA_PERSIST_CONVO=1 to resume saved turns.
PERSIST_CONVO = env_bool("RYODA_PERSIST_CONVO", False)
