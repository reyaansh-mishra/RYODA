"""Central settings for RYODA.

Single source of truth. Values come from the environment with safe defaults.
NO secrets are committed here: e.g. STT_TOKEN has no default; set it in the env.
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
WEBRTCVAD_MODE = env_int("WEBRTCVAD_MODE", 2)                # 0..3
VAD_START_FRAMES = env_int("VAD_START_FRAMES", 2)
VAD_END_SILENCE_MS = env_int("VAD_END_SILENCE_MS", 300)
VAD_MIN_SPEECH_MS = env_int("VAD_MIN_SPEECH_MS", 100)
VAD_PRE_ROLL_MS = env_int("VAD_PRE_ROLL_MS", 20)
PRE_ROLL_BYTES = SAMPLE_RATE * SAMPLE_WIDTH * VAD_PRE_ROLL_MS // 1000

# --- STT: ElevenLabs (cloud; needs network + key). NOT offline. ---
STT_URL = os.environ.get("STT_URL", "https://api.elevenlabs.io/v1/speech-to-text")
STT_TOKEN = os.environ.get("STT_TOKEN") or None              # no committed default; fail fast if unset
STT_MODEL = os.environ.get("STT_MODEL", "scribe_v2")
STT_LANGUAGE = os.environ.get("STT_LANGUAGE") or None        # optional ISO-639-1
STT_TIMEOUT = env_float("STT_TIMEOUT", 60.0)

# --- LLM: local Ollama, fully offline (no API keys) ---
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434/api/chat")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.2:1b")
OLLAMA_TIMEOUT = env_float("OLLAMA_TIMEOUT", 120.0)
OLLAMA_KEEP_ALIVE = os.environ.get("OLLAMA_KEEP_ALIVE", "30m")
OLLAMA_NUM_PREDICT = -1 # env_int("OLLAMA_NUM_PREDICT", 512)      # -1 = unlimited
OLLAMA_NUM_CTX = env_int("OLLAMA_NUM_CTX", 0)                # 0 = leave Ollama default
OLLAMA_TEMPERATURE = env_float("OLLAMA_TEMPERATURE", 0.0)
OLLAMA_SEED = env_int("OLLAMA_SEED", 42)
OLLAMA_TOP_P = env_float("OLLAMA_TOP_P", 0.1)
OLLAMA_TOP_K = env_int("OLLAMA_TOP_K", 1)
# env override; None -> use prompts.ORGAN_DONATION_SYSTEM_PROMPT
OLLAMA_SYSTEM = os.environ.get("OLLAMA_SYSTEM") or None

# --- Drop-in extra info (NOT system prompt; separate reference data; auto-source `.md`) ---
EXTRA_INFO_DIR = os.environ.get("RYODA_EXTRA_INFO_DIR") or None     # default: mac/extra_info
EXTRA_INFO_MODE = os.environ.get("RYODA_EXTRA_INFO_MODE", "auto").strip().lower()  # auto|off|catalog|all
EXTRA_INFO_ROLE = os.environ.get("RYODA_EXTRA_INFO_ROLE", "user")   # NOT `system`; separate message
EXTRA_INFO_TOP_K = env_int("RYODA_EXTRA_INFO_TOP_K", 4)             # chunks selected per query
EXTRA_INFO_CHUNK_CHARS = env_int("RYODA_EXTRA_INFO_CHUNK_CHARS", 1600)
EXTRA_INFO_MAX_CHARS = env_int("RYODA_EXTRA_INFO_MAX_CHARS", 12000) # total injected reference cap

# --- Conversation ---
MAX_HISTORY_MESSAGES = env_int("RYODA_MAX_HISTORY", 20)      # -1 = unlimited
SPEECH_QUIT_WORDS = ("quit", "exit", "q")

# --- Streaming TTS: macOS `say`. NOT portable. Speaks AI output as it streams. ---
SPEAK = env_bool("RYODA_SPEAK", True)                        # AI reply -> spoken; still printed
SAY_BIN = os.environ.get("RYODA_SAY_BIN", "/usr/bin/say")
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
