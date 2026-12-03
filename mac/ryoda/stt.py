"""Speech-to-text: OFFLINE whisper.cpp. No network, no API key, no per-minute cost.

Backend = native `whisper-cli` binary (whisper.cpp), invoked via subprocess.
Model weights are a local file (default `mac/models/ggml-small.en.bin`); nothing is
downloaded at runtime. Contract unchanged: raw s16le 16 kHz mono PCM in -> text out,
raises STTError on failure. `token`/`url` are accepted for backward compatibility and
IGNORED (this branch dropped ElevenLabs; STT_TOKEN is no longer used).
"""
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from . import settings
from .audio import create_wav

# Backward-compatible module constants (now offline; see settings).
STT_MODEL = settings.WHISPER_CPP_MODEL
WHISPER_CPP_BIN = settings.WHISPER_CPP_BIN
WHISPER_CPP_MODEL = settings.WHISPER_CPP_MODEL


class STTError(RuntimeError):
    pass


# whisper.cpp may emit `[hh:mm:ss.mmm --> hh:mm:ss.mmm]` timestamps + `[SPEAKER_TURN]`.
_TIMESTAMP_RE = re.compile(r"\[\d{2}:\d{2}:\d{2}\.\d{3}\s*-->\s*\d{2}:\d{2}:\d{2}\.\d{3}\]\s*")
# Non-speech annotations: `(beep)`, `[BLANK_AUDIO]`, `[MUSIC]`, `[NOISE]`, `*coughing*`.
# whisper.cpp emits these on silence/noise; they must never become a user turn.
_ANNOTATION_RE = re.compile(r"\[[^\[\]]*\]|\([^()]*\)|\*[^*]*\*")
_WS_RE = re.compile(r"\s+")


def transcribe(pcm, *, token=None, model=None, url=None, language=None, timeout=None):
    """pcm: raw s16le 16 kHz mono -> recognized text. Raises STTError on failure.

    OFFLINE. `token`/`url` accepted for backward compatibility; ignored.
    `model`: override local whisper.cpp model path (default settings.WHISPER_CPP_MODEL).
    `language`: ISO-639-1 (default settings.STT_LANGUAGE / WHISPER_CPP_LANGUAGE / 'en';
                'auto' lets whisper.cpp auto-detect).
    `timeout`: whisper-cli wall-clock seconds (default settings.STT_TIMEOUT).
    """
    bin_path = _resolve_bin(settings.WHISPER_CPP_BIN)
    model_path = _resolve_model(model or settings.WHISPER_CPP_MODEL)
    lang = _resolve_language(language)
    threads = max(1, int(settings.WHISPER_CPP_THREADS))
    timeout = timeout if timeout is not None else settings.STT_TIMEOUT

    # App already produces 16 kHz mono s16le; wrap as WAV for whisper.cpp.
    wav_bytes = create_wav(pcm).getvalue()

    print("[STT] Transcribing audio (whisper.cpp, offline)...")
    with tempfile.TemporaryDirectory(prefix="ryoda-whisper-") as td:
        td = Path(td)
        wav_path = td / "input.wav"
        wav_path.write_bytes(wav_bytes)
        out_base = td / "out"
        args = _build_args(bin_path, str(model_path), str(wav_path), str(out_base), lang, threads)
        try:
            proc = subprocess.run(args, capture_output=True, text=True, timeout=timeout, check=False)
        except subprocess.TimeoutExpired as e:
            raise STTError(f"whisper-cli timed out after {timeout}s") from e
        except OSError as e:
            raise STTError(f"failed to run whisper-cli ({bin_path}): {e}") from e
        if proc.returncode != 0:
            raise STTError(
                f"whisper-cli exited {proc.returncode}: {(proc.stderr or '').strip()[:500]}"
            )
        raw = _read_output(out_base, proc.stdout or "")

    text = _clean_text(raw)
    print(f"[STT] Recognized: {text}")
    return text


def _build_args(bin_path, model, wav_path, out_base, language, threads):
    return [
        bin_path,
        "-m", model,
        "-f", wav_path,
        "-l", language,
        "-t", str(threads),
        "-nt",          # no timestamps
        "-np",          # no prints (keep stdout clean; we read the .txt output)
        "-otxt",        # write plain-text output
        "-of", out_base,
        "-bs", "1", "-bo", "1",   # greedy decode, no beam search
        "-fa",                    # flash attention
        "-nf",                    # no temperature fallback (avoids re-decodes on shaky audio)
        "-ac", "512",             # shrink audio ctx (see warning below)
    ]


def _resolve_bin(name):
    name = os.path.expandvars(os.path.expanduser(str(name)))
    found = shutil.which(name)
    if found:
        return found
    if os.path.isfile(name) and os.access(name, os.X_OK):
        return os.path.abspath(name)
    raise STTError(
        f"whisper-cli not found (WHISPER_CPP_BIN={name!r}); build whisper.cpp or install the binary. "
        "See mac/WHISPER_CPP.md."
    )


def _resolve_model(model):
    raw = os.path.expandvars(os.path.expanduser(str(model)))
    p = Path(raw)
    if p.is_file():
        return p.resolve()
    candidates = []
    if not p.is_absolute():
        model_dir = Path(os.path.expandvars(os.path.expanduser(settings.WHISPER_CPP_MODEL_DIR)))
        mac_root = Path(__file__).resolve().parent.parent
        candidates.append(model_dir / p)
        candidates.append(mac_root / p)
        candidates.append(mac_root / "models" / p)
        if p.parts and p.parts[0] == "models":  # avoid models/models
            stripped = Path(*p.parts[1:])
            candidates.append(model_dir / stripped)
            candidates.append(mac_root / "models" / stripped)
    for c in candidates:
        if c.is_file():
            return c.resolve()
    raise STTError(
        f"whisper.cpp model not found: {model!r}; set WHISPER_CPP_MODEL to a local ggml .bin "
        "(e.g. mac/models/ggml-small.en.bin). See mac/WHISPER_CPP.md."
    )


def _resolve_language(language):
    if language is None:
        language = settings.STT_LANGUAGE or settings.WHISPER_CPP_LANGUAGE or "en"
    language = str(language).strip() or "en"
    return language


def _read_output(out_base, stdout):
    txt = Path(str(out_base) + ".txt")
    try:
        if txt.is_file():
            return txt.read_text(encoding="utf-8", errors="replace")
    except OSError:
        pass
    return stdout


def _clean_text(text):
    text = text.replace("[SPEAKER_TURN]", " ")
    text = _TIMESTAMP_RE.sub("", text)
    text = _ANNOTATION_RE.sub(" ", text)
    text = _WS_RE.sub(" ", text).strip()
    # Annotation- or punctuation-only output ("(beep)", "[BLANK_AUDIO]", "...") is
    # not speech. Return empty so callers skip the turn instead of asking the LLM.
    if not any(ch.isalnum() for ch in text):
        return ""
    return text
