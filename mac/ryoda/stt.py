"""Speech-to-text: OFFLINE whisper.cpp. No network, no API key, no per-minute cost.

Backend = native `whisper-cli` binary (whisper.cpp), invoked via subprocess.
Model weights are a local file (default `mac/models/ggml-small.en.bin`); nothing is
downloaded at runtime. Contract unchanged: raw s16le 16 kHz mono PCM in -> text out,
raises STTError on failure. `token`/`url` are accepted for backward compatibility and
IGNORED (this branch dropped ElevenLabs; STT_TOKEN is no longer used).
"""
import atexit
import math
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit

import requests

from . import settings
from .audio import create_wav

# whisper's encoder window is 1500 positions == 30 s, i.e. 50 positions/second.
# `-ac` must be >= ceil(audio_seconds * 50) or the decoder loops (see audio_ctx_for).
_AUDIO_CTX_PER_SEC = 50.0
_MIN_AUDIO_CTX = 256       # ~5.1 s; also the floor for sub-second utterances
_MAX_AUDIO_CTX = 1500      # 30 s = whisper's native window

# Backward-compatible module constants (now offline; see settings).
STT_MODEL = settings.WHISPER_CPP_MODEL
WHISPER_CPP_BIN = settings.WHISPER_CPP_BIN
WHISPER_CPP_MODEL = settings.WHISPER_CPP_MODEL

# Persistent-server state (opt-in via WHISPER_CPP_SERVER=1). One process for the whole
# app run; falls back to one-shot whisper-cli if it cannot start or a request fails.
_SERVER_LOCK = threading.Lock()
_server_proc = None
_server_disabled = False
_server_warned = False

atexit.register(lambda: _stop_server())


class STTError(RuntimeError):
    pass


# whisper.cpp may emit `[hh:mm:ss.mmm --> hh:mm:ss.mmm]` timestamps + `[SPEAKER_TURN]`.
_TIMESTAMP_RE = re.compile(r"\[\d{2}:\d{2}:\d{2}\.\d{3}\s*-->\s*\d{2}:\d{2}:\d{2}\.\d{3}\]\s*")
# Non-speech annotations: `(beep)`, `[BLANK_AUDIO]`, `[MUSIC]`, `[NOISE]`, `*coughing*`.
# whisper.cpp emits these on silence/noise; they must never become a user turn.
_ANNOTATION_RE = re.compile(r"\[[^\[\]]*\]|\([^()]*\)|\*[^*]*\*")
_WS_RE = re.compile(r"\s+")


def audio_ctx_for(pcm, sample_rate=None, sample_width=None):
    """Smallest safe `-ac` (audio context, in encoder positions) for this PCM.

    whisper-cli runs the encoder over a FIXED window. If the window is smaller than
    the audio it does not truncate cleanly: the decoder degenerates into repetition
    loops ("can you explain how a kidney can be explained" x20), and that text then
    reaches the LLM and TTS. 50 positions/second + 10% headroom, clamped to 30 s.

    A tight window is also faster: a 3.5 s question decodes in ~1.3 s at -ac 256 vs
    ~1.6 s at a fixed 512 (measured on a 4-core i5-10310U).
    """
    sr = int(sample_rate or settings.SAMPLE_RATE)
    sw = int(sample_width or settings.SAMPLE_WIDTH)
    seconds = len(pcm) / float(sr * sw)
    return max(_MIN_AUDIO_CTX,
               min(_MAX_AUDIO_CTX, int(math.ceil(seconds * _AUDIO_CTX_PER_SEC * 1.1)) + 16))


def audio_seconds(pcm, sample_rate=None, sample_width=None):
    sr = int(sample_rate or settings.SAMPLE_RATE)
    sw = int(sample_width or settings.SAMPLE_WIDTH)
    return len(pcm) / float(sr * sw)


def has_repetition_loop(text, min_repeats=3, max_period=12):
    """True when the decoder looped: one run of words repeats `min_repeats`+ times.

    Periods are searched up to `max_period` words, because the repeated unit is
    arbitrary ("can you explain how a kidney can be explained" is period 9).
    whisper.cpp's temperature fallback does NOT recover from these (measured: 33.6 s
    and still looping on an 18 s clip decoded with a 10 s window), and the output is
    long enough to look like a real answer to the LLM, so detect it explicitly.
    """
    words = re.findall(r"[a-z0-9']+", text.lower())
    total = len(words)
    if total < max(9, min_repeats * 2):
        return False
    for period in range(2, max_period + 1):
        i = 0
        while i + period * min_repeats <= total:
            reps = 1
            j = i + period
            while j + period <= total and words[j:j + period] == words[i:i + period]:
                reps += 1
                j += period
            if reps >= min_repeats and period * reps >= 9:
                return True
            i += 1
    return False


def _run_whisper(bin_path, model_path, pcm, lang, threads, timeout, audio_ctx, prompt=None):
    """One whisper-cli invocation on this PCM; returns raw (uncleaned) text."""
    # App already produces 16 kHz mono s16le; wrap as WAV for whisper.cpp.
    wav_bytes = create_wav(pcm).getvalue()
    with tempfile.TemporaryDirectory(prefix="ryoda-whisper-") as td:
        td = Path(td)
        wav_path = td / "input.wav"
        wav_path.write_bytes(wav_bytes)
        out_base = td / "out"
        args = _build_args(bin_path, str(model_path), str(wav_path), str(out_base),
                           lang, threads, audio_ctx=audio_ctx, prompt=prompt)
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
        return _read_output(out_base, proc.stdout or "")


def server_endpoint():
    """Base URL of the persistent server: external if configured, else the local one."""
    if settings.WHISPER_CPP_SERVER_URL:
        return settings.WHISPER_CPP_SERVER_URL
    return "http://%s:%d" % (settings.WHISPER_CPP_SERVER_HOST,
                             int(settings.WHISPER_CPP_SERVER_PORT))


def _stop_server():
    global _server_proc
    proc, _server_proc = _server_proc, None
    if proc is None or proc.poll() is not None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=5)
    except (subprocess.TimeoutExpired, OSError):
        try:
            proc.kill()
        except OSError:
            pass


def _disable_server(exc):
    global _server_disabled, _server_warned
    if not _server_warned:
        print(f"[STT] whisper-server unavailable ({exc}); "
              "falling back to whisper-cli per utterance.", file=sys.stderr, flush=True)
        _server_warned = True
    _server_disabled = True
    _stop_server()


def _server_bin():
    """`whisper-server` next to whisper-cli, or on PATH."""
    try:
        sibling = Path(_resolve_bin(settings.WHISPER_CPP_BIN)).with_name("whisper-server")
        if sibling.is_file() and os.access(sibling, os.X_OK):
            return str(sibling)
    except STTError:
        pass
    found = shutil.which("whisper-server")
    if found:
        return found
    raise STTError(
        "whisper-server not found next to whisper-cli; build whisper.cpp with "
        "WHISPER_BUILD_SERVER=ON or set WHISPER_CPP_BIN to the built whisper-server's "
        "sibling. See mac/WHISPER_CPP.md."
    )


def _wait_for_server(proc, host, port, deadline):
    while True:
        if proc is not None and proc.poll() is not None:
            raise STTError("whisper-server exited during startup")
        try:
            with socket.create_connection((host, port), timeout=0.25):
                return
        except OSError:
            if time.monotonic() >= deadline:
                raise STTError(
                    f"whisper-server did not accept connections on {host}:{port} within "
                    f"{settings.WHISPER_CPP_SERVER_START_TIMEOUT:.0f}s")
            time.sleep(0.05)


def ensure_server(model_path=None, threads=None, start_timeout=None):
    """Start (or verify) the persistent whisper-server. Returns its base URL.

    Raises STTError; callers fall back to the one-shot CLI. The model is loaded once
    here (~1.4s measured), instead of on every utterance.
    """
    global _server_proc
    if not settings.WHISPER_CPP_SERVER:
        raise STTError("persistent server is disabled (WHISPER_CPP_SERVER=0)")
    if _server_disabled:
        raise STTError("server disabled after an earlier failure")

    with _SERVER_LOCK:
        if _server_proc is not None and _server_proc.poll() is None:
            return server_endpoint()

        timeout = (float(start_timeout) if start_timeout is not None
                   else float(settings.WHISPER_CPP_SERVER_START_TIMEOUT))

        if settings.WHISPER_CPP_SERVER_URL:
            parts = urlsplit(settings.WHISPER_CPP_SERVER_URL)
            host = parts.hostname or "127.0.0.1"
            port = parts.port or (443 if parts.scheme == "https" else 80)
            _wait_for_server(None, host, port, time.monotonic() + min(timeout, 10.0))
            return server_endpoint()

        model_path = Path(model_path or _resolve_model(settings.WHISPER_CPP_MODEL))
        threads = max(1, int(threads if threads is not None
                             else settings.WHISPER_CPP_THREADS))
        host = settings.WHISPER_CPP_SERVER_HOST
        port = int(settings.WHISPER_CPP_SERVER_PORT)
        args = [_server_bin(), "-m", str(model_path), "-t", str(threads),
                "--host", host, "--port", str(port),
                "-nt",     # plain text, no timestamps
                "-nf"]     # no temperature fallback (same as the CLI path)
        proc = subprocess.Popen(args, stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL, start_new_session=True)
        try:
            _wait_for_server(proc, host, port, time.monotonic() + timeout)
        except STTError:
            proc.terminate()
            raise
        _server_proc = proc
        print(f"[STT] whisper-server ready on {server_endpoint()} "
              f"({model_path.name}, threads={threads}, pid={proc.pid})", flush=True)
        return server_endpoint()


def prestart_server(model=None, threads=None):
    """Warm the persistent server in the background (call from app startup). Never raises."""
    if not settings.WHISPER_CPP_SERVER:
        return False
    try:
        ensure_server(_resolve_model(model or settings.WHISPER_CPP_MODEL), threads)
        return True
    except (STTError, OSError) as e:
        _disable_server(e)
        return False


def _run_server(pcm, language, timeout, audio_ctx, prompt=None, model=None, threads=None):
    """One /inference request against the persistent server; returns raw text."""
    url = ensure_server(model, threads)
    wav_bytes = create_wav(pcm).getvalue()
    form = {
        "temperature": "0",
        "temperature_inc": "0",      # equivalent to whisper-cli -nf
        "response_format": "json",
        "no_timestamps": "true",
        "language": language,
        "audio_ctx": str(int(audio_ctx)),
    }
    if prompt:
        form["prompt"] = prompt
    resp = requests.post(url + "/inference",
                         files={"file": ("audio.wav", wav_bytes, "audio/wav")},
                         data=form, timeout=timeout)
    resp.raise_for_status()
    try:
        payload = resp.json()
    except ValueError as e:
        raise STTError(f"whisper-server returned invalid JSON: {resp.text[:200]}") from e
    text = payload.get("text") if isinstance(payload, dict) else None
    if text is None:
        raise STTError(f"whisper-server response has no text: {str(payload)[:200]}")
    return text


def transcribe(pcm, *, token=None, model=None, url=None, language=None, timeout=None):
    """pcm: raw s16le 16 kHz mono -> recognized text. Raises STTError on failure.

    OFFLINE. `token`/`url` accepted for backward compatibility; ignored.
    `model`: override local whisper.cpp model path (default settings.WHISPER_CPP_MODEL).
    `language`: ISO-639-1 (default settings.STT_LANGUAGE / WHISPER_CPP_LANGUAGE / 'en';
                'auto' lets whisper.cpp auto-detect).
    `timeout`: whisper-cli wall-clock seconds (default settings.STT_TIMEOUT).

    `-ac` is derived from the PCM length. If the transcript still loops, it retries
    once with whisper's full 30 s window and discards the turn if that loops too.
    """
    model_path = _resolve_model(model or settings.WHISPER_CPP_MODEL)
    lang = _resolve_language(language)
    threads = max(1, int(settings.WHISPER_CPP_THREADS))
    timeout = timeout if timeout is not None else settings.STT_TIMEOUT
    prompt = settings.WHISPER_CPP_PROMPT or None
    audio_ctx = audio_ctx_for(pcm)
    seconds = audio_seconds(pcm)
    use_server = bool(settings.WHISPER_CPP_SERVER)

    def attempt(ctx):
        """One decode: persistent server if enabled, else a fresh whisper-cli run."""
        if use_server and not _server_disabled:
            try:
                return (_run_server(pcm, lang, timeout, ctx, prompt,
                                    model=model_path, threads=threads), "server")
            except (STTError, requests.RequestException, OSError, ValueError) as e:
                _disable_server(e)          # one warning, then CLI for the rest of the run
        raw = _run_whisper(_resolve_bin(settings.WHISPER_CPP_BIN), model_path, pcm,
                           lang, threads, timeout, ctx, prompt)
        return raw, "cli"

    prefix = "persistent server" if use_server else "one-shot CLI"
    print(f"[STT] Transcribing audio (whisper.cpp, offline, {prefix})...")
    started = time.monotonic()
    raw, backend = attempt(audio_ctx)
    text = _clean_text(raw)

    if has_repetition_loop(text) and audio_ctx < _MAX_AUDIO_CTX:
        print("[STT] Repetition loop detected; retrying with the full 30s window...")
        raw, backend = attempt(_MAX_AUDIO_CTX)
        text = _clean_text(raw)
    if has_repetition_loop(text):
        print("[STT] Repetition loop persists; discarding this utterance.", file=sys.stderr)
        text = ""

    elapsed = time.monotonic() - started
    if text:
        print(f"[STT] Recognized in {elapsed:.2f}s ({seconds:.2f}s audio, ac={audio_ctx}, "
              f"threads={threads}, {backend}): {text}")
    else:
        print(f"[STT] No usable recognition after {elapsed:.2f}s "
              f"({seconds:.2f}s audio, ac={audio_ctx}, {backend})")
    return text


def _build_args(bin_path, model, wav_path, out_base, language, threads,
                audio_ctx=_MIN_AUDIO_CTX, prompt=None):
    args = [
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
        # Sized to the audio by audio_ctx_for(); too small a window makes the decoder loop.
        "-ac", str(int(audio_ctx)),
    ]
    if prompt:
        args += ["--prompt", str(prompt)]      # biases domain vocabulary / proper nouns
    return args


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
