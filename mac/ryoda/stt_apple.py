"""Speech-to-text via Apple's Speech framework (macOS only).

This is an OPTIONAL, CLOUD backend selected by `--use-apple-speech-recog` (or
`STT_BACKEND=apple`). It changes ONLY the recognizer: the microphone/UART source, VAD,
ring buffer, LLM, and TTS are untouched.

By default `requiresOnDeviceRecognition = false`, so **audio is uploaded to Apple**.
Set `APPLE_STT_ON_DEVICE=1` for local recognition when the locale has a local model.

Why a subprocess and not PyObjC:
  * Python 3.9 here has no PyObjC `Speech` module and a bare `python3` has no bundle,
    so it cannot carry `NSSpeechRecognitionUsageDescription`.
  * TCC does not prompt for a bare CLI binary at all (`requestAuthorization` returns
    `.notDetermined` forever); it only prompts for a bundled app launched through
    LaunchServices. So `scripts/build_apple_stt.sh` builds `bin/AppleSTT.app`, and this
    module runs it with `open -n -W ... --args ... --out <json>`.

The result file is how we get text back: `open` does not forward the helper's stdout or
exit code, but it does wait for the app (`-W`) and the helper writes one JSON line to
`--out`.

Contract matches `ryoda.stt`: raw s16le 16 kHz mono PCM in -> text out, `STTError` on
failure. If `APPLE_STT_FALLBACK=1` (default), any failure falls back to the offline
whisper.cpp backend so a network blip cannot hang the demo.
"""
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from . import settings
from .audio import create_wav
from .stt import STTError, audio_seconds, has_repetition_loop
from .stt import transcribe as whisper_transcribe

# Apple's file-based recognizer is documented around one minute per request; stay
# comfortably under that. Live use is capped by RING_SECONDS (10 s), so chunking only
# matters for `audio.wav` / --file inputs.
_CHUNK_SECONDS = 45.0

_ANNOUNCED = False


def _bundle_path():
    return Path(settings.APPLE_STT_APP).expanduser()


def announce_backend():
    """Print the cloud disclosure once per process (safe to call repeatedly)."""
    global _ANNOUNCED
    if _ANNOUNCED:
        return
    _ANNOUNCED = True
    where = ("on-device (local)" if settings.APPLE_STT_ON_DEVICE
             else "CLOUD: audio is sent to Apple's servers (NOT offline)")
    fallback = "whisper.cpp" if settings.APPLE_STT_FALLBACK else "disabled"
    print(f"[STT] Apple Speech Recognition: {where}.")
    print(f"[STT]   locale={settings.APPLE_STT_LOCALE}, fallback={fallback}.")


def _split_pcm(pcm):
    sr = int(settings.SAMPLE_RATE)
    sw = int(settings.SAMPLE_WIDTH)
    chunk_bytes = max(1, int(_CHUNK_SECONDS * sr * sw))
    # Round to a whole frame so create_wav() never gets a dangling half-sample.
    chunk_bytes -= chunk_bytes % max(1, sw)
    return [pcm[i:i + chunk_bytes] for i in range(0, len(pcm), chunk_bytes)] or [b""]


def _run_helper(bundle, wav_path, out_path, *, locale, on_device, timeout, auth_timeout):
    """Run AppleSTT.app on one WAV; return {"text": ...} or raise STTError.

    `open -W` waits for the app to exit, but returns 0 regardless of the app's exit
    status, so the --out JSON is the source of truth.
    """
    args = [
        "/usr/bin/open", "-n", "-W", str(bundle), "--args",
        str(wav_path),
        "--locale", str(locale),
        "--timeout", f"{timeout:g}",
        "--auth-timeout", f"{auth_timeout:g}",
        "--out", str(out_path),
    ]
    if on_device:
        args.append("--on-device")

    budget = float(auth_timeout) + float(timeout) + 20.0
    try:
        proc = subprocess.run(args, capture_output=True, text=True, timeout=budget, check=False)
    except subprocess.TimeoutExpired as e:
        raise STTError(f"Apple Speech helper timed out after {budget:.0f}s") from e
    except OSError as e:
        raise STTError(f"failed to launch the Apple Speech helper ({bundle}): {e}") from e

    # `open` can return just before the helper finishes writing (it warns "Unable to
    # block on application" for very fast exits), so give the file a moment.
    deadline = time.monotonic() + 5.0
    while not out_path.exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    if not out_path.exists():
        detail = (proc.stderr or proc.stdout or "").strip()
        raise STTError("Apple Speech helper produced no result"
                       + (f": {detail[:300]}" if detail else ""))

    try:
        payload = json.loads(out_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise STTError(f"unreadable Apple Speech result: {e}") from e
    if payload.get("error"):
        raise STTError(str(payload["error"]))
    text = payload.get("text")
    if text is None:
        raise STTError("Apple Speech result contained no text")
    return text


def _fallback(pcm, language, reason):
    if not settings.APPLE_STT_FALLBACK:
        raise reason
    print(f"[STT] Apple Speech Recognition failed ({reason}); "
          f"falling back to offline whisper.cpp.", file=sys.stderr)
    # Apple takes full locales ("en-IN"); whisper.cpp takes ISO-639-1 ("en").
    whisper_language = None
    if language:
        whisper_language = str(language).replace("_", "-").split("-", 1)[0] or None
    return whisper_transcribe(pcm, language=whisper_language)


def transcribe(pcm, *, token=None, model=None, url=None, language=None, timeout=None):
    """PCM -> text through Apple Speech Recognition.

    `token`/`model`/`url` are accepted for backward compatibility and ignored.
    `language`: pass a full locale (e.g. "en-IN") to override settings.APPLE_STT_LOCALE;
    a bare ISO-639-1 code cannot name an Apple locale and is ignored.
    `timeout`: per-request recognition budget (default settings.APPLE_STT_TIMEOUT).
    """
    if sys.platform != "darwin":
        return _fallback(pcm, language,
                         STTError("Apple Speech Recognition is macOS only"))

    bundle = _bundle_path()
    if not bundle.exists():
        return _fallback(pcm, language, STTError(
            f"Apple Speech helper not built ({bundle}); run "
            f"`mac/scripts/build_apple_stt.sh` once"))

    announce_backend()

    locale = settings.APPLE_STT_LOCALE
    if language and "-" in str(language):
        locale = str(language)
    per_request = float(timeout) if timeout is not None else float(settings.APPLE_STT_TIMEOUT)

    print(f"[STT] Transcribing with Apple Speech Recognition ({locale})...")
    started = time.monotonic()
    chunks = _split_pcm(pcm)
    parts = []

    with tempfile.TemporaryDirectory(prefix="ryoda-apple-stt-") as td:
        td = Path(td)
        for i, chunk in enumerate(chunks):
            wav_path = td / f"input-{i}.wav"
            wav_path.write_bytes(create_wav(chunk).getvalue())
            out_path = td / f"out-{i}.json"
            seconds = audio_seconds(chunk)
            # A 45 s clip over a slow link needs more than the default 30 s.
            request_timeout = max(per_request, seconds + 20.0)
            try:
                parts.append(_run_helper(
                    bundle, wav_path, out_path,
                    locale=locale,
                    on_device=bool(settings.APPLE_STT_ON_DEVICE),
                    timeout=request_timeout,
                    auth_timeout=float(settings.APPLE_STT_AUTH_TIMEOUT),
                ).strip())
            except STTError as e:
                return _fallback(pcm, language, e)

    text = " ".join(p for p in parts if p).strip()
    if has_repetition_loop(text):
        return _fallback(pcm, language, STTError("Apple returned a repetitive transcript"))

    elapsed = time.monotonic() - started
    mode = "on-device" if settings.APPLE_STT_ON_DEVICE else "cloud"
    if text:
        print(f"[STT] Recognized in {elapsed:.2f}s "
              f"({audio_seconds(pcm):.2f}s audio, {len(chunks)} chunk(s), {mode}): {text}")
    else:
        print(f"[STT] No usable recognition after {elapsed:.2f}s "
              f"({audio_seconds(pcm):.2f}s audio, {len(chunks)} chunk(s), {mode})")
    return text
