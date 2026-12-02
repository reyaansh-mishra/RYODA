"""Speech-to-text: ElevenLabs (cloud; needs network + key). NOT offline."""
import requests

from . import settings
from .audio import create_wav

STT_URL = settings.STT_URL
STT_MODEL = settings.STT_MODEL


class STTError(RuntimeError):
    pass


def transcribe(pcm, *, token=None, model=None, url=None, language=None, timeout=None):
    """pcm: raw s16le 16 kHz mono -> recognized text. Raises STTError on failure."""
    token = token if token is not None else settings.STT_TOKEN
    if not token:
        raise STTError("STT_TOKEN is required (no committed default); set the environment variable")
    model = model or settings.STT_MODEL
    url = url or settings.STT_URL
    language = language if language is not None else settings.STT_LANGUAGE
    timeout = timeout if timeout is not None else settings.STT_TIMEOUT

    audio = create_wav(pcm)
    headers = {"xi-api-key": token}
    files = {"file": ("audio.wav", audio, "audio/wav")}
    data = {"model_id": model}
    if language:
        data["language_code"] = language

    print("[STT] Transcribing audio (ElevenLabs)...")
    try:
        with requests.post(url, headers=headers, files=files, data=data, timeout=timeout) as response:
            response.raise_for_status()
            payload = response.json()
    except requests.RequestException as e:
        raise STTError(f"STT request failed: {e}") from e
    except ValueError as e:
        raise STTError(f"STT returned non-JSON: {e}") from e

    text = payload.get("text")
    if not isinstance(text, str):
        raise STTError(f"STT response missing 'text': {payload!r}")
    print(f"[STT] Recognized: {text}")
    return text
