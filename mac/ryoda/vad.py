"""Voice activity detection: smooth per-frame WebRTC VAD into speech_start / speech_end."""
from . import settings
from .audio import frame_rms  # re-exported convenience


class VADError(RuntimeError):
    pass


def make_vad(mode=settings.WEBRTCVAD_MODE, sample_rate=settings.SAMPLE_RATE):
    """Return callable is_speech(frame_bytes_s16le, rate) -> bool.

    Prefer `webrtcvad`, fall back to the native `_webrtcvad` extension
    (setuptools>=81 dropped pkg_resources, which webrtcvad 2.0.10 imports).
    No pure-Python fallback; raises VADError if neither is installed."""
    try:
        import webrtcvad
        impl = webrtcvad.Vad(mode)
        return lambda frame, rate=sample_rate: bool(impl.is_speech(frame, rate))
    except Exception:
        try:
            import _webrtcvad
        except Exception as e:
            raise VADError(
                "webrtcvad is required (or native _webrtcvad); install `webrtcvad`"
            ) from e
        handle = _webrtcvad.create()
        _webrtcvad.init(handle)
        _webrtcvad.set_mode(handle, mode)
        return lambda frame, rate=sample_rate: bool(_webrtcvad.process(handle, rate, frame, len(frame) // 2))


class SpeechActivityDetector:
    """Tracks global byte offsets (appended-stream space) for a captured segment,
    including `pre_roll_bytes` recovered before onset. Offsets line up with PCMRingBuffer."""

    def __init__(self, is_speech, sample_rate=settings.SAMPLE_RATE, frame_bytes=settings.FRAME_BYTES,
                 sample_width=settings.SAMPLE_WIDTH, start_frames=settings.VAD_START_FRAMES,
                 end_silence_ms=settings.VAD_END_SILENCE_MS, min_speech_ms=settings.VAD_MIN_SPEECH_MS,
                 pre_roll_bytes=settings.PRE_ROLL_BYTES):
        self.is_speech = is_speech
        self.sample_rate = sample_rate
        self.frame_bytes = frame_bytes
        self.frame_ms = frame_bytes * 1000 // (sample_rate * sample_width)
        self.start_frames = max(1, int(start_frames))
        self.end_silence_frames = max(1, round(end_silence_ms / self.frame_ms))
        self.min_speech_frames = max(1, round(min_speech_ms / self.frame_ms))
        self.pre_roll_bytes = max(0, int(pre_roll_bytes))
        # state
        self.speaking = False
        self._start_run = 0
        self._silence_run = 0
        self._speech_frames = 0
        self.appended = 0
        self.seg_start = None
        self.seg_end = None
        self.last_speech_appended = 0
        self.speech_frames = 0

    def push(self, frame):
        self.appended += 1
        cur_end = self.appended * self.frame_bytes
        cur_start = cur_end - self.frame_bytes
        speech = bool(self.is_speech(frame, self.sample_rate))
        event = None

        if not self.speaking:
            if speech:
                self._start_run += 1
                if self._start_run >= self.start_frames:
                    self.speaking = True
                    event = "speech_start"
                    onset_start = cur_start - (self.start_frames - 1) * self.frame_bytes
                    self.seg_start = max(0, onset_start - self.pre_roll_bytes)
                    self._start_run = 0
                    self._silence_run = 0
                    self._speech_frames = self.start_frames
                    self.last_speech_appended = self.appended
            else:
                self._start_run = 0
        else:
            if speech:
                self._silence_run = 0
                self._speech_frames += 1
                self.last_speech_appended = self.appended
            else:
                self._silence_run += 1
                if self._silence_run >= self.end_silence_frames:
                    event = "speech_end"
                    self.seg_end = self.last_speech_appended * self.frame_bytes
                    self.speech_frames = self._speech_frames
                    self.speaking = False
                    self._silence_run = 0
                    self._speech_frames = 0
        return event
