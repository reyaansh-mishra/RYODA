"""Audio primitives: PCM ring buffer, WAV IO, RMS. No numpy required."""
import io
import math
import os
import struct
import wave

from . import settings

try:
    import numpy as np
except Exception:  # numpy optional
    np = None


class AudioError(ValueError):
    pass


def frame_rms(frame):
    """RMS of a 16-bit PCM frame (diagnostics; VAD itself uses webrtcvad)."""
    if not frame:
        return 0.0
    if len(frame) % 2:
        raise AudioError("frame has odd byte length; expected s16le PCM")
    if np is not None:
        a = np.frombuffer(frame, dtype="<i2").astype(np.float32)
        return float(np.sqrt(np.mean(a * a))) if a.size else 0.0
    samples = struct.unpack("<%dh" % (len(frame) // 2), frame)
    return math.sqrt(sum(s * s for s in samples) / len(samples))


def create_wav(pcm, sample_rate=settings.SAMPLE_RATE, sample_width=settings.SAMPLE_WIDTH, channels=settings.CHANNELS):
    """Wrap raw s16le PCM in an in-memory WAV (16 kHz mono default). Returns BytesIO at pos 0."""
    pcm = bytes(pcm)
    if len(pcm) % (sample_width * channels):
        pcm = pcm[: len(pcm) - (len(pcm) % (sample_width * channels))]
    output = io.BytesIO()
    with wave.open(output, "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(sample_width)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm)
    output.seek(0)
    return output


def get_wav(path="audio.wav", sample_rate=settings.SAMPLE_RATE,
            sample_width=settings.SAMPLE_WIDTH, channels=settings.CHANNELS):
    """Read a local WAV and return raw s16le PCM frames.

    Validates format instead of silently treating stereo / wrong-rate / non-16-bit
    audio as 16 kHz mono s16. No `assert` (works under `python -O`)."""
    if not os.path.exists(path):
        raise AudioError(f"audio file not found: {path}")
    try:
        with wave.open(path, "rb") as wav:
            got_channels = wav.getnchannels()
            got_width = wav.getsampwidth()
            got_rate = wav.getframerate()
            nframes = wav.getnframes()
            pcm = wav.readframes(nframes)
    except wave.Error as e:
        raise AudioError(f"invalid WAV {path}: {e}") from e

    if got_width != sample_width:
        raise AudioError(f"{path}: expected {sample_width * 8}-bit PCM, got {got_width * 8}-bit")
    if got_channels != channels:
        raise AudioError(f"{path}: expected {channels} channel(s), got {got_channels}")
    if got_rate != sample_rate:
        raise AudioError(f"{path}: expected {sample_rate} Hz, got {got_rate} Hz")
    if not pcm:
        raise AudioError(f"{path}: no audio frames")

    if len(pcm) % (sample_width * channels):
        pcm = pcm[: len(pcm) - (len(pcm) % (sample_width * channels))]
    return pcm


class PCMRingBuffer:
    """Fixed-size byte ring holding ALL 16-bit PCM; keeps last `capacity_bytes`.
    Fed whole even-length frames; sample-aligned; tracks total_written (global offset)."""

    def __init__(self, capacity_bytes=settings.RING_CAPACITY_BYTES):
        self.capacity = max(2, capacity_bytes - (capacity_bytes % 2))
        self._buf = bytearray(self.capacity)
        self._pos = 0
        self._filled = 0
        self.total_written = 0

    def append(self, data):
        data = bytes(data)
        if len(data) % 2:
            raise AudioError("PCMRingBuffer.append: odd byte length; expected s16le")
        n = len(data)
        if n == 0:
            return
        self.total_written += n
        if n >= self.capacity:
            self._buf[:] = data[-self.capacity:]
            self._pos = 0
            self._filled = self.capacity
            return
        end = self._pos + n
        if end <= self.capacity:
            self._buf[self._pos:end] = data
        else:
            first = self.capacity - self._pos
            self._buf[self._pos:] = data[:first]
            self._buf[:end - self.capacity] = data[first:]
        self._pos = end % self.capacity
        self._filled = min(self.capacity, self._filled + n)

    def __len__(self):
        return self._filled

    @property
    def oldest_offset(self):
        return self.total_written - self._filled

    def snapshot(self, n=None):
        available = self._filled
        count = available if n is None else min(int(n), available)
        count -= count % 2
        if count <= 0:
            return b""
        start = (self._pos - count) % self.capacity
        if start + count <= self.capacity:
            return bytes(self._buf[start:start + count])
        first = self.capacity - start
        return bytes(self._buf[start:]) + bytes(self._buf[:count - first])

    def slice_global(self, start_global, end_global):
        lo = max(int(start_global), self.oldest_offset)
        hi = min(int(end_global), self.total_written)
        lo -= lo % 2
        hi -= hi % 2
        if hi <= lo:
            return b""
        data = self.snapshot()
        base = self.oldest_offset
        return data[lo - base: hi - base]
