"""System-microphone speech source: EXACT SAME ROUTE as UART, different audio source.

`SystemMicSpeechSource` reuses `uart.FrameSpeechSource` verbatim — same 16 kHz
mono s16le 320-sample (640-byte) 20 ms frames, same PCMRingBuffer, same
webrtcvad `SpeechActivityDetector`, same `utterance()` segmentation, same
half-duplex `_flush_stale()` + `ECHO_GUARD_MS` echo guard, same liveness
(`SERIAL_STALL_TIMEOUT` -> `SerialError`), same seq-gap counting. The ONLY
difference vs `UARTSpeechSource` is where frames come from: the system
microphone instead of an ESP32 serial packet stream. Persistent across the
whole speech conversation; `close()` always releases the capture.

Capture backend: `FFmpegMicCapture`, a subprocess running

    ffmpeg -nostdin -f <avfoundation|pulse> -i <device> \
        -vn -f s16le -acodec pcm_s16le -ar 16000 -ac 1 pipe:1

ffmpeg resamples/downmixes whatever the system mic delivers to the exact wire
format the ESP32 would have produced. Device defaults to the system default
input; override with `device=` or `RYODA_MIC_DEVICE` (name or index; macOS
avfoundation e.g. ":Built-in Microphone" audio part, index, or ":default";
Linux PulseAudio source name or "default"). Binary override: `RYODA_MIC_FFMPEG`.
macOS (AVFoundation) + Linux (PulseAudio).
No serial protocol, no CRC, no `SYNC`, no seq on the wire — seq is generated
locally (always +1, so `dropped` stays 0; backpressure on the pipe, not
dropped audio, absorbs slowness).
"""
import atexit
import os
import select
import shutil
import subprocess
import sys
import time

from . import settings
from .uart import FRAME_BYTES, FrameSpeechSource, SerialError

SAMPLE_RATE = settings.SAMPLE_RATE
SAMPLE_WIDTH = settings.SAMPLE_WIDTH
CHANNELS = settings.CHANNELS


class MicError(SerialError):
    """System-mic capture failure (caught on the same route as SerialError)."""


def _ffmpeg_bin(explicit=None):
    if explicit:
        return explicit
    if settings.MIC_FFMPEG_BIN:
        return settings.MIC_FFMPEG_BIN
    found = shutil.which("ffmpeg")
    if found:
        return found
    raise MicError("ffmpeg not found; system-mic capture needs ffmpeg on PATH "
                   "(or set RYODA_MIC_FFMPEG); UART mode needs no ffmpeg")


def _input_format_and_device(device=None):
    """Return (ffmpeg input format, input spec) for the system default input."""
    explicit = device or settings.MIC_DEVICE
    if sys.platform.startswith("darwin"):
        fmt = "avfoundation"
        if explicit is None:
            inp = ":default"                    # system default audio input device
        elif explicit.startswith(":") or ":" in explicit:
            inp = explicit                      # already "[video]:[audio]" form
        else:
            inp = ":" + explicit                # audio-only selection by name or index
        return fmt, inp
    if sys.platform.startswith("linux"):
        return "pulse", (explicit or "default")
    raise MicError(f"system-mic capture not supported on platform {sys.platform!r} "
                   f"(macOS AVFoundation / Linux PulseAudio only)")


class FFmpegMicCapture:
    """Real-time raw s16le 16 kHz mono PCM stream from the system mic (ffmpeg).

    `read_frame(n, deadline)` returns exactly `n` bytes; `TimeoutError` if no
    complete frame arrives before `deadline`; `MicError` if the capture process
    ends (e.g. mic permission denied / device gone). `drop_buffered()` discards
    everything captured but not yet read. `close()` always stops ffmpeg."""

    def __init__(self, device=None, sample_rate=SAMPLE_RATE, channels=CHANNELS,
                 ffmpeg_bin=None, extra_args=None):
        self.device = device
        fmt, inp = _input_format_and_device(device)
        cmd = [
            _ffmpeg_bin(ffmpeg_bin),
            "-nostdin",                          # never read our stdin
            "-hide_banner", "-loglevel", "error",
            "-f", fmt, "-i", inp,
            "-vn",                               # audio only
            *(extra_args or []),
            "-f", "s16le", "-acodec", "pcm_s16le",
            "-ar", str(sample_rate), "-ac", str(channels),
            "pipe:1",
        ]
        try:
            self.proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL,
                                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)
        except OSError as e:
            raise MicError(f"failed to start ffmpeg mic capture: {e}") from e
        self._fd = self.proc.stdout.fileno()
        self._buf = bytearray()
        self.description = f"ffmpeg:{fmt}:{inp}"
        atexit.register(self.close)             # always release ffmpeg; close() is idempotent

    def read_frame(self, n=FRAME_BYTES, deadline=None):
        """Read exactly `n` bytes; `TimeoutError` at `deadline`; `MicError` on EOF/death."""
        while len(self._buf) < n:
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("No mic frame before deadline")
            else:
                remaining = None
            try:
                ready, _, _ = select.select([self._fd], [], [], remaining)
            except InterruptedError:
                continue
            if not ready:
                raise TimeoutError("No mic frame before deadline")
            try:
                chunk = os.read(self._fd, 65536)
            except BlockingIOError:
                continue
            if not chunk:
                msg = "mic capture stream ended (ffmpeg exited); check mic permissions/device"
                detail = self._read_stderr_tail()
                if detail:
                    msg += ": " + detail
                raise MicError(msg)
            self._buf.extend(chunk)
        out = bytes(self._buf[:n])
        del self._buf[:n]
        return out

    def _read_stderr_tail(self, limit=500):
        """Best-effort non-blocking read of any pending ffmpeg stderr; never raises."""
        try:
            if self.proc.stderr is None:
                return ""
            err_fd = self.proc.stderr.fileno()
            ready, _, _ = select.select([err_fd], [], [], 0)
            if not ready:
                return ""
            data = os.read(err_fd, 65536)
            return data.decode("utf-8", "replace").strip()[-limit:]
        except Exception:
            return ""

    def drop_buffered(self):
        """Discard all captured-but-unread audio (non-blocking drain)."""
        self._buf.clear()
        while True:
            try:
                ready, _, _ = select.select([self._fd], [], [], 0)
                if not ready:
                    break
                chunk = os.read(self._fd, 65536)
                if not chunk:
                    break
            except (BlockingIOError, InterruptedError):
                continue
            except Exception:
                break

    def close(self):
        """Stop ffmpeg; always release pipes. Never raises."""
        proc = getattr(self, "proc", None)
        if proc is None:
            return
        try:
            proc.terminate()
        except Exception:
            pass
        try:
            proc.wait(timeout=2)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
            try:
                proc.wait(timeout=2)
            except Exception:
                pass
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            try:
                if stream is not None:
                    stream.close()
            except Exception:
                pass


class SystemMicSpeechSource(FrameSpeechSource):
    """System-microphone speech source; identical route to `UARTSpeechSource`.

    Opens the mic ONCE; keeps ring + VAD across a whole speech conversation.
    `utterance()` returns one speech segment (s16le, even length, <=RING_SECONDS)
    per call; `close()` always releases capture. Only `_read_frame` differs from
    UART. `capture=` injects any object with `read_frame(n, deadline)`,
    `drop_buffered()`, `close()` (tests / alternate backends)."""

    source_name = "system mic"

    def __init__(self, device=None, ring_capacity_bytes=settings.RING_CAPACITY_BYTES,
                 vad_mode=settings.WEBRTCVAD_MODE, capture=None, extra_args=None):
        if capture is None:
            capture = FFmpegMicCapture(device=device, extra_args=extra_args)
        self.capture = capture
        self.port = getattr(capture, "description", None) or device or "system-default-mic"
        self._mic_seq = 0
        super().__init__(ring_capacity_bytes=ring_capacity_bytes, vad_mode=vad_mode)
        print(f"[MIC] Connected to {self.port}")
        print(f"[MIC] 16 kHz mono s16le, {FRAME_BYTES}B/{settings.FRAME_MS}ms frames; "
              f"ring={ring_capacity_bytes}B ({settings.RING_SECONDS}s); VAD=webrtcvad mode {vad_mode}; "
              f"pre-roll={settings.VAD_PRE_ROLL_MS}ms")
        print("[MIC] Waiting for speech...")

    def close(self):
        try:
            self.capture.close()
        except Exception:
            pass

    def _drop_buffered_input(self):
        drop = getattr(self.capture, "drop_buffered", None)
        if callable(drop):
            drop()

    def _read_frame(self, deadline=None):
        """Return one (seq, payload); payload exactly FRAME_BYTES; seq +1/frame."""
        payload = self.capture.read_frame(FRAME_BYTES, deadline)
        seq = self._mic_seq & 0xFF
        self._mic_seq = (self._mic_seq + 1) & 0xFF
        return seq, payload

    def _stall_message(self, stall_timeout):
        return (f"no audio frames for {stall_timeout:g}s; "
                f"system mic stalled (check mic permissions/device)")


def receive_speech_system_mic(device=None):
    """One-shot convenience mirroring `uart.receive_speech_uart`."""
    with SystemMicSpeechSource(device=device) as src:
        return src.utterance()
