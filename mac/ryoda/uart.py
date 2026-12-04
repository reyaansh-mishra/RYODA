"""ESP32 USB-Serial-JTAG UART: packet protocol + continuous speech source.

Wire contract (see ESP/V1/main/src/mic_test.c):
  16 kHz mono s16le, 320-sample (640-byte) frames, 20 ms/frame,
  header [0xAA, 0x01, seq, len_lo, len_hi], PCM little-endian.
No CRC; seq gaps are counted (`dropped`), lost audio is NOT recovered.

Liveness: silence still produces frames, so the audio stream itself is the
heartbeat. If no valid frame arrives for `SERIAL_STALL_TIMEOUT`, `utterance()`
raises `SerialError` instead of blocking forever.

Half-duplex: `utterance()` first flushes stale audio. While TTS plays the host
reads nothing, so the host buffer and the ESP's TX FIFO fill with audio of the
robot's own voice; `_drop_buffered_input()` plus a short discard window
(`ECHO_GUARD_MS`) drops that backlog and the room reverb tail before VAD runs.

`FrameSpeechSource` holds ALL of that shared machinery (ring + VAD + utterance
segmentation + half-duplex flush + liveness); `UARTSpeechSource` only supplies
frames from the serial link, `mic.SystemMicSpeechSource` only supplies frames
from the system microphone. Same route, different audio source.
"""
import glob
import struct
import sys
import time

import serial

from . import message_protocol, settings
from .audio import PCMRingBuffer
from .vad import SpeechActivityDetector, make_vad

SYNC = settings.SYNC
PACKET_TYPE = settings.PACKET_TYPE
FRAME_BYTES = settings.FRAME_BYTES
BAUDRATE = settings.BAUDRATE

_HEADER = struct.Struct("<BBH")


class SerialError(RuntimeError):
    pass


def get_serial_port(explicit=None):
    if explicit:
        return explicit
    if settings.SERIAL_PORT:
        return settings.SERIAL_PORT
    patterns = ["/dev/cu.usbmodem*"]            # macOS
    if sys.platform.startswith("linux"):
        patterns += ["/dev/ttyACM*", "/dev/ttyUSB*"]
    for pattern in patterns:
        ports = sorted(glob.glob(pattern))
        if ports:
            return ports[0]
    raise SerialError("ESP32 USB Serial JTAG not found; set SERIAL_PORT")


def read_exact(ser, n, deadline=None):
    """Read exactly `n` bytes; raise TimeoutError once `deadline` passes."""
    buf = bytearray()
    while len(buf) < n:
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError("Serial stream stalled mid-frame")
        chunk = ser.read(n - len(buf))
        if not chunk:
            time.sleep(0.001)
            continue
        buf.extend(chunk)
    return bytes(buf)


class FrameSpeechSource:
    """Continuous speech source over a stream of 640-byte s16le frames @16 kHz.

    Subclass contract: provide `_read_frame(deadline) -> (seq, payload)` where
    `payload` is exactly FRAME_BYTES, `_drop_buffered_input()`, `close()`, and
    `_stall_message(stall_timeout)`. `_read_frame` raises `TimeoutError` when no
    complete frame arrives before `deadline`. Frame `seq` (uint8) advances by 1
    per frame; gaps are counted in `dropped`, never recovered.

    `utterance()` returns one speech segment (s16le, even length, <=RING_SECONDS)
    per call; `close()` always releases the source. No reopen per turn."""

    source_name = "SOURCE"

    def __init__(self, ring_capacity_bytes=settings.RING_CAPACITY_BYTES,
                 vad_mode=settings.WEBRTCVAD_MODE):
        self.ring = PCMRingBuffer(ring_capacity_bytes)
        self.vad = SpeechActivityDetector(make_vad(vad_mode))
        self.last_seq = None
        self.dropped = 0
        self.frames = 0
        self.last_frame_at = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def close(self):
        pass

    # --- subclass hooks ---
    def send_message(self, msg_type, msg_id=0, payload=0):
        """Send one struct MESSAGE control frame on the SAME link as audio.

        Base no-op: sources without a USB-Serial-JTAG output (e.g. system mic)
        silently drop control messages. `msg_type` is an `enum TYPE` value
        (message_protocol.DONOT_SEND / SEND / ...); for DONOT_SEND / SEND only
        `type` matters. Never raises. Returns True iff the frame was written.
        """
        return False

    def _drop_buffered_input(self):
        """Discard any source-buffered audio not yet read (pre-VAD flush)."""

    def _read_frame(self, deadline=None):
        """Return one (seq, payload); raise TimeoutError at `deadline`."""
        raise NotImplementedError

    def _stall_message(self, stall_timeout):
        return (f"no valid audio frames for {stall_timeout:g}s; "
                f"{self.source_name} stream stalled")

    def _flush_stale(self):
        """Drop audio captured while TTS was playing (self-echo + backlog)."""
        try:
            self._drop_buffered_input()
        except Exception:
            pass
        self.last_seq = None                     # don't count the flush as a seq gap
        if self.frames == 0:
            # First utterance: nothing has been spoken yet, so don't clip the user.
            return
        guard = max(0.0, float(settings.ECHO_GUARD_MS) / 1000.0)
        if guard <= 0:
            return
        deadline = time.monotonic() + guard
        while time.monotonic() < deadline:
            try:
                self._read_frame(deadline)       # discard; also drains the source backlog
            except TimeoutError:
                break

    def utterance(self):
        self._flush_stale()
        stall_timeout = max(0.1, float(settings.SERIAL_STALL_TIMEOUT))
        while True:
            deadline = time.monotonic() + stall_timeout
            try:
                seq, payload = self._read_frame(deadline)
            except TimeoutError as e:
                raise SerialError(self._stall_message(stall_timeout)) from e
            self.last_frame_at = time.monotonic()

            if self.last_seq is not None:
                delta = (seq - self.last_seq) & 0xFF
                if delta == 0:
                    continue                 # duplicate; don't double-store
                if delta > 1:
                    self.dropped += delta - 1
            self.last_seq = seq

            self.ring.append(payload)
            self.frames += 1
            event = self.vad.push(payload)

            if event == "speech_start":
                print(f"[VAD] speech start @frame {self.vad.appended} "
                      f"(+{self.vad.pre_roll_bytes}B pre-roll)")

            elif event == "speech_end":
                speech_ms = self.vad.speech_frames * self.vad.frame_ms
                if self.vad.speech_frames >= self.vad.min_speech_frames:
                    segment = self.ring.slice_global(self.vad.seg_start, self.vad.seg_end)
                    print(f"[VAD] speech end: {speech_ms} ms speech, segment={len(segment)}B "
                          f"({len(segment)/2/settings.SAMPLE_RATE:.2f}s) "
                          f"frames={self.frames} dropped={self.dropped} ring={len(self.ring)}B")
                    return segment
                print(f"[VAD] speech end (short {speech_ms} ms < "
                      f"{self.vad.min_speech_frames*self.vad.frame_ms} ms; ignored)")


class UARTSpeechSource(FrameSpeechSource):
    """Open ESP32 serial ONCE; keep ring + VAD across a whole speech conversation.
    `utterance()` returns one speech segment per call; `close()` releases the port.
    No serial reopen per turn."""

    source_name = "ESP32"

    def __init__(self, port=None, baudrate=BAUDRATE, ring_capacity_bytes=settings.RING_CAPACITY_BYTES,
                 vad_mode=settings.WEBRTCVAD_MODE, ser=None):
        if ser is None:
            self.port = get_serial_port(port)
            self.ser = serial.Serial(self.port, baudrate, timeout=1)
            self.ser.dtr = False
            self.ser.rts = False
            try:
                self.ser.reset_input_buffer()
            except Exception:
                pass
        else:
            self.ser = ser
            self.port = getattr(ser, "port", port or "<injected>")
        super().__init__(ring_capacity_bytes=ring_capacity_bytes, vad_mode=vad_mode)
        print(f"[UART] Connected to {self.port}")
        print(f"[UART] 16 kHz mono s16le, {FRAME_BYTES}B/{settings.FRAME_MS}ms frames; "
              f"ring={ring_capacity_bytes}B ({settings.RING_SECONDS}s); VAD=webrtcvad mode {vad_mode}; "
              f"pre-roll={settings.VAD_PRE_ROLL_MS}ms")
        print("[UART] Waiting for speech...")

    def close(self):
        try:
            self.ser.close()
        except Exception:
            pass

    def _drop_buffered_input(self):
        self.ser.reset_input_buffer()

    def send_message(self, msg_type, msg_id=0, payload=0):
        """Send one 9-byte struct MESSAGE (C `encode` layout) on the SAME serial
        port used for audio (full-duplex USB-Serial-JTAG; `self.ser`). Host
        writes are NOT echoed back on this link, so this never disturbs reads.

        `msg_type`: `enum TYPE` (message_protocol.DONOT_SEND / SEND / ...).
        `msg_id`: uint32 id. `payload`: union value (distance/degrees/status).
        For DONOT_SEND / SEND only `type` is set; id=0, payload=0. Best-effort:
        never raises (a failed control write must not break speech). Returns
        True iff the bytes were written+flushed.
        """
        try:
            frame = message_protocol.encode(message_protocol.message(msg_type, msg_id, payload))
            self.ser.write(frame)
            self.ser.flush()
            return True
        except Exception as e:                       # serial hiccup: keep conversation alive
            print(f"[UART] send_message(type={msg_type}) failed: {e}", file=sys.stderr)
            return False

    def _read_frame(self, deadline=None):
        """Return one (seq, payload), resyncing on SYNC. Raises TimeoutError at `deadline`."""
        while True:
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError("No audio frame before deadline")
            raw = self.ser.read(1)
            if not raw:
                time.sleep(0.001)
                continue
            if raw != bytes([SYNC]):
                continue
            header = read_exact(self.ser, 4, deadline)
            typ, seq, length = _HEADER.unpack(header)
            if typ != PACKET_TYPE or length != FRAME_BYTES:
                continue
            payload = read_exact(self.ser, length, deadline)
            return seq, payload

    def _stall_message(self, stall_timeout):
        return (f"no valid audio frames for {stall_timeout:g}s; "
                f"ESP32 stream stalled (check USB/port)")


def receive_speech_uart(port=None):
    """One-shot convenience: open source, return ONE utterance, close. (Conversation
    mode should use `with UARTSpeechSource() as src: ... src.utterance()`.)"""
    with UARTSpeechSource(port) as src:
        return src.utterance()
