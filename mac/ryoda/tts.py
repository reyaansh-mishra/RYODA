"""Streaming text-to-speech via macOS `say`. NOT portable by design.

As LLM tokens stream in (`on_token`), they are accumulated into SMALL chunks
(a sentence by default), cleaned, and written as LINES to the `current` `say`
process. `say`'s man page: if input is a TTY it speaks line by line; otherwise
all at once. We give `say` a PTY on stdin, write tiny line-chunks as the model
streams, and reuse one process — minimizing `say` startup/synthesis buffer time.

Two processes are kept alive:
  * `current` — speaks the reply that is streaming in now;
  * `spare`   — pre-spawned so its voice model is already loaded (startup is
                ~1.5 s for an Enhanced voice) when the next reply begins.

`say` exposes no playback-finished event. To get an exact one we append EOT
(^D) to `current`'s PTY after all text is queued: `say` speaks everything
already queued, then exits, so `proc.wait()` returns at the true end of audio.
The spare is then promoted, a new spare is launched during the next STT/LLM
phase, and the live process count stays bounded at two.

We never terminate/kill `say`: teardown waits for it to finish speaking.
"""
import os
import pty
import queue
import re
import shlex
import shutil
import subprocess
import sys
import threading

from . import settings


class TTSError(RuntimeError):
    pass


# `say -v '?'` is ~30 lines of "Name  locale   # Example text"; cache it once.
_VOICES_CACHE = None
_WARNED_VOICES = set()


def _available_voices(say_bin):
    """Installed voice names, or None when they cannot be determined.

    Needed because `say -v "Missing Voice"` exits 0 and speaks in the system default
    voice: a typo'd or not-yet-downloaded RYODA_SAY_VOICE fails completely silently.
    """
    global _VOICES_CACHE
    if _VOICES_CACHE is not None:
        return _VOICES_CACHE
    try:
        out = subprocess.run([say_bin, "-v", "?"], stdin=subprocess.DEVNULL,
                             capture_output=True, text=True, timeout=5)
    except Exception:
        _VOICES_CACHE = ()
        return _VOICES_CACHE
    names = set()
    for line in (out.stdout or "").splitlines():
        head = line.split("#", 1)[0].rstrip()
        if not head.strip():
            continue
        names.add(head.strip())
        names.add(head.rsplit("  ", 1)[0].strip())   # strip the trailing locale column
    _VOICES_CACHE = names
    return names


_WORD_RE = re.compile(r"\S+")

# Sentence boundary: [.!?…]+ + optional closing quote + trailing space, OR newline(s).
_SENTENCE_END_RE = re.compile(r'(?:[.!?…]+["\')\]]*\s+)|(?:\n+)')

# Markdown stripping for speech.
_CODE_FENCE_RE = re.compile(r"```.*?```", re.S)
_INLINE_CODE_RE = re.compile(r"`([^`]+)`")
_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+", re.M)
_BULLET_RE = re.compile(r"^\s*[-*+]\s+", re.M)
_NUMBERED_RE = re.compile(r"^\s*\d+\.\s+", re.M)
_EMPH_RE = re.compile(r"(\*\*|__|\*|_)")
_SPACES_RE = re.compile(r"[ \t]+")

_SENTINEL = object()
_EOT = b"\x04"          # VEOF in canonical mode: `say` finishes queued lines, then exits


def _normalize_say_args(value):
    """Accept list[...] (safe) or shell-style string; returns list[str]. No shell execution."""
    if value is None:
        return []
    if isinstance(value, str):
        value = value.strip()
        return shlex.split(value) if value else []
    if isinstance(value, (list, tuple)):
        return [str(x) for x in value]
    return [str(value)]


def clean_for_speech(text):
    """Strip Markdown so `say` speaks natural text, not symbols."""
    text = _CODE_FENCE_RE.sub(" ", text)
    text = _INLINE_CODE_RE.sub(r"\1", text)
    text = _LINK_RE.sub(r"\1", text)
    text = _HEADING_RE.sub("", text)
    text = _BULLET_RE.sub("", text)
    text = _NUMBERED_RE.sub("", text)
    text = _EMPH_RE.sub("", text)
    text = text.replace("\\", " ")
    text = _SPACES_RE.sub(" ", text)
    return text.strip()


class _SaySession:
    """One live `say` child plus its PTY master fd."""

    __slots__ = ("master", "proc")

    def __init__(self, master, proc):
        self.master = master
        self.proc = proc


class MacSayStreamingSpeaker:
    """Small-word-chunk streaming into a warm macOS `say` process over a PTY.

    Not portable: requires `/usr/bin/say`. `feed(piece)` per streamed token;
    emits chunks of ~`words_per_chunk` words as `say` TTY lines (in order);
    `end_message()` speaks the tail, waits for the audio to finish, then rotates
    to the pre-warmed spare.
    """

    def __init__(self, voice=None, rate=None, binary=None, words_per_chunk=None, chunk_unit=None, say_args=None):
        self.voice = voice if voice is not None else settings.SAY_VOICE
        self.rate = rate if rate is not None else settings.SAY_RATE
        self.binary = binary or settings.SAY_BIN
        # extra raw args appended after built-ins, before `-f -`; list or shell-style string.
        self.say_args = _normalize_say_args(say_args if say_args is not None else settings.SAY_ARGS)
        # chunk SIZE; interpreted as WORDS or NO. OF SENTENCES depending on chunk_unit.
        self.words_per_chunk = int(settings.SAY_WORDS_PER_CHUNK if words_per_chunk is None else words_per_chunk)
        self.words_per_chunk = max(1, self.words_per_chunk)
        if chunk_unit is not None:
            unit = str(chunk_unit).strip().lower()
        elif settings.SAY_USE_SENTENCES:
            unit = "sentences"
        else:
            unit = str(settings.SAY_CHUNK_UNIT).strip().lower()
        self.chunk_unit = "sentences" if unit in ("sentence", "sentences") else "words"

        resolved = shutil.which(self.binary)
        if resolved is None and self.binary.startswith("/") and os.path.exists(self.binary):
            resolved = self.binary
        self._resolved = resolved
        if self._resolved is None:
            raise TTSError(f"macOS `say` not found at {self.binary!r}; this TTS is macOS-only (not portable)")

        voices = _available_voices(self._resolved)
        if self.voice and voices and self.voice not in voices and self.voice not in _WARNED_VOICES:
            _WARNED_VOICES.add(self.voice)
            print(f"[TTS] Voice {self.voice!r} is not installed: macOS `say` will fall back to "
                  f"the system default voice. Install it (System Settings > Accessibility > "
                  f"Spoken Content > System Voice > Manage Voices) or set RYODA_SAY_VOICE.",
                  file=sys.stderr)

        self._buf = ""                      # unparsed raw token text
        self._q = queue.Queue()             # small speakable chunks (lines)
        self._closed = False
        self._spoken_chunks = 0

        # TWO persistent `say` processes: one speaking, one warming up.
        self._current = self._spawn()
        try:
            self._spare = self._spawn()
        except TTSError as e:                # still usable, just no pre-warm
            print(f"[TTS] could not pre-warm a spare `say`: {e}", file=sys.stderr)
            self._spare = None

        self._worker = threading.Thread(target=self._run_worker, name="say-stream", daemon=True)
        self._worker.start()

    # ---- persistent `say` processes ----
    def _spawn(self):
        cmd = self._build_say_command()
        master, slave = pty.openpty()
        try:
            proc = subprocess.Popen(cmd, stdin=slave, stdout=subprocess.DEVNULL,
                                    stderr=subprocess.DEVNULL, close_fds=True)
        except Exception as e:
            os.close(master)
            os.close(slave)
            raise TTSError(f"could not start macOS `say`: {e}") from e
        os.close(slave)
        return _SaySession(master, proc)

    def _build_say_command(self):
        """Construct argv for `say`. `say -v "Rishi"` -> `say -v Rishi`.
        No shell; extra args are appended safely. `-f -` reads PTY stdin last."""
        return [self._resolved, *self._say_args(), "-f", "-"]

    def _say_args(self):
        """Built-in `-v`/`-r` first, then user `say_args`. Edit here or set RYODA_SAY_*."""
        args = []
        if self.voice:
            args += ["-v", str(self.voice)]          # RYODA_SAY_VOICE=Rishi  ==  say -v "Rishi"
        if self.rate:
            args += ["-r", str(self.rate)]            # RYODA_SAY_RATE
        args += list(self.say_args)                  # raw extra args (RYODA_SAY_ARGS / say_args=...)
        return args

    @staticmethod
    def _wait_proc(proc):
        """Wait for `say` to exit. We never terminate/kill it, so Ctrl-C just
        keeps waiting rather than orphaning a speaking child."""
        while True:
            try:
                proc.wait()
                return
            except KeyboardInterrupt:
                continue

    def _finish_current(self):
        """EOT after the queued lines, then block until `say` has finished speaking.

        EOT is at the start of a line, so canonical-mode `say` reads every line
        written before it, then sees EOF, speaks what it has, and exits. That
        makes `proc.wait()` an exact end-of-playback signal (no timers)."""
        cur = self._current
        self._current = None
        if cur is None:
            return
        try:
            os.write(cur.master, _EOT)
        except OSError:
            pass
        try:
            self._wait_proc(cur.proc)
        finally:
            try:
                os.close(cur.master)
            except OSError:
                pass

    def _promote_spare(self):
        """Make the pre-warmed spare current; launch its replacement in the background."""
        if self._closed:
            return
        if self._spare is None:
            try:
                self._spare = self._spawn()
            except TTSError as e:
                print(f"[TTS] could not start `say`: {e}", file=sys.stderr)
                return
        self._current = self._spare
        self._spare = None
        try:
            self._spare = self._spawn()
        except TTSError as e:
            print(f"[TTS] could not pre-warm the next `say`: {e}", file=sys.stderr)
            self._spare = None

    # ---- streaming input ----
    def feed(self, piece):
        if not piece or self._closed:
            return
        if self._current is None:            # previous spawn failed; retry lazily
            try:
                self._current = self._spawn()
            except TTSError as e:
                print(f"[TTS] could not start `say`: {e}", file=sys.stderr)
                return
        self._buf += piece
        self._drain(force=False)

    def _drain(self, force):
        if self.chunk_unit == "sentences":
            self._drain_sentences(force)
        else:
            self._drain_words(force)

    def _drain_words(self, force):
        # emit ~words_per_chunk-word chunks; only emit COMPLETE words unless `force`.
        while True:
            matches = list(_WORD_RE.finditer(self._buf))
            complete = matches if force else [m for m in matches if m.end() < len(self._buf)]
            if len(complete) < self.words_per_chunk:
                break
            cut = complete[self.words_per_chunk - 1].end()
            chunk, self._buf = self._buf[:cut], self._buf[cut:]
            self._enqueue(chunk)
        if force:
            if self._buf.strip():
                self._enqueue(self._buf)
            self._buf = ""

    def _drain_sentences(self, force):
        # emit `words_per_chunk` SENTENCES per chunk (NO. OF SENTENCES mode); N = size var.
        n = self.words_per_chunk
        while True:
            matches = list(_SENTENCE_END_RE.finditer(self._buf))
            if len(matches) < n:
                break
            cut = matches[n - 1].end()
            chunk, self._buf = self._buf[:cut], self._buf[cut:]
            self._enqueue(chunk)
        if force:
            if self._buf.strip():
                self._enqueue(self._buf)
            self._buf = ""

    def _enqueue(self, text):
        text = clean_for_speech(text)
        if text:
            self._q.put(text)

    # ---- worker ----
    def _run_worker(self):
        while True:
            item = self._q.get()
            try:
                if item is _SENTINEL:
                    return
                self._write_line(item)
            finally:
                self._q.task_done()

    @staticmethod
    def _write_all(fd, data):
        view = memoryview(data)
        while view:
            written = os.write(fd, view)
            if written <= 0:
                raise OSError("short write to `say` stdin")
            view = view[written:]

    def _write_line(self, text):
        cur = self._current
        if cur is None:
            return
        line = (text + "\n").encode("utf-8")
        try:
            self._write_all(cur.master, line)
        except OSError as e:
            print(f"[TTS] say stdin failed: {e}", file=sys.stderr)
            return
        self._spoken_chunks += 1

    # ---- shutdown ----
    def finish(self):
        self._drain(force=True)

    def wait(self):
        self._q.join()

    def end_message(self):
        """End of ONE AI message: flush the tail, wait for `say` to actually finish
        speaking it, then rotate to the pre-warmed spare for the next message."""
        if self._closed:
            return
        self.finish()
        self.wait()                  # every queued line is now in `say`'s PTY
        self._finish_current()       # EOT + wait: returns at true end of audio
        self._promote_spare()

    def close(self):
        """Final teardown (app end / speaker discarded). Waits for `say` to finish
        speaking everything queued; never terminates/kills it."""
        if self._closed:
            return
        self._closed = True
        self.finish()
        self.wait()
        self._finish_current()
        spare = self._spare
        self._spare = None
        if spare is not None:
            try:
                os.write(spare.master, _EOT)
            except OSError:
                pass
            try:
                self._wait_proc(spare.proc)
            finally:
                try:
                    os.close(spare.master)
                except OSError:
                    pass
        self._q.put(_SENTINEL)
        self._worker.join()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    @property
    def spoken_chunks(self):
        return self._spoken_chunks
