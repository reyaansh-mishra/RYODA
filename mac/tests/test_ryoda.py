"""Unit tests for RYODA pure logic (no hardware, no Ollama, no STT network)."""
import json
import os
import sys
import tempfile
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ryoda.audio import PCMRingBuffer, create_wav, get_wav  # noqa: E402
from ryoda.vad import SpeechActivityDetector  # noqa: E402
from ryoda.llm import ROLE_MAP, build_messages  # noqa: E402
from ryoda.persistence import is_valid_convo, load_convo, save_convo  # noqa: E402
from ryoda.conversation import speech_conversation_mode  # noqa: E402
from ryoda.uart import _HEADER, FRAME_BYTES, PACKET_TYPE, SYNC  # noqa: E402


class TestPCMRingBuffer(unittest.TestCase):
    def test_append_snapshot_order(self):
        r = PCMRingBuffer(8)
        r.append(b"\x01\x02\x03\x04")
        r.append(b"\x05\x06\x07\x08")
        self.assertEqual(len(r), 8)
        self.assertEqual(r.snapshot(), b"\x01\x02\x03\x04\x05\x06\x07\x08")

    def test_overwrite_keeps_last_capacity(self):
        r = PCMRingBuffer(4)
        r.append(b"\x01\x02")
        r.append(b"\x03\x04\x05\x06\x07\x08")
        self.assertEqual(r.snapshot(), b"\x05\x06\x07\x08")
        self.assertEqual(r.total_written, 8)
        self.assertEqual(r.oldest_offset, 4)

    def test_slice_global_even_length(self):
        r = PCMRingBuffer(64)
        r.append(bytes(range(0, 32)))
        self.assertEqual(r.slice_global(4, 12), bytes(range(4, 12)))
        self.assertEqual(len(r.slice_global(4, 12)) % 2, 0)

    def test_odd_append_rejected(self):
        r = PCMRingBuffer(8)
        with self.assertRaises(Exception):
            r.append(b"\x01")


class TestVAD(unittest.TestCase):
    def test_speech_start_then_end(self):
        # speech on frames 0..4, silence after; end_silence_frames=3
        pattern = [True] * 5 + [False] * 10
        it = iter(pattern)
        vad = SpeechActivityDetector(lambda f, r: next(it), start_frames=2,
                                     end_silence_ms=60, min_speech_ms=0, pre_roll_bytes=0)
        events = [vad.push(b"\x00" * FRAME_BYTES) for _ in pattern]
        self.assertIn("speech_start", events)
        self.assertIn("speech_end", events)
        self.assertGreater(vad.speech_frames, 0)


class TestWav(unittest.TestCase):
    def test_create_wav_roundtrip(self):
        pcm = b"\x00\x01" * 160
        wav = create_wav(pcm, sample_rate=16000)
        self.assertTrue(wav.getvalue().startswith(b"RIFF"))

    def test_get_wav_validates_format(self):
        import wave
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "x.wav")
            with wave.open(p, "wb") as w:
                w.setnchannels(1); w.setsampwidth(2); w.setframerate(8000)
                w.writeframes(b"\x00\x00" * 16)
            with self.assertRaises(Exception):
                get_wav(p)  # 8 kHz != 16 kHz


class TestMessages(unittest.TestCase):
    def test_role_map_and_history_cap(self):
        conv = [{"role": "user", "text": "u1"}, {"role": "ai", "text": "a1"},
                {"role": "user", "text": "u2"}, {"role": "ai", "text": "a2"}]
        msgs = build_messages(conv, max_history=2)
        self.assertEqual(len(msgs), 2)
        self.assertEqual(msgs[0], {"role": ROLE_MAP["user"], "content": "u2"})
        self.assertEqual(msgs[1], {"role": ROLE_MAP["ai"], "content": "a2"})
        self.assertEqual(build_messages(conv, max_history=-1), [
            {"role": "user", "content": "u1"}, {"role": "assistant", "content": "a1"},
            {"role": "user", "content": "u2"}, {"role": "assistant", "content": "a2"}])


class TestHistoryWindow(unittest.TestCase):
    def test_trims_in_large_jumps_not_every_turn(self):
        from ryoda.llm import _history_start
        # max_history=10, jump=5: window grows 10 -> 6 -> 10 -> 6 ...
        self.assertEqual(_history_start(10, 10, jump=5), 0)
        self.assertEqual(_history_start(11, 10, jump=5), 5)    # first jump, keep 6
        self.assertEqual(_history_start(15, 10, jump=5), 5)    # stable for several turns
        self.assertEqual(_history_start(16, 10, jump=5), 10)   # next jump, keep 6
        self.assertEqual(_history_start(20, 10, jump=5), 10)
        self.assertEqual(_history_start(21, 10, jump=5), 15)

    def test_normal_session_never_trims(self):
        from ryoda import settings
        from ryoda.llm import _history_start
        # A resumed convo (40 messages) plus 10 more turns must stay append-only, so the
        # prefix Olama caches is never invalidated mid-session (that costs ~6-8s here).
        self.assertEqual(_history_start(40 + 2 * 10, settings.MAX_HISTORY_MESSAGES), 0)

    def test_retained_window_never_exceeds_cap_or_empties(self):
        from ryoda.llm import _history_start
        for total in range(1, 200):
            for cap in (1, 2, 5, 10, 20):
                start = _history_start(total, cap, jump=0)
                self.assertLessEqual(total - start, cap)
                self.assertGreaterEqual(total - start, 1)

    def test_unlimited_and_zero(self):
        from ryoda.llm import _history_start
        self.assertEqual(_history_start(100, -1), 0)
        self.assertEqual(_history_start(100, 0), 100)

    def test_build_messages_uses_jump_trim(self):
        from ryoda.llm import build_messages
        conv = [{"role": "user", "text": str(i)} for i in range(16)]
        msgs = build_messages(conv, max_history=10)
        self.assertEqual(len(msgs), 6)                    # start=10, not 6 (one-per-turn slide)
        self.assertEqual(msgs[0]["content"], "10")
        self.assertEqual(msgs[-1]["content"], "15")


class TestPersistence(unittest.TestCase):
    def test_atomic_roundtrip_and_schema(self):
        conv = [{"role": "user", "text": "hi"}, {"role": "ai", "text": "hello"}]
        self.assertTrue(is_valid_convo(conv))
        self.assertFalse(is_valid_convo([{"role": "user"}]))
        self.assertFalse(is_valid_convo("nope"))
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "sub", "convo.json")
            save_convo(p, conv)
            self.assertEqual(load_convo(p), conv)
            self.assertFalse(os.path.exists(p + ".tmp"))
            with open(p) as f:
                self.assertEqual(json.load(f), conv)

    def test_load_corrupt_returns_empty(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "convo.json")
            with open(p, "w") as f:
                f.write("{not json")
            self.assertEqual(load_convo(p), [])


class TestSpeechConversation(unittest.TestCase):
    def test_speech_turns_are_a_conversation_and_persisted(self):
        # two spoken utterances then a spoken quit; fake PCM + fake STT + fake reply
        pcms = iter([b"\x01\x02" * 320, b"\x03\x04" * 320, b"\x05\x06" * 320, b"\x00" * 640])
        spoken = iter(["one", "two", "quit"])
        conv = []

        def fake_get_pcm():
            return next(pcms)

        def fake_transcribe(pcm):
            return next(spoken)

        def fake_stream_block(you, messages, **kwargs):
            return "reply to " + you

        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "convo.json")
            speech_conversation_mode(conv, convo_path=p, stream_block=fake_stream_block,
                                     get_pcm=fake_get_pcm, transcribe_fn=fake_transcribe,
                                     speak=False)
            roles = [t["role"] for t in conv]
            self.assertEqual(roles, ["user", "ai", "user", "ai"])     # conversation, not one-off
            self.assertEqual(conv[0]["text"], "one")
            self.assertEqual(conv[1]["text"], "reply to one")
            saved = load_convo(p)
            self.assertEqual(saved, conv)                              # every turn persisted
            self.assertEqual(len(saved), 4)

    def test_quit_word_only_stops_conversation(self):
        spoken = iter(["hello", "q"])
        with tempfile.TemporaryDirectory() as d:
            conv = []
            speech_conversation_mode(conv, convo_path=os.path.join(d, "c.json"),
                                     stream_block=lambda y, m, **kwargs: "ok",
                                     get_pcm=lambda: b"\x00" * 640,
                                     transcribe_fn=lambda pcm: next(spoken),
                                     speak=False)
            self.assertEqual(len(conv), 2)                             # 'hello'+reply; 'q' not appended


class TestSayCommand(unittest.TestCase):
    def test_say_voice_and_extra_args_modular(self):
        import stat
        from ryoda.tts import MacSayStreamingSpeaker
        with tempfile.TemporaryDirectory() as d:
            fake = os.path.join(d, "say")
            with open(fake, "w") as f:
                f.write("#!/bin/sh\ncat >/dev/null\nexit 0\n")
            os.chmod(fake, 0o755)
            spk = MacSayStreamingSpeaker(binary=fake, voice="Rishi", say_args='-r 200 --foo "bar baz"')
            cmd = spk._build_say_command()
            self.assertEqual(cmd[:3], [fake, "-v", "Rishi"])     # say -v "Rishi"
            self.assertIn("-r", cmd); self.assertIn("200", cmd)
            self.assertIn("--foo", cmd); self.assertIn("bar baz", cmd)
            self.assertEqual(cmd[-2:], ["-f", "-"])              # PTY stdin last
            spk.close()


class TestExtraInfo(unittest.TestCase):
    def test_chunk_markdown_by_headings(self):
        from ryoda.extra_info import chunk_markdown
        text = "# Title\nintro\n\n## Section A\nalpha beta\n\n## Section B\ngamma\n"
        chunks = chunk_markdown(text, file="X.md", title="X", max_chars=80)
        self.assertTrue(chunks)
        self.assertTrue(any(c.heading == "Section A" for c in chunks))
        self.assertTrue(any(c.heading == "Section B" for c in chunks))
        self.assertTrue(all(c.file == "X.md" for c in chunks))

    def test_auto_source_md_drop_in_by_filename_and_content(self):
        from ryoda.extra_info import ExtraInfoStore, auto_extra_info_messages
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "YODA_INFO.md"), "w") as f:
                f.write("# Venky YODA\norgan donation club in Delhi\n\n## Pledges\n60+ pledges\n")
            with open(os.path.join(d, "UNRELATED.md"), "w") as f:
                f.write("# Bananas\nbanana smoothie recipe\n")
            store = ExtraInfoStore(directory=d)
            files = store.files()
            self.assertEqual(len(files), 2)
            self.assertTrue(any(f["file"] == "YODA_INFO.md" for f in files))
            # match by cached CONTENT
            msgs = auto_extra_info_messages([{"role": "user", "content": "how many pledges?"}], store=store)
            self.assertTrue(msgs and msgs[0]["role"] != "system")
            self.assertIn("pledges", msgs[0]["content"].lower())
            # match by FILE NAME
            msgs2 = auto_extra_info_messages([{"role": "user", "content": "what is YODA_INFO?"}], store=store)
            self.assertIn("YODA_INFO.md", msgs2[0]["content"])
            # drop-in: new .md picked up on rescan
            with open(os.path.join(d, "NEW.md"), "w") as f:
                f.write("# New\ndropped in extra data\n")
            msgs3 = auto_extra_info_messages([{"role": "user", "content": "dropped in extra data"}], store=store)
            self.assertIn("NEW.md", msgs3[0]["content"])

    def test_stable_block_is_identical_across_queries(self):
        from unittest import mock
        from ryoda import settings as st
        from ryoda.extra_info import ExtraInfoStore, auto_extra_info_messages
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "YODA_INFO.md"), "w") as f:
                f.write("# YODA\norgan donation club\n\n## Pledges\n60+ pledges\n")
            store = ExtraInfoStore(directory=d)
            with mock.patch.object(st, "EXTRA_INFO_MODE", "stable"):
                a = auto_extra_info_messages([{"role": "user", "content": "pledges"}], store=store)
                b = auto_extra_info_messages([{"role": "user", "content": "unrelated topic"}], store=store)
            self.assertEqual(a, b)                          # identical bytes -> prompt cache stays valid
            self.assertEqual(len(a), 1)
            self.assertNotEqual(a[0]["role"], "system")
            self.assertIn("60+ pledges", a[0]["content"])   # all chunks, not query-filtered

    def test_auto_mode_still_query_selects(self):
        from unittest import mock
        from ryoda import settings as st
        from ryoda.extra_info import ExtraInfoStore, auto_extra_info_messages
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "A.md"), "w") as f:
                f.write("# A\nalpha beta\n")
            with open(os.path.join(d, "B.md"), "w") as f:
                f.write("# B\ngamma delta\n")
            store = ExtraInfoStore(directory=d)
            with mock.patch.object(st, "EXTRA_INFO_MODE", "auto"):
                only_a = auto_extra_info_messages([{"role": "user", "content": "alpha"}], store=store)
            self.assertIn("alpha", only_a[0]["content"])
            self.assertNotIn("gamma", only_a[0]["content"])

    def test_extra_info_not_system_and_not_history(self):
        from ryoda.llm import build_messages
        conv = [{"role": "user", "text": "hi"}, {"role": "ai", "text": "hello"}]
        self.assertEqual(len(build_messages(conv)), 2)   # build_messages unaffected; ask_ai injects separately
        from ryoda.persistence import is_valid_convo
        self.assertTrue(is_valid_convo(conv))


class TestTTS(unittest.TestCase):
    def test_clean_for_speech_strips_markdown(self):
        from ryoda.tts import clean_for_speech
        s = clean_for_speech("## Title\n- **bold** and `code` and [link](http://x)\n```\ncode block\n```")
        self.assertNotIn("**", s)
        self.assertNotIn("`", s)
        self.assertNotIn("http://x", s)
        self.assertNotIn("#", s)
        self.assertIn("bold", s)
        self.assertIn("link", s)

    def test_stream_reply_without_speak_prints_and_returns(self):
        from ryoda.conversation import _stream_reply
        pieces = ["Hello", " world", "."]
        def fake_ask(messages, on_token=None):
            for p in pieces:
                if on_token:
                    on_token(p)
            return "".join(pieces)
        got = []
        out = _stream_reply([], ask_ai_fn=fake_ask, on_token=got.append, speak=False, print_tokens=False)
        self.assertEqual(out, "Hello world.")
        self.assertEqual(got, pieces)               # streaming tokens forwarded

    def test_mac_say_speaker_chunks_sentences_with_fake_binary(self):
        import stat
        from ryoda.tts import MacSayStreamingSpeaker
        with tempfile.TemporaryDirectory() as d:
            fake = os.path.join(d, "say")
            with open(fake, "w") as f:
                f.write("#!/bin/sh\ncat >/dev/null\nexit 0\n")
            os.chmod(fake, 0o755)
            spk = MacSayStreamingSpeaker(binary=fake)
            spk.feed("First sentence. Second ")
            spk.feed("sentence here. Tail")
            spk.close()                              # flush + wait
            self.assertGreaterEqual(spk.spoken_chunks, 1)   # spoken before/while streaming, ordered

    def test_sentence_chunk_unit_uses_size_as_number_of_sentences(self):
        import stat
        from ryoda.tts import MacSayStreamingSpeaker
        with tempfile.TemporaryDirectory() as d:
            fake = os.path.join(d, "say")
            with open(fake, "w") as f:
                f.write("#!/bin/sh\ncat >/dev/null\nexit 0\n")
            os.chmod(fake, 0o755)
            spk = MacSayStreamingSpeaker(binary=fake, words_per_chunk=2, chunk_unit="sentences")
            spk.feed("One. Two. Three. Four. ")
            spk.close()
            self.assertEqual(spk.chunk_unit, "sentences")
            self.assertGreaterEqual(spk.spoken_chunks, 2)   # 2 sentences per chunk


class TestUartPacket(unittest.TestCase):
    def test_header_format_matches_esp(self):
        # _HEADER is <BBH; full 4-byte header after SYNC:
        hdr = _HEADER.pack(PACKET_TYPE, 7, FRAME_BYTES)
        self.assertEqual(len(hdr), 4)
        self.assertEqual(_HEADER.unpack(hdr), (PACKET_TYPE, 7, FRAME_BYTES))
        self.assertEqual(SYNC, 0xAA)
        self.assertEqual(PACKET_TYPE, 0x01)
        self.assertEqual(FRAME_BYTES, 640)


class TestHardSplit(unittest.TestCase):
    def test_overlap_larger_than_chunk_terminates(self):
        # Regression: max_chars <= overlap used to loop forever.
        from ryoda.extra_info import _hard_split
        pieces = _hard_split("x" * 500, max_chars=50, overlap=120)
        self.assertTrue(pieces)
        self.assertTrue(all(len(p) <= 50 for p in pieces))
        self.assertLessEqual(len(pieces), 20)

    def test_one_char_chunks_terminate(self):
        from ryoda.extra_info import _hard_split
        self.assertEqual(_hard_split("abc", 1, 0), ["a", "b", "c"])


class TestTTSCycle(unittest.TestCase):
    """Uses a silent fake `say`; no audio is produced."""

    @staticmethod
    def _fake_say(directory, sleep_s=0.25):
        log = os.path.join(directory, "pids.txt")
        fake = os.path.join(directory, "say")
        with open(fake, "w") as f:
            f.write("#!/bin/sh\n")
            f.write(f'echo $$ >> "{log}"\n')
            f.write("while IFS= read -r line; do :; done\n")   # ends on EOT
            f.write(f"sleep {sleep_s}\n")
        os.chmod(fake, 0o755)
        return fake, log

    def test_end_message_waits_for_audio_then_rotates(self):
        from ryoda.tts import MacSayStreamingSpeaker
        with tempfile.TemporaryDirectory() as d:
            fake, log = self._fake_say(d)
            spk = MacSayStreamingSpeaker(binary=fake)
            try:
                self.assertIsNotNone(spk._current)
                self.assertIsNotNone(spk._spare)
                spk.feed("Hello there.")
                started = time.monotonic()
                spk.end_message()
                self.assertGreaterEqual(time.monotonic() - started, 0.2)  # waited for `say`
                self.assertIsNotNone(spk._current)      # spare promoted
                self.assertIsNotNone(spk._spare)        # next spare warming
                self.assertIsNone(spk._current.proc.poll())
                self.assertIsNone(spk._spare.proc.poll())
                self.assertEqual(self._logged_pids(log, 3), 3)
            finally:
                spk.close()
            self.assertIsNone(spk._current)
            self.assertIsNone(spk._spare)

    @staticmethod
    def _logged_pids(log, want, timeout=2.0):
        pids = set()
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with open(log) as f:
                pids = set(f.read().split())
            if len(pids) >= want:
                break
            time.sleep(0.01)
        return len(pids)

    def test_many_messages_do_not_leak_processes(self):
        from ryoda.tts import MacSayStreamingSpeaker
        with tempfile.TemporaryDirectory() as d:
            fake, log = self._fake_say(d, sleep_s=0)
            spk = MacSayStreamingSpeaker(binary=fake)
            try:
                for i in range(3):
                    spk.feed(f"Message {i}.")
                    spk.end_message()
            finally:
                spk.close()
            # 2 at startup + one replacement per message; only 2 ever alive.
            self.assertEqual(self._logged_pids(log, 5), 5)


class TestSpeakerLifecycle(unittest.TestCase):
    class FakeSpeaker:
        def __init__(self):
            self.fed = []
            self.ended = 0
            self.closed = 0

        def feed(self, piece):
            self.fed.append(piece)

        def end_message(self):
            self.ended += 1

        def close(self):
            self.closed += 1

    @staticmethod
    def _fake_ask(pieces):
        def ask(messages, on_token=None):
            for p in pieces:
                if on_token:
                    on_token(p)
            return "".join(pieces)
        return ask

    def test_ephemeral_speaker_is_closed_once(self):
        from unittest import mock
        import ryoda.conversation as conv_mod
        made = []

        def factory():
            s = self.FakeSpeaker()
            made.append(s)
            return s

        with mock.patch.object(conv_mod, "MacSayStreamingSpeaker", factory):
            out = conv_mod._stream_reply([], ask_ai_fn=self._fake_ask(["Hel", "lo."]),
                                         speak=True, print_tokens=False)
        self.assertEqual(out, "Hello.")
        self.assertEqual(len(made), 1)
        self.assertEqual(made[0].fed, ["Hel", "lo."])
        self.assertEqual(made[0].ended, 1)
        self.assertEqual(made[0].closed, 1)

    def test_injected_speaker_is_not_closed_here(self):
        from ryoda.conversation import _stream_reply
        spk = self.FakeSpeaker()
        out = _stream_reply([], ask_ai_fn=self._fake_ask(["ok"]), speak=True,
                            print_tokens=False, speaker=spk)
        self.assertEqual(out, "ok")
        self.assertEqual(spk.ended, 1)
        self.assertEqual(spk.closed, 0)      # owned by the conversation, not the turn


class TestUartLiveness(unittest.TestCase):
    class FakeSerial:
        def __init__(self, data=b""):
            self.data = bytearray(data)
            self.reset_calls = 0
            self.port = "fake"

        def read(self, n):
            if not self.data:
                time.sleep(0.002)
                return b""
            out = bytes(self.data[:n])
            del self.data[:n]
            return out

        def reset_input_buffer(self):
            self.reset_calls += 1

        def close(self):
            pass

    def test_utterance_raises_when_stream_stalls(self):
        from unittest import mock
        from ryoda import settings as st
        from ryoda.uart import UARTSpeechSource, SerialError
        src = UARTSpeechSource(ser=self.FakeSerial(), vad_mode=0)
        with mock.patch.object(st, "SERIAL_STALL_TIMEOUT", 0.05), \
             mock.patch.object(st, "ECHO_GUARD_MS", 0):
            with self.assertRaises(SerialError):
                src.utterance()

    def test_frame_parses(self):
        from ryoda.uart import UARTSpeechSource
        frame = bytes([SYNC]) + _HEADER.pack(PACKET_TYPE, 9, FRAME_BYTES) + b"\x00\x00" * (FRAME_BYTES // 2)
        src = UARTSpeechSource(ser=self.FakeSerial(frame), vad_mode=0)
        seq, payload = src._read_frame(deadline=time.monotonic() + 1)
        self.assertEqual(seq, 9)
        self.assertEqual(len(payload), FRAME_BYTES)

    def test_flush_resets_buffer_and_seq(self):
        from unittest import mock
        from ryoda import settings as st
        from ryoda.uart import UARTSpeechSource
        ser = self.FakeSerial()
        src = UARTSpeechSource(ser=ser, vad_mode=0)
        src.last_seq = 7
        with mock.patch.object(st, "ECHO_GUARD_MS", 0):
            src._flush_stale()
        self.assertEqual(ser.reset_calls, 1)
        self.assertIsNone(src.last_seq)


class TestSystemMicSource(unittest.TestCase):
    """`--use-system-mic`: EXACT SAME ROUTE as UART, system mic as audio source."""

    SILENCE = b"\x00\x00" * 320
    SPEECH = b"\x01\x02" * 320

    class FakeCapture:
        """Injected mic: yields pre-scripted frames; counts drop_buffered/close."""

        def __init__(self, frames):
            self.frames = list(frames)
            self.dropped = 0
            self.closed = False
            self.description = "fake-mic"

        def read_frame(self, n, deadline=None):
            if not self.frames:
                raise TimeoutError("no frame")
            return self.frames.pop(0)

        def drop_buffered(self):
            self.dropped += 1

        def close(self):
            self.closed = True

    def test_same_route_as_uart_shared_machinery(self):
        from ryoda.mic import SystemMicSpeechSource
        from ryoda.uart import FrameSpeechSource, UARTSpeechSource
        self.assertTrue(issubclass(SystemMicSpeechSource, FrameSpeechSource))
        self.assertTrue(issubclass(UARTSpeechSource, FrameSpeechSource))
        # only frame acquisition differs; segmentation/flush/liveness are inherited, not reimplemented
        self.assertIs(SystemMicSpeechSource.utterance, FrameSpeechSource.utterance)
        self.assertIs(UARTSpeechSource.utterance, FrameSpeechSource.utterance)
        self.assertIs(SystemMicSpeechSource._flush_stale, FrameSpeechSource._flush_stale)
        self.assertIs(UARTSpeechSource._flush_stale, FrameSpeechSource._flush_stale)

    def test_utterance_segments_speech_like_uart(self):
        from ryoda.mic import SystemMicSpeechSource
        cap = self.FakeCapture([self.SPEECH] * 6 + [self.SILENCE] * 16)
        src = SystemMicSpeechSource(capture=cap, vad_mode=0)
        src.vad.is_speech = lambda frame, rate: frame != self.SILENCE
        segment = src.utterance()
        self.assertTrue(segment)
        self.assertEqual(len(segment) % 2, 0)                     # s16le, even length
        self.assertLessEqual(len(segment), src.ring.capacity)     # <= RING_SECONDS
        self.assertEqual(src.dropped, 0)                          # local seq always +1
        self.assertEqual(cap.dropped, 1)                          # half-duplex pre-VAD flush
        with src:
            pass
        self.assertTrue(cap.closed)

    def test_stall_raises_serial_error(self):
        from unittest import mock
        from ryoda import settings as st
        from ryoda.mic import SystemMicSpeechSource
        from ryoda.uart import SerialError
        src = SystemMicSpeechSource(capture=self.FakeCapture([]), vad_mode=0)
        with mock.patch.object(st, "SERIAL_STALL_TIMEOUT", 0.05), \
             mock.patch.object(st, "ECHO_GUARD_MS", 0):
            with self.assertRaises(SerialError):
                src.utterance()

    def test_mic_error_is_serial_error(self):
        from ryoda.mic import MicError
        from ryoda.uart import SerialError
        self.assertTrue(issubclass(MicError, SerialError))

    def test_flush_drops_buffered_input_and_resets_seq(self):
        from unittest import mock
        from ryoda import settings as st
        from ryoda.mic import SystemMicSpeechSource
        cap = self.FakeCapture([])
        src = SystemMicSpeechSource(capture=cap, vad_mode=0)
        src.last_seq = 3
        with mock.patch.object(st, "ECHO_GUARD_MS", 0):
            src._flush_stale()
        self.assertEqual(cap.dropped, 1)
        self.assertIsNone(src.last_seq)

    def test_ffmpeg_mic_capture_frames_drain_close_and_eof(self):
        import stat
        from ryoda.mic import FFmpegMicCapture, MicError
        with tempfile.TemporaryDirectory() as d:
            fake = os.path.join(d, "ffmpeg")
            with open(fake, "w") as f:
                f.write("#!/bin/sh\nwhile true; do head -c 65536 /dev/zero || exit 1; done\n")
            os.chmod(fake, 0o755)
            cap = FFmpegMicCapture(ffmpeg_bin=fake)
            try:
                self.assertEqual(cap.read_frame(FRAME_BYTES, time.monotonic() + 2), b"\x00" * FRAME_BYTES)
                cap.drop_buffered()
                self.assertEqual(len(cap.read_frame(FRAME_BYTES, time.monotonic() + 2)), FRAME_BYTES)
            finally:
                cap.close()
            self.assertIsNotNone(cap.proc.poll())                 # ffmpeg stopped
            # finite stream -> EOF -> MicError
            fin = os.path.join(d, "ffmpeg-finite")
            with open(fin, "w") as f:
                f.write("#!/bin/sh\nhead -c 100 /dev/zero\n")
            os.chmod(fin, 0o755)
            cap2 = FFmpegMicCapture(ffmpeg_bin=fin)
            try:
                with self.assertRaises(MicError):
                    cap2.read_frame(FRAME_BYTES, time.monotonic() + 2)
            finally:
                cap2.close()

    def test_input_format_and_device_darwin(self):
        from unittest import mock
        import ryoda.mic as mic_mod
        with mock.patch.object(mic_mod.sys, "platform", "darwin"), \
             mock.patch.object(mic_mod.settings, "MIC_DEVICE", None):
            self.assertEqual(mic_mod._input_format_and_device(None), ("avfoundation", ":default"))
            self.assertEqual(mic_mod._input_format_and_device("1"), ("avfoundation", ":1"))
            self.assertEqual(mic_mod._input_format_and_device("Built-in Microphone"),
                             ("avfoundation", ":Built-in Microphone"))

    def test_cli_apple_speech_flag_swaps_only_the_recognizer(self):
        from unittest import mock
        import ryoda.cli as cli
        seen = {}

        class FakeSource:
            def __init__(self, *a, **k):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def utterance(self):
                return b"\x00" * 640

        with mock.patch.object(cli, "SystemMicSpeechSource", FakeSource), \
             mock.patch.object(cli, "start_llm_warmup", lambda **k: None), \
             mock.patch.object(cli, "speech_conversation_mode",
                               lambda conv, **kw: seen.update(kw)), \
             mock.patch.object(cli, "load_convo", lambda p: []), \
             mock.patch.object(cli, "convo_file_path",
                               lambda: os.path.join(tempfile.gettempdir(), "c.json")), \
             mock.patch.object(cli, "announce_apple_stt",
                               lambda: seen.update(announced=True)), \
             mock.patch.object(cli.settings, "USE_UART", True):
            cli.main(["--fresh", "--use-system-mic", "--use-apple-speech-recog"])

        self.assertIs(seen["transcribe_fn"], cli.apple_transcribe)
        self.assertTrue(seen["announced"])
        self.assertEqual(seen["label"], "MIC")        # audio source is untouched

    def test_cli_default_recognizer_is_whisper(self):
        from unittest import mock
        import ryoda.cli as cli
        seen = {}

        class FakeSource:
            def __init__(self, *a, **k):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def utterance(self):
                return b"\x00" * 640

        with mock.patch.object(cli, "SystemMicSpeechSource", FakeSource), \
             mock.patch.object(cli, "start_llm_warmup", lambda **k: None), \
             mock.patch.object(cli, "speech_conversation_mode",
                               lambda conv, **kw: seen.update(kw)), \
             mock.patch.object(cli, "load_convo", lambda p: []), \
             mock.patch.object(cli, "convo_file_path",
                               lambda: os.path.join(tempfile.gettempdir(), "c.json")), \
             mock.patch.object(cli.settings, "USE_UART", True), \
             mock.patch.object(cli.settings, "STT_BACKEND", "whisper.cpp"):
            cli.main(["--fresh", "--use-system-mic"])

        self.assertIs(seen["transcribe_fn"], cli.transcribe)

    def test_cli_use_system_mic_exact_same_route_as_uart(self):
        from unittest import mock
        import ryoda.cli as cli

        def run(argv, source_name):
            seen = {}

            class FakeSource:
                def __init__(self, *a, **k):
                    pass

                def __enter__(self):
                    return self

                def __exit__(self, *a):
                    return False

                def utterance(self):
                    return b"\x00" * 640

            with mock.patch.object(cli, source_name, FakeSource), \
                 mock.patch.object(cli, "start_llm_warmup", lambda **k: None), \
                 mock.patch.object(cli, "speech_conversation_mode",
                                   lambda conv, **kw: seen.update(conv=conv, kwargs=kw)), \
                 mock.patch.object(cli, "load_convo", lambda p: []), \
                 mock.patch.object(cli, "convo_file_path", lambda: os.path.join(tempfile.gettempdir(), "c.json")), \
                 mock.patch.object(cli.settings, "USE_UART", True):
                cli.main(argv)
            return seen

        uart = run(["--fresh"], "UARTSpeechSource")
        mic = run(["--fresh", "--use-system-mic"], "SystemMicSpeechSource")
        u = {k: v for k, v in uart["kwargs"].items() if k not in ("get_pcm", "label")}
        m = {k: v for k, v in mic["kwargs"].items() if k not in ("get_pcm", "label")}
        self.assertEqual(u, m)                                     # identical convo_path + stream_block + transcribe_fn
        # only the log prefix differs (a dead mic is terminal, a dead serial link retries)
        self.assertEqual(uart["kwargs"]["label"], "UART")
        self.assertEqual(mic["kwargs"]["label"], "MIC")
        self.assertEqual(uart["kwargs"]["get_pcm"].__name__, "utterance")
        self.assertEqual(mic["kwargs"]["get_pcm"].__name__, "utterance")
        self.assertIs(uart["kwargs"]["stream_block"], mic["kwargs"]["stream_block"])
        self.assertIs(uart["kwargs"]["transcribe_fn"], mic["kwargs"]["transcribe_fn"])

    def test_cli_use_system_mic_forces_speech_route_when_uart_disabled(self):
        from unittest import mock
        import ryoda.cli as cli
        called = {}

        class FakeMic:
            def __init__(self, *a, **k):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def utterance(self):
                return b"\x00" * 640

        with mock.patch.object(cli, "SystemMicSpeechSource", FakeMic), \
             mock.patch.object(cli, "start_llm_warmup", lambda **k: None), \
             mock.patch.object(cli, "speech_conversation_mode", lambda conv, **kw: called.setdefault("scm", kw)), \
             mock.patch.object(cli, "get_wav", lambda p: called.setdefault("get_wav", p)), \
             mock.patch.object(cli, "load_convo", lambda p: []), \
             mock.patch.object(cli, "convo_file_path", lambda: os.path.join(tempfile.gettempdir(), "c.json")), \
             mock.patch.object(cli.settings, "USE_UART", False):
            cli.main(["--use-system-mic", "--fresh"])
        self.assertIn("scm", called)
        self.assertNotIn("get_wav", called)                        # NOT the single-shot audio.wav path


class TestContextWindowAndPayload(unittest.TestCase):
    """num_ctx must always be sent; full ordered history; correct roles; serialization round-trip."""

    def _capture(self, messages, **kw):
        from unittest import mock
        import ryoda.llm as llm_mod

        captured = {}

        class FakeResp:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def raise_for_status(self):
                pass

            def iter_lines(self, decode_unicode=True):
                yield json.dumps({"message": {"role": "assistant", "content": "ok"}, "done": False})
                yield json.dumps({"done": True})

        def fake_post(url, json=None, **kwargs):
            captured["url"] = url
            captured["payload"] = json
            captured["kwargs"] = kwargs
            return FakeResp()

        with mock.patch.object(llm_mod.requests, "post", fake_post):
            out = llm_mod.ask_ai(messages, **kw)
        return out, captured

    def test_ask_ai_payload_full_ordered_history_roles_system_and_num_ctx(self):
        conv = [{"role": "user", "text": "My name is Reyansh."},
                {"role": "ai", "text": "Nice to meet you, Reyansh!"},
                {"role": "user", "text": "The sky is green."},
                {"role": "ai", "text": "Noted."},
                {"role": "user", "text": "What's my name?"}]
        msgs = build_messages(conv, max_history=-1)
        out, captured = self._capture(msgs, extra_info=False)
        self.assertEqual(out, "ok")
        payload = captured["payload"]
        sent = payload["messages"]
        # system first; then full chronological history; correct roles; latest last
        self.assertEqual(sent[0]["role"], "system")
        self.assertEqual([m["role"] for m in sent[1:]],
                         ["user", "assistant", "user", "assistant", "user"])
        self.assertEqual([m["content"] for m in sent[1:]],
                         ["My name is Reyansh.", "Nice to meet you, Reyansh!",
                          "The sky is green.", "Noted.", "What's my name?"])
        self.assertEqual(sent[-1], {"role": "user", "content": "What's my name?"})
        # conversation is multi-message, not a single prompt; nothing dropped
        self.assertEqual(len(sent), 1 + len(conv))
        # num_ctx ALWAYS present and >= 4096 so history is never silently truncated
        self.assertIn("num_ctx", payload["options"])
        self.assertGreaterEqual(payload["options"]["num_ctx"], 4096)
        # streaming + no hidden thinking preserved
        self.assertTrue(payload["stream"])
        self.assertFalse(payload["think"])

    def test_num_ctx_sent_even_when_setting_zero(self):
        from unittest import mock
        import ryoda.llm as llm_mod
        with mock.patch.object(llm_mod.settings, "OLLAMA_NUM_CTX", 0):
            _, captured = self._capture([{"role": "user", "content": "hi"}], extra_info=False)
        self.assertGreaterEqual(captured["payload"]["options"]["num_ctx"], 4096)

    def test_num_ctx_explicit_override_preserved(self):
        from unittest import mock
        import ryoda.llm as llm_mod
        with mock.patch.object(llm_mod.settings, "OLLAMA_NUM_CTX", 32768):
            _, captured = self._capture([{"role": "user", "content": "hi"}], extra_info=False)
        self.assertEqual(captured["payload"]["options"]["num_ctx"], 32768)

    def test_build_messages_serialization_and_history_cap(self):
        conv = [{"role": "user", "text": "u1"}, {"role": "ai", "text": "a1"},
                {"role": "user", "text": "u2"}, {"role": "ai", "text": "a2"}]
        full = [{"role": "user", "content": "u1"}, {"role": "assistant", "content": "a1"},
                {"role": "user", "content": "u2"}, {"role": "assistant", "content": "a2"}]
        self.assertEqual(build_messages(conv, max_history=-1), full)      # unlimited
        self.assertEqual(build_messages(conv, max_history=2), full[2:])   # keep LAST N, chronological
        self.assertEqual(build_messages(conv, max_history=0), [])         # 0 sends nothing (not everything)
        self.assertEqual(build_messages(conv, max_history=99), full)      # cap larger than history
        # conv itself is not mutated by building messages
        self.assertEqual(len(conv), 4)
        self.assertEqual(conv[0], {"role": "user", "text": "u1"})

    def test_identity_and_context_retained_across_turns_in_payload(self):
        # exact required scenario + intervening turns; nothing reset; nothing hardcoded
        spoken = iter(["My name is Reyansh.", "What color is the sky?", "Hmm, okay.",
                       "What's my name?", "quit"])
        seen = {}

        def fake_stream_block(you, messages, **kwargs):
            seen.setdefault("calls", []).append(messages)
            return "ok"

        conv = []
        speech_conversation_mode(
            conv, convo_path=None, stream_block=fake_stream_block,
            get_pcm=lambda: b"\x01\x02" * 320, transcribe_fn=lambda pcm: next(spoken), speak=False)
        recall_payload = seen["calls"][-1]                      # call for "What's my name?"
        contents = [m["content"] for m in recall_payload]
        roles = [m["role"] for m in recall_payload]
        self.assertIn("My name is Reyansh.", contents)          # earlier user fact retained
        self.assertEqual(roles[contents.index("My name is Reyansh.")], "user")
        self.assertEqual(roles.count("assistant"), roles.count("user") - 1)  # assistant turns included
        self.assertIn("ok", contents)                           # assistant responses in context
        self.assertEqual(recall_payload[-1], {"role": "user", "content": "What's my name?"})
        # chronological: introduction first, then intervening turns, recall question last
        self.assertEqual(contents[0], "My name is Reyansh.")
        self.assertLess(contents.index("My name is Reyansh."), contents.index("What color is the sky?"))
        self.assertLess(contents.index("What color is the sky?"), contents.index("Hmm, okay."))
        self.assertLess(contents.index("Hmm, okay."), contents.index("What's my name?"))


class TestPersistenceAppendPreservesLoaded(unittest.TestCase):
    def test_loaded_history_not_overwritten_by_appends_or_restart(self):
        conv = [{"role": "user", "text": "earlier"}, {"role": "ai", "text": "context"}]
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "convo.json")
            save_convo(p, conv)
            loaded = load_convo(p)
            self.assertEqual(loaded, conv)                                   # restored correctly
            loaded.append({"role": "user", "text": "new"})                   # append, not reset
            loaded.append({"role": "ai", "text": "reply"})
            save_convo(p, loaded)
            self.assertEqual(load_convo(p), conv + [{"role": "user", "text": "new"},
                                                    {"role": "ai", "text": "reply"}])
            # restart: fresh load sees everything; original prefix intact
            again = load_convo(p)
            self.assertEqual(again[:2], conv)
            self.assertEqual(len(again), 4)
            self.assertTrue(os.path.exists(p))
            self.assertFalse(os.path.exists(p + ".tmp"))


class TestSTTAnnotations(unittest.TestCase):
    def test_annotation_only_output_is_not_speech(self):
        from ryoda.stt import _clean_text
        for raw in ("(beep)", "[BLANK_AUDIO]", "[MUSIC]", "[NOISE]", "[SILENCE]",
                    "*coughing*", " ... ", "(", ")"):
            self.assertEqual(_clean_text(raw), "", raw)

    def test_annotations_stripped_from_real_speech(self):
        from ryoda.stt import _clean_text
        self.assertEqual(_clean_text("[MUSIC] hello there"), "hello there")
        self.assertEqual(_clean_text("hello [NOISE] world"), "hello world")
        self.assertEqual(_clean_text("(beep) what is organ donation?"), "what is organ donation?")
        self.assertEqual(_clean_text("[00:00:01.000 --> 00:00:02.000]  hi  there"), "hi there")

    def test_punctuation_only_output_is_not_speech(self):
        from ryoda.stt import _clean_text
        self.assertEqual(_clean_text("..."), "")
        self.assertEqual(_clean_text("?!"), "")

    def test_normal_speech_preserved(self):
        from ryoda.stt import _clean_text
        self.assertEqual(_clean_text("  I want to be a donor.  "), "I want to be a donor.")


class TestLLMStreamCompletion(unittest.TestCase):
    def _ask(self, lines):
        from unittest import mock
        import ryoda.llm as llm_mod

        class FakeResp:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def raise_for_status(self):
                pass

            def iter_lines(self, decode_unicode=True):
                yield from lines

        with mock.patch.object(llm_mod.requests, "post", lambda *a, **k: FakeResp()):
            return llm_mod.ask_ai([{"role": "user", "content": "hi"}], extra_info=False)

    def test_truncated_stream_raises_instead_of_returning_partial(self):
        from ryoda.llm import LLMError
        lines = [json.dumps({"message": {"content": "half a re"}, "done": False})]
        with self.assertRaises(LLMError):
            self._ask(lines)

    def test_completed_stream_returns_text(self):
        lines = [json.dumps({"message": {"content": "ok"}, "done": False}),
                 json.dumps({"done": True})]
        self.assertEqual(self._ask(lines), "ok")


class TestStartupPreload(unittest.TestCase):
    def tearDown(self):
        import ryoda.llm as llm_mod
        llm_mod._WARMUP_DONE.set()

    def test_warmup_prefills_stable_prefix_with_padding(self):
        from unittest import mock
        import ryoda.llm as llm_mod

        posted = []
        ref = [{"role": "user", "content": "STABLE REFERENCE BLOCK"}]

        class FakeResp:
            def raise_for_status(self):
                pass

            def json(self):
                return {"done": True, "prompt_eval_count": 100,
                        "prompt_eval_cached_count": 0, "prompt_eval_duration": 1}

        def fake_post(url, json=None, **kw):
            posted.append(json)
            return FakeResp()

        with mock.patch.object(llm_mod, "warmup_reference_messages", lambda: ref), \
             mock.patch.object(llm_mod.requests, "post", fake_post):
            self.assertTrue(llm_mod.warmup_llm())

        payload = posted[0]
        msgs = payload["messages"]
        self.assertEqual(msgs[0]["role"], "system")              # system prompt first
        self.assertEqual(msgs[1], ref[0])                        # stable reference next
        self.assertEqual(msgs[-1]["role"], "user")               # filler absorbs the tail
        self.assertTrue(msgs[-1]["content"])                     # non-empty
        self.assertFalse(payload["stream"])                      # non-streaming
        self.assertEqual(payload["options"]["num_predict"], 1)   # no real generation
        self.assertEqual(payload["options"]["num_batch"],
                         llm_mod.settings.OLLAMA_NUM_BATCH)      # must match ask_ai
        self.assertEqual(payload["options"]["num_ctx"],
                         llm_mod.settings.OLLAMA_NUM_CTX or llm_mod.DEFAULT_NUM_CTX)

    def test_warmup_prefills_loaded_history_prefix(self):
        from unittest import mock
        import ryoda.llm as llm_mod

        posted = []
        ref = [{"role": "user", "content": "STABLE REFERENCE BLOCK"}]
        conv = [
            {"role": "user", "text": "my cousin needs a kidney"},
            {"role": "ai", "text": "I can explain living donation."},
        ]

        class FakeResp:
            def raise_for_status(self):
                pass

            def json(self):
                return {"done": True, "prompt_eval_count": 100,
                        "prompt_eval_cached_count": 0, "prompt_eval_duration": 1}

        def fake_post(url, json=None, **kw):
            posted.append(json)
            return FakeResp()

        with mock.patch.object(llm_mod, "warmup_reference_messages", lambda: ref), \
             mock.patch.object(llm_mod.requests, "post", fake_post):
            self.assertTrue(llm_mod.warmup_llm(history=conv))

        msgs = posted[0]["messages"]
        self.assertEqual(msgs[0]["role"], "system")
        self.assertEqual(msgs[1], ref[0])
        # The prefilled history must be byte-identical to the history the first real
        # turn will send (after it appends its own user message).
        expected = llm_mod.build_messages(
            conv + [{"role": "user", "text": "Hello"}])[:-1]
        self.assertEqual(msgs[2:-1], expected)
        self.assertEqual(msgs[-1]["role"], "user")           # filler
        self.assertTrue(msgs[-1]["content"])

    def test_warmup_history_matches_first_turn_trim_boundary(self):
        import ryoda.llm as llm_mod

        conv = [{"role": "user" if i % 2 == 0 else "ai", "text": "turn %d" % i}
                for i in range(10)]
        history = llm_mod.warmup_history_messages(conv, max_history=5)
        first_turn = llm_mod.build_messages(
            conv + [{"role": "user", "text": "new"}], max_history=5)
        self.assertEqual(history, first_turn[:-1])

    def test_auto_mode_warmup_ignores_loaded_history(self):
        from unittest import mock
        import ryoda.llm as llm_mod

        posted = []
        conv = [{"role": "user", "text": "old"}, {"role": "ai", "text": "answer"}]

        class FakeResp:
            def raise_for_status(self):
                pass

            def json(self):
                return {"done": True}

        def fake_post(url, json=None, **kw):
            posted.append(json)
            return FakeResp()

        with mock.patch.object(llm_mod.settings, "EXTRA_INFO_MODE", "auto"), \
             mock.patch.object(llm_mod, "warmup_reference_messages", lambda: []), \
             mock.patch.object(llm_mod.requests, "post", fake_post):
            llm_mod.warmup_llm(history=conv)

        # `auto` re-ranks reference chunks per query, so history cannot be part of the
        # stable prefix; only system + filler are warmed.
        self.assertEqual([m["role"] for m in posted[0]["messages"]],
                         ["system", "user"])

    def test_start_warmup_snapshots_history(self):
        from unittest import mock
        import ryoda.llm as llm_mod

        seen = {}

        def fake_warmup(**kwargs):
            seen.update(kwargs)
            return True

        conv = [{"role": "user", "text": "only this"}]
        with mock.patch.object(llm_mod, "warmup_llm", side_effect=fake_warmup):
            thread = llm_mod.start_llm_warmup(history=conv)
            conv.append({"role": "user", "text": "not this"})
            thread.join(2)
        self.assertEqual([t["text"] for t in seen["history"]], ["only this"])

    def test_auto_mode_warmup_has_no_query_dependent_prefix(self):
        # Legacy `auto` re-ranks chunks against the query, so its prefix is unpredictable:
        # it must prewarm ONLY the system prompt, never fake a reference block.
        from unittest import mock
        import ryoda.llm as llm_mod

        with mock.patch.object(llm_mod.settings, "EXTRA_INFO_MODE", "auto"):
            self.assertEqual(llm_mod.warmup_reference_messages(), [])

    def test_ask_ai_sends_matching_num_batch(self):
        from unittest import mock
        import ryoda.llm as llm_mod

        captured = {}

        class FakeResp:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def raise_for_status(self):
                pass

            def iter_lines(self, decode_unicode=True):
                yield json.dumps({"done": True})

        def fake_post(url, json=None, **kw):
            captured["payload"] = json
            return FakeResp()

        with mock.patch.object(llm_mod.requests, "post", fake_post):
            llm_mod.ask_ai([{"role": "user", "content": "hi"}], extra_info=False)

        self.assertEqual(captured["payload"]["options"]["num_batch"],
                         llm_mod.settings.OLLAMA_NUM_BATCH)

    def test_warmup_event_set_on_success_and_failure(self):
        from unittest import mock
        import ryoda.llm as llm_mod

        with mock.patch.object(llm_mod, "warmup_llm", lambda **k: True):
            thread = llm_mod.start_llm_warmup()
            thread.join(2)
        self.assertTrue(llm_mod.wait_for_warmup(0))

        with mock.patch.object(llm_mod, "warmup_llm", side_effect=RuntimeError("boom")):
            thread = llm_mod.start_llm_warmup()
            thread.join(2)
        self.assertTrue(llm_mod.wait_for_warmup(0))                # failure still releases ask_ai

    def test_ask_ai_waits_for_running_model_load(self):
        from unittest import mock
        import ryoda.llm as llm_mod

        waited = []

        class FakeEvent:
            def wait(self, timeout=None):
                waited.append(timeout)
                return True

        class FakeResp:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def raise_for_status(self):
                pass

            def iter_lines(self, decode_unicode=True):
                yield json.dumps({"done": True})

        with mock.patch.object(llm_mod, "_WARMUP_DONE", FakeEvent()), \
             mock.patch.object(llm_mod.requests, "post", lambda *a, **k: FakeResp()):
            llm_mod.ask_ai([{"role": "user", "content": "hi"}], extra_info=False)
        self.assertEqual(len(waited), 1)
        self.assertGreater(waited[0], 0)


class TestCLIStartupErrors(unittest.TestCase):
    def test_missing_esp32_prints_message_and_returns_1(self):
        from unittest import mock
        import ryoda.cli as cli
        from ryoda.uart import SerialError

        called = {}

        def boom(*a, **k):
            raise SerialError("ESP32 USB Serial JTAG not found; set SERIAL_PORT")

        with mock.patch.object(cli, "UARTSpeechSource", boom), \
             mock.patch.object(cli, "speech_conversation_mode",
                               lambda *a, **k: called.setdefault("ran", True)), \
             mock.patch.object(cli, "start_llm_warmup", lambda **k: None), \
             mock.patch.object(cli, "load_convo", lambda p: []), \
             mock.patch.object(cli, "convo_file_path",
                               lambda: os.path.join(tempfile.gettempdir(), "c.json")), \
             mock.patch.object(cli.settings, "USE_UART", True):
            rc = cli.main([])
        self.assertEqual(rc, 1)
        self.assertNotIn("ran", called)

    def test_no_preload_skips_warmup(self):
        from unittest import mock
        import ryoda.cli as cli
        with mock.patch.object(cli, "start_llm_warmup",
                               side_effect=AssertionError("preload should be skipped")), \
             mock.patch.object(cli, "get_wav", lambda p: b""), \
             mock.patch.object(cli, "convo_file_path",
                               lambda: os.path.join(tempfile.gettempdir(), "c.json")), \
             mock.patch.object(cli.settings, "USE_UART", False):
            cli.main(["--no-preload", "--fresh"])                  # reaches the no-audio return, no preload


class TestCliWarmupHistory(unittest.TestCase):
    def test_loaded_history_is_passed_to_warmup(self):
        from unittest import mock
        import ryoda.cli as cli

        loaded = [{"role": "user", "text": "old question"},
                  {"role": "ai", "text": "old answer"}]
        seen = {}

        class FakeSource:
            def __init__(self, *a, **k):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def utterance(self):
                return b"\x00" * 640

        with mock.patch.object(cli, "SystemMicSpeechSource", FakeSource), \
             mock.patch.object(cli, "start_llm_warmup", lambda **k: seen.update(k)), \
             mock.patch.object(cli, "speech_conversation_mode", lambda *a, **k: None), \
             mock.patch.object(cli, "load_convo", lambda p: list(loaded)), \
             mock.patch.object(cli, "convo_file_path",
                               lambda: os.path.join(tempfile.gettempdir(), "c.json")), \
             mock.patch.object(cli.settings, "USE_UART", True), \
             mock.patch.object(cli.settings, "PERSIST_CONVO", True):
            cli.main(["--use-system-mic"])

        self.assertEqual(seen["history"], loaded)


class TestMicWaitsForModelLoad(unittest.TestCase):
    def test_mic_not_opened_until_warmup_finishes(self):
        import threading
        from unittest import mock
        import ryoda.cli as cli

        gate = threading.Event()
        order = []

        def fake_warmup(**kwargs):
            gate.wait(5)
            order.append("warmup-done")
            return True

        def fake_start(**kwargs):
            t = threading.Thread(target=fake_warmup, daemon=True)
            t.start()
            return t

        class FakeSource:
            def __init__(self, *a, **k):
                order.append("mic-open")

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def utterance(self):
                return b"\x00" * 640

        timer = threading.Timer(0.15, gate.set)
        timer.start()
        try:
            with mock.patch.object(cli, "SystemMicSpeechSource", FakeSource), \
                 mock.patch.object(cli, "start_llm_warmup", fake_start), \
                 mock.patch.object(cli, "prestart_whisper_server", lambda: None), \
                 mock.patch.object(cli, "speech_conversation_mode", lambda *a, **k: None), \
                 mock.patch.object(cli, "convo_file_path", lambda: "/tmp/c.json"), \
                 mock.patch.object(cli, "load_convo", lambda p: []), \
                 mock.patch.object(cli.settings, "USE_UART", True), \
                 mock.patch.object(cli.settings, "WHISPER_CPP_SERVER", False):
                cli.main(["--use-system-mic"])
        finally:
            timer.cancel()

        self.assertEqual(order, ["warmup-done", "mic-open"])

    def test_mic_waits_for_whisper_server_too(self):
        import threading
        from unittest import mock
        import ryoda.cli as cli

        gate = threading.Event()
        order = []

        def fake_prestart():
            gate.wait(5)
            order.append("whisper-ready")
            return True

        class FakeSource:
            def __init__(self, *a, **k):
                order.append("mic-open")

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def utterance(self):
                return b"\x00" * 640

        timer = threading.Timer(0.15, gate.set)
        timer.start()
        try:
            with mock.patch.object(cli, "SystemMicSpeechSource", FakeSource), \
                 mock.patch.object(cli, "start_llm_warmup", lambda **k: None), \
                 mock.patch.object(cli, "prestart_whisper_server", fake_prestart), \
                 mock.patch.object(cli, "speech_conversation_mode", lambda *a, **k: None), \
                 mock.patch.object(cli, "convo_file_path", lambda: "/tmp/c.json"), \
                 mock.patch.object(cli, "load_convo", lambda p: []), \
                 mock.patch.object(cli.settings, "USE_UART", True), \
                 mock.patch.object(cli.settings, "WHISPER_CPP_SERVER", True):
                cli.main(["--use-system-mic"])
        finally:
            timer.cancel()

        self.assertEqual(order, ["whisper-ready", "mic-open"])


class TestNoPersistentHistory(unittest.TestCase):
    def test_default_does_not_load_or_save_history(self):
        from unittest import mock
        import ryoda.cli as cli

        seen = {}

        class FakeSource:
            def __init__(self, *a, **k):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def utterance(self):
                return b"\x00" * 640

        with mock.patch.object(cli, "SystemMicSpeechSource", FakeSource), \
             mock.patch.object(cli, "start_llm_warmup", lambda **k: seen.update(k)), \
             mock.patch.object(cli, "speech_conversation_mode",
                               lambda conv, **kw: seen.update(conv=conv, kwargs=kw)), \
             mock.patch.object(cli, "load_convo",
                               side_effect=AssertionError("must not load history")), \
             mock.patch.object(cli, "save_convo",
                               side_effect=AssertionError("must not save history")), \
             mock.patch.object(cli, "convo_file_path",
                               side_effect=AssertionError("must not touch the ramdisk")), \
             mock.patch.object(cli.settings, "USE_UART", True), \
             mock.patch.object(cli.settings, "PERSIST_CONVO", False):
            cli.main(["--use-system-mic"])

        self.assertEqual(seen["conv"], [])                       # fresh in-memory convo
        self.assertEqual(seen["history"], [])                    # warmup has no history
        self.assertIsNone(seen["kwargs"]["convo_path"])          # nothing persisted


class TestPrewarmOnly(unittest.TestCase):
    def test_prewarm_uses_loaded_history_and_skips_audio(self):
        import ryoda.cli as cli
        from unittest import mock

        loaded = [{"role": "user", "text": "old question"},
                  {"role": "ai", "text": "old answer"}]
        seen = {}

        def fake_warmup(**kwargs):
            seen.update(kwargs)
            return True

        def boom(*a, **k):
            raise AssertionError("prewarm must not open audio")

        with mock.patch.object(cli, "warmup_llm", fake_warmup), \
             mock.patch.object(cli, "load_convo", lambda p: list(loaded)), \
             mock.patch.object(cli, "convo_file_path", lambda: "/tmp/c.json"), \
             mock.patch.object(cli.settings, "PERSIST_CONVO", True), \
             mock.patch.object(cli, "SystemMicSpeechSource", boom), \
             mock.patch.object(cli, "get_wav", boom):
            rc = cli.main(["--prewarm"])

        self.assertEqual(rc, 0)
        self.assertEqual(seen["history"], loaded)

    def test_prewarm_fresh_skips_history(self):
        import ryoda.cli as cli
        from unittest import mock

        seen = {}
        with mock.patch.object(cli, "warmup_llm",
                               lambda **k: seen.update(k) or True), \
             mock.patch.object(cli, "load_convo",
                               side_effect=AssertionError("--fresh must not load")), \
             mock.patch.object(cli, "convo_file_path", lambda: "/tmp/c.json"), \
             mock.patch.object(cli.settings, "PERSIST_CONVO", True):
            self.assertEqual(cli.main(["--prewarm", "--fresh"]), 0)
        self.assertEqual(seen["history"], [])

    def test_prewarm_failure_exits_nonzero(self):
        import ryoda.cli as cli
        from unittest import mock

        with mock.patch.object(cli, "warmup_llm", lambda **k: False), \
             mock.patch.object(cli, "load_convo", lambda p: []), \
             mock.patch.object(cli, "convo_file_path", lambda: "/tmp/c.json"), \
             mock.patch.object(cli.settings, "PERSIST_CONVO", True):
            self.assertEqual(cli.main(["--prewarm"]), 1)


class TestSpeechSourceFailures(unittest.TestCase):
    """A dead system mic is terminal; a stalled serial link retries, then stops."""

    @staticmethod
    def _run(get_pcm, **kwargs):
        conv = []
        with tempfile.TemporaryDirectory() as d:
            speech_conversation_mode(conv, convo_path=os.path.join(d, "c.json"),
                                     stream_block=lambda y, m, **k: "ok",
                                     get_pcm=get_pcm, transcribe_fn=lambda p: "x",
                                     speak=False, **kwargs)
        return conv

    def test_mic_error_stops_without_the_serial_retry_loop(self):
        from ryoda.mic import MicError
        calls = []

        def boom():
            calls.append(1)
            raise MicError("ffmpeg exited")

        conv = self._run(boom, label="MIC")
        self.assertEqual(len(calls), 1)          # retrying cannot fix a dead mic
        self.assertEqual(conv, [])

    def test_intentional_shutdown_reports_no_device_error(self):
        import io
        from unittest import mock
        from ryoda import conversation as conv_mod
        from ryoda.mic import MicError

        conv_mod.request_shutdown()
        try:
            with mock.patch("sys.stderr", new_callable=io.StringIO) as err:
                self._run(lambda: (_ for _ in ()).throw(MicError("ffmpeg exited")),
                          label="MIC")
            self.assertNotIn("ffmpeg exited", err.getvalue())
        finally:
            conv_mod._SHUTDOWN.clear()

    def test_serial_stall_retries_then_stops(self):
        from unittest import mock
        from ryoda import settings as st
        from ryoda.uart import SerialError
        calls = []

        def stall():
            calls.append(1)
            raise SerialError("no frames")

        with mock.patch.object(st, "SERIAL_MAX_STALLS", 2):
            conv = self._run(stall)
        self.assertEqual(len(calls), 2)
        self.assertEqual(conv, [])


if __name__ == "__main__":
    unittest.main()
