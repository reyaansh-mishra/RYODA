"""Offline whisper.cpp STT backend tests. No real binary, no model, no network."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ryoda import stt  # noqa: E402

PCM = b"\x00\x01" * 1600  # 100 ms of s16le silence @16 kHz


def _completed(args, returncode=0, stdout="", stderr="", write_text=None):
    # Emulate whisper-cli: write <of>.txt next to -of base.
    if write_text is not None and "-of" in args:
        out_base = args[args.index("-of") + 1]
        Path(out_base + ".txt").write_text(write_text, encoding="utf-8")
    return subprocess.CompletedProcess(args=args, returncode=returncode, stdout=stdout, stderr=stderr)


class TestCleanText(unittest.TestCase):
    def test_strips_timestamps_speaker_turn_and_whitespace(self):
        raw = "[00:00:00.000 --> 00:00:01.000] Hello\n[SPEAKER_TURN]   world \n"
        self.assertEqual(stt._clean_text(raw), "Hello world")

    def test_empty(self):
        self.assertEqual(stt._clean_text("   \n  "), "")


class TestArgBuilding(unittest.TestCase):
    def test_build_args_offline_flags(self):
        args = stt._build_args("/bin/whisper-cli", "/m/ggml-small.en.bin", "/tmp/in.wav", "/tmp/out", "en", 4)
        self.assertEqual(args[0], "/bin/whisper-cli")
        self.assertIn("-m", args); self.assertIn("/m/ggml-small.en.bin", args)
        self.assertIn("-f", args); self.assertIn("/tmp/in.wav", args)
        self.assertIn("-l", args); self.assertIn("en", args)
        self.assertIn("-t", args); self.assertIn("4", args)
        for flag in ("-nt", "-np", "-otxt", "-of"):
            self.assertIn(flag, args)
        # no ElevenLabs bits
        self.assertFalse(any("elevenlabs" in a.lower() for a in args))


class TestTranscribe(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.model = Path(self.tmp.name) / "ggml-small.en.bin"
        self.model.write_bytes(b"fake-model")
        # These tests exercise the one-shot CLI path; the server has its own test file.
        p = mock.patch.object(stt.settings, "WHISPER_CPP_SERVER", False)
        p.start()
        self.addCleanup(p.stop)

    def _run(self, *, returncode=0, stdout="", stderr="", write_text=" hello world \n",
             which="/fake/whisper-cli", side_effect=None, **t_kwargs):
        captured = {}

        def fake_run(args, **kwargs):
            captured["args"] = args
            captured["kwargs"] = kwargs
            if side_effect is not None:
                raise side_effect
            return _completed(args, returncode=returncode, stdout=stdout, stderr=stderr, write_text=write_text)

        with mock.patch.object(stt.shutil, "which", return_value=which), \
             mock.patch.object(stt.subprocess, "run", side_effect=fake_run):
            text = stt.transcribe(PCM, model=str(self.model), **t_kwargs)
        return text, captured

    def test_returns_cleaned_text_and_passes_16k_wav(self):
        text, captured = self._run(language="en", timeout=30)
        self.assertEqual(text, "hello world")
        args = captured["args"]
        wav = args[args.index("-f") + 1]
        # input written as a temp WAV
        self.assertTrue(wav.endswith(".wav"))
        self.assertEqual(captured["kwargs"].get("timeout"), 30)
        self.assertFalse(captured["kwargs"].get("check", False))
        # the temp wav no longer exists after the context manager; but it was created under the temp dir
        self.assertIn("ryoda-whisper-", wav)

    def test_token_and_url_ignored_no_stt_token_required(self):
        text, _ = self._run(token=None, url="https://api.elevenlabs.io/x")
        self.assertEqual(text, "hello world")

    def test_no_token_kwarg_at_all(self):
        text, _ = self._run()
        self.assertEqual(text, "hello world")

    def test_language_mapping_and_default(self):
        _, captured = self._run(language="fr")
        args = captured["args"]
        self.assertEqual(args[args.index("-l") + 1], "fr")

    def test_stdout_fallback_when_no_txt_file(self):
        text, _ = self._run(write_text=None, stdout="from stdout\n")
        self.assertEqual(text, "from stdout")

    def test_missing_binary_raises(self):
        with mock.patch.object(stt.shutil, "which", return_value=None):
            with self.assertRaises(stt.STTError):
                stt.transcribe(PCM, model=str(self.model))

    def test_missing_model_raises(self):
        with mock.patch.object(stt.shutil, "which", return_value="/fake/whisper-cli"):
            with self.assertRaises(stt.STTError):
                stt.transcribe(PCM, model=str(Path(self.tmp.name) / "nope.bin"))

    def test_nonzero_exit_raises(self):
        with self.assertRaises(stt.STTError):
            self._run(returncode=1, stderr="boom")

    def test_timeout_raises(self):
        with self.assertRaises(stt.STTError):
            self._run(side_effect=subprocess.TimeoutExpired(cmd="whisper-cli", timeout=1))

    def test_oserror_raises(self):
        with self.assertRaises(stt.STTError):
            self._run(side_effect=OSError("exec format error"))

    def test_empty_recognition_returns_empty_string(self):
        text, _ = self._run(write_text="   \n  ")
        self.assertEqual(text, "")


class TestResolveLanguage(unittest.TestCase):
    def test_defaults(self):
        self.assertEqual(stt._resolve_language(None), stt.settings.STT_LANGUAGE or stt.settings.WHISPER_CPP_LANGUAGE or "en")
        self.assertEqual(stt._resolve_language(""), "en")
        self.assertEqual(stt._resolve_language("auto"), "auto")


class TestAudioContext(unittest.TestCase):
    """`-ac` is sized to the audio: too small a window makes whisper loop, not truncate."""

    @staticmethod
    def _pcm(seconds):
        return b"\x00\x00" * int(16000 * seconds)

    def test_short_audio_uses_floor(self):
        self.assertEqual(stt.audio_ctx_for(self._pcm(0.5)), stt._MIN_AUDIO_CTX)

    def test_long_audio_clamped_to_native_window(self):
        self.assertEqual(stt.audio_ctx_for(self._pcm(40)), stt._MAX_AUDIO_CTX)

    def test_never_smaller_than_the_audio_needs(self):
        for secs in (6, 10, 12, 18, 24, 29):
            self.assertGreaterEqual(stt.audio_ctx_for(self._pcm(secs)), secs * 50,
                                    f"{secs}s audio would loop with a smaller window")

    def test_ten_seconds_exceeds_the_old_fixed_512(self):
        # the old hardcoded 512 == 10.24 s had ~0.24 s of headroom at RING_SECONDS=10
        self.assertGreater(stt.audio_ctx_for(self._pcm(10)), 512)


class TestRepetitionLoop(unittest.TestCase):
    LOOP = ("can you explain how a kidney can be explained " * 5).strip()

    def test_detects_decoder_loop(self):
        self.assertTrue(stt.has_repetition_loop(self.LOOP))

    def test_normal_speech_is_not_a_loop(self):
        text = ("My cousin has been on the transplant waiting list for eight months. "
                "What documents do I need to register as a donor in India?")
        self.assertFalse(stt.has_repetition_loop(text))

    def test_short_repeats_are_not_a_loop(self):
        self.assertFalse(stt.has_repetition_loop("Yes. Yes. Yes."))


class TestLoopRecovery(unittest.TestCase):
    def _run(self, texts):
        calls = []

        def fake_run(args, **kwargs):
            calls.append(args)
            return _completed(args, write_text=texts[len(calls) - 1])

        with tempfile.TemporaryDirectory() as d:
            model = Path(d) / "ggml-small.en.bin"
            model.write_bytes(b"fake-model")
            with mock.patch.object(stt.shutil, "which", return_value="/fake/whisper-cli"), \
                 mock.patch.object(stt.subprocess, "run", side_effect=fake_run), \
                 mock.patch.object(stt.settings, "WHISPER_CPP_SERVER", False):
                text = stt.transcribe(b"\x00\x00" * 16000 * 12, model=str(model))
        return text, calls

    @staticmethod
    def _ac(args):
        return args[args.index("-ac") + 1]

    def test_retries_once_with_full_window_and_recovers(self):
        text, calls = self._run([" " + "of whether " * 6,
                                 " hello world "])
        self.assertEqual(text, "hello world")
        self.assertEqual(len(calls), 2)
        self.assertLess(int(self._ac(calls[0])), stt._MAX_AUDIO_CTX)
        self.assertEqual(self._ac(calls[1]), str(stt._MAX_AUDIO_CTX))

    def test_persistent_loop_discards_the_turn(self):
        loop = " " + "of whether " * 6
        text, calls = self._run([loop, loop])
        self.assertEqual(text, "")
        self.assertEqual(len(calls), 2)


if __name__ == "__main__":
    unittest.main()
