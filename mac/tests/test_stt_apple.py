"""Tests for the optional Apple Speech Recognition backend (no macOS frameworks needed)."""
import io
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ryoda import settings  # noqa: E402
from ryoda import stt_apple  # noqa: E402
from ryoda.stt import STTError  # noqa: E402


def pcm(seconds):
    return b"\x00\x00" * int(settings.SAMPLE_RATE * seconds)


class TestAppleHelperInvocation(unittest.TestCase):
    def _run_helper(self, payload):
        calls = []
        out_dir = tempfile.mkdtemp()

        def fake_run(args, **kwargs):
            calls.append(args)
            out = Path(args[args.index("--out") + 1])
            out.write_text(payload, encoding="utf-8")
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        out = Path(out_dir) / "out.json"
        with mock.patch.object(stt_apple.subprocess, "run", side_effect=fake_run):
            text = stt_apple._run_helper(
                Path("/fake/AppleSTT.app"), Path("/fake/in.wav"), out,
                locale="en-IN", on_device=False, timeout=20, auth_timeout=90)
        return text, calls[0]

    def test_launches_bundle_through_launchservices(self):
        text, args = self._run_helper('{"text": "hello there"}')
        self.assertEqual(text, "hello there")
        self.assertEqual(args[:4], ["/usr/bin/open", "-n", "-W", "/fake/AppleSTT.app"])
        self.assertIn("--out", args)
        self.assertNotIn("--on-device", args)          # cloud by default

    def test_on_device_is_forwarded(self):
        with mock.patch.object(stt_apple.subprocess, "run") as run:
            out = Path(tempfile.mkdtemp()) / "out.json"
            run.return_value = SimpleNamespace(returncode=0, stdout="", stderr="")
            run.side_effect = lambda args, **kw: (
                out.write_text('{"text": "x"}', encoding="utf-8"),
                SimpleNamespace(returncode=0, stdout="", stderr=""))[1]
            stt_apple._run_helper(Path("/fake.app"), Path("/w.wav"), out,
                                  locale="en-IN", on_device=True, timeout=5, auth_timeout=5)
        self.assertIn("--on-device", run.call_args[0][0])

    def test_helper_error_json_becomes_stt_error(self):
        with self.assertRaises(STTError) as ctx:
            self._run_helper('{"error": "permission denied"}')
        self.assertIn("permission denied", str(ctx.exception))

    def test_missing_result_file_is_an_error(self):
        with mock.patch.object(stt_apple.subprocess, "run",
                               return_value=SimpleNamespace(returncode=0, stdout="", stderr="")), \
             mock.patch.object(stt_apple.time, "monotonic", side_effect=[0, 0, 0, 0, 99]), \
             mock.patch.object(stt_apple.time, "sleep", lambda s: None):
            with self.assertRaises(STTError) as ctx:
                stt_apple._run_helper(Path("/fake.app"), Path("/w.wav"),
                                      Path(tempfile.mkdtemp()) / "missing.json",
                                      locale="en-IN", on_device=False,
                                      timeout=5, auth_timeout=5)
        self.assertIn("no result", str(ctx.exception))


class TestAppleTranscribe(unittest.TestCase):
    def setUp(self):
        self._fallback = settings.APPLE_STT_FALLBACK
        self._on_device = settings.APPLE_STT_ON_DEVICE
        self._announced = stt_apple._ANNOUNCED
        stt_apple._ANNOUNCED = True          # keep stdout quiet unless a test asserts it
        settings.APPLE_STT_FALLBACK = True
        settings.APPLE_STT_ON_DEVICE = False

    def tearDown(self):
        settings.APPLE_STT_FALLBACK = self._fallback
        settings.APPLE_STT_ON_DEVICE = self._on_device
        stt_apple._ANNOUNCED = self._announced

    def _bundle(self, d):
        return mock.patch.object(stt_apple, "_bundle_path", return_value=Path(d))

    def test_parses_text_and_uses_configured_locale(self):
        seen = {}

        def fake_helper(bundle, wav, out, **kw):
            seen.update(kw)
            return "  hello world  "

        with tempfile.TemporaryDirectory() as d, self._bundle(d), \
             mock.patch.object(stt_apple, "_run_helper", side_effect=fake_helper):
            text = stt_apple.transcribe(pcm(3))
        self.assertEqual(text, "hello world")
        self.assertEqual(seen["locale"], settings.APPLE_STT_LOCALE)
        self.assertFalse(seen["on_device"])

    def test_bundle_missing_falls_back_to_whisper(self):
        with mock.patch.object(stt_apple, "_bundle_path", return_value=Path("/nope/AppleSTT.app")), \
             mock.patch.object(stt_apple, "whisper_transcribe", return_value="offline text") as whisper:
            self.assertEqual(stt_apple.transcribe(pcm(1)), "offline text")
        whisper.assert_called_once()

    def test_helper_failure_falls_back_to_whisper(self):
        with tempfile.TemporaryDirectory() as d, self._bundle(d), \
             mock.patch.object(stt_apple, "_run_helper", side_effect=STTError("boom")), \
             mock.patch.object(stt_apple, "whisper_transcribe", return_value="offline text"):
            self.assertEqual(stt_apple.transcribe(pcm(1)), "offline text")

    def test_fallback_can_be_disabled(self):
        settings.APPLE_STT_FALLBACK = False
        with mock.patch.object(stt_apple, "_bundle_path", return_value=Path("/nope/AppleSTT.app")):
            with self.assertRaises(STTError):
                stt_apple.transcribe(pcm(1))

    def test_long_audio_is_chunked(self):
        calls = []

        def fake_helper(bundle, wav, out, **kw):
            calls.append(kw)
            return f"part{len(calls)}"

        with tempfile.TemporaryDirectory() as d, self._bundle(d), \
             mock.patch.object(stt_apple, "_run_helper", side_effect=fake_helper):
            text = stt_apple.transcribe(pcm(100))
        self.assertEqual(len(calls), 3)          # 45 + 45 + 10
        self.assertEqual(text, "part1 part2 part3")

    def test_announcement_discloses_cloud(self):
        stt_apple._ANNOUNCED = False
        buf = io.StringIO()
        with redirect_stdout(buf):
            stt_apple.announce_backend()
            stt_apple.announce_backend()
        out = buf.getvalue()
        self.assertEqual(out.count("Apple Speech Recognition"), 1)
        self.assertIn("CLOUD", out)
        self.assertIn("NOT offline", out)
        self.assertIn(settings.APPLE_STT_LOCALE, out)

    def test_announcement_says_on_device_when_enabled(self):
        settings.APPLE_STT_ON_DEVICE = True
        stt_apple._ANNOUNCED = False
        buf = io.StringIO()
        with redirect_stdout(buf):
            stt_apple.announce_backend()
        self.assertIn("on-device", buf.getvalue())
        self.assertNotIn("CLOUD", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
