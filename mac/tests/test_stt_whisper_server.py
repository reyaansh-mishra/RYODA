"""Persistent whisper-server STT backend tests. No real binary, no model, no network."""
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ryoda import stt  # noqa: E402

PCM = b"\x00\x01" * 16000          # 1 s of s16le @ 16 kHz
LOOP = ("can you explain how a kidney can be explained " * 5).strip()


class _Resp:
    def __init__(self, payload):
        self._payload = payload
        self.text = str(payload)

    def raise_for_status(self):
        pass

    def json(self):
        return self._payload


class ServerTestCase(unittest.TestCase):
    """Server enabled, no process spawning, no CLI unless the test asks for it."""

    def setUp(self):
        self.posts = []
        self.model = Path("/tmp/ggml-small.en.bin")
        patches = [
            mock.patch.object(stt.settings, "WHISPER_CPP_SERVER", True),
            mock.patch.object(stt.settings, "WHISPER_CPP_SERVER_URL", ""),
            mock.patch.object(stt, "_server_disabled", False),
            mock.patch.object(stt, "_server_warned", False),
            mock.patch.object(stt, "_server_proc", None),
            mock.patch.object(stt, "ensure_server",
                              lambda *a, **k: "http://127.0.0.1:8081"),
            mock.patch.object(stt, "_resolve_model", lambda m: self.model),
            mock.patch.object(stt, "_resolve_bin", lambda b: "/fake/whisper-cli"),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def _post(self, payloads):
        payloads = list(payloads)

        def fake_post(url, files=None, data=None, timeout=None, **kw):
            self.posts.append({"url": url, "files": files, "data": data,
                               "timeout": timeout})
            return _Resp(payloads.pop(0) if len(payloads) > 1 else payloads[0])

        patch = mock.patch.object(stt.requests, "post", fake_post)
        patch.start()
        self.addCleanup(patch.stop)


class TestServerRequest(ServerTestCase):
    def test_posts_wav_and_parses_json(self):
        self._post([{"text": " Hello world. \n"}])

        text = stt.transcribe(PCM, timeout=7)

        self.assertEqual(text, "Hello world.")
        self.assertEqual(len(self.posts), 1)
        post = self.posts[0]
        self.assertEqual(post["url"], "http://127.0.0.1:8081/inference")
        self.assertEqual(post["timeout"], 7)
        name, payload, mime = post["files"]["file"]
        self.assertEqual(name, "audio.wav")
        self.assertEqual(mime, "audio/wav")
        self.assertTrue(payload.startswith(b"RIFF"))       # real WAV container
        form = post["data"]
        self.assertEqual(form["temperature"], "0")
        self.assertEqual(form["temperature_inc"], "0")     # no fallback, like -nf
        self.assertEqual(form["response_format"], "json")
        self.assertEqual(form["no_timestamps"], "true")
        self.assertEqual(form["language"], "en")
        self.assertEqual(form["audio_ctx"], str(stt.audio_ctx_for(PCM)))

    def test_prompt_forwarded_when_configured(self):
        self._post([{"text": "ok"}])
        with mock.patch.object(stt.settings, "WHISPER_CPP_PROMPT", "YODA, NOTTO"):
            stt.transcribe(PCM)
        self.assertEqual(self.posts[0]["data"]["prompt"], "YODA, NOTTO")

    def test_blank_annotations_are_not_speech(self):
        self._post([{"text": "[BLANK_AUDIO]"}])
        self.assertEqual(stt.transcribe(PCM), "")

    def test_loop_retries_with_full_window(self):
        self._post([{"text": LOOP}, {"text": "Hello."}])
        text = stt.transcribe(PCM)
        self.assertEqual(text, "Hello.")
        self.assertEqual(len(self.posts), 2)
        self.assertEqual(self.posts[0]["data"]["audio_ctx"],
                         str(stt.audio_ctx_for(PCM)))
        self.assertEqual(self.posts[1]["data"]["audio_ctx"], "1500")

    def test_persistent_loop_discards_utterance(self):
        self._post([{"text": LOOP}, {"text": LOOP}])
        self.assertEqual(stt.transcribe(PCM), "")


class TestServerFallback(ServerTestCase):
    def test_cli_used_when_server_request_fails(self):
        import requests

        def boom(*a, **k):
            raise requests.ConnectionError("refused")

        cli_calls = []

        def fake_cli(*a, **k):
            cli_calls.append(k.get("audio_ctx") or a[6])
            return " from cli "

        with mock.patch.object(stt.requests, "post", boom), \
             mock.patch.object(stt, "_run_whisper", fake_cli):
            text = stt.transcribe(PCM)

        self.assertEqual(text, "from cli")
        self.assertEqual(len(cli_calls), 1)
        self.assertTrue(stt._server_disabled)              # no repeated 1.4s retries

    def test_cli_failure_still_raises(self):
        def boom(*a, **k):
            raise stt.STTError("server down")

        with mock.patch.object(stt, "_run_server", boom), \
             mock.patch.object(stt, "_run_whisper",
                               side_effect=stt.STTError("cli down")):
            with self.assertRaises(stt.STTError):
                stt.transcribe(PCM)


class TestServerLifecycle(unittest.TestCase):
    def setUp(self):
        patches = [
            mock.patch.object(stt.settings, "WHISPER_CPP_SERVER", True),
            mock.patch.object(stt.settings, "WHISPER_CPP_SERVER_URL", ""),
            mock.patch.object(stt.settings, "WHISPER_CPP_SERVER_START_TIMEOUT", 2.0),
            mock.patch.object(stt, "_server_disabled", False),
            mock.patch.object(stt, "_server_warned", False),
            mock.patch.object(stt, "_server_proc", None),
            mock.patch.object(stt, "_server_bin", lambda: "/fake/whisper-server"),
            mock.patch.object(stt, "_resolve_model", lambda m: Path("/tmp/model.bin")),
            mock.patch.object(stt.socket, "create_connection",
                              lambda *a, **k: mock.MagicMock()),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def test_starts_once_and_reuses_process(self):
        proc = mock.MagicMock()
        proc.poll.return_value = None
        proc.pid = 4242
        with mock.patch.object(stt.subprocess, "Popen", return_value=proc) as popen:
            self.assertEqual(stt.ensure_server(), stt.server_endpoint())
            self.assertEqual(stt.ensure_server(), stt.server_endpoint())
        self.assertEqual(popen.call_count, 1)
        args = popen.call_args[0][0]
        self.assertIn("/fake/whisper-server", args)
        self.assertIn("-m", args)
        self.assertIn("-nt", args)
        self.assertIn("-nf", args)

    def test_external_url_does_not_spawn(self):
        with mock.patch.object(stt.settings, "WHISPER_CPP_SERVER_URL",
                               "http://127.0.0.1:9999"), \
             mock.patch.object(stt.subprocess, "Popen") as popen:
            self.assertEqual(stt.ensure_server(), "http://127.0.0.1:9999")
        popen.assert_not_called()

    def test_prestart_never_raises(self):
        with mock.patch.object(stt, "ensure_server",
                               side_effect=stt.STTError("no binary")):
            self.assertFalse(stt.prestart_server())
        self.assertTrue(stt._server_disabled)

    def test_prestart_noop_when_disabled(self):
        with mock.patch.object(stt.settings, "WHISPER_CPP_SERVER", False), \
             mock.patch.object(stt, "ensure_server",
                               side_effect=AssertionError("must not start")):
            self.assertFalse(stt.prestart_server())


if __name__ == "__main__":
    unittest.main()
