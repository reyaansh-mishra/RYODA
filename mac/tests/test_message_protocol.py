"""message_protocol mirrors ESP MessageProtocol.h / MessageProtocol.cpp `encode`/`decode`.

Wire (9-byte little-endian): type@0, id u32 LE @1..4, payload u32 LE @5..8.
DONOT_SEND=0x4, SEND=0x5, payload=0, id=0 for type-only control messages.
Verified byte-for-byte against the real C `encode`.
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ryoda.message_protocol import (  # noqa: E402
    DONOT_SEND, DO_NOT_SEND, SEND, TYPE_MOVE, TYPE_REPLY, TYPE_TURN, TYPE_REPLY as _TR,
    MESSAGE, MESSAGE_ENCODED_SIZE, MESSAGE_STRUCT_SIZE,
    STATUS_SUCCESS, STATUS_FAIL,
    encode, decode, message, donot_send, send, donot_send_frame, send_frame,
)

# Reference bytes produced by the actual ESP C `encode` (MessageProtocol.cpp).
C_DONOT_SEND = bytes.fromhex("040000000000000000")
C_SEND = bytes.fromhex("050000000000000000")
C_MOVE = bytes.fromhex("0244332211c01dfeff")   # id=0x11223344 dist=-123456


class TestProtocolConstants(unittest.TestCase):
    def test_type_values(self):
        self.assertEqual(TYPE_REPLY, 0x1)
        self.assertEqual(TYPE_MOVE, 0x2)
        self.assertEqual(TYPE_TURN, 0x3)
        self.assertEqual(DONOT_SEND, 0x4)
        self.assertEqual(SEND, 0x5)

    def test_do_not_send_alias_matches_C_DONOT_SEND(self):
        # C member is DONOT_SEND; user-facing spelling DO_NOT_SEND is an alias.
        self.assertEqual(DO_NOT_SEND, DONOT_SEND)
        self.assertEqual(DO_NOT_SEND, 0x4)

    def test_sizes(self):
        self.assertEqual(MESSAGE_ENCODED_SIZE, 9)
        self.assertEqual(MESSAGE_STRUCT_SIZE, 12)     # sizeof(struct MESSAGE) on ESP32-S3


class TestEncode(unittest.TestCase):
    def test_donot_send_type_only_matches_C(self):
        self.assertEqual(encode(donot_send()), C_DONOT_SEND)
        self.assertEqual(donot_send_frame(), C_DONOT_SEND)

    def test_send_type_only_matches_C(self):
        self.assertEqual(encode(send()), C_SEND)
        self.assertEqual(send_frame(), C_SEND)

    def test_id_is_ignored_for_control_types_but_packed(self):
        self.assertEqual(encode(MESSAGE(type=DONOT_SEND, id=0x11223344, payload=99)),
                         bytes.fromhex("0444332211" + "00000000"))
        self.assertEqual(encode(MESSAGE(type=SEND, id=0xAABBCCDD, payload=99)),
                         bytes.fromhex("05ddccbbaa" + "00000000"))

    def test_move_payload_distance_signed_LE_matches_C(self):
        self.assertEqual(encode(MESSAGE(type=TYPE_MOVE, id=0x11223344, payload=-123456)), C_MOVE)

    def test_turn_payload_degrees(self):
        w = encode(MESSAGE(type=TYPE_TURN, id=0, payload=-90))
        self.assertEqual(w[0], TYPE_TURN)
        self.assertEqual(int.from_bytes(w[5:9], "little", signed=True), -90)

    def test_reply_payload_status(self):
        w = encode(MESSAGE(type=TYPE_REPLY, id=0, payload=STATUS_SUCCESS))
        self.assertEqual(w[5:9], STATUS_SUCCESS.to_bytes(4, "little"))
        self.assertEqual(w[0], TYPE_REPLY)

    def test_unknown_type_payload_zero(self):
        w = encode(MESSAGE(type=0x7F, id=0, payload=123))
        self.assertEqual(w[5:9], b"\x00\x00\x00\x00")


class TestDecode(unittest.TestCase):
    def test_roundtrip_control(self):
        for t in (DONOT_SEND, SEND):
            m = decode(encode(MESSAGE(type=t, id=0, payload=0)))
            self.assertEqual(m.type, t)
            self.assertEqual(m.payload, 0)

    def test_decode_C_move_bytes(self):
        m = decode(C_MOVE)
        self.assertEqual((m.type, m.id, m.payload), (TYPE_MOVE, 0x11223344, -123456))
        self.assertEqual(m.distance, -123456)

    def test_decode_turn(self):
        w = encode(MESSAGE(type=TYPE_TURN, id=5, payload=-90))
        m = decode(w)
        self.assertEqual((m.type, m.id, m.degrees), (TYPE_TURN, 5, -90))

    def test_decode_reply_status_masked_to_uint8(self):
        w = encode(MESSAGE(type=_TR, id=0, payload=STATUS_FAIL))
        self.assertEqual(decode(w).status, STATUS_FAIL)

    def test_decode_short_raises(self):
        with self.assertRaises(ValueError):
            decode(b"\x04\x00")


class _FakeSer:
    def __init__(self, fail=False):
        self.written = bytearray()
        self.flushed = 0
        self.fail = fail

    def write(self, b):
        if self.fail:
            raise OSError("boom")
        self.written += b
        return len(b)

    def flush(self):
        self.flushed += 1


class TestUARTSendMessage(unittest.TestCase):
    def _src(self, ser):
        from ryoda.uart import UARTSpeechSource
        return UARTSpeechSource(ser=ser)

    def test_send_message_writes_9byte_frame_on_same_serial_and_flushes(self):
        ser = _FakeSer()
        src = self._src(ser)
        self.assertTrue(src.send_message(DONOT_SEND))
        self.assertEqual(bytes(ser.written), C_DONOT_SEND)
        self.assertEqual(ser.flushed, 1)
        ser.written.clear()
        self.assertTrue(src.send_message(SEND))
        self.assertEqual(bytes(ser.written), C_SEND)
        self.assertEqual(ser.flushed, 2)

    def test_send_message_never_raises(self):
        ser = _FakeSer(fail=True)
        src = self._src(ser)
        self.assertFalse(src.send_message(DONOT_SEND))   # swallowed; returns False

    def test_base_source_send_message_is_noop(self):
        from ryoda.uart import FrameSpeechSource
        base = FrameSpeechSource()
        self.assertFalse(base.send_message(DONOT_SEND))
        self.assertFalse(base.send_message(SEND))

    def test_system_mic_send_message_is_noop(self):
        from ryoda.mic import SystemMicSpeechSource

        class _Cap:
            def read_frame(self, n, deadline): return b"\x00" * n
            def drop_buffered(self): pass
            def close(self): pass

        src = SystemMicSpeechSource(capture=_Cap())
        self.assertFalse(src.send_message(DONOT_SEND))


class TestSpeechConversationSendMessage(unittest.TestCase):
    def _run(self, stream_block, order, texts=("hello", "quit")):
        from ryoda.conversation import speech_conversation_mode
        t = iter(texts)
        speech_conversation_mode(
            [], convo_path=None, stream_block=stream_block,
            get_pcm=lambda: b"\x00" * 640, transcribe_fn=lambda pcm: next(t),
            speak=False, speaker=None,
            send_message=lambda msg_type: order.append(("msg", msg_type)),
        )

    def test_donot_send_before_stream_block_send_after_say(self):
        order = []

        def fake_stream_block(you, messages, **kwargs):
            order.append(("stream_block",))     # returns only after `say` completes
            return "ok"

        self._run(fake_stream_block, order)
        self.assertEqual(order[0], ("msg", DONOT_SEND))
        self.assertEqual(order[1], ("stream_block",))
        self.assertEqual(order[2], ("msg", SEND))
        # second turn is the spoken quit word: no extra control messages
        self.assertEqual(order.count(("msg", DONOT_SEND)), 1)
        self.assertEqual(order.count(("msg", SEND)), 1)

    def test_send_sent_in_finally_on_llm_error(self):
        order = []

        def failing_stream_block(you, messages, **kwargs):
            raise RuntimeError("LLM down")

        self._run(failing_stream_block, order)
        self.assertEqual(order, [("msg", DONOT_SEND), ("msg", SEND)])

    def test_send_sent_in_finally_on_keyboardinterrupt(self):
        order = []

        def interrupting_stream_block(you, messages, **kwargs):
            raise KeyboardInterrupt()

        self._run(interrupting_stream_block, order, texts=("hello", "quit"))
        self.assertEqual(order, [("msg", DONOT_SEND), ("msg", SEND)])

    def test_no_messages_when_send_message_is_None(self):
        from ryoda.conversation import speech_conversation_mode
        t = iter(["hello", "quit"])
        called = []
        speech_conversation_mode(
            [], convo_path=None,
            stream_block=lambda y, m, **k: called.append(1) or "ok",
            get_pcm=lambda: b"\x00" * 640, transcribe_fn=lambda pcm: next(t),
            speak=False, speaker=None, send_message=None,
        )
        self.assertEqual(called, [1])          # still one real turn; no crash without send_message


if __name__ == "__main__":
    unittest.main()
