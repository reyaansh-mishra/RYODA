"""Conversation engine: typed REPL + continuous speech conversation. One ongoing conv, persisted.

KEY REQUIREMENTS:
- every conversation going through the STT engine is a CONVERSATION, not a one-off message;
- the AI STREAMS its reply AND speaks it out **as the data is being sent** (macOS `say`,
  not portable), in addition to printing tokens to the terminal.

Speech output is half-duplex: `_stream_reply()` does not return until `say` has
finished speaking the reply, so the microphone is never listened to while the
robot is talking to itself. One speaker (and therefore at most two warm `say`
processes) lives for the whole conversation.
"""
import sys
import threading

from . import settings
from .llm import ask_ai, build_messages
from .message_protocol import DONOT_SEND, SEND
from .mic import MicError
from .persistence import save_convo
from .tts import MacSayStreamingSpeaker
from .uart import SerialError

SPEECH_QUIT_WORDS = settings.SPEECH_QUIT_WORDS

# Set by the SIGINT handler (cli.main) so teardown paths can tell an intentional
# Ctrl-C from a device failure: Ctrl-C kills ffmpeg too, which otherwise surfaces
# as "mic capture stream ended" and a 3x stall/retry loop on the way out.
_SHUTDOWN = threading.Event()


def request_shutdown():
    """Mark an intentional interrupt (called from the SIGINT handler)."""
    _SHUTDOWN.set()


def shutdown_requested():
    return _SHUTDOWN.is_set()


def _print_token(piece):
    # stream tokens to the terminal as they arrive
    print(piece, end="", flush=True)


def _open_speaker(speak, speaker):
    """Return (speaker, owns) for one conversation / one reply."""
    if not speak:
        return None, False
    if speaker is not None:
        return speaker, False
    return MacSayStreamingSpeaker(), True


def _stream_reply(messages, ask_ai_fn=ask_ai, on_token=None, speak=None, print_tokens=True, speaker=None):
    """Call ask_ai with a token handler that (a) prints, (b) feeds streaming TTS,
    (c) forwards to `on_token`. Speech starts at first speakable chunk; not after full reply.

    Returns only after the spoken reply has finished playing (end_message() waits)."""
    if speak is None:
        speak = settings.SPEAK

    active, owns = _open_speaker(speak, speaker)

    def emit(piece):
        if print_tokens:
            _print_token(piece)
        if active is not None:
            active.feed(piece)
        if on_token is not None:
            on_token(piece)

    try:
        return ask_ai_fn(messages, on_token=emit)
    finally:
        if active is not None:
            try:
                active.end_message()          # blocks until `say` finishes the audio
            except Exception as e:
                print(f"\n[TTS] end_message failed: {e}", file=sys.stderr)
        if owns:
            try:
                active.close()
            except Exception as e:
                print(f"\n[TTS] close failed: {e}", file=sys.stderr)


def stream_block(you, messages, on_token=None, speak=None, print_tokens=True, speaker=None):
    """Print the user's turn, then STREAM the AI reply token-by-token as it arrives,
    speaking it out via macOS `say` as it streams."""
    print()
    print("=" * 45)
    print("YOU:", you)
    print("AI : ", end="", flush=True)
    reply = _stream_reply(messages, ask_ai_fn=ask_ai, on_token=on_token, speak=speak,
                          print_tokens=print_tokens, speaker=speaker)
    print()
    print("=" * 45)
    return reply


def conversation_mode(conv, convo_path=None, ask_ai_fn=ask_ai, speak=None, speaker=None):
    """gdb/lldb-style typed REPL; convo continues in-memory. Sequential, one call at a time.

    AI streams + speaks (macOS `say`) as tokens arrive. If convo_path is set, persist
    after EVERY turn and on exit. A failed LLM turn does not kill the REPL; dangling
    user turn is dropped. Type quit/exit/q or Ctrl-D."""
    if speak is None:
        speak = settings.SPEAK
    speaker, owns_speaker = _open_speaker(speak, speaker)

    def _save():
        if convo_path:
            save_convo(convo_path, conv)

    print()
    print("[MODE] Conversation mode. Streaming output; history sent each turn.")
    print("[MODE] Type quit, exit, q, or Ctrl-D to leave.")

    try:
        while True:
            try:
                line = input("ryoda> ")
            except (EOFError, KeyboardInterrupt):
                print()
                break

            text = line.strip()
            if not text:
                continue
            if text.lower() in SPEECH_QUIT_WORDS:
                break

            conv.append({"role": "user", "text": text})
            print("AI : ", end="", flush=True)
            try:
                reply = _stream_reply(build_messages(conv), ask_ai_fn=ask_ai_fn, speak=speak,
                                      speaker=speaker)
            except KeyboardInterrupt:
                conv.pop()                       # drop dangling user; keep prior saved turns
                print("\n[ERROR] Interrupted.")
                break
            except Exception as e:
                conv.pop()                       # drop dangling user; don't save a half-turn
                print(f"\n[ERROR] LLM/TTS request failed: {e}")
                _save()
                continue
            conv.append({"role": "ai", "text": reply})
            _save()
            print("\n")
    finally:
        if owns_speaker and speaker is not None:
            try:
                speaker.close()                  # waits for `say`; never kills it
            except Exception as e:
                print(f"\n[TTS] close failed: {e}", file=sys.stderr)
        _save()


def speech_conversation_mode(conv, convo_path=None, stream_block=stream_block,
                             get_pcm=None, transcribe_fn=None, speak=None, speaker=None,
                             send_message=None, label="UART"):
    """CONTINUOUS SPEECH CONVERSATION (not a one-off message).

    listen -> transcribe -> STREAM+SPEAK reply, appending every utterance to ONE ongoing
    conv, persisted after every turn. Stop with a spoken quit word (quit/exit/q) or Ctrl-C.

    `label` is the log prefix for the audio source ("UART" for the ESP32, "MIC" for
    `--use-system-mic`). A dead system mic is terminal (retrying cannot fix mic
    permissions, a busy device, or an unplugged headset), so MicError stops at once
    instead of running the serial stall/retry loop.

    `get_pcm()` returns one utterance; `transcribe_fn(pcm)` -> text; `stream_block` injectable.
    AI output is spoken via macOS `say` as it streams (unless `speak=False`)."""
    if get_pcm is None:
        from .uart import receive_speech_uart
        get_pcm = receive_speech_uart
    if transcribe_fn is None:
        from .stt import transcribe
        transcribe_fn = transcribe
    if speak is None:
        speak = settings.SPEAK
    speaker, owns_speaker = _open_speaker(speak, speaker)

    def _save():
        if convo_path:
            save_convo(convo_path, conv)

    print()
    print("[SPEECH] Speech conversation mode. Listening for each turn; history kept.")
    print("[SPEECH] Say quit, exit, q, or press Ctrl-C to leave.")

    stalls = 0
    max_stalls = max(1, int(settings.SERIAL_MAX_STALLS))
    try:
        while True:
            try:
                pcm = get_pcm()
            except KeyboardInterrupt:
                print()
                break
            except MicError as e:
                if not _SHUTDOWN.is_set():
                    print(f"[MIC] {e}; stopping.", file=sys.stderr)
                break
            except (TimeoutError, SerialError) as e:
                stalls += 1
                print(f"[{label}] {e}; listening again ({stalls}/{max_stalls})...")
                if stalls >= max_stalls:
                    print(f"[{label}] audio source looks dead; stopping. "
                          f"Check the device/cable and reconnect.")
                    break
                continue
            stalls = 0

            if not pcm:
                print("[ERROR] No audio received; listening again...")
                continue

            try:
                text = transcribe_fn(pcm)
            except Exception as e:
                print(f"[STT] Transcription failed ({e}); listening again...")
                continue

            if not text.strip():
                print("[STT] No speech recognized; listening again...")
                continue

            stripped = text.strip().strip(" .,!?;:").lower()
            if stripped in SPEECH_QUIT_WORDS:
                print(f"[SPEECH] Recognized quit ('{text.strip()}'); ending conversation.")
                break

            conv.append({"role": "user", "text": text})

            # Send one struct MESSAGE over USB (same port as audio): TYPE=DONOT_SEND
            # tells the ESP to stop streaming mic frames while we call the AI and
            # `say` speaks. We are ABOUT to send the STT text to the AI here.
            if send_message is not None:
                send_message(DONOT_SEND)

            try:
                try:
                    reply = stream_block(text, build_messages(conv), speak=speak, speaker=speaker)
                except KeyboardInterrupt:
                    conv.pop()               # drop dangling user; keep saved turns
                    print("\n[ERROR] Interrupted.")
                    break
                except Exception as e:
                    conv.pop()               # don't save a half-turn; keep listening
                    print(f"[ERROR] LLM/TTS request failed: {e}; listening again...")
                    _save()
                    continue
            finally:
                # After `say` completes (stream_block returns once `say` has
                # finished speaking), send another struct MESSAGE: TYPE=SEND,
                # resuming ESP mic frames. In `finally` so it ALWAYS fires.
                if send_message is not None:
                    send_message(SEND)

            conv.append({"role": "ai", "text": reply})
            _save()
    finally:
        if owns_speaker and speaker is not None:
            try:
                speaker.close()                  # waits for `say`; never kills it
            except Exception as e:
                print(f"\n[TTS] close failed: {e}", file=sys.stderr)
        _save()
