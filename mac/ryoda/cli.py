"""CLI: thin orchestration. No business logic, serial protocol, prompts, or persistence here."""
import argparse
import signal
import sys
import threading

from . import settings
from .audio import get_wav
from .conversation import (conversation_mode, request_shutdown, speech_conversation_mode,
                           stream_block)
from .llm import ask_ai, build_messages, start_llm_warmup, warmup_llm
from .mic import MicError, SystemMicSpeechSource
from .persistence import convo_file_path, load_convo, save_convo
from .stt import prestart_server as prestart_whisper_server
from .stt import transcribe
from .stt_apple import announce_backend as announce_apple_stt
from .stt_apple import transcribe as apple_transcribe
from .uart import SerialError, UARTSpeechSource


def _on_sigint(signum, frame):
    """Ctrl-C: flag an intentional shutdown, then behave like the default handler."""
    request_shutdown()
    raise KeyboardInterrupt


def main(argv=None):
    try:
        signal.signal(signal.SIGINT, _on_sigint)
    except (ValueError, OSError):
        pass                                    # non-main thread / unsupported platform

    parser = argparse.ArgumentParser(
        description="Organ-donation assistant (local Ollama; offline whisper.cpp STT by default, "
                    "or optional Apple Speech Recognition). Speech in -> STT -> local LLM, "
                    "or text in -> local LLM."
    )
    parser.add_argument(
        "-t", "--text", metavar="TEXT", default=None,
        help="Skip audio + STT, send this string directly to the AI, then enter conversation mode.",
    )
    parser.add_argument(
        "--fresh", action="store_true",
        help="Ignore any saved conversation on disk; start with empty history.",
    )
    parser.add_argument(
        "--use-system-mic", action="store_true",
        help="EXACT SAME speech route as UART mode (persistent source + ring + VAD + half-duplex + STT + "
             "streaming conversation), but capture audio from the system microphone instead of ESP32 UART.",
    )
    parser.add_argument(
        "--use-apple-speech-recog", action="store_true",
        help="Use Apple Speech Recognition instead of whisper.cpp. Swaps ONLY the recognizer "
             "(mic/UART, VAD, LLM and TTS are unchanged). macOS only, and CLOUD by default: "
             "audio is uploaded to Apple's servers. Build the helper once with "
             "mac/scripts/build_apple_stt.sh. Falls back to offline whisper.cpp on failure "
             "unless APPLE_STT_FALLBACK=0. Env equivalent: STT_BACKEND=apple.",
    )
    parser.add_argument(
        "--no-preload", action="store_true",
        help="Skip the startup model load + reference prewarm; the first turn pays both.",
    )
    parser.add_argument(
        "--prewarm", action="store_true",
        help="Load the model and prefill the exact startup prefix (saved history included "
             "when RYODA_PERSIST_CONVO=1), then exit. Run at login or before a demo: the "
             "model stays resident via OLLAMA_KEEP_ALIVE, so the next launch is a cache "
             "hit instead of a cold prefill.",
    )
    args = parser.parse_args(argv)

    # -------- Case P: --prewarm. Pay the cold-start prefill without a mic, then exit. --------
    if args.prewarm:
        persist = settings.PERSIST_CONVO
        convo_path = convo_file_path() if persist else None
        conv = ([] if (args.fresh or settings.RYODA_FRESH or not persist)
                else load_convo(convo_path))
        if conv:
            print("[RAMDISK] Loaded %d turns from %s" % (len(conv), convo_path))
        ok = warmup_llm(history=conv)
        print("[LLM] Prewarm %s" % ("complete" if ok else "failed"))
        return 0 if ok else 1

    # Recognizer selection. `--use-apple-speech-recog` is sugar for STT_BACKEND=apple and
    # changes nothing else about the audio pipeline.
    use_apple_stt = args.use_apple_speech_recog or settings.STT_BACKEND == "apple"
    transcribe_fn = apple_transcribe if use_apple_stt else transcribe
    if use_apple_stt:
        # Disclose before the user speaks, not after their first utterance is uploaded.
        announce_apple_stt()

    # -------- Case A: -t passed. Fresh conversation; first turn = TEXT; then conversation mode. In-memory only. --------
    if args.text is not None:
        # Prewarm the model AND the stable prompt prefix in the background; overlap with
        # the first POST. `ask_ai` waits for this before sending. Non-blocking and
        # failure-tolerant: app startup is not held up if Ollama is down.
        if not args.no_preload and settings.PRELOAD:
            start_llm_warmup()
        conv = [{"role": "user", "text": args.text}]
        reply = stream_block(args.text, build_messages(conv))
        conv.append({"role": "ai", "text": reply})
        conversation_mode(conv)
        return

    # -------- Case B: -t NOT passed. Speech; history is in-memory unless persistence is on. --------
    persist = settings.PERSIST_CONVO
    convo_path = convo_file_path() if persist else None
    fresh = args.fresh or settings.RYODA_FRESH or not persist
    conv = [] if fresh else load_convo(convo_path)
    if conv:
        print("[RAMDISK] Loaded %d turns from %s" % (len(conv), convo_path))
    elif not persist:
        print("[SPEECH] Persistent history is OFF: starting with an empty conversation "
              "(set RYODA_PERSIST_CONVO=1 to resume saved turns).")

    # Prewarm AFTER loading history so the startup prefill includes the exact saved
    # prefix the first turn will send. Previously only system+reference were warmed, so
    # the first turn after a resume re-prefilled all loaded turns (~4.5s for 8 turns).
    warmup_threads = []
    if not args.no_preload and settings.PRELOAD:
        warmup_threads.append(start_llm_warmup(history=conv))

    # Persistent whisper-server (WHISPER_CPP_SERVER=1): load the model in the background
    # so the first utterance is not the one paying for it. No-op for the Apple backend.
    if not use_apple_stt and settings.WHISPER_CPP_SERVER:
        whisper_thread = threading.Thread(target=prestart_whisper_server,
                                          name="whisper-server-warmup", daemon=True)
        whisper_thread.start()
        warmup_threads.append(whisper_thread)

    # Keep the microphone/UART closed until the model is loaded. Listening during a cold
    # start only captures an utterance that then sits in STT/ask_ai waiting for the
    # prefill anyway, and the user gets no sign why nothing is happening.
    pending = [t for t in warmup_threads if t is not None and t.is_alive()]
    if pending:
        print("[MIC] Waiting for the model to load before listening...", flush=True)
        for t in pending:
            t.join()
        print("[MIC] Model ready; opening audio source.", flush=True)

    if settings.USE_UART or args.use_system_mic:
        # All conversations going through the STT engine are CONVERSATIONS, not one-off msgs.
        # Persistent source + ring + VAD across the whole speech conversation.
        # `--use-system-mic`: EXACT SAME ROUTE as UART, system mic instead of ESP32 serial.
        # Startup failures (missing ESP32, busy port, no mic permission, ffmpeg missing)
        # must be a clear message, not a raw traceback.
        try:
            if args.use_system_mic:
                source = SystemMicSpeechSource()
            else:
                source = UARTSpeechSource()
        except (SerialError, MicError, OSError) as e:
            print(f"[ERROR] Could not open audio source: {e}", file=sys.stderr)
            if args.use_system_mic:
                print("[ERROR] Check microphone permission and `RYODA_MIC_DEVICE` "
                      "(needs ffmpeg on PATH).", file=sys.stderr)
            else:
                print("[ERROR] Check the ESP32 is connected and `SERIAL_PORT` is free; "
                      "or try --use-system-mic.", file=sys.stderr)
            return 1
        try:
            with source:
                speech_conversation_mode(
                    conv,
                    convo_path=convo_path,
                    stream_block=stream_block,
                    get_pcm=source.utterance,
                    transcribe_fn=transcribe_fn,
                    # send control structs over USB on the SAME port as audio;
                    # no-op for sources without a USB-Serial-JTAG output.
                    send_message=getattr(source, "send_message", None),
                    label="MIC" if args.use_system_mic else "UART",
                )
        except (SerialError, MicError, OSError) as e:
            print(f"[ERROR] Audio source failed: {e}", file=sys.stderr)
            return 1
        if convo_path:
            print("[RAMDISK] Saved %d turns to %s" % (len(conv), convo_path))
        return

    # USE_UART=False: single local audio.wav -> one speech turn, then CONTINUE the conversation (not one-off).
    pcm = get_wav("audio.wav")
    if not pcm:
        print("[ERROR] No audio received")
        return

    text = transcribe_fn(pcm)
    if not text.strip():
        print("[STT] No speech recognized")
        return

    conv.append({"role": "user", "text": text})
    reply = stream_block(text, build_messages(conv))
    conv.append({"role": "ai", "text": reply})
    if convo_path:
        save_convo(convo_path, conv)
        print("[RAMDISK] Saved %d turns to %s" % (len(conv), convo_path))
    conversation_mode(conv, convo_path=convo_path)


if __name__ == "__main__":
    main()
