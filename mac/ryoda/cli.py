"""CLI: thin orchestration. No business logic, serial protocol, prompts, or persistence here."""
import argparse
import sys

from . import settings
from .audio import get_wav
from .conversation import conversation_mode, speech_conversation_mode, stream_block
from .llm import ask_ai, build_messages, start_llm_warmup
from .mic import MicError, SystemMicSpeechSource
from .persistence import convo_file_path, load_convo, save_convo
from .stt import transcribe
from .uart import SerialError, UARTSpeechSource


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Organ-donation assistant (local Ollama + offline whisper.cpp STT). Speech in -> STT -> local LLM, or text in -> local LLM."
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
        "--no-preload", action="store_true",
        help="Skip the startup model load + reference prewarm; the first turn pays both.",
    )
    args = parser.parse_args(argv)

    # Prewarm the model AND the stable prompt prefix in the background; overlap with
    # audio setup / user speaking. `ask_ai` waits for this before its first POST.
    # Non-blocking and failure-tolerant: app startup is not held up if Ollama is down.
    if not args.no_preload and settings.PRELOAD:
        start_llm_warmup()

    # -------- Case A: -t passed. Fresh conversation; first turn = TEXT; then conversation mode. In-memory only. --------
    if args.text is not None:
        conv = [{"role": "user", "text": args.text}]
        reply = stream_block(args.text, build_messages(conv))
        conv.append({"role": "ai", "text": reply})
        conversation_mode(conv)
        return

    # -------- Case B: -t NOT passed. Speech; persist convo; load it to continue where left off. --------
    convo_path = convo_file_path()
    fresh = args.fresh or settings.RYODA_FRESH
    conv = [] if fresh else load_convo(convo_path)
    if conv:
        print("[RAMDISK] Loaded %d turns from %s" % (len(conv), convo_path))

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
                    transcribe_fn=transcribe,
                    # send control structs over USB on the SAME port as audio;
                    # no-op for sources without a USB-Serial-JTAG output.
                    send_message=getattr(source, "send_message", None),
                )
        except (SerialError, MicError, OSError) as e:
            print(f"[ERROR] Audio source failed: {e}", file=sys.stderr)
            return 1
        print("[RAMDISK] Saved %d turns to %s" % (len(conv), convo_path))
        return

    # USE_UART=False: single local audio.wav -> one speech turn, then CONTINUE the conversation (not one-off).
    pcm = get_wav("audio.wav")
    if not pcm:
        print("[ERROR] No audio received")
        return

    text = transcribe(pcm)
    if not text.strip():
        print("[STT] No speech recognized")
        return

    conv.append({"role": "user", "text": text})
    reply = stream_block(text, build_messages(conv))
    conv.append({"role": "ai", "text": reply})
    save_convo(convo_path, conv)
    print("[RAMDISK] Saved %d turns to %s" % (len(conv), convo_path))
    conversation_mode(conv, convo_path=convo_path)


if __name__ == "__main__":
    main()
