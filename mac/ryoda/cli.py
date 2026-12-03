"""CLI: thin orchestration. No business logic, serial protocol, prompts, or persistence here."""
import argparse

from . import settings
from .audio import get_wav
from .conversation import conversation_mode, speech_conversation_mode, stream_block
from .llm import ask_ai, build_messages, start_llm_warmup
from .mic import SystemMicSpeechSource
from .persistence import convo_file_path, load_convo, save_convo
from .stt import transcribe
from .uart import UARTSpeechSource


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
    args = parser.parse_args(argv)

    # Start loading the local LLM in the background; overlap with audio setup / user speaking.
    # Non-blocking and failure-tolerant: app startup is not held up if Ollama is not ready.
    _warmup_thread = start_llm_warmup()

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
        if args.use_system_mic:
            source = SystemMicSpeechSource()
        else:
            source = UARTSpeechSource()
        with source:
            speech_conversation_mode(
                conv,
                convo_path=convo_path,
                stream_block=stream_block,
                get_pcm=source.utterance,
                transcribe_fn=transcribe,
            )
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
