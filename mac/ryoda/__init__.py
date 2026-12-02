"""RYODA core engine — reusable mechanism, separated from app policy.

App-specific organ-donation policy lives in `prompts.py`; CLI app in `cli.py`."""
from . import settings, prompts
from .audio import AudioError, PCMRingBuffer, create_wav, frame_rms, get_wav
from .vad import SpeechActivityDetector, VADError, make_vad
from .uart import (BAUDRATE, FRAME_BYTES, PACKET_TYPE, SYNC, SerialError, UARTSpeechSource,
                   FrameSpeechSource, read_exact, receive_speech_uart)
from .mic import FFmpegMicCapture, MicError, SystemMicSpeechSource, receive_speech_system_mic
from .stt import STTError, transcribe
from .llm import LLMError, ROLE_MAP, ask_ai, build_messages, start_llm_warmup, warmup_llm
from .extra_info import ExtraInfoStore, MDChunk, auto_extra_info_messages, extra_info_messages, chunk_markdown
from .persistence import convo_file_path, ensure_ramdisk, load_convo, save_convo
from .conversation import conversation_mode, speech_conversation_mode, stream_block
from .tts import MacSayStreamingSpeaker, TTSError, clean_for_speech

__all__ = [
    "settings", "prompts",
    "AudioError", "PCMRingBuffer", "create_wav", "frame_rms", "get_wav",
    "SpeechActivityDetector", "VADError", "make_vad",
    "BAUDRATE", "FRAME_BYTES", "PACKET_TYPE", "SYNC", "SerialError", "UARTSpeechSource", "FrameSpeechSource",
    "read_exact", "receive_speech_uart",
    "FFmpegMicCapture", "MicError", "SystemMicSpeechSource", "receive_speech_system_mic",
    "STTError", "transcribe",
    "LLMError", "ROLE_MAP", "ask_ai", "build_messages", "start_llm_warmup", "warmup_llm",
    "ExtraInfoStore", "MDChunk", "auto_extra_info_messages", "extra_info_messages", "chunk_markdown",
    "convo_file_path", "ensure_ramdisk", "load_convo", "save_convo",
    "conversation_mode", "speech_conversation_mode", "stream_block",
    "MacSayStreamingSpeaker", "TTSError", "clean_for_speech",
]
