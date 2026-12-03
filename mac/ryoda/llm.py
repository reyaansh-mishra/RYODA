"""Local LLM via Ollama /api/chat (fully offline; no API keys)."""
import json
import sys
import threading

import requests

from . import settings
from .extra_info import REFERENCE_HEADER, auto_extra_info_messages, last_user_text
from .prompts import DEFAULT_SYSTEM_PROMPT

# In-memory roles -> Ollama chat roles.
ROLE_MAP = {"user": "user", "ai": "assistant"}

# Cap resent history by COUNT; Ollama reprocesses the whole prompt each turn on CPU.
# -1 = unlimited. (num_ctx is set separately in the Ollama options.)
MAX_HISTORY_MESSAGES = settings.MAX_HISTORY_MESSAGES

# Context window sent to Ollama. Ollama's own default is num_ctx=4096, which silently
# truncates the EARLIEST prompt content (system + injected reference + oldest history)
# once the prompt exceeds it -> conversational memory loss. Must exceed worst-case
# payload; model supports 131072. Kept in sync with settings.OLLAMA_NUM_CTX.
DEFAULT_NUM_CTX = 8192


class LLMError(RuntimeError):
    pass


def build_messages(conv, max_history=MAX_HISTORY_MESSAGES):
    """Ollama /api/chat is stateless; send transcript as structured messages.

    Roles map user->user, ai->assistant; output is chronological; loaded/previously
    appended turns are preserved. `max_history`: -1 unlimited; 0 sends nothing;
    N>0 keeps the LAST N turns (oldest dropped from the request, not from `conv`)."""
    if max_history < 0:
        turns = conv
    elif max_history == 0:
        turns = []
    else:
        turns = conv[-max_history:]
    return [
        {"role": ROLE_MAP.get(turn["role"], turn["role"]), "content": turn["text"]}
        for turn in turns
    ]


def system_prompt():
    return settings.OLLAMA_SYSTEM or DEFAULT_SYSTEM_PROMPT


def warmup_llm(*, model=None, timeout=None):
    """Load the model before the first real turn; never raises.

    Sends a tiny non-streaming `/api/chat` request with the same model, system prompt,
    `think=False`, `keep_alive`, and `num_ctx` as `ask_ai`, but `num_predict=1`.
    Not inserted into conversation history. Returns True on success, False otherwise.
    """
    payload = {
        "model": model or settings.OLLAMA_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt()},
            {"role": "user", "content": "warmup"},
        ],
        "stream": False,
        "think": False,
        "keep_alive": settings.OLLAMA_KEEP_ALIVE,
        "options": {
            "temperature": settings.OLLAMA_TEMPERATURE,
            "seed": settings.OLLAMA_SEED,
            "top_p": settings.OLLAMA_TOP_P,
            "top_k": settings.OLLAMA_TOP_K,
            "num_predict": 1,
            # Always send num_ctx; never fall back to Ollama's 4096 default (would truncate history).
            "num_ctx": settings.OLLAMA_NUM_CTX or DEFAULT_NUM_CTX,
        },
    }

    print("[LLM] Warming up model...", flush=True)
    try:
        response = requests.post(
            settings.OLLAMA_URL,
            json=payload,
            timeout=settings.OLLAMA_TIMEOUT if timeout is None else timeout,
        )
        response.raise_for_status()
        try:
            data = response.json()
        except ValueError:
            data = {}
        if isinstance(data, dict) and data.get("error"):
            print(f"[LLM] warmup skipped: Ollama error: {data['error']}", file=sys.stderr, flush=True)
            return False
    except requests.RequestException as e:
        print(f"[LLM] warmup skipped: {e}", file=sys.stderr, flush=True)
        return False

    print("[LLM] Model ready", flush=True)
    return True


def start_llm_warmup(*, model=None, timeout=None):
    """Start `warmup_llm` in a daemon thread; return the thread. Never blocks app startup."""
    thread = threading.Thread(
        target=warmup_llm,
        kwargs={"model": model, "timeout": timeout},
        name="llm-warmup",
        daemon=True,
    )
    thread.start()
    return thread


def ask_ai(messages, on_token=None, *, system=None, model=None,
           extra_info=None, extra_info_query=None, extra_info_store=None):
    """POST /api/chat stream=true; pass each token piece to on_token; return full text.

    EXTRA INFO (not a system prompt): drop-in `.md` in `mac/extra_info/`, auto-sourced
    on demand by file name + cached content; injected as a SEPARATE non-authoritative
    message after `system`, before conversation. `extra_info=None` -> auto; `False` ->
    off; `str` -> explicit reference text; `list` -> prebuilt messages; `True` -> auto.
    `extra_info_query` overrides query used for matching. RYODA_EXTRA_INFO_MODE=off.
    Does not alter `system`; not saved into conversation history.

    Raises LLMError on connection/HTTP/Ollama `error` events; callers decide whether
    to break a conversation or continue. `think` is disabled."""
    system = system if system is not None else system_prompt()
    msg_list = list(messages)

    if extra_info is False:
        extra_msgs = []
    elif extra_info is None or extra_info is True:
        query_msgs = ([{"role": "user", "content": extra_info_query}]
                      if extra_info_query is not None else msg_list)
        extra_msgs = auto_extra_info_messages(query_msgs, store=extra_info_store)
    elif isinstance(extra_info, str):
        extra_msgs = [{"role": settings.EXTRA_INFO_ROLE,
                       "content": REFERENCE_HEADER + "\n\n" + extra_info}]
    elif isinstance(extra_info, list):
        extra_msgs = list(extra_info)
    else:
        extra_msgs = list(extra_info)

    payload = {
        "model": model or settings.OLLAMA_MODEL,
        "messages": [{"role": "system", "content": system}] + extra_msgs + msg_list,
        "stream": True,
        "think": False,
        "keep_alive": settings.OLLAMA_KEEP_ALIVE,
        "options": {
            "temperature": settings.OLLAMA_TEMPERATURE,
            "seed": settings.OLLAMA_SEED,
            "top_p": settings.OLLAMA_TOP_P,
            "top_k": settings.OLLAMA_TOP_K,
            "num_predict": settings.OLLAMA_NUM_PREDICT,
            # Always send num_ctx; never fall back to Ollama's 4096 default (would truncate history).
            "num_ctx": settings.OLLAMA_NUM_CTX or DEFAULT_NUM_CTX,
        },
    }

    try:
        with requests.post(settings.OLLAMA_URL, json=payload, timeout=settings.OLLAMA_TIMEOUT,
                           stream=True) as response:
            response.raise_for_status()
            chunks = []
            for line in response.iter_lines(decode_unicode=True):
                if not line:
                    continue
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                if event.get("error"):
                    raise LLMError(f"Ollama error event: {event['error']}")
                piece = (event.get("message") or {}).get("content") or ""
                if piece:
                    chunks.append(piece)
                    if on_token is not None:
                        on_token(piece)
                if event.get("done"):
                    print(f"\n[LLM] load={event.get('load_duration',0)/1e9:.2f}s "
                    f"prompt_tokens={event.get('prompt_eval_count')} "
                    f"prompt_eval={event.get('prompt_eval_duration',0)/1e9:.2f}s "
                    f"gen_tokens={event.get('eval_count')} "
                    f"gen={event.get('eval_duration',0)/1e9:.2f}s", file=sys.stderr, flush=True)
                    break
    except requests.RequestException as e:
        raise LLMError(f"Ollama request failed: {e}") from e

    return "".join(chunks)
