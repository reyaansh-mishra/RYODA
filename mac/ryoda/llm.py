"""Local LLM via Ollama /api/chat (fully offline; no API keys)."""
import json
import sys
import threading
import time

import requests

from . import settings
from .extra_info import REFERENCE_HEADER, auto_extra_info_messages, last_user_text
from .prompts import DEFAULT_SYSTEM_PROMPT

# In-memory roles -> Ollama chat roles.
ROLE_MAP = {"user": "user", "ai": "assistant"}

# Cap resent history by COUNT; Ollama reprocesses the whole prompt each turn on CPU.
# -1 = unlimited. (num_ctx is set separately in the Ollama options.)
# When the cap is exceeded, trim in LARGE JUMPS (see `_history_start`) so the prompt
# prefix stays append-only for several turns instead of changing every turn.
MAX_HISTORY_MESSAGES = settings.MAX_HISTORY_MESSAGES

# Context window sent to Ollama. Ollama's own default is num_ctx=4096, which silently
# truncates the EARLIEST prompt content (system + injected reference + oldest history)
# once the prompt exceeds it -> conversational memory loss. Must exceed worst-case
# payload; model supports 131072. Kept in sync with settings.OLLAMA_NUM_CTX.
DEFAULT_NUM_CTX = 8192


class LLMError(RuntimeError):
    pass


def _history_start(total, max_history, jump=None):
    """Index of the first history message to send.

    Dropping messages from the FRONT changes the prompt prefix, which forces Ollama
    to re-prefill the retained prompt. Sliding one message per turn therefore pays
    that cost every turn. Instead, once `total` exceeds `max_history`, drop a whole
    block at once (half the window by default), then let the window grow back to the
    cap. The prefix stays append-only for ~`jump/2` turns at a time.

    `jump`: messages to drop per trim (None -> settings.HISTORY_TRIM_JUMP, or half
    the window when that is 0). Always keeps at least the newest message.
    """
    if max_history < 0:
        return 0
    if max_history == 0:
        return total
    if total <= max_history:
        return 0
    jump = int(jump if jump is not None else settings.HISTORY_TRIM_JUMP)
    if jump <= 0:
        jump = max(2, max_history // 2)
    jump = max(2, jump)
    drop = ((total - max_history + jump - 1) // jump) * jump
    return min(drop, max(0, total - 1))


def build_messages(conv, max_history=MAX_HISTORY_MESSAGES):
    """Ollama /api/chat is stateless; send transcript as structured messages.

    Roles map user->user, ai->assistant; output is chronological; loaded/previously
    appended turns are preserved. `max_history`: -1 unlimited; 0 sends nothing;
    N>0 keeps at most the LAST N messages (oldest dropped from the request, not from
    `conv`). When the cap is exceeded, history is trimmed in large jumps so Ollama's
    prompt cache survives for several turns at a time (see `_history_start`)."""
    if max_history < 0:
        turns = conv
    else:
        turns = conv[_history_start(len(conv), max_history):]
    return [
        {"role": ROLE_MAP.get(turn["role"], turn["role"]), "content": turn["text"]}
        for turn in turns
    ]


def system_prompt():
    return settings.OLLAMA_SYSTEM or DEFAULT_SYSTEM_PROMPT


# Cleared while the startup model load runs; `ask_ai` waits on it before its first
# POST so it doesn't queue behind the load with its own read timeout already ticking.
_WARMUP_DONE = threading.Event()
_WARMUP_DONE.set()


def warmup_llm(*, model=None, timeout=None):
    """Load model weights before the first real turn; never raises.

    Sends an EMPTY `/api/chat` request (`messages: []`), which Ollama answers with
    `done_reason: "load"` without prefilling or generating. That moves the expensive
    weight load off the first turn.

    We deliberately do NOT prefill the stable reference block. This Ollama CPU runner
    (qwen3.5 hybrid attention) restores its cache only at internal checkpoints; a warmup
    that generates even one token leaves state the real first prompt cannot fully reuse.
    Measured: prefilling the block at startup still left the first turn re-processing
    ~1k tokens, so it only doubled the work. Returns True on success, False otherwise.
    """
    payload = {
        "model": model or settings.OLLAMA_MODEL,
        "messages": [],
        "stream": False,
        "think": False,
        "keep_alive": settings.OLLAMA_KEEP_ALIVE,
        "options": {
            # Always send num_ctx; never fall back to Ollama's 4096 default (would truncate history).
            # It also keeps the loaded runner identical to the one `ask_ai` will use.
            "num_ctx": settings.OLLAMA_NUM_CTX or DEFAULT_NUM_CTX,
        },
    }

    print("[LLM] Preloading model...", flush=True)
    started = time.monotonic()
    try:
        response = requests.post(
            settings.OLLAMA_URL,
            json=payload,
            timeout=(settings.OLLAMA_WARMUP_TIMEOUT if timeout is None else timeout),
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

    print(f"[LLM] Model ready in {time.monotonic() - started:.2f}s", flush=True)
    return True


def _run_warmup(**kwargs):
    try:
        warmup_llm(**kwargs)
    except Exception as e:                      # warmup must never crash the app/thread
        print(f"[LLM] warmup skipped: {e}", file=sys.stderr, flush=True)
    finally:
        _WARMUP_DONE.set()


def start_llm_warmup(*, model=None, timeout=None):
    """Start `warmup_llm` in a daemon thread; return the thread. Never blocks app startup."""
    _WARMUP_DONE.clear()
    thread = threading.Thread(
        target=_run_warmup,
        kwargs={"model": model, "timeout": timeout},
        name="llm-warmup",
        daemon=True,
    )
    thread.start()
    return thread


def wait_for_warmup(timeout=None):
    """Block until the startup model load finishes (or `timeout`); True if it is done."""
    return _WARMUP_DONE.wait(timeout)


def ask_ai(messages, on_token=None, *, system=None, model=None,
           extra_info=None, extra_info_query=None, extra_info_store=None):
    """POST /api/chat stream=true; pass each token piece to on_token; return full text.

    EXTRA INFO (not a system prompt): drop-in `.md` in `mac/extra_info/`, injected as a
    SEPARATE non-authoritative message after `system`, before conversation. Default
    mode is `stable`: ONE fixed block for the whole conversation, so Ollama's prompt
    prefix (and KV cache) stays valid across turns. `extra_info=None` -> auto;
    `False` -> off; `str` -> explicit reference text; `list` -> prebuilt messages;
    `True` -> auto. `extra_info_query` is only used by the legacy `auto` mode.
    RYODA_EXTRA_INFO_MODE=stable|auto|catalog|all|off.
    Does not alter `system`; not saved into conversation history.

    Raises LLMError on connection/HTTP/Ollama `error` events; callers decide whether
    to break a conversation or continue. `think` is disabled.

    If the startup model load is still running, wait for it before POSTing: Ollama
    would otherwise serialize this request behind the load while our read timeout is
    already ticking."""
    _WARMUP_DONE.wait(timeout=settings.OLLAMA_WARMUP_TIMEOUT + 10)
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
            saw_done = False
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
                    saw_done = True
                    print(f"\n[LLM] load={event.get('load_duration',0)/1e9:.2f}s "
                    f"prompt_tokens={event.get('prompt_eval_count')} "
                    f"prompt_cached={event.get('prompt_eval_cached_count')} "
                    f"prompt_eval={event.get('prompt_eval_duration',0)/1e9:.2f}s "
                    f"gen_tokens={event.get('eval_count')} "
                    f"gen={event.get('eval_duration',0)/1e9:.2f}s", file=sys.stderr, flush=True)
                    break
    except requests.RequestException as e:
        raise LLMError(f"Ollama request failed: {e}") from e

    # A stream that ends without Ollama's terminal `done` event was cut short. Raising
    # makes the caller drop the turn instead of persisting a truncated reply as complete.
    if not saw_done:
        raise LLMError("Ollama stream ended before completion (missing done event); reply discarded")
    return "".join(chunks)
