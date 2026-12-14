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


# Cleared while the startup prefill runs; `ask_ai` waits on it before its first POST
# so it doesn't queue behind the prefill with its own read timeout already ticking.
_WARMUP_DONE = threading.Event()
_WARMUP_DONE.set()

# Modes whose injected reference block does NOT depend on the user's text, so the
# first real prompt starts with exactly the same bytes as the warmup. `off` is safe too
# (there is no reference block); `auto` is NOT, because it re-ranks against the query.
_PREFILL_MODES = ("stable", "fixed", "block", "all", "catalog", "names", "files",
                  "off", "none", "false", "0")

# Harmless word used only to pad the warmup. Never shown to the user or saved.
_PAD_WORD = "word "

# llama.cpp (this hybrid/recurrent model) keeps only the last couple of context
# checkpoints, and a checkpoint must sit STRICTLY BEFORE where the real prompt diverges
# to be reusable. With num_batch=32 the last usable checkpoint is ~one batch before the
# warmup end, so the filler must be shorter than one batch. Measured: 16 filler tokens
# reused 178/195 tokens (first turn ~1.2s); 24+ tokens fell past the boundary and the
# cache was unusable (full re-prefill). Stay safely below the cliff.
_PAD_FILLER_WORDS = 16


def warmup_reference_messages():
    """Reference messages the first real turn will use, or [] if they depend on the query.

    `stable`/`catalog`/`all` are query-independent, so the first prompt's prefix can be
    prefilled byte-for-byte. Legacy `auto` re-ranks chunks against the user text, so it
    only prewarms the system prompt and gets a slower first turn.
    """
    mode = (settings.EXTRA_INFO_MODE or "stable").strip().lower()
    if mode not in _PREFILL_MODES:
        return []
    return auto_extra_info_messages([])


def warmup_history_messages(conv, max_history=None):
    """History messages the FIRST real turn will send, for prefix prefill.

    The first real turn appends its user message BEFORE calling build_messages(), and
    that extra message can move `_history_start()`'s trim boundary. Probe with a dummy
    user turn and drop it, so the prefilled history is exactly the prefix ask_ai will
    see. Without this, a warmup can prefill a history prefix the real prompt no longer
    starts with, and Ollama has to re-prefill all of it.
    """
    if not conv:
        return []
    if max_history is None:
        max_history = MAX_HISTORY_MESSAGES
    probe = list(conv) + [{"role": "user", "text": "x"}]
    return build_messages(probe, max_history=max_history)[:-1]


def _prefill_filler():
    """Short padding that places Ollama's context checkpoint just before the prefix end.

    Checkpoints are saved near the end of a prompt, and only a checkpoint at a token
    position before the first real turn's divergence is reusable. A filler of ~half a
    batch lands the usable checkpoint within a few tokens of the stable-prefix boundary,
    so the first turn only re-evaluates its user message.
    """
    words = max(4, min(_PAD_FILLER_WORDS, max(4, int(settings.OLLAMA_NUM_BATCH) // 2)))
    return (_PAD_WORD * words).strip()


def warmup_llm(*, model=None, timeout=None, history=None):
    """Load the model AND prefill the exact prefix the first real turn will use.

    Sends one non-streaming `/api/chat` request shaped like `ask_ai`:
    `[system, stable reference, loaded history, short filler]`, `num_predict=1`, same
    `num_ctx`, `keep_alive`, and `num_batch`. llama.cpp restores a context checkpoint
    that sits just before the real turn's divergence point, so the whole prefix is
    reused and the first turn only re-evaluates its new user message instead of the
    entire resumed conversation.

    `history`: RYODA turns (the loaded `conv`) that the first turn will include. The
    caller should pass a snapshot; `start_llm_warmup` copies it before starting the
    thread. Ignored for query-dependent legacy `auto` mode, which has no predictable
    prefix (it prewarms only the system prompt).

    Never raises; returns True on success, False otherwise.
    """
    mode = (settings.EXTRA_INFO_MODE or "stable").strip().lower()
    ref_msgs = warmup_reference_messages()
    history_msgs = []
    if history and mode in _PREFILL_MODES:
        history_msgs = warmup_history_messages(history)
    filler = _prefill_filler()
    payload = {
        "model": model or settings.OLLAMA_MODEL,
        "messages": ([{"role": "system", "content": system_prompt()}]
                     + ref_msgs
                     + history_msgs
                     + [{"role": "user", "content": filler}]),
        "stream": False,
        "think": False,
        "keep_alive": settings.OLLAMA_KEEP_ALIVE,
        "options": {
            # Keep every runner-affecting option identical to `ask_ai`; a mismatch
            # reloads the runner and throws the prefilled prefix away.
            "temperature": settings.OLLAMA_TEMPERATURE,
            "seed": settings.OLLAMA_SEED,
            "top_p": settings.OLLAMA_TOP_P,
            "top_k": settings.OLLAMA_TOP_K,
            "num_predict": 1,
            "num_ctx": settings.OLLAMA_NUM_CTX or DEFAULT_NUM_CTX,
            "num_batch": settings.OLLAMA_NUM_BATCH,
        },
    }

    if history_msgs:
        what = (f"reference context + {len(history_msgs)} history msg(s) "
                f"({len(ref_msgs)} reference msg(s))")
    else:
        what = f"reference context ({len(ref_msgs)} msg(s))" if ref_msgs else "system prompt"
    print(f"[LLM] Prewarming {what}...", flush=True)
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

    elapsed = time.monotonic() - started
    if isinstance(data, dict):
        prefill = data.get("prompt_eval_duration", 0) / 1e9
        cached = data.get("prompt_eval_cached_count") or 0
        print(f"[LLM] Context ready in {elapsed:.2f}s "
              f"(tokens={data.get('prompt_eval_count')} "
              f"cached={cached} "
              f"prefill={prefill:.2f}s)", flush=True)
        if prefill > 5.0 and not cached:
            # The model was not resident (or another client reconfigured/reloaded the
            # runner), so the first real turn would have paid this too.
            print("[LLM] COLD START: model was not resident; the whole prefix was "
                  "prefilled. Keep Ollama running and avoid other clients (`ollama run`, "
                  "benchmarks) between runs; run `python3 main.py --prewarm` before a "
                  "demo so the first turn is a cache hit.", flush=True)
    else:
        print(f"[LLM] Context ready in {elapsed:.2f}s", flush=True)
    return True


def _run_warmup(**kwargs):
    try:
        warmup_llm(**kwargs)
    except Exception as e:                      # warmup must never crash the app/thread
        print(f"[LLM] warmup skipped: {e}", file=sys.stderr, flush=True)
    finally:
        _WARMUP_DONE.set()


def start_llm_warmup(*, model=None, timeout=None, history=None):
    """Start `warmup_llm` in a daemon thread; return the thread. Never blocks app startup.

    `history` is snapshotted first: the main thread appends each new user turn to the
    live conversation while this thread is still prefilling, and the warmup must see
    only the history that existed at startup.
    """
    _WARMUP_DONE.clear()
    thread = threading.Thread(
        target=_run_warmup,
        kwargs={"model": model, "timeout": timeout,
                "history": list(history) if history else None},
        name="llm-warmup",
        daemon=True,
    )
    thread.start()
    return thread


def wait_for_warmup(timeout=None):
    """Block until the startup prefill finishes (or `timeout`); True if it is done."""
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

    If the startup prefill is still running, wait for it before POSTing: Ollama would
    otherwise serialize this request behind it while our read timeout is already ticking."""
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
            # Must match `warmup_llm`: a different batch size reloads the runner and
            # discards the prefilled prefix. Small batch = shorter re-evaluated tail.
            "num_batch": settings.OLLAMA_NUM_BATCH,
        },
    }

    started = time.monotonic()
    ttft = None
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
                    if ttft is None:
                        ttft = time.monotonic() - started
                    chunks.append(piece)
                    if on_token is not None:
                        on_token(piece)
                if event.get("done"):
                    saw_done = True
                    ttft_text = f"{ttft:.2f}s" if ttft is not None else "n/a"
                    print(f"\n[LLM] load={event.get('load_duration',0)/1e9:.2f}s "
                          f"ttft={ttft_text} "
                          f"prompt_tokens={event.get('prompt_eval_count')} "
                          f"prompt_cached={event.get('prompt_eval_cached_count')} "
                          f"prompt_eval={event.get('prompt_eval_duration',0)/1e9:.2f}s "
                          f"gen_tokens={event.get('eval_count')} "
                          f"gen={event.get('eval_duration',0)/1e9:.2f}s",
                          file=sys.stderr, flush=True)
                    break
    except requests.RequestException as e:
        raise LLMError(f"Ollama request failed: {e}") from e

    # A stream that ends without Ollama's terminal `done` event was cut short. Raising
    # makes the caller drop the turn instead of persisting a truncated reply as complete.
    if not saw_done:
        raise LLMError("Ollama stream ended before completion (missing done event); reply discarded")
    return "".join(chunks)
