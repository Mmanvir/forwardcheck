"""The ONLY module that talks to Nexus AI. Every call is logged to usage_log (tokens, latency, success)."""
import base64
import json
import os
import sqlite3
import time

import requests

import config as C


class NexusError(Exception):
    """Raised when a Nexus call fails; the UI turns this into a friendly message."""


# Tag written with every usage row, so eval runs / model comparisons can be measured separately.
RUN = {"tag": "app", "prompt_version": "v1"}


def db():
    os.makedirs(os.path.dirname(C.DB_PATH) or ".", exist_ok=True)
    con = sqlite3.connect(C.DB_PATH)
    con.execute(
        """CREATE TABLE IF NOT EXISTS usage_log(
            ts REAL, run_tag TEXT, op TEXT, model TEXT, prompt_version TEXT,
            in_tok INTEGER, out_tok INTEGER, latency_ms INTEGER, ok INTEGER, error TEXT)"""
    )
    return con


def log_usage(op, model, in_tok, out_tok, latency_ms, ok, error=None):
    with db() as con:
        con.execute(
            "INSERT INTO usage_log VALUES (?,?,?,?,?,?,?,?,?,?)",
            (time.time(), RUN["tag"], op, model, RUN["prompt_version"],
             int(in_tok or 0), int(out_tok or 0), int(latency_ms), int(ok), error),
        )


def _headers():
    return {C.NEXUS_AUTH_HEADER: f"{C.NEXUS_AUTH_PREFIX}{C.NEXUS_API_KEY}"}


def _post(path, *, json_body=None, files=None, data=None, want="json"):
    """POST with timeout + limited retries (only on network errors, 429 and 5xx)."""
    if not C.NEXUS_API_KEY or not C.NEXUS_BASE_URL:
        raise NexusError("Nexus API key or base URL is not set.")
    url = C.NEXUS_BASE_URL + path
    last = "unknown error"
    for attempt in range(C.LIMITS["retries"] + 1):
        try:
            r = requests.post(url, headers=_headers(), json=json_body, files=files,
                              data=data, timeout=C.LIMITS["timeout_s"])
        except requests.RequestException as e:
            last = f"network error ({type(e).__name__})"
            time.sleep(1.5 * (attempt + 1))
            continue
        if r.status_code == 429 or r.status_code >= 500:
            last = f"HTTP {r.status_code}"
            time.sleep(1.5 * (attempt + 1))
            continue
        if r.status_code >= 400:
            raise NexusError(f"HTTP {r.status_code}: {r.text[:200]}")
        return r.json() if want == "json" else r.content
    raise NexusError(f"Nexus unavailable after retries: {last}")


def _usage(resp):
    u = (resp or {}).get("usage") or {}
    return (u.get("prompt_tokens", u.get("input_tokens", 0)),
            u.get("completion_tokens", u.get("output_tokens", 0)))


def _chat_body(model, messages, max_tokens):
    body = {"model": model, "messages": messages}
    # gpt-5 / o-series reasoning models reject temperature and use max_completion_tokens,
    # and spend part of the budget on hidden reasoning, so give them headroom.
    if model.startswith(("gpt-5", "o1", "o3", "o4")):
        body["max_completion_tokens"] = max_tokens * 4
    else:
        body["max_tokens"] = max_tokens
        body["temperature"] = 0
    return body


def chat(op, model, system, user, max_tokens=400, image_bytes=None, image_mime="image/png"):
    """Text or vision chat call. Returns the model's text."""
    if image_bytes is None:
        content = user
    else:
        b64 = base64.b64encode(image_bytes).decode()
        content = [{"type": "text", "text": user},
                   {"type": "image_url", "image_url": {"url": f"data:{image_mime};base64,{b64}"}}]
    messages = [{"role": "system", "content": system}, {"role": "user", "content": content}]
    t0 = time.time()
    try:
        resp = _post(C.PATHS["chat"], json_body=_chat_body(model, messages, max_tokens))
        text = resp["choices"][0]["message"]["content"] or ""
        if isinstance(text, list):  # some providers return content parts
            text = "".join(p.get("text", "") for p in text if isinstance(p, dict))
    except (NexusError, KeyError, IndexError, TypeError, ValueError) as e:
        log_usage(op, model, 0, 0, (time.time() - t0) * 1000, False, str(e)[:200])
        raise NexusError(f"{op} failed: {e}") from e
    i, o = _usage(resp)
    log_usage(op, model, i, o, (time.time() - t0) * 1000, True)
    return text


def transcribe(audio_bytes, filename):
    t0 = time.time()
    try:
        resp = _post(C.PATHS["stt"], files={"file": (filename, audio_bytes)},
                     data={"model": C.MODELS["stt"]})
        text = resp.get("text", "")
    except (NexusError, AttributeError) as e:
        log_usage("stt", C.MODELS["stt"], 0, 0, (time.time() - t0) * 1000, False, str(e)[:200])
        raise NexusError(f"Speech-to-text failed: {e}") from e
    i, o = _usage(resp)
    log_usage("stt", C.MODELS["stt"], i, o, (time.time() - t0) * 1000, True)
    return text


def embed(texts, op="embed"):
    t0 = time.time()
    try:
        resp = _post(C.PATHS["embed"], json_body={"model": C.MODELS["embed"], "input": texts})
        rows = sorted(resp["data"], key=lambda d: d.get("index", 0))
        vecs = [d["embedding"] for d in rows]
    except (NexusError, KeyError, TypeError) as e:
        log_usage(op, C.MODELS["embed"], 0, 0, (time.time() - t0) * 1000, False, str(e)[:200])
        raise NexusError(f"Embedding failed: {e}") from e
    i, _ = _usage(resp)
    log_usage(op, C.MODELS["embed"], i, 0, (time.time() - t0) * 1000, True)
    return vecs


def tts(text, voice):
    """Returns MP3 bytes. Handles raw-audio responses and JSON-with-base64 responses."""
    t0 = time.time()
    body = {"model": C.MODELS["tts"], "input": text, "voice": voice, "response_format": "mp3"}
    try:
        raw = _post(C.PATHS["tts"], json_body=body, want="bytes")
        if raw[:1] == b"{":
            j = json.loads(raw)
            b64 = j.get("audio") or j.get("data") or j.get("audio_base64")
            if not b64:
                raise NexusError("TTS response had no audio field")
            raw = base64.b64decode(b64)
    except (NexusError, ValueError) as e:
        log_usage("tts", C.MODELS["tts"], 0, 0, (time.time() - t0) * 1000, False, str(e)[:200])
        raise NexusError(f"Text-to-speech failed: {e}") from e
    # TTS is billed per character, so log characters as "input tokens" for the evidence table.
    log_usage("tts", C.MODELS["tts"], len(text), 0, (time.time() - t0) * 1000, True)
    return raw


def usage_summary(tag=None):
    q = """SELECT run_tag, op, model, COUNT(*) calls, SUM(in_tok) in_tok, SUM(out_tok) out_tok,
                  ROUND(AVG(latency_ms)) avg_ms, SUM(1-ok) failures
           FROM usage_log {where} GROUP BY run_tag, op, model ORDER BY run_tag, op"""
    with db() as con:
        if tag:
            return con.execute(q.format(where="WHERE run_tag=?"), (tag,)).fetchall()
        return con.execute(q.format(where="")).fetchall()
