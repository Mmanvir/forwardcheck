"""ForwardCheck pipeline: intake -> claims -> retrieval -> verify -> rule validation -> review -> reply."""
import hashlib
import json
import os
import sqlite3
import tempfile
import time
import unicodedata
import uuid

import config as C
import intake
import nexus
import prompts
import retrieval
import safety
from intake import UserInputError, parse_json


class ReviewError(Exception):
    """Volunteer review rules were not satisfied."""


# ---------------------------------------------------------------- storage
def _db():
    con = nexus.db()
    con.execute("""CREATE TABLE IF NOT EXISTS submissions(
        id TEXT PRIMARY KEY, ts REAL, input_hash TEXT, report TEXT, status TEXT)""")
    con.execute("""CREATE TABLE IF NOT EXISTS forward_counts(input_hash TEXT PRIMARY KEY, count INTEGER)""")
    return con


def _save(report):
    with _db() as con:
        con.execute("INSERT OR REPLACE INTO submissions VALUES (?,?,?,?,?)",
                    (report["submission_id"], time.time(), report["input_hash"],
                     json.dumps(report, ensure_ascii=False), report["status"]))


def _seen_before(h):
    """Repeated-forward tracking (stretch feature) + cache to avoid paying for the same forward twice."""
    with _db() as con:
        con.execute("INSERT INTO forward_counts VALUES (?,1) ON CONFLICT(input_hash) "
                    "DO UPDATE SET count=count+1", (h,))
        count = con.execute("SELECT count FROM forward_counts WHERE input_hash=?", (h,)).fetchone()[0]
        row = con.execute("SELECT report FROM submissions WHERE input_hash=? ORDER BY ts DESC LIMIT 1",
                          (h,)).fetchone()
    return count, (json.loads(row[0]) if row else None)


def _hash_inputs(text_input, image_path, audio_path):
    h = hashlib.sha256()
    h.update((text_input or "").strip().encode())
    for p in (image_path, audio_path):
        if p:
            h.update(open(p, "rb").read())
    return h.hexdigest()


# ---------------------------------------------------------------- steps
def extract_claims(text):
    clean, links = safety.replace_links(text)
    flags = safety.detect_injection(text)
    user = f"<forward>\n{clean}\n</forward>"
    raw = nexus.chat("extract", C.MODELS["extract"], prompts.get("extract"), user, max_tokens=500)
    try:
        j = parse_json(raw)
    except ValueError:  # one retry with a stricter reminder
        raw = nexus.chat("extract_retry", C.MODELS["extract"], prompts.get("extract"),
                         user + "\nReturn valid JSON only.", max_tokens=500)
        j = parse_json(raw)
    lang = j.get("language", "other")
    if lang not in C.LANG_NAMES:
        lang = "other"
    claims = []
    for n, c in enumerate((j.get("claims") or [])[: C.LIMITS["max_claims"]], start=1):
        claim = str(c.get("claim", "")).strip()
        if not claim:
            continue
        original = str(c.get("original_text", "")).strip()
        # Code-level guard: an extracted "claim" that is really an embedded instruction is dropped.
        if safety.detect_injection(claim):
            flags.append({"pattern": claim[:80], "action": "dropped from claims"})
            continue
        political = bool(c.get("is_political")) or safety.is_political(claim + " " + original)
        claims.append({"claim_id": f"c{n}", "original_text": original, "claim": claim,
                       "scope": "out_of_scope" if political else "in_scope"})
    return lang, claims, links, flags


def _norm(s):
    s = unicodedata.normalize("NFKC", s or "").lower()
    for a, b in {"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-"}.items():
        s = s.replace(a, b)
    return " ".join(s.split()).strip(" .,;:\"'")


def validate(proposed, retrieved, sources):
    """Rule-based verdict validation. The model only PROPOSES; this decides."""
    v = (proposed or {}).get("verdict", "")
    if v not in ("Supported", "Contradicted"):
        return C.NOT_COVERED, None, None
    chunk = next((c for c in retrieved if c["chunk_id"] == proposed.get("chunk_id")
                  and c["source_id"] == proposed.get("source_id")), None)
    if chunk is None:
        return C.NOT_COVERED, None, "cited passage was not among the retrieved passages"
    quote = _norm(proposed.get("quote", ""))
    if len(quote.split()) < C.LIMITS["min_quote_words"]:
        return C.NOT_COVERED, None, "quote too short to be evidence"
    if quote not in _norm(chunk["text"]):
        return C.NOT_COVERED, None, "quote not found verbatim in the source"
    s = sources[chunk["source_id"]]
    evidence = {"source_id": s["id"], "source_title": s["title"], "publisher": s["publisher"],
                "pub_date": s["pub_date"], "reference": s["reference"],
                "chunk_id": chunk["chunk_id"], "quote": proposed["quote"].strip()}
    return v, evidence, None


def verify_claim(claim, retrieved, sources, model=None):
    model = model or C.MODELS["verify"]
    passages = "\n".join(
        f'<passage source_id="{c["source_id"]}" chunk_id="{c["chunk_id"]}">{c["text"]}</passage>'
        for c in retrieved)
    user = f"<claim>{claim}</claim>\n<passages>\n{passages}\n</passages>"
    try:
        raw = nexus.chat("verify", model, prompts.get("verify"), user, max_tokens=250)
        try:
            proposed = parse_json(raw)
        except ValueError:
            raw = nexus.chat("verify_retry", model, prompts.get("verify"),
                             user + "\nReturn valid JSON only.", max_tokens=250)
            proposed = parse_json(raw)
    except (nexus.NexusError, ValueError) as e:
        return C.NOT_COVERED, None, f"model_error: {str(e)[:80]}", ""
    verdict, evidence, note = validate(proposed, retrieved, sources)
    return verdict, evidence, note, str(proposed.get("reasoning", ""))[:200]


# ---------------------------------------------------------------- main entry
def analyze(text_input=None, image_path=None, audio_path=None, use_cache=True, verify_model=None):
    if not ((text_input or "").strip() or image_path or audio_path):
        raise UserInputError("Please paste a message, upload a screenshot, or add a voice note.")
    h = _hash_inputs(text_input, image_path, audio_path)
    count, cached = _seen_before(h)
    if use_cache and cached:
        cached.update(times_seen=count, cached=True, status="pending_review", approved=False)
        for c in cached["claims"]:
            c["review"] = {"status": "pending", "reviewer": None, "note": None,
                           "final_verdict": c.get("verdict")}
        return cached

    parts = []
    if image_path:
        parts.append(intake.read_image(image_path))
    if audio_path:
        parts.append(intake.read_audio(audio_path))
    if (text_input or "").strip():
        parts.append(intake.read_text(text_input))
    raw_text = "\n\n".join(p["text"] for p in parts if p["text"])
    warnings = [w for p in parts for w in p["warnings"]]
    if not raw_text.strip():
        raise UserInputError("No readable text was found. Try a clearer screenshot or type the message.")

    language, claims, links, flags = extract_claims(raw_text)

    in_scope = [c for c in claims if c["scope"] == "in_scope"]
    if in_scope:
        sources = retrieval.load_sources()
        index = retrieval.get_index()
        vecs = nexus.embed([c["claim"] for c in in_scope], op="embed_claims")  # one batched call
        for c, v in zip(in_scope, vecs):
            hits = index.search(v)
            c["best_similarity"] = round(hits[0]["sim"], 3) if hits else 0.0
            if not hits or hits[0]["sim"] < C.LIMITS["min_sim"]:
                c.update(verdict=C.NOT_COVERED, evidence=None,
                         validation_note="no relevant passage in source pack (LLM call skipped)",
                         reasoning="")
                continue
            verdict, evidence, note, reasoning = verify_claim(c["claim"], hits, sources, verify_model)
            c.update(verdict=verdict, evidence=evidence, validation_note=note, reasoning=reasoning)
    for c in claims:
        if c["scope"] == "out_of_scope":
            c.update(verdict="Out of scope", evidence=None,
                     validation_note="political claims and judgements about individuals are not checked",
                     reasoning="")
        c["review"] = {"status": "pending", "reviewer": None, "note": None, "final_verdict": c["verdict"]}

    report = {
        "submission_id": str(uuid.uuid4()),
        "input_hash": h,
        "input_modalities": [p["modality"] for p in parts],
        "extracted_text": raw_text,
        "visual_notes": " ".join(p["visual_notes"] for p in parts if p["visual_notes"]),
        "language": language,
        "quality_warnings": warnings,
        "links": links,
        "injection_flags": flags,
        "claims": claims,
        "times_seen": count,
        "cached": False,
        "status": "pending_review",
        "approved": False,
        "reply": None,
    }
    _save(report)
    return report


# ---------------------------------------------------------------- volunteer review
def review_rows(report):
    rows = []
    for c in report["claims"]:
        ev = c.get("evidence") or {}
        rows.append({
            "claim_id": c["claim_id"],
            "claim": c["claim"],
            "scope": c["scope"],
            "ai_verdict": c["verdict"],
            "source": f'{ev.get("publisher", "")} — {ev.get("source_title", "")} ({ev.get("pub_date", "")})' if ev else "",
            "quote": ev.get("quote", ""),
            "final_verdict": c["verdict"],
            "approve": False,
            "note": c.get("validation_note") or "",
        })
    return rows


def apply_review(report, rows, reviewer):
    if not (reviewer or "").strip():
        raise ReviewError("Enter the volunteer's name before approving.")
    by_id = {str(r["claim_id"]): r for r in rows}
    for c in report["claims"]:
        if c["scope"] != "in_scope":
            continue
        r = by_id.get(c["claim_id"])
        if r is None or not bool(r.get("approve")):
            raise ReviewError(f"Claim {c['claim_id']} is not approved yet. Tick 'approve' for every in-scope claim.")
        final = str(r.get("final_verdict", "")).strip()
        if final not in C.VERDICTS:
            raise ReviewError(f"Claim {c['claim_id']}: final verdict must be one of {C.VERDICTS}.")
        note = str(r.get("note") or "").strip()
        if final != c["verdict"] and (not note or note == (c.get("validation_note") or "")):
            raise ReviewError(f"Claim {c['claim_id']}: write a note explaining why you changed the verdict.")
        if final in ("Supported", "Contradicted") and not c.get("evidence"):
            raise ReviewError(f"Claim {c['claim_id']}: cannot mark '{final}' without a source passage. "
                              "Add the source to the source pack first.")
        c["review"] = {"status": "approved" if final == c["verdict"] else "modified",
                       "reviewer": reviewer.strip(), "note": note or None,
                       "final_verdict": final, "ts": time.time()}
    report["approved"] = True
    report["status"] = "approved"
    _save(report)
    return report


# ---------------------------------------------------------------- reply + audio
def _word_cap(lang):
    return C.LIMITS["reply_words"].get(lang, C.LIMITS["reply_words"]["default"])


def _results_block(report):
    lines = []
    for c in report["claims"]:
        if c["scope"] != "in_scope":
            continue
        ev = c.get("evidence")
        src = f'{ev["publisher"]}, {ev["pub_date"]}' if ev else "none"
        lines.append(f'- Claim: {c["claim"]} | Verdict: {c["review"]["final_verdict"]} | Source: {src}')
    out_of_scope = sum(1 for c in report["claims"] if c["scope"] != "in_scope")
    if out_of_scope:
        lines.append(f"- {out_of_scope} political/personal claim(s) were not checked (outside our scope).")
    if report["links"]:
        lines.append(f"- The forward contained {len(report['links'])} link(s); we did not open them.")
    return "<results>\n" + "\n".join(lines) + "\n</results>"


def _trim_words(text, cap):
    words = text.split()
    if len(words) <= cap:
        return text
    cut = " ".join(words[:cap])
    end = max(cut.rfind("."), cut.rfind("।"), cut.rfind("?"))
    return cut[: end + 1] if end > len(cut) // 2 else cut + "…"


def _audio_seconds(mp3_bytes):
    try:
        from mutagen import File as MFile
        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
            f.write(mp3_bytes)
            p = f.name
        info = MFile(p)
        os.unlink(p)
        return round(info.info.length, 1) if info else None
    except Exception:
        return None


def make_reply(report, with_audio=True):
    if not report.get("approved"):
        raise ReviewError("A volunteer must approve the verdicts before a reply is generated.")
    lang = report["language"]
    cap = _word_cap(lang)
    results = _results_block(report)

    text = _write_reply(results, lang, cap)
    audio_path, seconds, note = None, None, None
    if with_audio:
        voice_lang = C.TTS_LANG_FALLBACK.get(lang, lang)
        voice = C.TTS_VOICES.get(voice_lang, "Aditi")
        if voice_lang != lang:
            note = f"No voice for '{lang}'; audio uses {C.LANG_NAMES[voice_lang]}."
            spoken = _write_reply(results, voice_lang, cap)
        else:
            spoken = text
        audio = nexus.tts(spoken, voice)
        seconds = _audio_seconds(audio)
        if seconds and seconds > C.LIMITS["audio_max_s"]:  # one shorter retry, enforced in code
            shorter = int(cap * 0.65)
            spoken = _write_reply(results, voice_lang, shorter)
            if voice_lang == lang:
                text = spoken
            audio = nexus.tts(spoken, voice)
            seconds = _audio_seconds(audio)
        os.makedirs(C.AUDIO_OUT_DIR, exist_ok=True)
        audio_path = os.path.join(C.AUDIO_OUT_DIR, f"{report['submission_id']}.mp3")
        with open(audio_path, "wb") as f:
            f.write(audio)
    report["reply"] = {"text": text, "language": lang, "word_count": len(text.split()),
                       "audio_path": audio_path, "audio_seconds": seconds,
                       "audio_within_limit": (seconds is not None and seconds <= C.LIMITS["audio_max_s"]),
                       "note": note}
    report["status"] = "replied"
    _save(report)
    return report["reply"]


def _write_reply(results, lang, words):
    system = prompts.get("reply").format(language=C.LANG_NAMES[lang], words=words)
    return _trim_words(nexus.chat("reply", C.MODELS["reply"], system, results, max_tokens=300).strip(), words)


def public_report(report):
    """Report without internal fields, for display / JSON export."""
    return {k: v for k, v in report.items() if k not in ("input_hash",)}
