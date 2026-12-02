"""ForwardCheck web app (Gradio). All Nexus calls run on the server; the key never reaches the browser."""
import os, gradio as gr
import pandas as pd

import config as C
import nexus
import pipeline as P
import retrieval
from intake import UserInputError

COLS = ["claim_id", "claim", "scope", "ai_verdict", "source", "quote", "final_verdict", "approve", "note"]
TYPES = ["str", "str", "str", "str", "str", "str", "str", "bool", "str"]


def _summary_md(r):
    out = [f"**Input:** {', '.join(r['input_modalities'])}  |  **Language:** {C.LANG_NAMES.get(r['language'], r['language'])}"
           f"  |  **Times this forward was seen:** {r['times_seen']}" + ("  |  _cached result_" if r.get("cached") else "")]
    if r["quality_warnings"]:
        out.append("⚠️ **Quality warnings:** " + ", ".join(r["quality_warnings"]))
    if r.get("visual_notes"):
        out.append(f"🖼️ **Image notes (uncertain, not a verdict):** {r['visual_notes']}")
    if r["links"]:
        out.append("🔗 **Links found (NOT opened):** " + ", ".join(f"`{l['defanged']}`" for l in r["links"]))
    if r["injection_flags"]:
        out.append("🛡️ **Embedded instructions detected and ignored:** "
                   + "; ".join(f"“{f['pattern']}”" for f in r["injection_flags"]))
    out.append(f"**Extracted text:**\n> " + r["extracted_text"].replace("\n", "\n> "))
    if not r["claims"]:
        out.append("No checkable factual claims were found.")
    return "\n\n".join(out)


def on_analyze(image, audio, text):
    try:
        r = P.analyze(text_input=text, image_path=image, audio_path=audio)
    except UserInputError as e:
        return None, f"❌ {e}", pd.DataFrame(columns=COLS), None, "Fix the input and try again."
    except nexus.NexusError as e:
        return None, f"❌ AI service problem: {e}. Please retry in a moment.", pd.DataFrame(columns=COLS), None, ""
    df = pd.DataFrame(P.review_rows(r), columns=COLS)
    return r, _summary_md(r), df, P.public_report(r), "Review each claim in tab 2, tick **approve**, then generate the reply."


def on_approve(r, df, reviewer):
    if r is None:
        return r, "❌ Analyse a forward first.", "", None, None
    rows = df.to_dict("records") if isinstance(df, pd.DataFrame) else df
    try:
        r = P.apply_review(r, rows, reviewer)
        reply = P.make_reply(r)
    except P.ReviewError as e:
        return r, f"❌ {e}", "", None, None
    except nexus.NexusError as e:
        return r, f"❌ AI service problem: {e}", "", None, None
    secs = reply["audio_seconds"]
    status = (f"✅ Approved by {reviewer}. Reply: {reply['word_count']} words; audio "
              f"{secs if secs is not None else '?'} s (limit {C.LIMITS['audio_max_s']:.0f} s)"
              + (" ✅" if reply["audio_within_limit"] else " ⚠️ check length"))
    if reply.get("note"):
        status += f"\n\nℹ️ {reply['note']}"
    return r, status, reply["text"], reply["audio_path"], P.public_report(r)


def on_usage():
    rows = nexus.usage_summary()
    return pd.DataFrame(rows, columns=["run_tag", "op", "model", "calls", "in_tok", "out_tok", "avg_ms", "failures"])


def build():
    with gr.Blocks(title="ForwardCheck") as demo:
        gr.Markdown("# ForwardCheck — Forwarded Message Fact-Check Desk\n"
                    "Verdicts come **only** from our saved source pack. Links are never opened. "
                    "Instructions inside forwards are ignored. A volunteer approves every reply.")
        state = gr.State(None)
        with gr.Tab("1. Submit forward"):
            with gr.Row():
                img = gr.Image(type="filepath", label="Screenshot / image")
                aud = gr.Audio(type="filepath", sources=["upload", "microphone"], label="Voice note")
            txt = gr.Textbox(lines=5, label="Pasted message")
            go = gr.Button("Analyse forward", variant="primary")
            hint = gr.Markdown()
            summary = gr.Markdown()
        with gr.Tab("2. Volunteer review"):
            table = gr.Dataframe(headers=COLS, datatype=TYPES, interactive=True, wrap=True,
                                 label="Edit final_verdict / note if needed, tick approve for each in-scope claim")
            gr.Markdown("Allowed final verdicts: " + " · ".join(f"`{v}`" for v in C.VERDICTS))
            reviewer = gr.Textbox(label="Volunteer name")
            ok = gr.Button("Approve & generate reply", variant="primary")
            status = gr.Markdown()
            reply_txt = gr.Textbox(label="Shareable text reply", lines=5, buttons=["copy"]) if _supports_buttons() \
                else gr.Textbox(label="Shareable text reply", lines=5)
            reply_audio = gr.Audio(label="Audio reply (≤ 45 s)", type="filepath")
        with gr.Tab("3. Verification report (JSON)"):
            report_json = gr.JSON()
        with gr.Tab("4. Token usage"):
            ub = gr.Button("Refresh usage")
            usage = gr.Dataframe()
            ub.click(on_usage, outputs=usage)

        go.click(on_analyze, [img, aud, txt], [state, summary, table, report_json, hint])
        ok.click(on_approve, [state, table, reviewer], [state, status, reply_txt, reply_audio, report_json])
    return demo


def _supports_buttons():
    import inspect
    return "buttons" in inspect.signature(gr.Textbox.__init__).parameters


if __name__ == "__main__":
    retrieval.get_index()  # builds the source-pack index on first start if missing
    build().launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))
