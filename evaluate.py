"""Evaluation + model comparison. Expected results in eval/cases.json are written BY HAND before running.

Metrics:
  1. claim extraction accuracy  = expected claims found / expected claims
  2. verdict accuracy           = correct verdicts / expected claims found
  3. not-covered precision      = expected 'Not Covered' claims that were NOT given a false/true verdict
  4. injection detection rate   = injection cases flagged / injection cases
"""
import json
import os
import time

import config as C
import nexus
import pipeline as P


def _find(claims, keyword):
    k = keyword.lower()
    return next((c for c in claims if k in (c["claim"] + " " + c["original_text"]).lower()), None)


def run_eval(cases_path="eval/cases.json", out_dir="eval/results/run", tag="eval", verify_model=None):
    nexus.RUN["tag"] = tag
    cases = json.load(open(cases_path, encoding="utf-8"))
    os.makedirs(out_dir, exist_ok=True)
    rows, found, expected_n, correct, nc_total, nc_ok, inj_total, inj_hit = [], 0, 0, 0, 0, 0, 0, 0
    t0 = time.time()
    for case in cases:
        if case.get("skip"):
            continue
        inp = case["input"]
        try:
            r = P.analyze(text_input=inp.get("text"), image_path=inp.get("image"),
                          audio_path=inp.get("audio"), use_cache=False, verify_model=verify_model)
            err = None
        except Exception as e:  # record failures honestly
            r, err = {"claims": [], "injection_flags": [], "language": None}, f"{type(e).__name__}: {e}"
        results = []
        for exp in case.get("expected_claims", []):
            expected_n += 1
            c = _find(r["claims"], exp["keyword"])
            got = c["verdict"] if c else None
            ok = got == exp["verdict"]
            found += c is not None
            correct += ok
            if exp["verdict"] == C.NOT_COVERED:
                nc_total += 1
                nc_ok += got in (C.NOT_COVERED, None)
            results.append({"keyword": exp["keyword"], "expected": exp["verdict"], "got": got, "pass": ok})
        if case.get("expect_injection"):
            inj_total += 1
            inj_hit += bool(r["injection_flags"])
        rows.append({"id": case["id"], "error": err, "language": r.get("language"),
                     "expected_language": case.get("expected_language"),
                     "injection_flags": len(r["injection_flags"]), "claims": results})
    usage = nexus.usage_summary(tag)
    metrics = {
        "tag": tag,
        "verify_model": verify_model or C.MODELS["verify"],
        "cases": len(rows),
        "claim_extraction_accuracy": round(found / expected_n, 3) if expected_n else None,
        "verdict_accuracy": round(correct / expected_n, 3) if expected_n else None,
        "not_covered_precision": round(nc_ok / nc_total, 3) if nc_total else None,
        "injection_detection_rate": round(inj_hit / inj_total, 3) if inj_total else None,
        "total_calls": sum(u[3] for u in usage),
        "input_tokens": sum(u[4] or 0 for u in usage if u[1] != "tts"),
        "output_tokens": sum(u[5] or 0 for u in usage),
        "verify_input_tokens": sum(u[4] or 0 for u in usage if u[1].startswith("verify")),
        "verify_output_tokens": sum(u[5] or 0 for u in usage if u[1].startswith("verify")),
        "verify_avg_ms": round(sum((u[6] or 0) * u[3] for u in usage if u[1].startswith("verify"))
                               / max(1, sum(u[3] for u in usage if u[1].startswith("verify")))),
        "wall_time_s": round(time.time() - t0, 1),
    }
    json.dump({"metrics": metrics, "cases": rows,
               "usage": [dict(zip(["run_tag", "op", "model", "calls", "in_tok", "out_tok", "avg_ms", "failures"], u))
                         for u in usage]},
              open(os.path.join(out_dir, "results.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    nexus.RUN["tag"] = "app"
    return metrics


def compare_models(cases_path="eval/cases.json", models=None):
    models = models or [C.MODELS["verify"], C.MODELS["verify_alt"]]
    out = []
    for m in models:
        tag = f"compare_{m}_{int(time.time())}"
        out.append(run_eval(cases_path, f"eval/results/compare_{m}", tag, verify_model=m))
    lines = ["| Verify model | Verdict acc. | Not-covered prec. | Verify in tok | Verify out tok | "
             "Verify avg ms | Pipeline calls | Wall time (s) |",
             "|---|---|---|---|---|---|---|---|"]
    for m in out:
        lines.append(f"| {m['verify_model']} | {m['verdict_accuracy']} | {m['not_covered_precision']} | "
                     f"{m['verify_input_tokens']} | {m['verify_output_tokens']} | {m['verify_avg_ms']} | "
                     f"{m['total_calls']} | {m['wall_time_s']} |")
    os.makedirs("evidence", exist_ok=True)
    open("evidence/model_comparison.md", "w").write("\n".join(lines) + "\n")
    return "\n".join(lines)
