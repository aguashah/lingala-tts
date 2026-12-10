"""Step 3 - align-check: ASR each clip, compare with the given transcript.

CER > drop_cer           -> dropped
borderline_cer..drop_cer -> logged to review/borderline.csv with the ASR text as a
                            proposed correction (kept / dropped / replaced per config)
Comparison uses tone-stripped, punctuation-free text (ASR models don't output tones).
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

from lingala_tts.config import base_parser, load_config
from lingala_tts.lingala_text import normalize_for_asr
from lingala_tts.manifest import read_manifest, write_manifest
from lingala_tts.metrics import cer


def decide(c: float, drop_cer: float, borderline_cer: float) -> str:
    if c > drop_cer:
        return "drop"
    if c >= borderline_cer:
        return "borderline"
    return "ok"


def main() -> None:
    a = base_parser(__doc__).parse_args()
    cfg = load_config(a.config, a.overrides)
    ac = cfg["align_check"]
    man = Path(cfg["paths"]["manifests"])
    rows = list(read_manifest(man / "clean.jsonl"))
    review_dir = Path(cfg["paths"]["review"])
    review_dir.mkdir(parents=True, exist_ok=True)

    if ac["backend"] == "none":
        print("[align_check] backend=none -> SKIPPED (no ASR available). All clips pass through, flagged.")
        for r in rows:
            r["align"] = "unchecked"
        write_manifest(man / "aligned.jsonl", rows)
        (man / "align_report.json").write_text(json.dumps({"skipped": True, "n": len(rows)}, indent=2))
        return

    from lingala_tts.asr import load_asr
    from lingala_tts.audio import load_mono

    asr = load_asr(ac["backend"], ac["model"], ac["device"])
    bs = ac["batch_size"]
    for i in range(0, len(rows), bs):
        batch = rows[i : i + bs]
        hyps = asr.transcribe([load_mono(r["audio"], 16000) for r in batch], sr=16000)
        for r, h in zip(batch, hyps, strict=True):
            ref = normalize_for_asr(r["text"])
            r["asr_hyp"] = h
            r["cer"] = round(cer(ref, normalize_for_asr(h)), 4)
            r["align"] = decide(r["cer"], ac["drop_cer"], ac["borderline_cer"])
        if (i // bs) % 50 == 0:
            print(f"  {i + len(batch)}/{len(rows)}")

    kept, border = [], []
    for r in rows:
        if r["align"] == "drop":
            continue
        if r["align"] == "borderline":
            border.append(r)
            if ac["borderline_action"] == "drop":
                continue
            if ac["borderline_action"] == "use_asr":
                r["text_original"], r["text"] = r["text"], r["asr_hyp"]
        kept.append(r)

    with open(review_dir / "borderline.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "source", "cer", "given_text", "proposed_text_asr", "decision_by_reviewer"])
        for r in sorted(border, key=lambda r: -r["cer"]):
            w.writerow(
                [
                    r["id"],
                    r["source"],
                    r["cer"],
                    r["text"] if "text_original" not in r else r["text_original"],
                    r["asr_hyp"],
                    "",
                ]
            )

    write_manifest(man / "aligned.jsonl", kept)
    write_manifest(man / "align_dropped.jsonl", [r for r in rows if r["align"] == "drop"])
    report = {
        "input": len(rows),
        "kept": len(kept),
        "dropped_cer_gt": sum(r["align"] == "drop" for r in rows),
        "borderline_logged": len(border),
        "median_cer": sorted(r["cer"] for r in rows)[len(rows) // 2] if rows else None,
        "asr_model": ac["model"],
    }
    (man / "align_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
