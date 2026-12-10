"""Step 4 - text normalization: adds `text_norm` to every utterance (lingala_text.py)."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from lingala_tts.config import base_parser, load_config
from lingala_tts.lingala_text import NormalizerConfig, has_tone_marks, normalize
from lingala_tts.manifest import read_manifest, write_manifest


def load_lexicon(path: str | None) -> dict[str, str]:
    if not path:
        return {}
    lex = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            fr, _, ln = line.partition("\t")
            lex[fr.strip().lower()] = ln.strip()
    return lex


def main() -> None:
    a = base_parser(__doc__).parse_args()
    cfg = load_config(a.config, a.overrides)
    tc = cfg["text"]
    ncfg = NormalizerConfig(
        tone_mode=tc["tone_mode"],
        loanwords=tc["loanwords"],
        extra_lexicon=load_lexicon(tc.get("lexicon_file")),
    )
    man = Path(cfg["paths"]["manifests"])
    rows, empty, tones = [], 0, Counter()
    for r in read_manifest(man / "aligned.jsonl"):
        r["text_norm"] = normalize(r["text"], ncfg, source="bible" if r["domain"] == "bible" else None)
        if not r["text_norm"]:
            empty += 1
            continue
        tones[r["source"], has_tone_marks(r["text_norm"])] += 1
        rows.append(r)
    write_manifest(man / "normalized.jsonl", rows)
    report = {
        "kept": len(rows),
        "empty_after_norm": empty,
        "share_with_tone_marks": {
            s: round(tones[s, True] / max(1, tones[s, True] + tones[s, False]), 3)
            for s in sorted({k[0] for k in tones})
        },
    }
    (man / "normalize_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
