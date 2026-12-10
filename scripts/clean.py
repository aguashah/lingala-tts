"""Step 2 - clean: 22.05 kHz mono, -23 LUFS, VAD trim, 1-15 s, SNR/music filter, dedupe.

Reads data/manifests/raw_*.jsonl, writes cleaned FLAC (16-bit) to data/clean/<source>/ and
data/manifests/clean.jsonl plus a per-reason drop report (clean_report.json).
"""

from __future__ import annotations

import json
from collections import Counter
from functools import partial
from multiprocessing import Pool
from pathlib import Path

from lingala_tts.config import base_parser, load_config
from lingala_tts.manifest import read_manifest, write_manifest


def _process(row: dict, cc: dict, clean_dir: str) -> dict:
    import soundfile as sf

    from lingala_tts.audio import clean_clip, fingerprint, load_mono

    sr = cc["sample_rate"]
    try:
        y = load_mono(row["audio"], sr)
    except Exception as e:  # unreadable file
        return {**row, "drop": f"unreadable:{type(e).__name__}"}
    res = clean_clip(
        y,
        sr,
        target_lufs=cc["target_lufs"],
        peak_limit=cc["peak_limit"],
        min_sec=cc["min_sec"],
        max_sec=cc["max_sec"],
        vad_aggressiveness=cc["vad_aggressiveness"],
        vad_pad_ms=cc["vad_pad_ms"],
        snr_min_db=cc["snr_min_db"],
        max_voiced_ratio=cc["max_voiced_ratio"],
    )
    out = {**row, "snr_db": round(res.snr_db, 1), "voiced_ratio": round(res.voiced_ratio, 3)}
    if res.reason:
        out["drop"] = res.reason
        return out
    dest = Path(clean_dir) / row["source"] / f"{row['id']}.flac"  # lossless, ~half the size of wav
    dest.parent.mkdir(parents=True, exist_ok=True)
    sf.write(dest, res.audio, sr, subtype="PCM_16")
    out.update(
        raw_audio=row["audio"],
        audio=str(dest),
        duration=round(res.duration, 3),
        fp=fingerprint(res.audio, sr),
    )
    return out


def dedupe(rows: list[dict]) -> tuple[list[dict], int]:
    """Drop exact audio duplicates (fingerprint) and same-text + same-length near-duplicates."""
    seen_fp, seen_txt, kept, dropped = set(), set(), [], 0
    for r in rows:
        key_txt = (" ".join(r["text"].lower().split()), round(r["duration"], 1))
        if r["fp"] in seen_fp or key_txt in seen_txt:
            dropped += 1
            continue
        seen_fp.add(r["fp"])
        seen_txt.add(key_txt)
        kept.append(r)
    return kept, dropped


def main() -> None:
    a = base_parser(__doc__).parse_args()
    cfg = load_config(a.config, a.overrides)
    cc = cfg["clean"]
    man = Path(cfg["paths"]["manifests"])
    rows = [r for f in sorted(man.glob("raw_*.jsonl")) for r in read_manifest(f)]
    print(f"[clean] {len(rows)} raw utterances")
    with Pool(cc["workers"]) as pool:
        results = pool.map(partial(_process, cc=cc, clean_dir=cfg["paths"]["clean"]), rows, chunksize=16)
    reasons = Counter(r.get("drop", "kept") for r in results)
    kept = [r for r in results if "drop" not in r]
    n_dup = 0
    if cc["dedupe"]:
        kept, n_dup = dedupe(kept)
        reasons["duplicate"] = n_dup
        reasons["kept"] -= n_dup
    write_manifest(man / "clean.jsonl", kept)
    write_manifest(man / "clean_dropped.jsonl", [r for r in results if "drop" in r])
    report = {
        "input": len(rows),
        "kept": len(kept),
        "kept_hours": round(sum(r["duration"] for r in kept) / 3600, 3),
        "by_reason": dict(reasons),
        "by_source_hours": {
            s: round(sum(r["duration"] for r in kept if r["source"] == s) / 3600, 3)
            for s in sorted({r["source"] for r in kept})
        },
    }
    (man / "clean_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
