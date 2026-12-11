"""Build the training mix: all clean BibleTTS + ~20-30% (by duration) conversational clips.

Conversational speakers can be restricted to the ones whose voice is closest to the
BibleTTS speaker (ECAPA cosine), to reduce "Bible cadence" without the single-speaker
VITS voice drifting. Writes data/manifests/{train,val}.jsonl and train/val .csv
("audio_path|text_norm") for the Coqui trainer.
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

from lingala_tts.config import base_parser, load_config
from lingala_tts.manifest import read_manifest, write_manifest


def select_similar_speakers(bible: list[dict], conv: list[dict], top_k: int, seed: int) -> set[str] | None:
    try:
        import numpy as np
        import torch
        from speechbrain.inference.speaker import EncoderClassifier

        from lingala_tts.audio import load_mono
    except Exception as e:
        print(f"  speaker selection unavailable ({e}); using all speakers")
        return None
    rng = random.Random(seed)
    enc = EncoderClassifier.from_hparams("speechbrain/spkrec-ecapa-voxceleb")

    def emb(rows):
        vecs = []
        for r in rows:
            y = torch.from_numpy(load_mono(r["audio"], 16000)).unsqueeze(0)
            vecs.append(enc.encode_batch(y).squeeze().detach().cpu().numpy())
        v = np.mean(vecs, axis=0)
        return v / (np.linalg.norm(v) + 1e-9)

    ref = emb(rng.sample(bible, min(50, len(bible))))
    by_spk = defaultdict(list)
    for r in conv:
        by_spk[r["speaker"]].append(r)
    scores = {s: float(emb(rng.sample(rs, min(5, len(rs)))) @ ref) for s, rs in by_spk.items()}
    keep = sorted(scores, key=scores.get, reverse=True)[:top_k]
    print(f"  kept {len(keep)}/{len(scores)} conversational speakers (cos >= {scores[keep[-1]]:.3f})")
    return set(keep)


def build_mix(rows: list[dict], frac: float, seed: int, allowed: set[str] | None = None) -> list[dict]:
    rng = random.Random(seed)
    bible = [r for r in rows if r["domain"] == "bible"]
    conv = [r for r in rows if r["domain"] != "bible" and (allowed is None or r["speaker"] in allowed)]
    bible_s = sum(r["duration"] for r in bible)
    if not bible:
        return conv
    target = bible_s * frac / (1 - frac)
    rng.shuffle(conv)
    picked, s = [], 0.0
    for r in conv:
        if s >= target:
            break
        picked.append(r)
        s += r["duration"]
    return bible + picked


def main() -> None:
    a = base_parser(__doc__).parse_args()
    cfg = load_config(a.config, a.overrides)
    mc, seed = cfg["mix"], cfg["subset"]["seed"]
    man = Path(cfg["paths"]["manifests"])
    rows = list(read_manifest(man / "normalized.jsonl"))
    allowed = None
    if mc["speaker_selection"] == "similar":
        bible = [r for r in rows if r["domain"] == "bible"]
        conv = [r for r in rows if r["domain"] != "bible"]
        if bible and conv:
            try:
                allowed = select_similar_speakers(bible, conv, mc["top_k_speakers"], seed)
            except Exception as e:  # never lose a GPU session over the optional speaker filter
                print(f"  speaker selection failed ({e!r}); using all speakers")
    mix = build_mix(rows, mc["conversational_fraction"], seed, allowed)
    rng = random.Random(seed)
    rng.shuffle(mix)
    n_val = max(1, int(len(mix) * mc["val_fraction"]))
    val, train = mix[:n_val], mix[n_val:]
    write_manifest(man / "train.jsonl", train)
    write_manifest(man / "val.jsonl", val)
    for name, part in (("train", train), ("val", val)):
        with open(man / f"{name}.csv", "w", encoding="utf-8") as f:
            for r in part:
                f.write(f"{Path(r['audio']).resolve()}|{r['text_norm']}\n")

    def hours(rs, d=None):
        return round(sum(r["duration"] for r in rs if d is None or (r["domain"] == "bible") == d) / 3600, 3)

    report = {
        "train_utts": len(train),
        "val_utts": len(val),
        "train_hours": hours(train),
        "bible_hours": hours(train, True),
        "conversational_hours": hours(train, False),
        "conversational_fraction": round(hours(train, False) / max(1e-9, hours(train)), 3),
    }
    (man / "mix_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
