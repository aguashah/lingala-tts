"""Build the blind native-speaker MOS sheet from synthesized eval audio.

Picks `eval.mos_sentences` sentences (not in the ASR held-out set, stratified by
category), takes each system's wav from eval/results/<system>/, copies them under
anonymous names into eval/mos/audio/ (gitignored, zip and send to raters) and writes:

  eval/mos_sheet.csv  - what raters fill in (no system names, shuffled order)
  eval/mos_key.csv    - clip -> system mapping (keep away from raters)

Rating columns: naturalness_1to5, sounds_foreign_Y_N, tone_errors_count, comment.
`python scripts/make_mos_sheet.py --score ratings.csv` aggregates filled-in sheets.
"""

from __future__ import annotations

import csv
import random
import shutil
from collections import defaultdict
from pathlib import Path

from lingala_tts.config import base_parser, load_config
from lingala_tts.metrics import mean_ci95

COLS = [
    "clip_id",
    "audio_file",
    "text",
    "naturalness_1to5",
    "sounds_foreign_Y_N",
    "tone_errors_count",
    "comment",
]


def build(cfg: dict, systems: list[str], seed: int = 2026) -> None:
    rng = random.Random(seed)
    with open(cfg["eval"]["sentences"], encoding="utf-8") as f:
        sents = [r for r in csv.DictReader(f) if r["heldout_asr"] == "0"]
    by_cat = defaultdict(list)
    for s in sents:
        by_cat[s["category"]].append(s)
    n = cfg["eval"]["mos_sentences"]
    picked = []
    cats = sorted(by_cat)
    while len(picked) < n:
        for c in cats:
            if by_cat[c] and len(picked) < n:
                picked.append(by_cat[c].pop(rng.randrange(len(by_cat[c]))))
    res = Path("eval/results")
    audio_dir = Path("eval/mos/audio")
    audio_dir.mkdir(parents=True, exist_ok=True)
    items = []
    for s in picked:
        for sysname in systems:
            src = res / sysname / f"{s['id']}.wav"
            items.append({"sentence": s, "system": sysname, "src": src})
    rng.shuffle(items)
    missing = 0
    with (
        open("eval/mos_sheet.csv", "w", newline="", encoding="utf-8") as f,
        open("eval/mos_key.csv", "w", newline="", encoding="utf-8") as k,
    ):
        w, wk = csv.writer(f), csv.writer(k)
        w.writerow(COLS)
        wk.writerow(["clip_id", "system", "sentence_id", "category"])
        for i, it in enumerate(items, 1):
            cid = f"c{i:03d}"
            fname = f"{cid}.wav"
            if it["src"].exists():
                shutil.copy(it["src"], audio_dir / fname)
            else:
                missing += 1
                fname = f"{cid}.wav (PENDING: {it['system']} not synthesized yet)"
            w.writerow([cid, fname, it["sentence"]["text"], "", "", "", ""])
            wk.writerow([cid, it["system"], it["sentence"]["id"], it["sentence"]["category"]])
    print(
        f"MOS sheet: {len(items)} clips ({len(picked)} sentences x {len(systems)} systems), {missing} pending audio"
    )


def score(ratings: list[str]) -> None:
    key = {r["clip_id"]: r for r in csv.DictReader(open("eval/mos_key.csv", encoding="utf-8"))}
    nat, foreign, tones = defaultdict(list), defaultdict(list), defaultdict(list)
    for path in ratings:
        for r in csv.DictReader(open(path, encoding="utf-8")):
            sysname = key[r["clip_id"]]["system"]
            if r["naturalness_1to5"].strip():
                nat[sysname].append(float(r["naturalness_1to5"]))
            if r["sounds_foreign_Y_N"].strip():
                foreign[sysname].append(r["sounds_foreign_Y_N"].strip().upper().startswith("Y"))
            if r["tone_errors_count"].strip():
                tones[sysname].append(float(r["tone_errors_count"]))
    print("| system | MOS (95% CI) | sounds foreign | tone errors / clip | n |")
    print("|---|---|---|---|---|")
    for s in sorted(nat, key=lambda s: -sum(nat[s]) / len(nat[s])):
        m, ci = mean_ci95(nat[s])
        fr = sum(foreign[s]) / max(1, len(foreign[s]))
        te = sum(tones[s]) / max(1, len(tones[s]))
        print(f"| {s} | {m:.2f} ± {ci:.2f} | {fr:.0%} | {te:.2f} | {len(nat[s])} |")


def main() -> None:
    p = base_parser(__doc__)
    p.add_argument("--systems", nargs="+", default=None)
    p.add_argument("--score", nargs="*", default=None, help="filled-in rating CSVs to aggregate")
    a = p.parse_args()
    cfg = load_config(a.config, a.overrides)
    if a.score:
        score(a.score)
    else:
        build(cfg, a.systems or list(cfg["eval"]["systems"]))


if __name__ == "__main__":
    main()
