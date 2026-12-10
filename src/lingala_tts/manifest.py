"""JSONL manifests: one utterance per line.

Fields: id, audio, text, source, domain, speaker, license, duration (optional),
plus whatever later stages add (text_norm, cer, asr_hyp, ...).
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from pathlib import Path


def read_manifest(path: str | Path) -> Iterator[dict]:
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_manifest(path: str | Path, rows: Iterable[dict]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def total_hours(rows: Iterable[dict]) -> float:
    return sum(float(r.get("duration", 0.0)) for r in rows) / 3600.0
