"""Smoke-test data WITHOUT network access to OpenSLR / HF.

Synthesizes ~1 h of Lingala audio with the base Coqui openbible VITS (CC-BY-SA-4.0, ONNX export)
and writes it in the same raw-manifest format as scripts/download.py:

- smoke_bible (domain=bible): clean 22.05 kHz, raw text WITH verse numbers/references
  (audio without them) to exercise reference stripping
- smoke_conv (domain=conversational): 16 kHz, light noise, plus deliberate junk the
  cleaner must catch: very noisy clips, too-short clips, exact duplicates, and a few
  clips with a wrong transcript (for align-check once an ASR is available)

This proves the pipeline runs end to end; it says nothing about final voice quality.
Templates are disjoint from eval/sentences.csv.
"""

from __future__ import annotations

import csv
import random
from pathlib import Path

import numpy as np

from lingala_tts.config import base_parser, load_config
from lingala_tts.lingala_text import normalize
from lingala_tts.manifest import write_manifest

SUBJ_SG = [
    "Moto moko",
    "Mwana",
    "Mokonzi",
    "Mobateli ya bibwele",
    "Mwasi oyo",
    "Mobali yango",
    "Moteki",
    "Molakisi",
    "Mobokoli",
    "Mosali",
]
SUBJ_PL = ["Bayekoli", "Bato ya mboka", "Bana", "Basali", "Bakoko"]
VERB = ["lobaki na", "monaki", "bengaki", "salisaki", "landaki", "yebisaki", "talaki", "zelaki"]
OBJ = [
    "bato nyonso",
    "bana na ye",
    "baninga na ye",
    "mokonzi ya mboka",
    "mwasi na ye",
    "bandeko na ye",
    "moto ya mobola",
    "mobateli",
]
TAIL = [
    "na ntongo makasi.",
    "pembeni ya ebale.",
    "kati na zamba.",
    "na mokolo ya mposo.",
    "na esengo mingi.",
    "liboso ya ndako.",
    "na mongongo makasi.",
    "na butu.",
    "na nzela ya mboka.",
    "na ntango ya mpokwa.",
]
BOOKS = ["Matai", "Malako", "Luka", "Yoane", "Misala"]

CONV = [
    "Nakei na bureau na {h}h30, nakozonga na mpokwa.",
    "Ntalo ya {item} ezali {n} FC na zando ya lelo.",
    "Moninga na ngai alobi ete {item} esili na magazini.",
    "Tokokutana na {place} sima ya mosala.",
    "Pesa ngai {item} mpe mai ya malili, merci.",
    "Bana {k} bazali kozela taksi pembeni ya {place}.",
    "Mobali yango azali kotonga ndako na {place}.",
    "Nalingi koyekola mosala ya {job} mbula ekoya.",
    "Nakozonga na {place} na {h}h00 mpo na kosomba {item}.",
    "Moninga na ngai ya {place} azali {job}.",
    "Pesa ngai {item} ya {n} FC, nabondeli yo.",
]
ITEMS = ["mbala", "ndunda", "kawa", "mbisi ya mai", "nzete ya moto", "sabuni", "lotoko", "mafuta ya nguba"]
PLACES = ["Kintambo", "Ngaliema", "Masina", "Limete", "Bandal", "Kasa-Vubu"]
JOBS = ["monganga", "molakisi", "motongi ndako", "mokambi motuka", "moteki"]


def bible_lines(rng: random.Random, n: int, banned: set[str]) -> list[tuple[str, str]]:
    out, seen = [], set()
    while len(out) < n:
        if rng.random() < 0.7:
            s, pre = rng.choice(SUBJ_SG), "a"
        else:
            s, pre = rng.choice(SUBJ_PL), "ba"
        spoken = f"{s} {pre}{rng.choice(VERB)} {rng.choice(OBJ)} {rng.choice(TAIL)}"
        if spoken in seen or normalize(spoken) in banned:
            continue
        seen.add(spoken)
        verse = rng.randint(1, 40)
        raw = f"{verse} {spoken}"
        if rng.random() < 0.2:
            raw += f" ({rng.choice(BOOKS)} {rng.randint(1, 20)}:{rng.randint(1, 30)})"
        out.append((raw, spoken))
    return out


def conv_lines(rng: random.Random, n: int, banned: set[str]) -> list[str]:
    out, seen = [], set()
    for _ in range(n * 200):  # bounded: the template space is finite
        if len(out) >= n:
            break
        s = rng.choice(CONV).format(
            h=rng.randint(6, 11),
            item=rng.choice(ITEMS),
            n=rng.choice([500, 1500, 2000, 3500]),
            place=rng.choice(PLACES),
            k=rng.randint(2, 6),
            job=rng.choice(JOBS),
        )
        if s not in seen and normalize(s) not in banned:
            seen.add(s)
            out.append(s)
    return out


def pink_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    white = rng.standard_normal(n)
    f = np.fft.rfft(white)
    f /= np.sqrt(np.arange(1, len(f) + 1))
    x = np.fft.irfft(f, n)
    return (x / (np.std(x) + 1e-9)).astype(np.float32)


def add_noise(y: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    p = np.mean(y**2) + 1e-12
    noise = pink_noise(len(y), rng) * np.sqrt(p / 10 ** (snr_db / 10))
    return (y + noise).astype(np.float32)


def main() -> None:
    p = base_parser(__doc__)
    p.add_argument(
        "--model-dir",
        default="exports/baseline_openbible",
        help="ONNX export of the base model (scripts/export.py --base)",
    )
    p.add_argument("--n-bible", type=int, default=500)
    p.add_argument("--n-conv", type=int, default=200)
    a = p.parse_args()
    cfg = load_config(a.config, a.overrides)

    import librosa
    import soundfile as sf

    from lingala_tts.synth import OnnxVits

    with open("eval/sentences.csv", encoding="utf-8") as f:
        banned = {r["text_norm"] for r in csv.DictReader(f)}
    rng, nrng = random.Random(42), np.random.default_rng(42)
    # ONNX Runtime: ~2x faster than the PyTorch Synthesizer on CPU and no memory growth
    syn = OnnxVits(a.model_dir)
    sr = syn.sample_rate
    raw = Path(cfg["paths"]["raw"])
    man = Path(cfg["paths"]["manifests"])

    def tts(text: str) -> np.ndarray:
        return syn.synthesize(text)

    def pad(y: np.ndarray, sr_: int) -> np.ndarray:  # leading/trailing silence for VAD trim to remove
        z = np.zeros(int(0.4 * sr_), dtype=np.float32)
        return np.concatenate([z + 1e-4 * nrng.standard_normal(len(z)).astype(np.float32), y, z])

    rows = []
    d = raw / "smoke_bible"
    d.mkdir(parents=True, exist_ok=True)
    for i, (raw_text, spoken) in enumerate(bible_lines(rng, a.n_bible, banned)):
        path = d / f"b{i:04d}.wav"
        if path.exists():  # resume after an interrupted run
            y, _ = sf.read(path, dtype="float32")
        else:
            y = pad(tts(spoken), sr)
            sf.write(path, y, sr)
        rows.append(
            dict(
                id=f"smoke_bible_b{i:04d}",
                audio=str(path),
                text=raw_text,
                source="smoke_bible",
                domain="bible",
                speaker="bibletts_lin",
                license="CC-BY-SA-4.0 (synthetic)",
                duration=round(len(y) / sr, 3),
            )
        )
        if i % 50 == 0:
            print(f"  bible {i}/{a.n_bible}", flush=True)
    print("  bible done", flush=True)
    write_manifest(man / "raw_smoke_bible.jsonl", rows)

    rows, kinds = [], {}
    d = raw / "smoke_conv"
    d.mkdir(parents=True, exist_ok=True)
    texts = conv_lines(rng, a.n_conv, banned)
    print(f"  conversational: {len(texts)} unique sentences", flush=True)
    for i, text in enumerate(texts):
        y = librosa.resample(pad(tts(text), sr), orig_sr=sr, target_sr=16000)
        r = rng.random()
        kind = "ok"
        if r < 0.08:
            y, kind = add_noise(y, 0.0, nrng), "very_noisy"
        elif r < 0.11:
            y, kind = y[: int(0.6 * 16000)], "too_short"
        elif r < 0.14:
            text, kind = rng.choice(texts), "wrong_transcript"
            y = add_noise(y, 30.0, nrng)
        else:
            y = add_noise(y, 30.0, nrng)
        path = d / f"c{i:04d}.wav"
        sf.write(path, y, 16000)
        kinds[kind] = kinds.get(kind, 0) + 1
        rows.append(
            dict(
                id=f"smoke_conv_c{i:04d}",
                audio=str(path),
                text=text,
                source="smoke_conv",
                domain="conversational",
                speaker=f"smoke_conv_spk{i % 8}",
                license="synthetic",
                duration=round(len(y) / 16000, 3),
                injected=kind,
            )
        )
    for j in range(max(1, a.n_conv // 30)):  # exact duplicates under new ids
        src = rows[j]
        if src["injected"] != "ok":
            continue
        rows.append({**src, "id": src["id"] + "_dup", "injected": "duplicate"})
        kinds["duplicate"] = kinds.get("duplicate", 0) + 1
    write_manifest(man / "raw_smoke_conv.jsonl", rows)
    print("injected:", kinds)


if __name__ == "__main__":
    main()
