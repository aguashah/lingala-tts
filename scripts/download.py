"""Step 1 - download: fetch licensed sources into data/raw and write per-source manifests.

Only sources marked enabled in config.yaml AND listed as USE in LICENSES.md.
Audio never leaves data/ (gitignored).

    python scripts/download.py                       # everything enabled
    python scripts/download.py --only waxal fleurs   # some sources
    python scripts/download.py --set subset.max_hours_per_source=0.5
"""

from __future__ import annotations

import io
import random
import tarfile
from pathlib import Path

from lingala_tts.config import base_parser, load_config
from lingala_tts.manifest import write_manifest

AUDIO_EXT = {".flac", ".wav", ".mp3", ".ogg"}


# ----------------------------------------------------------------------------- OpenSLR
def _http_download(urls: list[str], dest: Path) -> Path:
    import requests

    dest.parent.mkdir(parents=True, exist_ok=True)
    last_err = None
    for url in urls:
        try:
            have = dest.stat().st_size if dest.exists() else 0
            headers = {"Range": f"bytes={have}-"} if have else {}
            with requests.get(url, stream=True, timeout=60, headers=headers) as r:
                if r.status_code == 416:  # already complete
                    return dest
                r.raise_for_status()
                mode = "ab" if have and r.status_code == 206 else "wb"
                total = int(r.headers.get("Content-Length", 0)) + (have if mode == "ab" else 0)
                done = have if mode == "ab" else 0
                with open(dest, mode) as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
                        done += len(chunk)
                        if total and done % (512 << 20) < (1 << 20):
                            print(f"  {dest.name}: {done / 2**30:.1f}/{total / 2**30:.1f} GiB")
            return dest
        except Exception as e:  # try next mirror
            last_err = e
            print(f"  mirror failed: {url} ({e})")
    raise RuntimeError(f"all mirrors failed for {dest.name}: {last_err}")


def _read_text_index(root: Path) -> dict[str, str]:
    """Collect stem -> text from sidecar .txt files and any tsv/csv metadata."""
    index: dict[str, str] = {}
    for p in root.rglob("*"):
        if p.suffix == ".txt" and p.is_file():
            index[p.stem] = p.read_text(encoding="utf-8").strip()
        elif p.suffix in {".tsv", ".csv"} and p.is_file():
            sep = "\t" if p.suffix == ".tsv" else ","
            for line in p.read_text(encoding="utf-8").splitlines():
                parts = line.split(sep)
                if len(parts) >= 2:
                    index.setdefault(Path(parts[0]).stem, parts[-1].strip())
    return index


def ingest_folder(root: Path, name: str, src: dict, max_hours: float | None, seed: int) -> list[dict]:
    import soundfile as sf

    texts = _read_text_index(root)
    audio_files = sorted(p for p in root.rglob("*") if p.suffix.lower() in AUDIO_EXT)
    random.Random(seed).shuffle(audio_files)
    rows, secs = [], 0.0
    for p in audio_files:
        split = next((s for s in ("train", "dev", "test") if s in p.parts), "train")
        if split == "test":
            continue  # keep BibleTTS test untouched
        text = texts.get(p.stem)
        if not text:
            continue
        dur = sf.info(str(p)).duration
        rows.append(
            dict(
                id=f"{name}_{p.stem}",
                audio=str(p),
                text=text,
                source=name,
                domain=src["domain"],
                speaker=src.get("speaker", name),
                license=src["license"],
                duration=round(dur, 3),
            )
        )
        secs += dur
        if max_hours and secs >= max_hours * 3600:
            break
    return rows


def download_openslr(name: str, src: dict, raw: Path, max_hours: float | None, seed: int) -> list[dict]:
    out_dir = raw / name
    marker = out_dir / ".extracted"
    if not marker.exists():
        archive = _http_download(src["urls"], raw / "_archives" / Path(src["urls"][0]).name)
        print(f"  extracting {archive} ...")
        with tarfile.open(archive) as tf:
            tf.extractall(out_dir, filter="data")
        marker.touch()
        archive.unlink()  # free ~13 GB
    return ingest_folder(out_dir, name, src, max_hours, seed)


# ----------------------------------------------------------------------------- HF Hub
def download_hf(name: str, src: dict, raw: Path, max_hours: float | None, seed: int) -> list[dict]:
    import soundfile as sf
    from datasets import Audio, load_dataset

    out_dir = raw / name
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, secs = [], 0.0
    lf = src.get("language_filter")
    for split in src.get("splits", ["train"]):
        ds = load_dataset(src["repo"], src.get("config"), split=split, streaming=True)
        ds = ds.cast_column("audio", Audio(decode=False))
        ds = ds.shuffle(seed=seed, buffer_size=2000)
        for i, ex in enumerate(ds):
            if lf and str(ex.get(lf["field"], "")).lower() != lf["value"]:
                continue
            text = (ex.get(src["text_field"]) or "").strip()
            audio = ex["audio"]
            data = audio.get("bytes")
            if not text or not data:
                continue
            try:
                y, sr = sf.read(io.BytesIO(data), dtype="float32")
            except Exception:
                continue
            uid = str(ex.get("id") or f"{split}_{i}").replace("/", "_")
            path = out_dir / f"{uid}.flac"
            if not path.exists():
                sf.write(path, y, sr)
            dur = len(y) / sr
            rows.append(
                dict(
                    id=f"{name}_{uid}",
                    audio=str(path),
                    text=text,
                    source=name,
                    domain=src["domain"],
                    speaker=f"{name}_{ex.get('speaker_id') or ex.get('speaker') or 'unk'}",
                    gender=ex.get("gender"),
                    license=src["license"],
                    duration=round(dur, 3),
                )
            )
            secs += dur
            if max_hours and secs >= max_hours * 3600:
                return rows
    return rows


def main() -> None:
    p = base_parser(__doc__)
    p.add_argument("--only", nargs="*", default=None)
    a = p.parse_args()
    cfg = load_config(a.config, a.overrides)
    raw = Path(cfg["paths"]["raw"])
    man = Path(cfg["paths"]["manifests"])
    max_h = cfg["subset"]["max_hours_per_source"]
    seed = cfg["subset"]["seed"]
    for name, src in cfg["sources"].items():
        if not src.get("enabled") or (a.only and name not in a.only):
            continue
        print(f"[download] {name} ({src['license']})")
        fn = download_openslr if src["kind"] == "openslr" else download_hf
        rows = fn(name, src, raw, max_h, seed)
        n = write_manifest(man / f"raw_{name}.jsonl", rows)
        print(f"  -> {n} utterances, {sum(r['duration'] for r in rows) / 3600:.2f} h")


if __name__ == "__main__":
    main()
