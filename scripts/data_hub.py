"""Push/pull the processed dataset (clean FLAC + manifests) to a private HF dataset repo.

Data prep runs once (mostly on CPU); every GPU training session then pulls the
ready-to-train data in minutes instead of re-downloading 13 GB and re-cleaning.
The repo must stay PRIVATE or be published under CC-BY-SA-4.0 with attribution
(it contains adapted CC-BY-SA audio).

Audio is stored as a few uncompressed tar SHARDS (FLAC is already compressed), not as
thousands of single files: HF rate-limits to ~1000 API requests per 5 minutes, which a
per-file download of ~9k clips blows through (seen on Kaggle, Dec 2026).

    python scripts/data_hub.py push --repo me/lingala-tts-data
    python scripts/data_hub.py pull --repo me/lingala-tts-data
"""

from __future__ import annotations

import argparse
import os
import tarfile
import time
from pathlib import Path

MANIFEST_SUFFIXES = (".jsonl", ".json", ".csv")
SHARD_FILES = 2500  # ~250-400 MB of 22 kHz FLAC per shard


def make_shards(data: Path, out_dir: Path, per_shard: int = SHARD_FILES) -> list[Path]:
    """Pack data/clean/** into clean_000.tar, clean_001.tar, ... (paths relative to data/)."""
    files = sorted(p for p in (data / "clean").rglob("*") if p.is_file())
    out_dir.mkdir(parents=True, exist_ok=True)
    shards = []
    for i in range(0, len(files), per_shard):
        path = out_dir / f"clean_{i // per_shard:03d}.tar"
        with tarfile.open(path, "w") as tf:
            for f in files[i : i + per_shard]:
                tf.add(f, arcname=f.relative_to(data).as_posix())
        shards.append(path)
    return shards


def push(api, repo: str, data: Path, per_shard: int = SHARD_FILES, audio: bool = True) -> list[str]:
    """Upload audio shards + manifests. Re-running replaces them (a few requests total).

    audio=False uploads only the manifests (after align/normalize/prepare, audio is unchanged)."""
    import tempfile

    api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
    uploaded = []
    with tempfile.TemporaryDirectory(prefix="shards_") as tmp:
        if not audio:
            shards = []
        else:
            shards = make_shards(data, Path(tmp), per_shard)
        print(f"clean audio -> {len(shards)} shards")
        for s in shards:
            name = f"shards/{s.name}"
            api.upload_file(
                path_or_fileobj=str(s),
                path_in_repo=name,
                repo_id=repo,
                repo_type="dataset",
                commit_message=f"audio shard {s.name}",
            )
            uploaded.append(name)
            print(f"  uploaded {name} ({s.stat().st_size / 2**20:.0f} MB)", flush=True)
    man = data / "manifests"
    for f in sorted(man.iterdir()) if man.exists() else []:
        if f.suffix in MANIFEST_SUFFIXES:
            uploaded.append(f"manifests/{f.name}")
    api.upload_folder(
        repo_id=repo,
        repo_type="dataset",
        folder_path=str(data),
        allow_patterns=[f"manifests/*{s}" for s in MANIFEST_SUFFIXES],
        commit_message="manifests",
    )
    return uploaded


def _with_retry(fn, *a, tries: int = 6, **k):
    for attempt in range(tries):
        try:
            return fn(*a, **k)
        except Exception as e:  # 429 rate limit -> wait it out
            if "429" not in str(e) or attempt == tries - 1:
                raise
            wait = 60 * (attempt + 1)
            print(f"  rate-limited, sleeping {wait}s", flush=True)
            time.sleep(wait)


def pull(api, repo: str, data: Path, token: str | None = None, download=None) -> int:
    """Download shards + manifests and unpack into data/. Returns number of shards."""
    if download is None:
        from huggingface_hub import hf_hub_download as download
    files = _with_retry(api.list_repo_files, repo, repo_type="dataset")
    shards = sorted(f for f in files if f.startswith("shards/") and f.endswith(".tar"))
    if not shards:
        raise SystemExit(
            f"{repo} has no shards/ yet: run `data_hub.py push` from the data-prep session first"
        )
    data.mkdir(parents=True, exist_ok=True)
    for name in shards:
        local = _with_retry(download, repo, name, repo_type="dataset", token=token)
        with tarfile.open(local) as tf:
            tf.extractall(data, filter="data")
        print(f"  unpacked {name}", flush=True)
    for name in files:
        if name.startswith("manifests/") and name.endswith(MANIFEST_SUFFIXES):
            local = _with_retry(download, repo, name, repo_type="dataset", token=token)
            dst = data / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(Path(local).read_bytes())
    return len(shards)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["push", "pull"])
    p.add_argument("--repo", default="me/lingala-tts-data")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--manifests-only", action="store_true", help="push: skip the audio shards")
    a = p.parse_args()
    from huggingface_hub import HfApi

    token = os.environ.get("HF_TOKEN")
    api = HfApi(token=token)
    if a.repo.startswith("me/"):
        a.repo = f"{api.whoami()['name']}/{a.repo[3:]}"
    if a.action == "push":
        push(api, a.repo, Path(a.data_dir), audio=not a.manifests_only)
    else:
        pull(api, a.repo, Path(a.data_dir), token=token)
    print(f"{a.action} done: {a.repo} <-> {a.data_dir}")


if __name__ == "__main__":
    main()
