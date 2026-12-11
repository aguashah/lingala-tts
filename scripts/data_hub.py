"""Push/pull the processed dataset (clean FLAC + manifests) to a private HF dataset repo.

Data prep runs once (mostly on CPU); every GPU training session then pulls the
ready-to-train data in minutes instead of re-downloading 13 GB and re-cleaning.
The repo must stay PRIVATE or be published under CC-BY-SA-4.0 with attribution
(it contains adapted CC-BY-SA audio).

    python scripts/data_hub.py push --repo me/lingala-tts-data
    python scripts/data_hub.py pull --repo me/lingala-tts-data
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

PATTERNS = ["clean/**", "manifests/*.jsonl", "manifests/*.json", "manifests/*.csv"]
CHUNK = 3000  # files per commit: keeps each commit small; re-running skips what is already uploaded


def push(api, repo: str, data: Path, chunk: int = CHUNK) -> int:
    """Resumable upload with plain upload_folder (huggingface_hub 2.x has no upload_large_folder).

    Each chunk is hard-linked into a staging dir (no copy, no per-file pattern matching), so a
    dropped session only redoes the current chunk. Returns the number of files uploaded.
    """
    import shutil
    import tempfile

    api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
    have = set(api.list_repo_files(repo, repo_type="dataset"))
    files = sorted(p.relative_to(data).as_posix() for p in (data / "clean").rglob("*") if p.is_file())
    todo = [f for f in files if f not in have]
    print(f"clean audio: {len(files)} files, {len(todo)} to upload")
    for i in range(0, len(todo), chunk):
        part = todo[i : i + chunk]
        stage = Path(tempfile.mkdtemp(prefix="hubchunk_"))
        try:
            for rel in part:
                dst = stage / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                try:
                    os.link(data / rel, dst)
                except OSError:
                    shutil.copy2(data / rel, dst)
            api.upload_folder(
                repo_id=repo,
                repo_type="dataset",
                folder_path=str(stage),
                commit_message=f"clean audio {i + len(part)}/{len(todo)}",
            )
        finally:
            shutil.rmtree(stage, ignore_errors=True)
        print(f"  uploaded {i + len(part)}/{len(todo)}", flush=True)
    api.upload_folder(
        repo_id=repo,
        repo_type="dataset",
        folder_path=str(data),
        allow_patterns=PATTERNS[1:],
        commit_message="manifests",
    )
    return len(todo)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["push", "pull"])
    p.add_argument("--repo", default="me/lingala-tts-data")
    p.add_argument("--data-dir", default="data")
    a = p.parse_args()
    from huggingface_hub import HfApi, snapshot_download

    token = os.environ.get("HF_TOKEN")
    if a.repo.startswith("me/"):
        a.repo = f"{HfApi(token=token).whoami()['name']}/{a.repo[3:]}"
    if a.action == "push":
        push(HfApi(token=token), a.repo, Path(a.data_dir))
    else:
        snapshot_download(
            a.repo,
            repo_type="dataset",
            local_dir=a.data_dir,
            allow_patterns=PATTERNS,
            token=token,
            max_workers=16,
        )
    print(f"{a.action} done: {a.repo} <-> {a.data_dir}")


if __name__ == "__main__":
    main()
