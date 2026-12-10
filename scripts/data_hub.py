"""Push/pull the processed dataset (clean FLAC + manifests) to a private HF dataset repo.

Data prep runs once (mostly on CPU); every GPU training session then pulls the
ready-to-train data in minutes instead of re-downloading 13 GB and re-cleaning.
The repo must stay PRIVATE or be published under CC-BY-SA-4.0 with attribution
(it contains adapted CC-BY-SA audio).

    python scripts/data_hub.py push --repo aguashah/lingala-tts-data
    python scripts/data_hub.py pull --repo aguashah/lingala-tts-data
"""

from __future__ import annotations

import argparse
import os

PATTERNS = ["clean/**", "manifests/*.jsonl", "manifests/*.json", "manifests/*.csv"]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["push", "pull"])
    p.add_argument("--repo", default="aguashah/lingala-tts-data")
    p.add_argument("--data-dir", default="data")
    a = p.parse_args()
    from huggingface_hub import HfApi, snapshot_download

    token = os.environ.get("HF_TOKEN")
    if a.action == "push":
        api = HfApi(token=token)
        api.create_repo(a.repo, repo_type="dataset", private=True, exist_ok=True)
        api.upload_large_folder(
            repo_id=a.repo, folder_path=a.data_dir, repo_type="dataset", allow_patterns=PATTERNS, private=True
        )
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
