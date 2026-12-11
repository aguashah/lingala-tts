"""Checkpoint sync with a private Hugging Face model repo, so a dropped Kaggle/Colab
session loses minutes, not the run.

- pull_run(): download the latest run folder (config + newest checkpoint) to resume
- HubPusher: background thread that pushes the newest checkpoint every N minutes
  (and once more on exit), deleting older remote checkpoints to stay within quota
- GPU-hours ledger (gpu_hours.json in the same repo) so usage is tracked across sessions

Needs HF_TOKEN with write access (Kaggle: Add-ons -> Secrets -> HF_TOKEN).
"""

from __future__ import annotations

import json
import os
import re
import tempfile
import threading
import time
from pathlib import Path

CKPT_RE = re.compile(r"(checkpoint_(\d+)\.pth|checkpoint-step-(\d+))$")


def _api():
    from huggingface_hub import HfApi

    return HfApi(token=os.environ.get("HF_TOKEN"))


def resolve_repo(repo: str) -> str:
    """'me/name' -> '<owner of HF_TOKEN>/name'. Other ids pass through unchanged."""
    if repo.startswith("me/"):
        return f"{_api().whoami()['name']}/{repo[3:]}"
    return repo


def ensure_repo(repo: str) -> None:
    _api().create_repo(resolve_repo(repo), repo_type="model", private=True, exist_ok=True)


def newest_checkpoint(run_dir: Path) -> Path | None:
    best, best_step = None, -1
    for p in Path(run_dir).rglob("*"):
        m = CKPT_RE.search(p.name)
        if m:
            step = int(m.group(2) or m.group(3))
            if step > best_step:
                best, best_step = p, step
    return best


def pull_run(repo: str, subdir: str, local_dir: Path) -> Path | None:
    """Fetch <subdir>/ from the hub. Returns the local run dir, or None if nothing to resume."""
    repo = resolve_repo(repo)
    from huggingface_hub import snapshot_download
    from huggingface_hub.utils import RepositoryNotFoundError

    try:
        files = _api().list_repo_files(repo)
    except RepositoryNotFoundError:
        return None
    if not any(f.startswith(subdir + "/") for f in files):
        return None
    snapshot_download(
        repo,
        allow_patterns=[f"{subdir}/*", f"{subdir}/**"],
        local_dir=str(local_dir),
        token=os.environ.get("HF_TOKEN"),
    )
    return Path(local_dir) / subdir


def push_now(
    repo: str, run_dir: Path, subdir: str, extra_files: tuple[str, ...] = ("config.json",)
) -> str | None:
    ck = newest_checkpoint(run_dir)
    if ck is None:
        return None
    repo = resolve_repo(repo)
    api = _api()
    if ck.is_dir():  # HF-style checkpoint folder (LLM LoRA)
        api.upload_folder(
            repo_id=repo,
            folder_path=str(ck),
            path_in_repo=f"{subdir}/{ck.name}",
            commit_message=f"{subdir}: {ck.name}",
        )
        # keep only the newest remote folder
        stale = {
            f.split("/")[1]
            for f in api.list_repo_files(repo)
            if f.startswith(subdir + "/checkpoint-step-") and f.split("/")[1] != ck.name
        }
        for d in stale:
            api.delete_folder(path_in_repo=f"{subdir}/{d}", repo_id=repo, commit_message=f"prune {d}")
        return ck.name
    allow = [ck.name, *extra_files]
    api.upload_folder(
        repo_id=repo,
        folder_path=str(ck.parent),
        path_in_repo=subdir,
        allow_patterns=allow,
        delete_patterns=["checkpoint_*.pth"],
        commit_message=f"{subdir}: {ck.name}",
    )
    return ck.name


class HubPusher:
    def __init__(self, repo: str, run_dir: Path, subdir: str, every_min: float = 30.0):
        self.repo, self.run_dir, self.subdir, self.every = repo, Path(run_dir), subdir, every_min * 60
        self._stop = threading.Event()
        self._last = None
        self.thread = threading.Thread(target=self._loop, daemon=True)

    def start(self) -> HubPusher:
        self.thread.start()
        return self

    def _loop(self) -> None:
        while not self._stop.wait(self.every):
            self.push()

    def push(self) -> None:
        try:
            ck = newest_checkpoint(self.run_dir)
            if ck is not None and ck != self._last:
                name = push_now(self.repo, self.run_dir, self.subdir)
                self._last = ck
                print(f"[hub] pushed {name} -> {self.repo}/{self.subdir}", flush=True)
        except Exception as e:  # never kill training because of the network
            print(f"[hub] push failed: {e}", flush=True)

    def stop(self) -> None:
        self._stop.set()
        self.push()


# ----------------------------------------------------------------------------- GPU-hours ledger
def ledger_add(repo: str, stage: str, hours: float, gpu: str = "") -> dict:
    from huggingface_hub import hf_hub_download

    ensure_repo(repo)
    repo = resolve_repo(repo)
    api = _api()
    try:
        path = hf_hub_download(repo, "gpu_hours.json", token=os.environ.get("HF_TOKEN"))
        led = json.loads(Path(path).read_text())
    except Exception:
        led = {"sessions": []}
    led["sessions"].append(
        {
            "stage": stage,
            "hours": round(hours, 3),
            "gpu": gpu,
            "ended_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
    )
    led["total_hours"] = round(sum(s["hours"] for s in led["sessions"]), 3)
    led["by_stage"] = {}
    for s in led["sessions"]:
        led["by_stage"][s["stage"]] = round(led["by_stage"].get(s["stage"], 0) + s["hours"], 3)
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(led, f, indent=2)
    api.upload_file(
        path_or_fileobj=f.name,
        path_in_repo="gpu_hours.json",
        repo_id=repo,
        commit_message=f"ledger: {stage} +{hours:.2f} h",
    )
    return led


def stage_hours(repo: str, stage: str) -> float:
    from huggingface_hub import hf_hub_download

    repo = resolve_repo(repo)
    try:
        path = hf_hub_download(repo, "gpu_hours.json", token=os.environ.get("HF_TOKEN"))
        return float(json.loads(Path(path).read_text()).get("by_stage", {}).get(stage, 0.0))
    except Exception:
        return 0.0
