"""Generate the Kaggle notebooks from plain Python so they stay reviewable in git.

python notebooks/build_notebooks.py
"""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).parent

SETUP = r"""# --- setup: secrets, repo, deps (re-run every session) ---------------------------
import os, subprocess, sys, time
SESSION_T0 = time.time()
try:
    from kaggle_secrets import UserSecretsClient          # Kaggle
    _s = UserSecretsClient()
    os.environ["HF_TOKEN"] = _s.get_secret("HF_TOKEN")
    try:
        os.environ["GITHUB_TOKEN"] = _s.get_secret("GITHUB_TOKEN")
    except Exception:
        pass                                              # optional: code can come from the bundle
    WORK = "/kaggle/working"
except ImportError:                                       # Colab backup
    from google.colab import userdata
    os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
    os.environ["GITHUB_TOKEN"] = userdata.get("GITHUB_TOKEN") or ""
    WORK = "/content"
REPO = f"{WORK}/lingala-tts"
# Code source, in order: GitHub (if GITHUB_TOKEN is set) or lingala-tts.bundle attached as a Kaggle dataset
import glob
bundles = sorted(glob.glob("/kaggle/input/**/lingala-tts.bundle", recursive=True) + glob.glob(f"{WORK}/lingala-tts.bundle"))
if os.path.exists(REPO):
    subprocess.run(["git", "-C", REPO, "pull", "--ff-only"], check=False)
elif os.environ.get("GITHUB_TOKEN"):
    subprocess.run(["git", "clone", "--depth", "1",
                    f"https://x-access-token:{os.environ['GITHUB_TOKEN']}@github.com/SlicingReaper/lingala-tts.git", REPO],
                   check=True)
elif bundles:
    subprocess.run(["git", "clone", "-b", "main", bundles[-1], REPO], check=True)
    print("code from bundle:", bundles[-1])
else:
    raise SystemExit("No code: add the GITHUB_TOKEN secret, or attach lingala-tts.bundle as a dataset (Add Input)")
os.chdir(REPO)
os.environ["PYTHONPATH"] = "src:scripts"
sys.path[:0] = ["src", "scripts"]
try:
    import torch
    os.environ["GPU_NAME"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
except Exception:
    os.environ["GPU_NAME"] = "unknown"
print("GPU:", os.environ["GPU_NAME"])
"""


def nb(cells: list[tuple[str, str]]) -> dict:
    out = []
    for kind, src in cells:
        cell = {"cell_type": kind, "metadata": {}, "source": src.strip("\n").splitlines(keepends=True)}
        if kind == "code":
            cell.update(outputs=[], execution_count=None)
        out.append(cell)
    return {
        "cells": out,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            "kaggle": {"accelerator": "gpu", "isInternetEnabled": True},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


DATA = nb(
    [
        (
            "markdown",
            """
# 00 · Data prep (download → clean → normalize), CPU session

**Accelerator: None** (CPU sessions don't use GPU quota). **Internet: on.** Secrets: `HF_TOKEN` (write). Code: attach `lingala-tts.bundle` as a dataset (*Add Input*), or add a `GITHUB_TOKEN` secret.
Before the first run, accept the AfriVoice gate once on huggingface.co with the same HF account.
Output: processed data pushed to the private HF dataset `me/lingala-tts-data`. Every step is resumable: just re-run all.
""",
        ),
        ("code", SETUP),
        ("code", '!pip -q install -e ".[audio,train,data]"'),
        (
            "code",
            "# Kaggle's disk: keep the bulky raw audio in /tmp (not saved as notebook output)\n"
            "!mkdir -p /tmp/lingala-data && ln -sfn /tmp/lingala-data data && ls -la data",
        ),
        (
            "code",
            "!python scripts/download.py            # ~13 GB BibleTTS + HF sources; mirrors + HTTP resume",
        ),
        ("code", "!python scripts/clean.py --set clean.workers=4"),
        ("code", "!cat data/manifests/clean_report.json"),
        ("code", "!python scripts/data_hub.py push   # clean FLAC + manifests -> private HF dataset"),
    ]
)

ALIGN = nb(
    [
        (
            "markdown",
            """
# 01 · Align-check + training mix, GPU session (~1-1.5 GPU h)

**Accelerator: GPU T4.** Runs the Lingala ASR over every clean clip (CER filter), normalizes text,
builds the 75/25 BibleTTS/conversational mix and pushes it back to the data repo.
Borderline transcripts (CER 0.15–0.30) land in `review/borderline.csv`: download it and give it to a native reviewer.
""",
        ),
        ("code", SETUP),
        ("code", '!pip -q install -e ".[audio,asr,train,data]" speechbrain'),
        (
            "code",
            "!mkdir -p /tmp/lingala-data && ln -sfn /tmp/lingala-data data && python scripts/data_hub.py pull",
        ),
        ("code", "!python scripts/align_check.py --set align_check.batch_size=24"),
        ("code", "!python scripts/normalize_text.py && python scripts/prepare_train.py"),
        (
            "code",
            "!python scripts/data_hub.py push\n"
            "from hub_sync import ledger_add\n"
            "print(ledger_add('me/lingala-tts-checkpoints', 'data_align', (time.time()-SESSION_T0)/3600, os.environ['GPU_NAME']))",
        ),
        ("code", "from IPython.display import FileLink; FileLink('review/borderline.csv')"),
    ]
)

VITS = nb(
    [
        (
            "markdown",
            """
# 5b · VITS fine-tune (Coqui openbible → Lala voice), GPU T4, resumable

**Accelerator: GPU T4 ×1** (not P100: fp16 on a T4 is faster). **Internet: on.** **Persistence: off is fine.**
Run all cells. Every session:
1. pulls the processed data and the newest checkpoint from the private HF repo,
2. trains, pushing a checkpoint every 30 min (a dropped session loses at most ~30 min),
3. stops itself at 11.5 h or when the 20 GPU-h budget in `gpu_hours.json` is used up.

Just start a new session to continue. When `budget exhausted` prints, run the export/eval cells.
""",
        ),
        ("code", SETUP),
        ("code", '!pip -q install -e ".[audio,train,export,data]"'),
        (
            "code",
            "!mkdir -p /tmp/lingala-data && ln -sfn /tmp/lingala-data data && python scripts/data_hub.py pull",
        ),
        (
            "code",
            "# Train. Safe to interrupt: the newest checkpoint is on the Hub within 30 min.\n"
            "!python scripts/train_vits.py",
        ),
        ("markdown", "## After training: export + automatic eval + MOS audio"),
        (
            "code",
            "!python scripts/export.py --out exports/vits_5b\n"
            "!python scripts/export.py --base --out exports/baseline_openbible",
        ),
        (
            "code",
            "!pip -q install -e '.[asr]' speechbrain\n"
            "!python scripts/evaluate.py --systems baseline_openbible vits_5b\n"
            "!python scripts/evaluate.py --all-sentences --systems baseline_openbible vits_5b",
        ),
        (
            "code",
            "# push exports + eval audio so nothing is lost when the session ends\n"
            "from huggingface_hub import HfApi\n"
            "api = HfApi(token=os.environ['HF_TOKEN'])\n"
            "from hub_sync import resolve_repo\n"
            "api.upload_folder(repo_id=resolve_repo('me/lingala-tts-checkpoints'), folder_path='exports', path_in_repo='exports')\n"
            "api.upload_folder(repo_id=resolve_repo('me/lingala-tts-checkpoints'), folder_path='eval/results', path_in_repo='eval_results')",
        ),
    ]
)

LLM = nb(
    [
        (
            "markdown",
            """
# 5c · Qwen3-TTS-0.6B LoRA (experiment), GPU T4, resumable

Only start this once 5b works. Same data as 5b. LoRA on the talker + trainable text embeddings,
fp16/SDPA (T4 has no bf16/FlashAttention-2), 4-bit base if bitsandbytes loads it, else fp16 (0.6B fits).
Checkpoints (adapter + optimizer + step) go to the Hub every 30 min; budget 8 GPU h (`train_llm.max_gpu_hours`).
""",
        ),
        ("code", SETUP),
        (
            "code",
            '!pip -q install -e ".[audio,llm,asr]" speechbrain\n'
            "# optional: Unsloth (patched kernels). The script works without it.\n"
            "!pip -q install unsloth || echo 'unsloth not installed - PEFT path will be used'",
        ),
        (
            "code",
            "!mkdir -p /tmp/lingala-data && ln -sfn /tmp/lingala-data data && python scripts/data_hub.py pull",
        ),
        ("code", "!python scripts/train_llm.py"),
        (
            "code",
            "!python scripts/evaluate.py --systems llm_5c && python scripts/evaluate.py --all-sentences --systems llm_5c",
        ),
        (
            "code",
            "from huggingface_hub import HfApi\n"
            "from hub_sync import resolve_repo\n"
            "HfApi(token=os.environ['HF_TOKEN']).upload_folder(repo_id=resolve_repo('me/lingala-tts-checkpoints'),\n"
            "    folder_path='eval/results', path_in_repo='eval_results')",
        ),
    ]
)

if __name__ == "__main__":
    for name, book in [
        ("00_data_prep_cpu", DATA),
        ("01_align_check_gpu", ALIGN),
        ("5b_vits_finetune_kaggle", VITS),
        ("5c_qwen3tts_lora_kaggle", LLM),
    ]:
        if name.startswith("00"):
            book["metadata"]["kaggle"]["accelerator"] = "none"
        (HERE / f"{name}.ipynb").write_text(json.dumps(book, indent=1, ensure_ascii=False) + "\n")
        print("wrote", name)
