"""One-command Kaggle/Colab runner, so a notebook needs only a tiny bootstrap cell:

    import glob, os, subprocess
    b = sorted(glob.glob("/kaggle/input/**/lingala-tts.bundle", recursive=True))[-1]
    subprocess.run(["git", "clone", "-q", "-b", "main", b, "/kaggle/working/lingala-tts"])
    os.chdir("/kaggle/working/lingala-tts")
    !python scripts/kaggle_run.py data        # or: align | vits | llm | eval

Stages (same as the notebooks in notebooks/):
  data   CPU   download -> clean -> push processed data to the private HF dataset
  align  GPU   pull data -> ASR CER filter -> normalize -> training mix -> push
  vits   GPU   pull data -> 5b fine-tune (resumes from Hub, 30-min checkpoints, budgeted)
  eval   GPU   export ONNX (5b + baseline) -> evaluate -> push exports + eval audio
  llm    GPU   pull data -> 5c Qwen3-TTS LoRA -> evaluate
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXTRAS = {
    "data": "audio,train,data",
    "align": "audio,asr,train,data",
    "vits": "audio,train,export,data",
    "eval": "audio,asr,train,export,data",
    "sweep": "audio,asr,train,data",
    "llm": "audio,llm,asr,data",
}


def sh(cmd: str) -> None:
    print(f"\n$ {cmd}", flush=True)
    subprocess.run(cmd, shell=True, check=True, cwd=ROOT)


def secrets() -> None:
    if os.environ.get("HF_TOKEN"):
        return
    try:
        from kaggle_secrets import UserSecretsClient

        os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
    except Exception:
        try:
            from google.colab import userdata

            os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
        except Exception:
            sys.exit(
                "HF_TOKEN missing: Kaggle -> Add-ons -> Secrets -> add HF_TOKEN (write token) and switch it on"
            )


def data_dir() -> None:
    """Bulky audio lives in /tmp (not saved as notebook output); data/ points there."""
    big = Path("/tmp/lingala-data")
    big.mkdir(parents=True, exist_ok=True)
    link = ROOT / "data"
    if not link.exists():
        link.symlink_to(big)


def main() -> None:
    stage = sys.argv[1] if len(sys.argv) > 1 else ""
    if stage not in EXTRAS:
        sys.exit(f"usage: kaggle_run.py {{{'|'.join(EXTRAS)}}}")
    t0 = time.time()
    secrets()
    os.environ["PYTHONPATH"] = f"{ROOT / 'src'}:{ROOT / 'scripts'}"
    # Kaggle "T4 x2": Coqui's Trainer refuses to start with 2 visible GPUs unless launched via
    # trainer.distribute. One T4 is enough for this fine-tune and keeps resume logic simple.
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    sh(
        f'pip -q install -e ".[{EXTRAS[stage]}]"'
        + (" speechbrain" if stage in ("align", "eval", "llm", "sweep") else "")
    )
    data_dir()
    if stage == "data":
        sh("python scripts/download.py")
        sh("python scripts/clean.py --set clean.workers=4")
        sh("cat data/manifests/clean_report.json")
        sh("python scripts/data_hub.py push")
        return
    sh("python scripts/data_hub.py pull")
    if stage == "align":
        if (ROOT / "data/manifests/aligned.jsonl").exists():
            print("aligned.jsonl already on the Hub -> skipping ASR align check")
        else:
            sh("python scripts/align_check.py --set align_check.batch_size=24")
            sh("python scripts/data_hub.py push --manifests-only")  # save GPU work before the next step
        sh("python scripts/normalize_text.py")
        sh("python scripts/prepare_train.py")
        sh("python scripts/data_hub.py push --manifests-only")
        sys.path[:0] = [str(ROOT / "scripts")]
        from hub_sync import ledger_add

        try:  # bookkeeping only: never fail the stage (and the following `&& vits`) over it
            ledger_add(
                "me/lingala-tts-checkpoints",
                "data_align",
                (time.time() - t0) / 3600,
                os.environ.get("GPU_NAME", ""),
            )
        except Exception as e:
            print(f"ledger update failed: {e!r}")
    elif stage == "vits":
        sh("python scripts/train_vits.py")
    elif stage == "eval":
        sh("python scripts/train_vits.py")  # budget exhausted -> just pulls the final checkpoint
        sh("python scripts/export.py --out exports/vits_5b")
        sh("python scripts/export.py --base --out exports/baseline_openbible")
        sh("python scripts/evaluate.py --systems baseline_openbible vits_5b")
        sh("python scripts/evaluate.py --all-sentences --systems baseline_openbible vits_5b")
        sh("python scripts/make_mos_sheet.py")
        sh(
            'python -c "from hub_sync import resolve_repo; from huggingface_hub import HfApi; import os; '
            "a=HfApi(token=os.environ['HF_TOKEN']); r=resolve_repo('me/lingala-tts-checkpoints'); "
            "a.upload_folder(repo_id=r, folder_path='exports', path_in_repo='exports'); "
            "a.upload_folder(repo_id=r, folder_path='eval', path_in_repo='eval')\""
        )
    elif stage == "sweep":
        sh("python scripts/ckpt_sweep.py --n 8")
    elif stage == "llm":
        # peft's LoRA dispatch imports torchao when present; Kaggle ships 0.10, peft needs >0.16 -> merge crashed
        sh("pip -q uninstall -y torchao || true")
        sh("python scripts/train_llm.py")  # budget exhausted -> pulls the last checkpoint and merges
        up = (
            'python -c "from hub_sync import resolve_repo; from huggingface_hub import HfApi; import os; '
            "a=HfApi(token=os.environ['HF_TOKEN']); r=resolve_repo('me/lingala-tts-checkpoints'); "
            "a.upload_folder(repo_id=r, folder_path='{src}', path_in_repo='{dst}')\""
        )
        # upload the merged model FIRST: v21's eval crashed and the merged weights were lost with it
        steps = [
            up.format(src="runs/llm_5c/merged", dst="exports/llm_5c"),
            "python scripts/evaluate.py --systems llm_5c",
            # separate path: don't overwrite the baseline/5b metrics.json already on the Hub
            up.format(src="eval/results", dst="eval/results_llm_5c"),
            "rm -rf eval/results && python scripts/evaluate.py --systems mms_lin && "
            + up.format(src="eval/results", dst="eval/results_mms"),
            # 5b export with the 'durations' output (word mode)
            'python -c "from hub_sync import resolve_repo; from huggingface_hub import HfApi, snapshot_download; '
            "import os, sys; sys.path.insert(0, 'scripts'); from export import add_durations_output; "
            "r=resolve_repo('me/lingala-tts-checkpoints'); t=os.environ['HF_TOKEN']; "
            "snapshot_download(r, allow_patterns=['exports/vits_5b/*'], local_dir='hubx', token=t); "
            "[add_durations_output(f'hubx/exports/vits_5b/{f}') for f in ('model.onnx', 'model.int8.onnx')]; "
            "HfApi(token=t).upload_folder(repo_id=r, folder_path='hubx/exports/vits_5b', path_in_repo='exports/vits_5b')\"",
        ]
        failed = []
        for cmd in steps:  # each step independent: one failure must not lose the others' results
            try:
                sh(cmd)
            except subprocess.CalledProcessError as e:
                failed.append(cmd[:60])
                print(f"step failed (continuing): {e}")
        if failed:
            print("FAILED STEPS:", failed)


if __name__ == "__main__":
    main()
