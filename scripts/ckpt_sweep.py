"""Diagnose 5b: score historical VITS checkpoints from the HF repo history.

The final 5b checkpoint scored far worse than the untouched base (ASR CER 0.71 vs 0.02,
outputs ~3x longer). Every pushed checkpoint is still in the Hub repo's git history, so
this script walks the history, picks a spread of steps, and scores each one (plus the
base) on the 50 held-out sentences with the same metrics as evaluate.py:
ASR round-trip CER, ECAPA speaker similarity to the BibleTTS voice, and duration ratio
vs the base. Results -> eval/ckpt_sweep.json (+ uploaded to the checkpoint repo).

    python scripts/ckpt_sweep.py --n 8
"""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np

from lingala_tts.config import base_parser, load_config
from lingala_tts.lingala_text import normalize, normalize_for_asr
from lingala_tts.metrics import cer, mean_ci95

STAGE = "vits_5b"  # overridden by train_vits.stage


def history(api, repo: str, stage: str = STAGE) -> list[tuple[int, str]]:
    """(step, commit_id) for every checkpoint push, oldest first, one entry per step."""
    title_re = re.compile(rf"{re.escape(stage)}: checkpoint_(\d+)\.pth")
    seen: dict[int, str] = {}
    for c in api.list_repo_commits(repo):
        m = title_re.search(c.title or "")
        if m:
            seen.setdefault(int(m.group(1)), c.commit_id)
    return sorted(seen.items())


def pick(steps: list[tuple[int, str]], n: int) -> list[tuple[int, str]]:
    if len(steps) <= n:
        return steps
    idx = np.unique(np.round(np.geomspace(1, len(steps), n)).astype(int) - 1)
    out = [steps[i] for i in idx]
    if steps[-1] not in out:
        out.append(steps[-1])
    return out


class Torchvits:
    def __init__(self, ckpt: Path, cfg_path: Path):
        import torch
        from TTS.tts.configs.vits_config import VitsConfig
        from TTS.tts.models.vits import Vits

        self.torch = torch
        c = VitsConfig()
        c.load_json(str(cfg_path))
        self.model = Vits.init_from_config(c)
        self.model.load_checkpoint(c, str(ckpt), eval=True)
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.dev)
        self.sr = c.audio.sample_rate

    def synth(self, text: str) -> np.ndarray:
        ids = self.model.tokenizer.text_to_ids(normalize(text))
        x = self.torch.tensor([ids], device=self.dev)
        aux = {"speaker_ids": self.torch.tensor([0], device=self.dev)} if self.model.num_speakers > 1 else {}
        with self.torch.no_grad():
            y = self.model.inference(x, aux_input=aux)["model_outputs"]
        return y.detach().cpu().numpy().reshape(-1).astype(np.float32)


def main() -> None:
    p = base_parser(__doc__)
    p.add_argument("--n", type=int, default=8, help="number of checkpoints to score")
    a = p.parse_args()
    cfg = load_config(a.config, a.overrides)
    global STAGE
    STAGE = cfg["train_vits"].get("stage", STAGE)
    import librosa
    from evaluate import SpeakerEncoder, load_sentences, reference_voice
    from hub_sync import resolve_repo
    from huggingface_hub import HfApi, hf_hub_download
    from train_vits import fetch_base

    from lingala_tts.asr import load_asr

    token = os.environ.get("HF_TOKEN")
    api = HfApi(token=token)
    repo = resolve_repo(cfg["hub"]["checkpoint_repo"])
    steps = history(api, repo, STAGE)
    print(f"[sweep] {len(steps)} checkpoints in history: {[s for s, _ in steps][:5]} ... {steps[-1][0]}")
    chosen = pick(steps, a.n)
    print(f"[sweep] scoring steps {[s for s, _ in chosen]}")

    ec = cfg["eval"]
    sents = load_sentences(ec["sentences"], heldout_only=True)
    asr = load_asr("hf_ctc", ec["asr_model"])
    enc = SpeakerEncoder(ec["speaker_model"])
    ref = reference_voice(cfg, enc)
    cfg_path = Path(hf_hub_download(repo, f"{STAGE}/config.json", token=token))

    def score(name, sysm):
        t0 = time.time()
        cers, sims, durs, rms = [], [], [], []
        for s in sents:
            y = sysm.synth(s["text"])
            durs.append(len(y) / sysm.sr)
            rms.append(float(np.sqrt(np.mean(y**2))) if len(y) else 0.0)
            if ref is not None and len(y) > sysm.sr // 2:
                sims.append(float(enc.embed(y, sysm.sr) @ ref))
            hyp = asr.transcribe([librosa.resample(y, orig_sr=sysm.sr, target_sr=16000)])[0]
            cers.append(cer(normalize_for_asr(s["text"]), normalize_for_asr(hyp)))
        cm, cci = mean_ci95(cers)
        sm, _ = mean_ci95(sims)
        r = {
            "cer": round(cm, 4),
            "cer_ci95": round(cci, 4),
            "speaker_sim": round(sm, 4) if sims else None,
            "mean_dur_s": round(float(np.mean(durs)), 2),
            "mean_rms": round(float(np.mean(rms)), 4),
            "secs": round(time.time() - t0, 1),
        }
        print(f"[sweep] {name}: {json.dumps(r)}", flush=True)
        return r

    out = Path("eval/ckpt_sweep.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    res = {}
    bck, bcfg = fetch_base(cfg["train_vits"]["base_url"], Path(cfg["paths"]["runs"]) / "base_openbible")
    res["base"] = score("base", Torchvits(bck, bcfg))
    for step, commit in chosen:
        tmp = Path(tempfile.mkdtemp(prefix="ck_"))
        ck = Path(
            hf_hub_download(
                repo, f"{STAGE}/checkpoint_{step}.pth", revision=commit, token=token, local_dir=str(tmp)
            )
        )
        res[str(step)] = score(f"step {step}", Torchvits(ck, cfg_path))
        out.write_text(json.dumps(res, indent=2))
        shutil.rmtree(tmp, ignore_errors=True)  # 1 GB each; keep the disk free
    out.write_text(json.dumps(res, indent=2))
    best = min((k for k in res if k != "base"), key=lambda k: res[k]["cer"])
    res["best_step"] = best
    out.write_text(json.dumps(res, indent=2))
    print(f"[sweep] best checkpoint by CER: step {best} -> {res[best]}")
    api.upload_file(path_or_fileobj=str(out), path_in_repo=f"eval/ckpt_sweep_{STAGE}.json", repo_id=repo)


if __name__ == "__main__":
    main()
