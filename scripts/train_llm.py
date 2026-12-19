"""Step 5c - LoRA fine-tune Qwen3-TTS-12Hz-0.6B-Base (Apache-2.0) on the 5b training mix.

Run only after 5b works. Adapted from QwenLM/Qwen3-TTS finetuning/sft_12hz.py (Apache-2.0),
with these changes for a free 16 GB T4:
  * fp16 + SDPA attention (T4 has no bf16 / FlashAttention-2)
  * LoRA on the talker (optionally 4-bit base via Unsloth, else PEFT + bitsandbytes, else fp16)
  * Lingala text embeddings trainable (Lingala is not among the base model's languages)
  * time-based checkpoints (adapter + optimizer + step) pushed to the private HF repo
    every 30 min; automatic resume; GPU-hour budget from gpu_hours.json

    python scripts/train_llm.py --prepare-only     # resample to 24 kHz + build JSONL (CPU ok)
    python scripts/train_llm.py                    # Kaggle T4
    python scripts/train_llm.py --merge-only       # merge newest adapter -> runs/llm_5c/merged
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import time
from pathlib import Path

import numpy as np

from lingala_tts.config import base_parser, load_config
from lingala_tts.manifest import read_manifest

STAGE = "llm_5c"  # local run dir name; the Hub/ledger name comes from train_llm.stage (default STAGE)
SPK_ID = 3000  # free codec-embedding slot used by the official custom-voice recipe


# ----------------------------------------------------------------------------- data
def prepare(cfg: dict, work: Path) -> tuple[Path, Path]:
    import librosa
    import soundfile as sf

    man = Path(cfg["paths"]["manifests"])
    rows = list(read_manifest(man / "train.jsonl"))
    wav_dir = work / "wav24k"
    wav_dir.mkdir(parents=True, exist_ok=True)

    # Per-speaker reference clips: each utterance is conditioned on a clip of *its own* speaker, so the
    # other speakers' audio teaches content/prosody without being averaged into the target voice (the
    # VITS runs showed that mixing speakers under one identity destroys the voice). The saved custom
    # voice uses the Bible speaker's embedding (see bible_ref.json / train()).
    def pick_ref(rs):
        good = sorted((r for r in rs if 3 <= r["duration"] <= 10), key=lambda r: -r["duration"])
        return (good or sorted(rs, key=lambda r: -r["duration"]))[0]

    by_spk: dict[str, list] = {}
    for r in rows:
        by_spk.setdefault(r["speaker"], []).append(r)
    refs = {spk: pick_ref(rs) for spk, rs in by_spk.items()}
    bible_rows = [r for r in rows if r["domain"] == "bible"] or rows
    ref_src = refs[bible_rows[0]["speaker"]]
    # The vendored collate torch.cat()s ref mels along the batch dim, so every reference clip must have
    # the same length: write each speaker's reference as exactly REF_SEC seconds (crop / zero-pad).
    ref_n = int(REF_SEC * 24000)
    ref_path = {}
    for spk, r in refs.items():
        dst = wav_dir / f"ref_{re.sub(r'[^A-Za-z0-9_-]', '_', spk)}.wav"
        if not dst.exists():
            y, _ = librosa.load(r["audio"], sr=24000, mono=True)
            y = y[:ref_n] if len(y) >= ref_n else np.pad(y, (0, ref_n - len(y)))
            sf.write(dst, y, 24000)
        ref_path[spk] = str(dst)
    out_rows = []
    for r in rows:
        dst = wav_dir / f"{r['id']}.wav"
        if not dst.exists():
            y, _ = librosa.load(r["audio"], sr=24000, mono=True)
            sf.write(dst, y, 24000)
        out_rows.append(
            {
                "audio": str(dst),
                "text": r["text_norm"],
                "ref_audio": ref_path[r["speaker"]],
                "language": "Auto",
                "id": r["id"],
            }
        )
    raw_jsonl = work / "train_raw.jsonl"
    raw_jsonl.write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in out_rows) + "\n", encoding="utf-8"
    )
    (work / "bible_ref.json").write_text(json.dumps({"ref_audio": ref_path[ref_src["speaker"]]}))
    print(
        f"[5c] prepared {len(out_rows)} clips at 24 kHz, {len(refs)} speaker refs, voice ref={ref_src['id']}"
    )
    return raw_jsonl, work / "train_with_codes.jsonl"


REF_SEC = 4.0  # fixed reference-clip length (see prepare)


def encode_codes(cfg: dict, raw_jsonl: Path, out_jsonl: Path, device: str) -> None:
    if out_jsonl.exists():
        return
    from qwen_tts import Qwen3TTSTokenizer

    tok = Qwen3TTSTokenizer.from_pretrained(cfg["train_llm"]["tokenizer_model"], device_map=device)
    lines = [json.loads(x) for x in raw_jsonl.read_text(encoding="utf-8").splitlines() if x.strip()]
    with open(out_jsonl, "w", encoding="utf-8") as f:
        for i in range(0, len(lines), 32):
            batch = lines[i : i + 32]
            enc = tok.encode([b["audio"] for b in batch])
            for code, b in zip(enc.audio_codes, batch, strict=True):
                b["audio_codes"] = code.cpu().tolist()
                f.write(json.dumps(b, ensure_ascii=False) + "\n")
    print(f"[5c] encoded audio codes -> {out_jsonl}")


# ----------------------------------------------------------------------------- model
def load_model(tl: dict):
    import torch
    from qwen_tts.inference.qwen3_tts_model import Qwen3TTSModel

    dt = torch.float32 if tl.get("precision", "fp32") == "fp32" else torch.float16
    kw = dict(torch_dtype=dt, attn_implementation="sdpa")
    tts, how = None, str(dt).split(".")[-1]
    if tl["load_in_4bit"]:
        if tl["use_unsloth"]:
            try:
                import unsloth  # noqa: F401  (patches transformers / peft when importable)

                how = "unsloth-patched "
            except Exception as e:
                print(
                    f"[5c] Unsloth unavailable for qwen3_tts ({type(e).__name__}); using PEFT + bitsandbytes"
                )
                how = ""
        try:
            from transformers import BitsAndBytesConfig

            q = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=dt,
                llm_int8_skip_modules=["speaker_encoder", "code_predictor", "codec_head"],
            )
            tts = Qwen3TTSModel.from_pretrained(
                tl["base_model"], quantization_config=q, device_map="cuda:0", **kw
            )
            how += "4bit-nf4"
        except Exception as e:
            print(f"[5c] 4-bit load failed ({e}); falling back to fp16 (0.6B fits a T4 anyway)")
            tts = None
    if tts is None:
        tts = Qwen3TTSModel.from_pretrained(tl["base_model"], device_map="cuda:0", **kw)
        how = str(dt).split(".")[-1]
    print(f"[5c] base loaded as {how}")
    return tts


def add_lora(model, tl: dict):
    import torch
    from peft import LoraConfig, get_peft_model

    modules_to_save = ["text_embedding"] if tl["train_text_embeddings"] else None
    lc = LoraConfig(
        r=tl["lora_r"],
        lora_alpha=tl["lora_alpha"],
        lora_dropout=tl["lora_dropout"],
        target_modules=r".*talker\.model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)",
        modules_to_save=modules_to_save,
        bias="none",
    )
    pm = get_peft_model(model, lc)
    # Trainable weights must be fp32 for torch.amp.GradScaler ("Attempting to unscale FP16 gradients"):
    # the base was loaded in fp16 / 4-bit, so the LoRA adapters and the saved text_embedding copy came out fp16.
    # Matmuls still run in fp16 under autocast; only the master weights/optimizer state are fp32.
    for p in pm.parameters():
        if p.requires_grad and p.dtype != torch.float32:
            p.data = p.data.float()
    pm.print_trainable_parameters()
    return pm


# ----------------------------------------------------------------------------- loss
def compute_loss(m, b: dict, dtype):
    """One SFT step's loss, as in QwenLM finetuning/sft_12hz.py (plus text_projection, see below).

    m: the Qwen3TTSForConditionalGeneration module (PEFT-wrapped modules are fine).
    Returns (loss, speaker_embedding).
    """
    se = m.speaker_encoder(b["ref_mels"].to(dtype)).detach()
    ids_t, ids_c = b["input_ids"][:, :, 0], b["input_ids"][:, :, 1]
    # text_projection maps text_hidden_size -> hidden_size (2048 -> 1024 on the 0.6B model), as at inference
    # (modeling_qwen3_tts: talker.text_projection(talker.get_text_embeddings()(ids))). Upstream sft_12hz.py
    # skips it, which only works when both sizes are equal (1.7B).
    emb = m.talker.text_projection(m.talker.model.text_embedding(ids_t)) * b["text_embedding_mask"]
    cemb = m.talker.model.codec_embedding(ids_c) * b["codec_embedding_mask"]
    cemb[:, 6, :] = se
    x = emb + cemb
    for k in range(1, 16):
        e = m.talker.code_predictor.get_input_embeddings()[k - 1](b["codec_ids"][:, :, k])
        x = x + e * b["codec_mask"].unsqueeze(-1)
    out = m.talker(
        inputs_embeds=x[:, :-1, :],
        attention_mask=b["attention_mask"][:, :-1],
        labels=b["codec_0_labels"][:, 1:],
        output_hidden_states=True,
    )
    hs = out.hidden_states[0][-1][b["codec_mask"][:, :-1]]
    _, sub_loss = m.talker.forward_sub_talker_finetune(b["codec_ids"][b["codec_mask"]], hs)
    return out.loss + 0.3 * sub_loss, se


# ----------------------------------------------------------------------------- train
def train(cfg: dict, codes_jsonl: Path, run_dir: Path, use_hub: bool, budget_h: float) -> None:
    import sys

    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoConfig

    sys.path.insert(0, str(Path(__file__).parent / "third_party"))
    from qwen3_tts_dataset import TTSDataset  # vendored from QwenLM/Qwen3-TTS (Apache-2.0)

    tl, hub = cfg["train_llm"], cfg["hub"]
    tts = load_model(tl)
    config = AutoConfig.from_pretrained(tl["base_model"])
    data = [json.loads(x) for x in codes_jsonl.read_text(encoding="utf-8").splitlines() if x.strip()]
    ds = TTSDataset(data, tts.processor, config)
    dl = DataLoader(ds, batch_size=tl["batch_size"], shuffle=True, collate_fn=ds.collate_fn, num_workers=2)

    base = tts.model
    model = add_lora(base, tl)
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=tl["lr"], weight_decay=0.01
    )
    # Run 1 (fp16 autocast on a T4) was NaN from the very first step and burned its whole 3.5 h budget:
    # Qwen3-TTS is a bf16 model and overflows in fp16; T4 has no bf16. Default is now fp32 compute.
    fp16 = tl.get("precision", "fp32") == "fp16"
    adt = torch.float16 if fp16 else torch.float32
    amp = (lambda: torch.autocast("cuda", dtype=torch.float16)) if fp16 else contextlib.nullcontext
    scaler = torch.amp.GradScaler("cuda", enabled=fp16)
    step, epoch, spk_emb = 0, 0, None

    ck = latest_local(run_dir)
    if ck is not None:
        state = torch.load(ck / "trainer_state.pt", map_location="cpu")
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file

        set_peft_model_state_dict(model, load_file(str(ck / "adapter_model.safetensors")))
        opt.load_state_dict(state["optimizer"])
        if fp16 and state.get("scaler"):  # a disabled (fp32) scaler saves an empty state: nothing to load
            scaler.load_state_dict(state["scaler"])
        step, epoch, spk_emb = state["step"], state["epoch"], state.get("spk_emb")
        print(f"[5c] resumed from {ck.name} (step {step}, epoch {epoch})")

    pusher = None
    if use_hub:
        from hub_sync import HubPusher

        pusher = HubPusher(
            hub["checkpoint_repo"], run_dir, tl.get("stage", STAGE), hub["push_every_minutes"]
        ).start()
    t0 = last_save = time.time()
    limit_s = min(tl["session_max_hours"], budget_h) * 3600
    save_every_s = hub["push_every_minutes"] * 60 * 0.9  # save just before each push
    accum = tl["grad_accum"]
    dev = next(model.parameters()).device
    m = model.base_model.model  # the Qwen3-TTS module under PEFT
    model.train()

    def save():
        nonlocal last_save
        d = run_dir / f"checkpoint-step-{step}"
        model.save_pretrained(str(d))
        torch.save(
            {
                "optimizer": opt.state_dict(),
                "scaler": scaler.state_dict(),
                "step": step,
                "epoch": epoch,
                "spk_emb": spk_emb,
            },
            d / "trainer_state.pt",
        )
        for old in run_dir.glob("checkpoint-step-*"):
            if old != d:
                shutil.rmtree(old, ignore_errors=True)
        last_save = time.time()
        print(f"[5c] saved {d.name}", flush=True)

    if spk_emb is None:  # the voice we ship = the Bible speaker's embedding
        ref = json.loads((codes_jsonl.parent / "bible_ref.json").read_text())["ref_audio"]
        wav, sr = ds._load_audio_to_np(ref)
        mel = ds.extract_mels(audio=wav, sr=sr).to(dev)
        with torch.no_grad(), amp():
            spk_emb = m.speaker_encoder(mel.to(adt))[0].float().cpu()
        if not torch.isfinite(spk_emb).all():
            raise SystemExit("[5c] voice embedding is not finite - refusing to train")
        print(f"[5c] voice embedding from {Path(ref).name} ({adt})")

    bad = 0
    done = False
    while not done:
        for i, b in enumerate(dl):
            with amp():
                b = {k: v.to(dev) for k, v in b.items()}
                loss, se = compute_loss(m, b, adt)
                if spk_emb is None:
                    spk_emb = se[0].float().cpu()
                loss = loss / accum
            if not torch.isfinite(loss):  # never burn the budget on NaNs again
                bad += 1
                opt.zero_grad(set_to_none=True)
                if bad >= tl.get("max_nonfinite", 20):
                    raise SystemExit(
                        f"[5c] {bad} non-finite losses (step {step}) - stopping to save GPU time"
                    )
                continue
            bad = 0
            scaler.scale(loss).backward()
            if (i + 1) % accum == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                step += 1
                if step % 10 == 0:
                    print(f"[5c] epoch {epoch} step {step} loss {loss.item() * accum:.4f}", flush=True)
                if time.time() - last_save > save_every_s:
                    save()
                if time.time() - t0 > limit_s:
                    done = True
                    break
        else:
            epoch += 1
    save()
    if pusher:
        pusher.stop()
    if use_hub:
        from hub_sync import ledger_add

        ledger_add(
            hub["checkpoint_repo"],
            tl.get("stage", STAGE),
            (time.time() - t0) / 3600,
            gpu=os.environ.get("GPU_NAME", ""),
        )


def latest_local(run_dir: Path) -> Path | None:
    cks = sorted(run_dir.glob("checkpoint-step-*"), key=lambda p: int(p.name.rsplit("-", 1)[1]))
    return cks[-1] if cks else None


def merge(cfg: dict, run_dir: Path) -> Path:
    """Merge the newest adapter into the base and save in the official custom-voice layout."""
    import torch
    from huggingface_hub import snapshot_download
    from peft import PeftModel
    from qwen_tts.inference.qwen3_tts_model import Qwen3TTSModel
    from safetensors.torch import save_file

    tl = cfg["train_llm"]
    ck = latest_local(run_dir)
    assert ck is not None, "no checkpoint to merge"
    base_dir = Path(snapshot_download(tl["base_model"]))
    tts = Qwen3TTSModel.from_pretrained(str(base_dir), torch_dtype=torch.float32, attn_implementation="sdpa")
    merged = PeftModel.from_pretrained(tts.model, str(ck)).merge_and_unload()
    out = run_dir / "merged"
    shutil.copytree(base_dir, out, dirs_exist_ok=True)
    conf = json.loads((base_dir / "config.json").read_text())
    conf["tts_model_type"] = "custom_voice"
    conf.setdefault("talker_config", {})["spk_id"] = {tl["speaker_name"]: SPK_ID}
    conf["talker_config"]["spk_is_dialect"] = {tl["speaker_name"]: False}
    (out / "config.json").write_text(json.dumps(conf, indent=2, ensure_ascii=False))
    sd = {k: v.detach().cpu() for k, v in merged.state_dict().items() if not k.startswith("speaker_encoder")}
    spk = torch.load(ck / "trainer_state.pt", map_location="cpu")["spk_emb"]
    w = sd["talker.model.codec_embedding.weight"]
    w[SPK_ID] = spk.to(w.dtype)
    save_file(sd, str(out / "model.safetensors"))
    print(f"[5c] merged -> {out} (speaker '{tl['speaker_name']}')")
    return out


def main() -> None:
    p = base_parser(__doc__)
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--merge-only", action="store_true")
    p.add_argument("--no-hub", action="store_true")
    a = p.parse_args()
    cfg = load_config(a.config, a.overrides)
    tl, hub = cfg["train_llm"], cfg["hub"]
    runs = Path(cfg["paths"]["runs"]).resolve()
    work = Path(cfg["paths"]["data"]).resolve() / "llm"
    run_dir = runs / STAGE
    run_dir.mkdir(parents=True, exist_ok=True)
    use_hub = not a.no_hub

    if a.merge_only:
        merge(cfg, run_dir)
        return
    if a.prepare_only:
        prepare(cfg, work)
        return

    budget = tl["max_gpu_hours"]
    if use_hub:
        from hub_sync import ensure_repo, pull_run, stage_hours

        ensure_repo(hub["checkpoint_repo"])
        used = stage_hours(hub["checkpoint_repo"], tl.get("stage", STAGE))
        print(f"[5c] GPU budget: {used:.2f}/{budget} h used")
        got = pull_run(hub["checkpoint_repo"], tl.get("stage", STAGE), runs / "_hub")
        if got:
            for d in got.glob("checkpoint-step-*"):
                shutil.copytree(d, run_dir / d.name, dirs_exist_ok=True)
        if used >= budget:
            print("[5c] budget exhausted - merging the latest adapter for eval")
            merge(cfg, run_dir)
            return
        budget -= used
    raw_jsonl, codes_jsonl = prepare(cfg, work)
    encode_codes(cfg, raw_jsonl, codes_jsonl, "cuda:0")
    train(cfg, codes_jsonl, run_dir, use_hub, budget)
    merge(cfg, run_dir)


if __name__ == "__main__":
    main()
