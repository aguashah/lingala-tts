"""Step 5b - fine-tune Coqui `tts_models/lin/openbible/vits` (CC-BY-SA-4.0) on the mix.

Resumable: pulls runs/vits_5b from the private HF repo if present, pushes the newest
checkpoint every 30 min, stops cleanly before the Kaggle session limit or when the
GPU-hour budget (train_vits.max_gpu_hours, tracked in gpu_hours.json) is used up.

    python scripts/train_vits.py                    # Kaggle / Colab (GPU)
    python scripts/train_vits.py --smoke --max-steps 20 --no-hub   # local CPU smoke test
"""

from __future__ import annotations

import os
import time
import zipfile
from pathlib import Path

from lingala_tts.config import base_parser, load_config

STAGE = "vits_5b"  # overridden by train_vits.stage in config.yaml
TEST_SENTENCES = [
    ["mbote, ozali malamu?"],
    ["ntalo ya mampa ezali boni lelo na zando?"],
    ["kende liboso, sima baluka na loboko ya mobali."],
    ["tata na ngai azali kosala na biro mokolo nyonso."],
]


def fetch_base(url: str, dest: Path) -> tuple[Path, Path]:
    """Download + unzip the Coqui openbible checkpoint (GitHub release asset)."""
    dest.mkdir(parents=True, exist_ok=True)
    ckpt = next(dest.rglob("model_file.pth"), None)
    if ckpt is None:
        import requests

        zpath = dest / "base.zip"
        with requests.get(url, stream=True, timeout=120) as r:
            r.raise_for_status()
            with open(zpath, "wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
        with zipfile.ZipFile(zpath) as z:
            z.extractall(dest)
        zpath.unlink()
        ckpt = next(dest.rglob("model_file.pth"))
    return ckpt, ckpt.parent / "config.json"


def lala_formatter(root_path, meta_file, **kwargs):
    items = []
    with open(os.path.join(root_path, meta_file), encoding="utf-8") as f:
        for line in f:
            path, _, rest = line.rstrip("\n").partition("|")
            text, _, speaker = rest.partition("|")
            if path and text:
                items.append(
                    {
                        "text": text,
                        "audio_file": path,
                        "speaker_name": speaker or "lala",
                        "root_path": root_path,
                        "audio_unique_name": Path(path).stem,
                    }
                )
    return items


def base_load_probe(model) -> dict:
    """Snapshot one weight-normed decoder tensor + a quick synthesis RMS (catches a partial load)."""
    import torch

    k = next(n for n in model.state_dict() if n.startswith("waveform_decoder") and "original1" in n)
    model.eval()
    ids = model.tokenizer.text_to_ids("mbote, ozali malamu?")
    aux = {"speaker_ids": torch.tensor([0])} if getattr(model, "num_speakers", 0) > 1 else {}
    with torch.no_grad():
        y = model.inference(torch.tensor([ids]), aux_input=aux)["model_outputs"].detach().cpu().numpy()
    model.train()
    return {
        "key": k,
        "value": model.state_dict()[k].detach().cpu().clone(),
        "rms": float((y**2).mean() ** 0.5),
    }


def subset_csv(man: Path, part: str, domains: list[str] | None, speakers: bool = False) -> str:
    """Write a Coqui csv ('abs_path|text[|speaker]') from <part>.jsonl, optionally keeping only `domains`."""
    from lingala_tts.manifest import read_manifest

    name = f"{part}_{'_'.join(domains or ['all'])}{'_spk' if speakers else ''}.csv"
    rows = [r for r in read_manifest(man / f"{part}.jsonl") if not domains or r["domain"] in domains]
    with open(man / name, "w", encoding="utf-8") as f:
        for r in rows:
            spk = f"|{r['speaker']}" if speakers else ""
            f.write(f"{Path(r['audio']).resolve()}|{r['text_norm']}{spk}\n")
    print(f"[5b] {part}: {len(rows)} utts (domains {domains or 'all'}) -> {name}")
    return name


def speaker_list(man: Path, bible_speaker: str) -> list[str]:
    """All speakers in train+val, the Bible (base) voice first so it gets speaker id 0."""
    from lingala_tts.manifest import read_manifest

    spk = {r["speaker"] for part in ("train", "val") for r in read_manifest(man / f"{part}.jsonl")}
    return [bible_speaker] + sorted(spk - {bible_speaker})


def load_base_into_multispeaker(model, ckpt: Path) -> list[str]:
    """Load single-speaker base weights into a speaker-conditioned VITS so that, for any speaker,
    step 0 reproduces the base exactly: emb_g stays random, every *new* conditioning layer is
    zero-initialised (weights/biases; for weight-norm layers the magnitude `original0`), so g has
    no effect until training learns it - and gradients still flow (emb_g != 0)."""
    import torch

    state = torch.load(str(ckpt), map_location="cpu", weights_only=False)["model"]
    res = model.load_state_dict(state, strict=False)
    if res.unexpected_keys:
        raise SystemExit(f"[5b] unexpected keys loading base: {res.unexpected_keys[:5]}")
    sd = model.state_dict()
    zeroed = []
    with torch.no_grad():
        for k in res.missing_keys:
            if k.startswith("emb_g") or k.endswith("original1"):
                continue
            sd[k].zero_()
            zeroed.append(k)
    print(f"[5b] base -> multi-speaker: {len(res.missing_keys)} new tensors, {len(zeroed)} zero-initialised")
    return zeroed


def build_config(base_cfg: Path, cfg: dict, out: Path, smoke: bool):
    from TTS.config.shared_configs import BaseDatasetConfig
    from TTS.tts.configs.vits_config import VitsConfig

    tv = cfg["train_vits"]
    c = VitsConfig()
    c.load_json(str(base_cfg))
    # Coqui requires audio paths under the dataset root -> root = data/, csvs in data/manifests/
    root = Path(cfg["paths"]["data"]).resolve()
    man = Path(cfg["paths"]["manifests"]).resolve()
    rel = man.relative_to(root)
    train_csv, val_csv = "train.csv", "val.csv"
    multi = bool(tv.get("speaker_conditioning"))
    if tv.get("domains") or multi:  # subset of the prepared mix and/or a speaker column
        train_csv, val_csv = (subset_csv(man, part, tv.get("domains"), multi) for part in ("train", "val"))
    if multi:
        # Runs 1-3: single-speaker VITS + 25% audio from 40 other speakers -> averaged voice within 500 steps.
        # Run 4 (Bible-only) kept the voice. So condition on speaker; synthesize with id 0 (Bible voice).
        c.speakers = speaker_list(man, tv.get("bible_speaker", "bibletts_lin"))
        c.use_speaker_embedding = True
        c.model_args.use_speaker_embedding = True
        c.model_args.num_speakers = len(c.speakers)
        c.num_speakers = len(c.speakers)
    c.datasets = [
        BaseDatasetConfig(
            formatter="ljspeech",
            path=str(root),
            meta_file_train=str(rel / train_csv),
            meta_file_val=str(rel / val_csv),
            language="ln",
        )
    ]
    c.output_path = str(out)
    c.run_name = STAGE
    c.batch_size = 2 if smoke else tv["batch_size"]
    c.eval_batch_size = 2 if smoke else tv["eval_batch_size"]
    c.num_loader_workers = 0 if smoke else tv["num_loader_workers"]
    c.num_eval_loader_workers = 0 if smoke else 1
    c.epochs = tv["epochs"]
    c.lr_gen = tv["lr_gen"]
    c.lr_disc = tv["lr_disc"]
    c.mixed_precision = (not smoke) and tv["mixed_precision"]
    c.save_step = 10 if smoke else tv["save_step"]
    c.save_n_checkpoints = 2
    c.save_on_interrupt = False  # we save + push ourselves before stopping
    c.print_step = 5 if smoke else 50
    c.run_eval = not smoke
    c.test_delay_epochs = 0 if smoke else 1
    c.test_sentences = TEST_SENTENCES
    c.min_audio_len = int(cfg["clean"]["min_sec"] * 22050)
    c.max_audio_len = int(cfg["clean"]["max_sec"] * 22050)
    c.max_text_len = 400
    c.text_cleaner = "multilingual_cleaners"  # NFC + lowercase only; lingala_text did the rest
    c.dashboard_logger = "tensorboard"
    return c


def main() -> None:
    p = base_parser(__doc__)
    p.add_argument("--smoke", action="store_true", help="CPU, tiny batches, no eval")
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--no-hub", action="store_true")
    p.add_argument("--continue-path", default=None, help="resume from a local run dir (no Hub)")
    a = p.parse_args()
    cfg = load_config(a.config, a.overrides)
    tv, hub = cfg["train_vits"], cfg["hub"]
    global STAGE
    STAGE = tv.get("stage", STAGE)
    runs = Path(cfg["paths"]["runs"]).resolve()
    use_hub = not a.no_hub

    budget_h = tv["max_gpu_hours"]
    if use_hub:
        from hub_sync import ensure_repo, stage_hours

        ensure_repo(hub["checkpoint_repo"])
        used = stage_hours(hub["checkpoint_repo"], STAGE)
        print(f"[5b] GPU budget: {used:.2f}/{budget_h} h used")
        if used >= budget_h:
            from hub_sync import pull_run

            pull_run(hub["checkpoint_repo"], STAGE, runs / "_hub")  # so export/eval can run
            print("[5b] budget exhausted - pulled the final checkpoint, nothing to train")
            return
        budget_h -= used
    session_limit_s = min(tv["session_max_hours"], budget_h) * 3600

    import torch
    from trainer import Trainer, TrainerArgs
    from TTS.tts.datasets import load_tts_samples
    from TTS.tts.models.vits import Vits

    run_dir = Path(a.continue_path) if a.continue_path else None
    if use_hub and run_dir is None:
        from hub_sync import pull_run

        run_dir = pull_run(hub["checkpoint_repo"], STAGE, runs / "_hub")
    args = TrainerArgs()
    if run_dir is not None and (run_dir / "config.json").exists():
        print(f"[5b] resuming from hub checkpoint in {run_dir}")
        args.continue_path = str(run_dir)
        from TTS.tts.configs.vits_config import VitsConfig

        config = VitsConfig()
        config.load_json(str(run_dir / "config.json"))
        out_dir = run_dir
    else:
        ckpt, base_cfg = fetch_base(tv["base_url"], runs / "base_openbible")
        config = build_config(base_cfg, cfg, runs, a.smoke)
        out_dir = runs

    train, val = load_tts_samples(config, eval_split=True, formatter=lala_formatter)  # coqui-tts>=0.28 API
    model = Vits.init_from_config(config)  # builds audio processor + tokenizer from config
    probe = None
    if not args.continue_path:
        # Do NOT use TrainerArgs.restore_path for the base: the 2022 openbible checkpoint stores
        # weight-norm layers as weight_g/weight_v, and the Trainer's restore silently fell back to a
        # *partial* load (all 354 weight-normed layers - decoder, flow, posterior encoder -
        # left random). That ruined the first 5b run. Vits.load_checkpoint maps the legacy keys.
        if getattr(config.model_args, "use_speaker_embedding", False):
            load_base_into_multispeaker(model, ckpt)
        else:
            model.load_checkpoint(config, str(ckpt), strict=True)
        model.train()
        probe = base_load_probe(model)
        print(f"[5b] base weights loaded; probe rms={probe['rms']:.3f}")
        if probe["rms"] < 0.02:
            raise SystemExit("[5b] base model produced near-silence after loading - refusing to train")

    t0 = time.time()
    pusher = None

    def on_step_end(trainer):
        steps = trainer.total_steps_done
        over_time = time.time() - t0 > session_limit_s
        over_steps = a.max_steps is not None and steps >= a.max_steps
        if over_time or over_steps:
            print(f"[5b] stopping at step {steps} ({'time' if over_time else 'max-steps'})", flush=True)
            trainer.save_checkpoint()
            if pusher:
                pusher.stop()
            _ledger()
            raise KeyboardInterrupt

    def _ledger():
        if use_hub and not a.smoke:
            from hub_sync import ledger_add

            ledger_add(
                hub["checkpoint_repo"], STAGE, (time.time() - t0) / 3600, gpu=os.environ.get("GPU_NAME", "")
            )

    trainer = Trainer(
        args,
        config,
        str(out_dir),
        model=model,
        train_samples=train,
        eval_samples=val,
        callbacks={"on_train_step_end": on_step_end},
    )
    if probe is not None:  # the Trainer must not re-initialise or partially reload the weights
        k = probe["key"]
        if not torch.equal(trainer.model.state_dict()[k].detach().cpu(), probe["value"]):
            raise SystemExit(f"[5b] weights changed between load and Trainer init ({k})")
    if use_hub:
        from hub_sync import HubPusher

        pusher = HubPusher(
            hub["checkpoint_repo"], Path(trainer.output_path), STAGE, hub["push_every_minutes"]
        ).start()
    trainer.fit()  # exits the process itself on stop (Coqui calls os._exit)
    if pusher:
        pusher.stop()
    _ledger()


if __name__ == "__main__":
    main()
