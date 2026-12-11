# Running the training on Kaggle (free) — and resuming

Budget: Kaggle gives ~30 GPU h/week (T4 or P100). This plan needs **~30 GPU h in total, spread over two weeks**:

| Week | Notebook | Accelerator | GPU h |
|---|---|---|---|
| 1 | `00_data_prep_cpu` | **None (CPU)** | 0 |
| 1 | `01_align_check_gpu` | T4 | ~1–1.5 |
| 1 (+2) | `5b_vits_finetune_kaggle` | T4 | ≤ 20 (budget enforced) |
| 2 | `5c_qwen3tts_lora_kaggle` | T4 | ≤ 8 (budget enforced) |

All GPU time is logged to `gpu_hours.json` in the private HF repo `<your HF user>/lingala-tts-checkpoints` (`me/` in config.yaml = the account that owns `HF_TOKEN`). The training scripts read it and stop when the stage budget is used up.

## One-time setup (≈10 min)

1. **Hugging Face**: make a token with *write* access (huggingface.co → Settings → Access Tokens). Open https://huggingface.co/datasets/DigitalUmuganda/Afrivoice and accept the gate (auto-approved) with the same account.
2. **Code** (pick one):
   - **No GitHub needed:** on Kaggle, *Datasets → New Dataset*, upload `lingala-tts.bundle`, name it `lingala-tts-code`, keep it private. Then in each notebook use *Add Input* to attach it. To update the code later, upload a new bundle as a new dataset version.
   - **Or** GitHub: a fine-grained token with *read* access to `SlicingReaper/lingala-tts`, saved as the Kaggle secret `GITHUB_TOKEN`.
3. **Kaggle**: phone-verify the account (needed for GPU + internet). For each notebook: *File → Import notebook* → upload the `.ipynb` from `notebooks/`. Then *Add-ons → Secrets*: add `HF_TOKEN` and switch it on for that notebook. *Settings*: Internet **on**, Accelerator as in the table.

## Running

Open the notebook and click **Run all**. That's it. Every notebook is idempotent:

- `00` downloads → cleans → pushes processed data (FLAC + manifests) to the private dataset `me/lingala-tts-data`. If the session dies, re-run: downloads resume over HTTP, and finished sources are skipped.
- `01` pulls the data, runs the ASR CER filter, normalizes text, builds the 75/25 mix and pushes it back. Download `review/borderline.csv` at the end for native review.
- `5b` / `5c` pull data plus the newest checkpoint, train, and push a checkpoint **every 30 minutes**. They stop on their own before Kaggle's 12 h limit.

## Resuming after a dropped session

Do nothing special: start a new session and **Run all** again.

- 5b: `train_vits.py` finds `vits_5b/` in the HF repo and continues from the newest `checkpoint_N.pth`, keeping optimizer state and step counter (Coqui `continue_path`).
- 5c: `train_llm.py` finds `llm_5c/checkpoint-step-N/` (LoRA adapter + optimizer + GradScaler + step) and continues.
- At most ~30 min of training is lost. To lose even less, lower `hub.push_every_minutes` in `config.yaml` (and `train_vits.save_step`).

Check progress any time: open the HF repo → *Files* → `gpu_hours.json` (hours per stage) and the newest checkpoint name (step count).

## When it's done

- 5b prints `budget exhausted` on the next run. Then it pulls the final checkpoint so the export + eval cells work. Those cells write `exports/vits_5b/` (ONNX) and `eval_results/` to the HF repo.
- Build the blind sheet locally or in the notebook: `python scripts/make_mos_sheet.py`. Zip `eval/mos/audio/` and send it with `eval/mos_sheet.csv` to native raters. **Keep `eval/mos_key.csv` to yourself.**
- Score the returned sheets: `python scripts/make_mos_sheet.py --score rater1.csv rater2.csv ...`.

## Colab (backup)

The same notebooks run on Colab free: the setup cell falls back to `google.colab.userdata` for the two secrets (add them under the key icon), and `WORK=/content`. Colab disconnects more aggressively, and that's exactly what the 30-min Hub checkpoints are for.

## Knobs (config.yaml)

| Key | Default | Why you'd change it |
|---|---|---|
| `train_vits.max_gpu_hours` | 20 | total 5b budget |
| `train_vits.batch_size` | 24 | lower if T4 runs out of memory with long clips |
| `train_vits.lr_gen` / `lr_disc` | 5e-5 | fine-tuning LR (base was trained at 2e-4) |
| `mix.conversational_fraction` | 0.25 | 0.20–0.30: more = less "Bible cadence", more risk of voice drift |
| `train_llm.max_gpu_hours` | 8 | 5c budget |
| `hub.push_every_minutes` | 30 | checkpoint push interval |

## Shortest path: one bootstrap cell

Instead of importing the notebooks, any blank Kaggle notebook works. Attach the `lingala-tts.bundle` dataset, add the `HF_TOKEN` secret, then run:

```python
import glob, os, subprocess
b = sorted(glob.glob("/kaggle/input/**/lingala-tts.bundle", recursive=True))[-1]
subprocess.run(["git", "clone", "-q", "-b", "main", b, "/kaggle/working/lingala-tts"])
os.chdir("/kaggle/working/lingala-tts")
!python scripts/kaggle_run.py data   # then: align (GPU) -> vits (GPU, repeat until budget) -> eval -> llm
```
