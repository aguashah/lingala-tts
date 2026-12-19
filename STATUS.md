# Status (2026-12-11)

Done
- LICENSES.md (license gate), full pipeline code, tests (51 pass), ruff clean, uv.lock
- Kaggle notebooks (00 data CPU, 01 align GPU, 5b VITS, 5c Qwen3-TTS LoRA) + KAGGLE.md
- eval/sentences.csv (500, 50 held out), docs (README, MODEL_CARD, ATTRIBUTION)
- GitHub: github.com/aguashah/lingala-tts (public). HF: junoplans/lingala-tts-data (private), checkpoints go to <token owner>/lingala-tts-checkpoints
- Base openbible VITS exported to ONNX: matches PyTorch exactly (corr 1.0), 109 MB fp32 / 37 MB int8
- Synthetic smoke data generated (400 bible-style + 160 conversational with injected junk) in data/ (workspace only)

- Smoke test passes end to end (results in README + results/); found and fixed 2 coqui-tts 0.28 API breaks in train_vits
- Resume verified locally: model + optimizer + scheduler restored from checkpoint_30, continued to step 40 (`--continue-path`)

- 5c wiring verified: tiny random Qwen3-TTS (real qwen-tts 0.1.1 code) + LoRA as in train_llm.py -> loss + backward OK (tests/test_llm_step.py, runs when the `llm` extra is installed)

- data_hub push rewritten for huggingface_hub 2.x (no upload_large_folder): hard-linked chunks of 3000 files, resumable, tested with a fake Hub
- Python 3.12 allowed (Kaggle images may ship it): install + all tests pass on 3.12

- New tests: BibleTTS-style folder ingest, HF streaming download on a local WAXAL-shaped parquet, MOS scoring (56 pass)

- 2026-12-11 07:45: Kaggle data prep RUNNING (Bot Bot account, notebook botbot112/notebook258d4ae4f0, interactive session: account too new for background commits). BibleTTS download ~8 MB/s

- 2026-12-11 09:11: data prep finished download+clean on Kaggle. Raw 29,044 utts (BibleTTS 11,295 / 55.0 h, WAXAL 14,399 / 71.9 h, FLEURS 3,350 / 10.2 h).
  Clean kept 8,790 utts / 28.4 h (BibleTTS 14.7 h, WAXAL 12.7 h, FLEURS 1.0 h). Dropped: too_long 18,451, low_snr 554, too_short 841, duplicate 488.
  The 15 s cap removes most Bible verses; 14.7 h of the same voice the base model was trained on is enough to fine-tune. Option for later: clean.max_sec=20 for BibleTTS.
  Push of processed data to HF in progress.

- 2026-12-11 10:05: GPU align session failed at data pull: HF 429 rate limit (8.8k single-file downloads > 1000 requests / 5 min). ~0.6 GPU h wasted, GPU switched off.
  Fix: data_hub now stores audio as a few tar shards (pull = ~5 requests). Re-running data prep on CPU to publish shards.

- 2026-12-11 10:55: interactive CPU session died during the WAXAL download; Kaggle now allows background commits for this account, so data prep moved to a headless commit (v1, CPU).
- 2026-12-11 13:00: data commit v1 succeeded (3,845 s). Same result as before: 8,790 utts / 28.4 h, now on HF as 4 tar shards (466 + 445 + 463 + 237 MB) + manifests.
- 2026-12-11 13:38: GPU commit v2 started (T4 x2, headless): `kaggle_run.py align && kaggle_run.py vits`. Runs up to Kaggle's 12 h limit; checkpoints to HF every 30 min; vits resumes from the Hub in the next commit.

- 2026-12-11 14:05: GPU commit v2 ran 27 min. ASR align check finished: 8,790 -> 8,511 kept (279 dropped CER > 0.3, 185 borderline logged, median CER 0.023).
  Then prepare_train crashed (speaker embeddings left on the GPU -> `.numpy()` TypeError) before anything was pushed, so the align result was lost.
  Fixes: `.detach().cpu()`, speaker filter failure is non-fatal, align results are pushed to HF right after the ASR pass (`data_hub push --manifests-only`), and a rerun skips the ASR pass when aligned.jsonl is already on HF.

- 2026-12-11 17:04: GPU commit v3: align done and pushed to HF. 8,511 aligned; speaker filter kept 40/66 conversational speakers (cos >= 0.21);
  train mix 6,041 utts / 19.2 h (bible 14.4 h + conversational 4.8 h = 25.1%), val 123.
  The stage then failed on the GPU-hours ledger (checkpoint repo did not exist yet), so `&& vits` never ran. Fixed: ledger creates the repo and can't fail the stage.
  Next commit skips the ASR pass (aligned.jsonl is on HF) and goes straight to VITS.

- 2026-12-11 17:19: commit v4: align stage skipped the ASR pass as intended; train_vits stopped at start: Coqui Trainer refuses 2 visible GPUs (T4 x2).
  Fixed: kaggle_run pins CUDA_VISIBLE_DEVICES=0 (one T4). ~0.07 GPU h.

- 2026-12-11 18:41: commit v5 queued ~25 min for a free T4, now running 21 min (past the 4 min align stage) -> VITS 5b training.

- 2026-12-12 05:56: commit v5 stopped cleanly at its 11.5 h session limit; ledger: vits_5b 11.51 h. Last checkpoints ~step 31k on HF (2,700 steps/h on one T4).
- 2026-12-12 06:45: Kaggle had signed the Bot Bot account out; signed back in via Google. Commit v6 started: resumes 5b from HF for the remaining ~8.5 h of the 20 h budget.
- 5c LoRA budget lowered 8 -> 6 GPU h so the whole week fits in Kaggle's 30 h (used ~13.2 h so far incl. failed runs).

- 2026-12-12 10:00-18:34: commit v6 (after ~3 h in Kaggle's GPU queue) resumed 5b from checkpoint ~31k; budget reached: vits_5b = 20.0 GPU h total (ledger), last checkpoint ~step 54k.
- Kaggle's weekly GPU quota reset on Saturday morning (00:00 / 30 h).
- Fixed the same GPU-tensor `.numpy()` bug in evaluate.py (speaker similarity) and export.py before running eval.

- 2026-12-12 19:35: eval commit v7 (48 min GPU) finished. Held-out 50 sentences, ASR round-trip CER / ECAPA speaker sim / mean duration:
  baseline_openbible 0.022 / 0.765 / 3.3 s; **vits_5b (final step ~54k) 0.710 / 0.206 / 9.6 s -> 5b got much worse than the base.**
  Outputs ~3x too long, voice drifted. Diagnosing: scripts/ckpt_sweep.py scores checkpoints from the HF history (steps 1k..54k) to find
  where quality broke, so we can ship the best checkpoint (early stopping) and fix the recipe.

- 2026-12-12 20:25: checkpoint sweep (commit v8, 6 min GPU), torch inference, 50 held-out sentences, CER / speaker sim / mean dur / rms:
  base 0.022 / 0.766 / 3.26 s / 0.120; step 1k 0.153 / 0.277 / 2.20 s / 0.050; 4k 0.186 / 0.235; 11k 0.222 / 0.257; 34k 0.216 / 0.259 / 2.88 s; 57.8k 0.338 / 0.212 / 5.21 s / 0.041.
  The voice was already gone at step 1,000 -> not over-training but a broken start. Root cause: the 2022 openbible checkpoint stores
  weight-norm layers as weight_g/weight_v; Coqui's Trainer `restore_path` fell back to a *partial* load and left all 354 weight-normed
  layers (HiFi-GAN decoder, flow, posterior encoder) randomly initialised. So run 1 was mostly training a vocoder from scratch.
  Fix: load the base with Vits.load_checkpoint(strict=True) (maps legacy keys) and hand the model to the Trainer; a probe checks the
  base synthesises speech after loading and that the Trainer didn't change the weights. Verified locally (probe rms 0.121).
- Run 2 = stage `vits_5b2`, budget 7 GPU h (run 1's 20 h are written off).

- 2026-12-13 04:30: run 2 (stage vits_5b2, 7.0 GPU h, probes passed = base fully loaded) behaved like run 1:
  base 0.020 / 0.769 / 3.28 s; step 1k 0.191 / 0.235 / 2.01 s; 13k (best) 0.171 / 0.280; 19.1k 0.253 / 0.223.
  So the partial init was real but not the main problem. The remaining difference from how the base was trained:
  mixed_precision fp16 (no grad scaler) vs fp32. Run 3 (stage vits_5b3): fp32, 2 GPU h diagnostic, checkpoints every 500 steps,
  pushed every 15 min, then the sweep. Other suspects if fp32 also fails: loudness (-23 LUFS targets vs louder base data),
  25% other speakers, optimizer re-init.

- 2026-12-13 07:20: run 3 (fp32, 2.2 GPU h): collapses the same way (step 500: CER 0.171 / sim 0.358; 1k: 0.259 / 0.175). fp16 is not the cause.
  Training losses look normal (loss_mel ~14-15 from 17.6 at step 0, no divergence) and save/load + inference config are verified
  identical to the base. Leading hypothesis: single-speaker VITS (no speaker conditioning) + 25% audio from 40 other speakers ->
  the prior learns an averaged voice. Run 4 (stage vits_5b4): Bible-only data, fp16, 1.2 h diagnostic.
  If the voice holds -> proper fix = speaker-conditioned fine-tune (speaker embedding, new conditioning layers zero-initialised
  so the model starts exactly at the base, inference with the Bible speaker id).

- 2026-12-13 09:00: run 4 (Bible-only, fp16, 1.3 GPU h) KEEPS the voice: base 0.018 / 0.772; steps 500-3383: CER 0.020-0.023,
  speaker sim 0.770-0.780 (outputs ~-4 dB quieter: our -23 LUFS targets). **Root cause of runs 1-3 confirmed: speaker mixing.**
- Run 5 (stage vits_5b5): speaker-conditioned VITS on the full mix (66+1 speakers via speaker embedding). New conditioning layers
  zero-initialised -> step 0 reproduces the base exactly (verified locally: max |diff| 0.0 for speaker ids 0 and 5). Inference/ONNX
  use speaker id 0 = Bible voice (`sid` input). 4 GPU h, then sweep.

- 2026-12-13 13:25: run 5 (speaker-conditioned full mix, 4.0 GPU h): voice held better than runs 1-3 but intelligibility fell steadily:
  base 0.023 / 0.766; step 500 0.062 / 0.632; 1.5k 0.127 / 0.495; 4.5k 0.221 / 0.516; 11.2k 0.268 / 0.555.
- **Decision: ship 5b = run 4 (Bible-only fine-tune, final step 3383: CER 0.0205, speaker sim 0.777).** It matches the base
  (no measurable gain - it is mostly a re-fit to cleaned/loudness-normalised BibleTTS), but it is the only 5b recipe that did not
  degrade. The 20-30% conversational share from the brief could not be met without hurting intelligibility on this data (5 runs).
- 5c (Qwen3-TTS LoRA) uses per-speaker reference clips (each utterance conditioned on its own speaker) and ships the Bible
  speaker's embedding, so conversational audio can teach content without averaging the voice. Budget 3.5 GPU h.
- Commit v13: eval (run 4 vs base) ; 5c.

- 2026-12-13 (commit v13, 36 min GPU): **eval of the shipped 5b (run 4) vs base**, 50 held-out everyday sentences, ONNX:
  baseline_openbible CER 0.0235 ±0.012 / speaker sim 0.766 / 3.18 s; **vits_5b CER 0.024 ±0.012 / sim 0.772 / 2.70 s** -> on par.
  MOS audio for 40 sentences x systems + mos_sheet.csv on HF (eval/mos).
- 5c crashed at the first batch: the vendored collate concatenates reference mels, so per-speaker reference clips of different
  lengths broke it. Fix: every speaker reference is written as exactly 4.0 s (crop/pad). The monitoring chain then stalled for 2 days
  (a scheduled check was delivered 2 days late), so 5c was only resubmitted on 2026-12-15.

- 2026-12-15 19:50: 5c commit v14 (~10 min GPU) crashed at step 1: `text_embedding + codec_embedding` 2048 vs 1024.
  The 0.6B model has text_hidden_size 2048 and needs `talker.text_projection` (as its own inference code does); the upstream
  sft_12hz.py omits it (fine only for 1.7B). Fixed; the CPU wiring test now uses text_hidden_size != hidden_size and reproduces
  the crash without the fix (verified with qwen-tts 0.1.1 / transformers 4.57.3). llm stage now uploads its eval + merged model
  to the Hub under separate paths.

- 2026-12-15 20:30: commit v15 got through forward+backward, then GradScaler refused fp16 gradients (trainable LoRA/embedding
  weights inherited fp16 from the base). Fix: add_lora upcasts trainable params to fp32 (autocast keeps matmuls fp16); new test.

- 2026-12-16 01:45: 5c run 1 (commit v16, 3.7 GPU h) was **NaN from step 1**: fp16 autocast on a T4 overflows in this bf16 model.
  My 21:24 check only looked at checkpoint uploads, not the loss lines, so the whole budget was spent on NaNs (my mistake).
  The final merge also crashed (peft dispatch vs Kaggle's old torchao). Fixes: fp32 compute by default, abort after 20 non-finite
  losses, finite check on the voice embedding, uninstall torchao before 5c, new Hub stage name `llm_5c2` (never resume the NaN run).
- Kaggle GPU this week: 28.8 / 30 h used (resets Saturday 19 Dec). Commit v18: 0.5 h fp32 check that the loss is finite.

- 2026-12-16 02:10: fp32 check (commit v18, ~12 min): voice embedding finite, then CUDA OOM at the first backward (14.5 GB).
  Main cost was the trainable text-embedding copy (151k x 2048, ~5 GB with grads + Adam in fp32). Now: LoRA only (no embedding
  training), batch 2 x accum 16. Commit v19: 0.3 h check.

- 2026-12-16 02:50: fp32 check (commit v19, 0.3 h train + merge): **5c trains** - loss 4.90 (step 10) -> 3.54 (step 70), finite;
  merge OK. Eval then crashed: inference in fp16 sampled from NaN probabilities (CUDA device-side assert). Fix: fp32 inference
  and fp32 merge. When the budget is exhausted the stage now pulls + merges the latest adapter instead of doing nothing.
- Kaggle GPU: ~29.5 / 30 h this week. Full 5c run (stage llm_5c2, resumes from step 70, budget 4 h) after the Saturday 19 Dec reset.

Not done yet
- 5c full run + eval (Sat 19 Dec); MOS sheet needs native raters; then docs/model card/final report; MOS sheet needs native raters
- GPU used: ~0.6 h (failed pull) + 0.46 h (v2) + 0.46 h (v3) ≈ 1.5 h of 30 (ledger on HF starts after this)


## 2026-12-16 — first native listening check (5b)
- 2-min casual monologue in 7 emotional sections. Verdict: easy to understand, text natural, tones sometimes off/exaggerated (OK for learners), single-word emphasis far too frequent, one fixed emotion throughout.
- Fix shipped: default scales noise 0.6 / noise_w 0.3 (was 0.667 / 0.8) in synth.py and CLI (`--noise-w`). Listener confirmed the emphasis is better.
- iOS app should pass scales [0.6, length_scale, 0.3] to the ONNX `scales` input.
- Emotion: needs 5c (reference-audio-driven) or multi-mood data from one speaker.

## 2026-12-16 — word mode (single words came out wrong)
- Listener report: single words often come out very wrong. Cause: the model only saw full Bible sentences; bare words are rushed (e.g. "zando" 0.5 s, "te" 0.4 s) and cut short.
- Fix: inputs of 1–2 words are said inside a carrier sentence ("Liloba oyo ezali …") and the word is cut out at the exact token boundary, using per-token durations that the ONNX export now exposes as a 2nd output `durations` (frames × 256 = samples; Identity node, waveform unchanged). On by default in `OnnxVits.synthesize` and the CLI (`--no-word-mode` to disable). `scripts/export.py` adds the output on every export.
- iOS app: do the same — prefix the carrier, read `durations`, cut at sum(durations[:2·len(prefix chars)])·256.
- TODO: patched exports are local only; re-upload exports/vits_5b to HF on Saturday's run. Native A/B of old vs new pending.

## 2026-12-19 — 5c full run: trained, evaluated, rejected
- v20: crashed at resume (empty fp32 GradScaler state) after ~10 min → fixed (5fc9fb5).
- v21: trained llm_5c2 to step 913 (3.7 h; loss 4.9 → ~2.8–3.5, noisy, finite throughout). Merge OK. Eval crashed: the first sentence never emitted end-of-speech, ran to the 2048-token default (~170 s audio, 28 min) and the ASR OOM'd; merged weights lost with it.
- v22 (eval only, f6d309a): length cap + 30 s ASR guard; merged model uploaded first (HF exports/llm_5c).
- **Result 5c: ASR CER 0.935 ± 0.033, speaker sim 0.119 ± 0.014, 0/50 clips hit the length cap.** It now stops, but it is unintelligible and not the Bible voice. Rejected; no more GPU on 5c. Likely cause: Qwen3-TTS has no Lingala in pretraining, and ~900 LoRA steps on a few hours of mixed-speaker audio is far too little to teach a 0.6B LLM-TTS a new language.
- 5b export on HF (exports/vits_5b) re-uploaded with the `durations` output (word mode).
- MMS comparison did not run: `facebook/mms-tts-lin` does not exist (Meta never released Lingala TTS). Only an unofficial community fine-tune exists (khof312/mms-tts-lin); not evaluated.
- Kaggle GPU this week: ~5 h / 30 h. Project total ≈ 43 GPU h (VITS 34.2, align 0.1, 5c 3.5 lost to NaN + 4.0 + ~1 h crashed/eval runs).
