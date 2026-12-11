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

Not done yet
- align + 5b VITS (running in commit v2), then eval, then 5c
- GPU used before v2: ~0.6 h (the failed align attempt); Kaggle showed 29 h left at v2 start
