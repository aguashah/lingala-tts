# Status (2026-12-11 07:10 CET)

Done
- LICENSES.md (license gate), full pipeline code, tests (51 pass), ruff clean, uv.lock
- Kaggle notebooks (00 data CPU, 01 align GPU, 5b VITS, 5c Qwen3-TTS LoRA) + KAGGLE.md
- eval/sentences.csv (500, 50 held out), docs (README, MODEL_CARD, ATTRIBUTION)
- Private HF repo created: aguashah/lingala-tts-checkpoints (empty)
- Base openbible VITS exported to ONNX: matches PyTorch exactly (corr 1.0), 109 MB fp32 / 37 MB int8
- Synthetic smoke data generated (400 bible-style + 160 conversational with injected junk) in data/ (workspace only)

- Smoke test passes end to end (results in README + results/); found and fixed 2 coqui-tts 0.28 API breaks in train_vits
- Resume verified locally: model + optimizer + scheduler restored from checkpoint_30, continued to step 40 (`--continue-path`)

- 5c wiring verified: tiny random Qwen3-TTS (real qwen-tts 0.1.1 code) + LoRA as in train_llm.py -> loss + backward OK (tests/test_llm_step.py, runs when the `llm` extra is installed)

- data_hub push rewritten for huggingface_hub 2.x (no upload_large_folder): hard-linked chunks of 3000 files, resumable, tested with a fake Hub
- Python 3.12 allowed (Kaggle images may ship it): install + all tests pass on 3.12

- New tests: BibleTTS-style folder ingest, HF streaming download on a local WAXAL-shaped parquet, MOS scoring (56 pass)

- 2026-12-11 07:45: Kaggle data prep RUNNING (Bot Bot account, notebook botbot112/notebook258d4ae4f0, interactive session: account too new for background commits). BibleTTS download ~8 MB/s

Not done yet
- GitHub push: repo SlicingReaper/lingala-tts does not exist yet (creating it from this session was blocked);
  create it (private, empty), then `git push -u origin main`
- GPU training: 0 GPU h used. Real-data smoke needs huggingface.co + openslr.org allowed (or run on Kaggle)
