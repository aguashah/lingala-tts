# Status / resume point (paused 2026-12-10 17:45 CET)

Done
- LICENSES.md (license gate), full pipeline code, tests (51 pass), ruff clean, uv.lock
- Kaggle notebooks (00 data CPU, 01 align GPU, 5b VITS, 5c Qwen3-TTS LoRA) + KAGGLE.md
- eval/sentences.csv (500, 50 held out), docs (README, MODEL_CARD, ATTRIBUTION)
- Private HF repo created: aguashah/lingala-tts-checkpoints (empty)
- Base openbible VITS exported to ONNX: matches PyTorch exactly (corr 1.0), 109 MB fp32 / 37 MB int8
- Synthetic smoke data generated (400 bible-style + 160 conversational with injected junk) in data/ (workspace only)

Not done yet
- Smoke test run interrupted by the pause -> re-run: `SMOKE_SYNTHETIC=1 bash scripts/smoke_test.sh`
  then paste results/smoke_results.md into README between SMOKE_RESULTS markers
- GitHub push: repo SlicingReaper/lingala-tts does not exist yet (creating it from this session was blocked);
  create it (private, empty), then `git push -u origin main`
- GPU training: 0 GPU h used. Real-data smoke needs huggingface.co + openslr.org allowed (or run on Kaggle)
