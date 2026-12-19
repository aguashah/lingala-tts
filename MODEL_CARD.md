---
language:
  - ln
license: cc-by-sa-4.0
library_name: coqui-tts
pipeline_tag: text-to-speech
tags:
  - text-to-speech
  - vits
  - lingala
  - onnx
base_model: coqui/tts_models--lin--openbible--vits
datasets:
  - openslr/SLR129-BibleTTS-lingala
  - google/WaxalNLP
  - DigitalUmuganda/Afrivoice
  - google/fleurs
model-index:
  - name: lala-lingala-vits
    results: []
---

# Lala Lingala TTS (VITS)

A single-speaker Lingala text-to-speech voice for the **Lala** language-learning app. It is fine-tuned from Coqui's open.bible Lingala VITS on cleaned BibleTTS audio plus ~25% conversational speech (WAXAL, AfriVoice, FLEURS), to keep the voice consistent while softening the Bible-reading cadence. It is exported to ONNX for on-device iOS inference.

> **Status (2026-12-10): pipeline built and smoke-tested; GPU fine-tuning not run yet.** The numbers below come from the CPU smoke test (synthetic data) and are not quality claims. See README → Results.

## Model details

- **Architecture:** VITS (conditional VAE + adversarial training, stochastic duration predictor), 22.05 kHz, character input (no phonemizer). Lingala orthography is close to phonemic, and acute tone marks are input symbols.
- **Init:** `tts_models/lin/openbible/vits` (Coqui, CC BY-SA 4.0)
- **Training (shipped 5b = run 4):** Coqui `coqui-tts` 0.28 trainer, LR 5e-5 (gen/disc), fp16, batch 24, 3,383 steps (1.2 GPU h on one Kaggle T4), **Bible-only data** (cleaned BibleTTS, ~14.4 h). Base weights loaded with `Vits.load_checkpoint` (the Trainer's `restore_path` silently does a partial load of this 2022 checkpoint).
- **Text frontend:** `lingala_tts.lingala_text.normalize`: NFC, lowercase, numbers → Lingala words, verse/reference stripping, French-loanword respelling, circumflex/caron → acute
- **Formats:** `model.onnx` (fp32), `model.int8.onnx` (dynamic int8), `tokenizer.json`, `meta.json`

## Intended use

- On-device Lingala speech for vocabulary, phrases and short sentences in a language-learning app
- Not for impersonating a real person. The voice derives from one professional Bible narrator, so don't present output as that person's speech.

## Training data

| Source | License | Role |
|---|---|---|
| BibleTTS Lingala (OpenSLR 129) | CC BY-SA 4.0 | **the only data in the shipped 5b** |
| WAXAL `lin_asr` (train) | CC BY-SA 4.0 | conversational share (runs 1-3, 5; 5c) |
| FLEURS `ln_cd` (train) | CC BY 4.0 | conversational share (runs 1-3, 5; 5c) |
| AfriVoice Lingala | CC BY 4.0 | disabled (82 GB sharded layout; WAXAL already contains AfriVoice data) |

**Why no conversational data in 5b.** The brief asked for a 20-30% conversational share. Five runs tested it
(ASR round-trip CER / ECAPA speaker similarity on 50 held-out everyday sentences; base = 0.02 / 0.77):

| Run | Data | Change | Step 500-1k | End |
|---|---|---|---|---|
| 1 | 75% Bible + 25% other speakers | partial init (Trainer bug) | 0.15 / 0.28 | 0.71 / 0.21 (ONNX, step 58k) |
| 2 | same | full init | 0.19 / 0.23 | 0.25 / 0.22 |
| 3 | same | fp32 instead of fp16 | 0.17 / 0.36 | 0.24 / 0.26 |
| **4** | **Bible only** | - | **0.020 / 0.770** | **0.021 / 0.777** |
| 5 | same mix, speaker-conditioned (zero-init) | Bible voice = speaker 0 | 0.062 / 0.632 | 0.268 / 0.555 |

A single-speaker VITS fed 40+ other speakers averages them within ~500 steps; even with speaker conditioning,
intelligibility of the target voice kept falling. So the shipped 5b is Bible-only: it holds the base's quality but
does **not** add conversational prosody. Everyday-speech improvements are left to 5c and to future data
(more speech from one or a few consistent speakers).

Cleaning: 22.05 kHz mono, −23 LUFS, VAD trim, 1–15 s, SNR ≥ 15 dB, dedupe. ASR CER filter (> 0.30 dropped, 0.15–0.30 logged for review).

## Evaluation

- **Automatic:** ASR round-trip CER (`keystats/w2v-bert-2.0-lingala`) and ECAPA speaker similarity on 50 held-out everyday sentences (`eval/sentences.csv`, no Bible text)
- **Human (decides what ships):** blind native-speaker MOS (naturalness 1–5, "sounds foreign?", tone errors), comparing the openbible baseline vs this model vs the Qwen3-TTS LoRA experiment

| System | ASR CER ↓ | Speaker sim ↑ | MOS ↑ | Sounds foreign ↓ |
|---|---|---|---|---|
| openbible baseline | 0.024 ± 0.012 | 0.766 ± 0.020 | pending raters | pending |
| this model (5b) | 0.024 ± 0.012 | 0.772 ± 0.021 | pending raters | pending |
| Qwen3-TTS LoRA (5c) | 0.935 ± 0.033 | 0.119 ± 0.014 | not rated (unintelligible) | - |

## Limitations

- **Tones are mostly unwritten in the source text.** The model learns tone from context. Where input text carries no tone marks, tonal minimal pairs can come out wrong.
- **Bible-domain bias:** ~75% of the audio is Bible reading (formal register, slow and even cadence, religious vocabulary). Everyday and slang registers are under-represented.
- **Number words and loanword respellings** in the normalizer follow common Kinshasa usage and still need native review. Noun-class agreement on numerals isn't modelled.
- **Single voice** (adult male narrator). There is no speaker, emotion or speed control beyond the `length_scale` / noise scales.
- **Default sampling scales: noise 0.6, noise_w 0.3** (Coqui's defaults are 0.667 / 0.8). In a listening check on 2026-12-16 a native listener found the original defaults stressed single words far too often (a Bible-narration habit); lowering duration randomness fixed that while keeping the tones clear. Tones can still sound somewhat exaggerated, which is acceptable for teaching. The voice has one fixed mood: emotion does not change between sentences.

## License and attribution

Weights: **CC BY-SA 4.0** (share-alike inherited from BibleTTS, the open.bible VITS checkpoint and WAXAL-Lingala). Commercial use is allowed. Redistributed weights must stay CC BY-SA 4.0, with attribution. See `ATTRIBUTION.md` and `LICENSES.md`.
