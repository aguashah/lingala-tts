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
- **Training:** Coqui `coqui-tts` 0.28 trainer, LR 5e-5 (gen/disc), fp16, ≤ 20 GPU h on a Kaggle T4
- **Text frontend:** `lingala_tts.lingala_text.normalize`: NFC, lowercase, numbers → Lingala words, verse/reference stripping, French-loanword respelling, circumflex/caron → acute
- **Formats:** `model.onnx` (fp32), `model.int8.onnx` (dynamic int8), `tokenizer.json`, `meta.json`

## Intended use

- On-device Lingala speech for vocabulary, phrases and short sentences in a language-learning app
- Not for impersonating a real person. The voice derives from one professional Bible narrator, so don't present output as that person's speech.

## Training data

| Source | License | Role |
|---|---|---|
| BibleTTS Lingala (OpenSLR 129) | CC BY-SA 4.0 | main voice (~75% of duration) |
| WAXAL `lin_asr` (train) | CC BY-SA 4.0 | conversational share |
| AfriVoice Lingala | CC BY 4.0 | conversational share |
| FLEURS `ln_cd` (train) | CC BY 4.0 | conversational share |

Cleaning: 22.05 kHz mono, −23 LUFS, VAD trim, 1–15 s, SNR ≥ 15 dB, dedupe. ASR CER filter (> 0.30 dropped, 0.15–0.30 logged for review).

## Evaluation

- **Automatic:** ASR round-trip CER (`keystats/w2v-bert-2.0-lingala`) and ECAPA speaker similarity on 50 held-out everyday sentences (`eval/sentences.csv`, no Bible text)
- **Human (decides what ships):** blind native-speaker MOS (naturalness 1–5, "sounds foreign?", tone errors), comparing the openbible baseline vs this model vs the Qwen3-TTS LoRA experiment

| System | ASR CER ↓ | Speaker sim ↑ | MOS ↑ | Sounds foreign ↓ |
|---|---|---|---|---|
| openbible baseline | pending (GPU run) | pending | pending | pending |
| this model (5b) | pending | pending | pending | pending |
| Qwen3-TTS LoRA (5c) | pending | pending | pending | pending |

## Limitations

- **Tones are mostly unwritten in the source text.** The model learns tone from context. Where input text carries no tone marks, tonal minimal pairs can come out wrong.
- **Bible-domain bias:** ~75% of the audio is Bible reading (formal register, slow and even cadence, religious vocabulary). Everyday and slang registers are under-represented.
- **Number words and loanword respellings** in the normalizer follow common Kinshasa usage and still need native review. Noun-class agreement on numerals isn't modelled.
- **Single voice** (adult male narrator). There is no speaker, emotion or speed control beyond the `length_scale` / noise scales.

## License and attribution

Weights: **CC BY-SA 4.0** (share-alike inherited from BibleTTS, the open.bible VITS checkpoint and WAXAL-Lingala). Commercial use is allowed. Redistributed weights must stay CC BY-SA 4.0, with attribution. See `ATTRIBUTION.md` and `LICENSES.md`.
