# lingala-tts

**▶ [Hear it in your browser](https://aguashah.github.io/lingala-tts/)**: type Lingala and the baseline voice speaks it, fully on your device.

An open, commercially usable **Lingala text-to-speech** voice for the **Lala** language-learning app. The voice should sound native, not French- or English-accented, and run on device on iOS. This repo is the full, reproducible pipeline: **data → cleaning → training → evaluation → export**, with GPU training on free Kaggle notebooks (€0).

> **Status (2026-12-10):** license gate done, pipeline implemented and smoke-tested end to end on CPU, Kaggle notebooks ready. **No GPU training has run yet** (0 of ~30 planned GPU h used). Smoke test: **passes end to end** (`SMOKE_SYNTHETIC=1 bash scripts/smoke_test.sh`, ~35 min on 2 CPU cores). The smoke-test numbers below prove the plumbing, not voice quality.

## Quickstart

```bash
uv sync --extra dev --extra audio --extra train --extra export   # Python 3.11, locked deps
export PYTHONPATH=src:scripts

# synthesize with an exported model
uv run lingala-tts "Mbote, ozali malamu?" -o out.wav -m exports/vits_5b
uv run lingala-tts "Ntalo ezali 1500 FC" --print-normalized -o price.wav   # -> ntalo ezali nkoto moko na nkama mitano falanga

# end-to-end smoke test on ~1 h of data (CPU)
bash scripts/smoke_test.sh                       # real 1 h subset (needs huggingface.co + openslr.org)
SMOKE_SYNTHETIC=1 bash scripts/smoke_test.sh     # offline: synthetic 1 h set from the base model
```

Full training: see **[KAGGLE.md](KAGGLE.md)** (run all, resumable, checkpoints on the HF Hub every 30 min).

## Pipeline

```mermaid
flowchart LR
  subgraph Gate[License gate]
    L[LICENSES.md<br/>verified at source]
  end
  subgraph Data
    D1[download.py<br/>BibleTTS · WAXAL · AfriVoice · FLEURS] --> D2[clean.py<br/>22.05 kHz · −23 LUFS · VAD · 1–15 s · SNR · dedupe]
    D2 --> D3[align_check.py<br/>Lingala ASR · CER &gt; 0.3 drop · 0.15–0.3 review]
    D3 --> D4[normalize_text.py<br/>lingala_text.py]
    D4 --> D5[prepare_train.py<br/>75% Bible + 25% conversational]
  end
  subgraph Train[Kaggle T4, resumable]
    T1[5b train_vits.py<br/>fine-tune Coqui openbible VITS]
    T2[5c train_llm.py<br/>Qwen3-TTS-0.6B LoRA]
  end
  subgraph Eval
    E1[evaluate.py<br/>ASR CER · speaker sim]
    E2[make_mos_sheet.py<br/>blind native MOS]
  end
  X[export.py<br/>ONNX · int8 · Core ML try] --> C[lingala-tts CLI / iOS]
  L --> D1
  D5 --> T1 --> X
  D5 --> T2
  X --> E1
  T2 --> E1
  E1 --> E2
  E2 -->|native blind test picks| C
```

| Step | Script | Notes |
|---|---|---|
| 1 download | `scripts/download.py` | OpenSLR with mirrors + HTTP resume; HF via streaming. Audio stays in `data/` (gitignored) |
| 2 clean | `scripts/clean.py` | resample, loudness, VAD trim, duration, SNR/no-pause (music) filter, fingerprint + text dedupe |
| 3 align-check | `scripts/align_check.py` | `keystats/w2v-bert-2.0-lingala` (Apache-2.0). Borderline cases → `review/borderline.csv` with the ASR text as a proposed correction |
| 4 text | `src/lingala_tts/lingala_text.py` | NFC, lowercase, keeps acute tones (maps â/ǎ → á), numbers → Lingala, verse/reference stripping, French-loanword respelling. 39 unit tests |
| 5a mix | `scripts/prepare_train.py` | all clean BibleTTS + 20–30% conversational, optionally only the speakers closest to the main voice (ECAPA) |
| 5b VITS | `scripts/train_vits.py` | fine-tune `tts_models/lin/openbible/vits`, ≤ 20 GPU h, LR 5e-5 |
| 5c LLM-TTS | `scripts/train_llm.py` | LoRA on Qwen3-TTS-12Hz-0.6B-Base (smallest LLM-TTS that passes the license gate), ≤ 8 GPU h |
| 6 eval | `scripts/evaluate.py`, `scripts/make_mos_sheet.py` | 500 everyday sentences (`eval/sentences.csv`), 50 held out for ASR CER; blind MOS sheet |
| 7 export | `scripts/export.py`, `lingala-tts` CLI | ONNX fp32 + int8, shared `tokenizer.json` for Python and iOS |

All knobs live in **`config.yaml`**. Every script takes `--config` and `--set key.sub=value` overrides.

## Results

### Smoke test (CPU, synthetic ~1 h set, 2026-12-10)

<!-- SMOKE_RESULTS_START -->
| Stage | Metric | Value |
|---|---|---|
| clean | input → kept utterances | 565 → 544 (0.795 h) |
| clean | dropped by reason | low_snr: 13, too_short: 3, duplicate: 5 |
| align-check | status | skipped (no ASR access in smoke env) |
| normalize | utterances / share with tone marks | 544 / {'smoke_bible': 0.0, 'smoke_conv': 0.0} |
| mix | train h (bible / conversational) | 0.709 (0.529 / 0.18), conv. share 0.254 |
| export | ONNX fp32 / int8 size (MB) | 108.9 / 36.5 |
| export | ONNX CPU real-time factor | 0.47 |
| export | ONNX vs PyTorch waveform corr. | 1.0 |
| export | Core ML | skipped: coremltools not installed (pip install coremltools on macOS to try) |
| eval: baseline_openbible | ASR CER / speaker sim (mfcc_proxy) / mean dur | n/a / 0.9935 / 3.17 s |
| eval: vits_5b | ASR CER / speaker sim (mfcc_proxy) / mean dur | n/a / 0.9957 / 2.66 s |
<!-- SMOKE_RESULTS_END -->

How to read this: the smoke data is synthesized with the base openbible model (the workspace couldn't reach huggingface.co / openslr.org). It shows every stage runs and that the cleaner catches the junk injected on purpose. **ASR CER is n/a** because the ASR model is hosted on the HF Hub, and speaker similarity uses an MFCC proxy instead of ECAPA. The 30-step CPU "fine-tune" exists only to prove that training → checkpoint → ONNX → CLI works.

### Full run (Kaggle T4, 2026-12-13)

50 held-out everyday sentences (no Bible text), ONNX export, ASR round-trip CER with `keystats/w2v-bert-2.0-lingala`,
ECAPA similarity to BibleTTS reference clips. ± = 95% CI.

| System | ASR CER ↓ | Speaker sim ↑ | Mean length | MOS (native, blind) ↑ | Sounds foreign ↓ | Tone errors / clip ↓ |
|---|---|---|---|---|---|---|
| Coqui openbible baseline | 0.024 ± 0.012 | 0.766 ± 0.020 | 3.18 s | pending raters | pending | pending |
| VITS fine-tune (5b, Bible-only run 4) | 0.024 ± 0.012 | 0.772 ± 0.021 | 2.70 s | pending raters | pending | pending |
| Qwen3-TTS LoRA (5c, 913 steps / 4 GPU h) | 0.935 ± 0.033 | 0.119 ± 0.014 | 5.42 s | not rated: unintelligible | - | - |

5c was trained and evaluated on 2026-12-19 and rejected: it learned to stop but not to speak Lingala (see STATUS.md). The shipped voice is 5b.

5b is statistically indistinguishable from the base on these metrics (and ~15% faster speech). Why it is Bible-only,
and the 5 training runs behind that decision, are in [MODEL_CARD.md](MODEL_CARD.md).

**The native blind test decides which model ships.**

## Known limitations

- **Tones are often unwritten in the source text.** BibleTTS/WAXAL transcripts mostly carry no tone marks, so the model infers tone from context. Lexical/grammatical tone errors are the most likely "foreign-sounding" artefact, which is why the MOS sheet counts them.
- **Bible-domain bias.** The shipped VITS (5b) is trained on one narrator reading scripture only: formal register, even cadence. Adding 20–30% conversational audio from other speakers made the voice and intelligibility worse in every recipe tried (see MODEL_CARD), so everyday prosody may still sound like reading.
- **Normalizer word lists need native review.** Number words (e.g. *ntuku mibale na misato* = 23) and loanword respellings (*merci → mɛrsi*) follow common Kinshasa usage. Noun-class agreement on numerals isn't modelled.
- **Eval sentences are machine-drafted.** All 500 are marked `needs native review` and should be corrected before the MOS test.
- **Core ML:** VITS has data-dependent output length and random sampling. ONNX Runtime for iOS (`onnxruntime-objc`) is the supported path. Core ML conversion is only attempted when `coremltools` is installed (macOS).

## License & share-alike

- **Code:** MIT. `scripts/third_party/qwen3_tts_dataset.py`: Apache-2.0 (Qwen). `coqui-tts`: MPL-2.0.
- **Model weights: CC BY-SA 4.0.** BibleTTS, the Coqui openbible checkpoint and the WAXAL-Lingala data are CC BY-SA 4.0, and fine-tuned weights are treated as adapted material. **Commercial use in the iOS app is allowed**, but:
  1. give attribution in the app (text in [ATTRIBUTION.md](ATTRIBUTION.md)),
  2. the **weights file** must stay CC BY-SA 4.0 if anyone extracts or redistributes it (and so must any derived audio dataset),
  3. the app's own code is **not** affected.
- Excluded after the license check: Meta MMS-TTS/MMS-ASR (CC BY-NC), F5-TTS weights (CC BY-NC), Coqui XTTS-v2 (CPML, non-commercial), Orpheus-3B (Llama 3.2 license stacked under an Apache tag, so unclear), Mozilla Data Collective Lingala (NOODL + "no generative AI"). Details: **[LICENSES.md](LICENSES.md)**. Not legal advice.

## Attribution

BibleTTS (Meyer et al., Interspeech 2022; audio/text © Biblica, open.bible, CC BY-SA 4.0) · Coqui `tts_models/lin/openbible/vits` (CC BY-SA 4.0) · WAXAL (Google et al. 2026; Lingala by Digital Umuganda, CC BY-SA 4.0) · AfriVoice (Digital Umuganda, CC BY 4.0) · FLEURS (Conneau et al. 2022, CC BY 4.0) · coqui-tts (MPL-2.0) · Qwen3-TTS (Apache-2.0). Full text: [ATTRIBUTION.md](ATTRIBUTION.md).

## Repo layout

```
config.yaml            one config for every step
src/lingala_tts/       lingala_text (normalizer), audio, asr, metrics, synth (ONNX), cli
scripts/               pipeline steps, hub_sync (30-min checkpoints + GPU ledger), smoke_test.sh
notebooks/             Kaggle notebooks (generated by build_notebooks.py)
eval/                  sentences.csv (500), mos_sheet.csv
review/                borderline transcripts for native review
tests/                 pytest (CPU-only, runs in CI)
LICENSES.md · ATTRIBUTION.md · MODEL_CARD.md · KAGGLE.md
```
