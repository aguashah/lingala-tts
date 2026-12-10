# License gate

Every dataset and pretrained weight was checked **on its own source page** on 2026-12-10, before anything was downloaded. Rule: anything non-commercial (NC), "research only", or unclear is excluded. This is a good-faith engineering check, not legal advice. Re-check before each release, because licenses and dataset cards change.

## Datasets

| Source | URL | License (as stated at source) | Commercial use | Attribution text | Share-alike obligations | Decision |
|---|---|---|---|---|---|---|
| BibleTTS — Lingala (OpenSLR SLR129) | https://www.openslr.org/129/ | CC BY-SA 4.0 | **Y** | "BibleTTS (Meyer et al., Interspeech 2022), original audio and text by Biblica / open.bible, CC BY-SA 4.0" | **Yes.** Adapted material (and, most likely, model weights trained on it) must be shared under CC BY-SA 4.0 | **USE** (main voice) |
| Google WAXAL — `lin_asr` (Lingala ASR) | https://huggingface.co/datasets/google/WaxalNLP | **CC BY-SA 4.0** for Lingala (Digital Umuganda provider row). Note: the brief said CC BY 4.0, but the card's per-provider table lists Lingala ASR as CC-BY-SA-4.0 | **Y** | "WAXAL (Google et al., 2026, arXiv:2602.02734), Lingala data by Digital Umuganda, CC BY-SA 4.0" | **Yes** (same as BibleTTS) | **USE** (conversational share, max ~30%) |
| AfriVoice — Lingala (Digital Umuganda) | https://huggingface.co/datasets/DigitalUmuganda/Afrivoice | CC BY 4.0 (gated: auto-approve, needs an HF click-through) | **Y** | "AfriVoice by Digital Umuganda, CC BY 4.0" | No | **USE** (conversational share). Accept the gate on HF once with the account whose token Kaggle uses |
| Google FLEURS — `ln_cd` | https://huggingface.co/datasets/google/fleurs | CC BY 4.0 | **Y** | "FLEURS (Conneau et al., 2022), CC BY 4.0" | No | **USE** (conversational share; dev/test kept out of training) |
| Mozilla Data Collective — Lingala-TTS-Dataset (NOODL-1.0) | https://datacollective.mozillafoundation.org/datasets/cmm23jslb003znq07vdska54l | NOODL-1.0 plus listed restrictions: no voice cloning, **no "Generative AI"**, no modification | **N** | — | — | **EXCLUDED** (training a TTS model is generative AI) |
| Third-party HF re-uploads (e.g. `KasuleTrevor/*`, `sulaimank/afrivoice-lingala-asr`) | various | Missing, gated, or not stated | Unclear | — | — | **EXCLUDED.** Always load from the original publisher |

## Pretrained weights and code

| Source | URL | License | Commercial use | Attribution / notes | Share-alike | Decision |
|---|---|---|---|---|---|---|
| Coqui `tts_models/lin/openbible/vits` | https://github.com/idiap/coqui-ai-TTS/blob/dev/TTS/.models.json (entry `lin/openbible/vits`, `"license": "CC-BY-SA 4.0"`) | CC BY-SA 4.0 | **Y** | "Original work (audio and text) by Biblica, available at open.bible. VITS model by Coqui." | **Yes** | **USE** as the 5b init + MOS baseline |
| `coqui-tts` (idiap fork, code) | https://github.com/idiap/coqui-ai-TTS | MPL-2.0 (LICENSE.txt) | **Y** | Keep license headers on any modified files | File-level copyleft (only modified MPL files) | **USE** |
| Qwen3-TTS-12Hz-0.6B-Base | https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-Base | Apache-2.0 | **Y** | Keep NOTICE / license | No | **USE** for 5c (smallest LLM-TTS that passes) |
| Qwen3-TTS-Tokenizer-12Hz (codec) | https://huggingface.co/Qwen/Qwen3-TTS-Tokenizer-12Hz | Apache-2.0 | **Y** | as above | No | **USE** (needed by 5c) |
| Orpheus-3B (canopylabs) | https://huggingface.co/canopylabs/orpheus-3b-0.1-pretrained | Card says Apache-2.0, but the model is fine-tuned from `meta-llama/Llama-3.2-3B-Instruct`, so Llama 3.2 Community License terms carry over (naming, "Built with Llama", AUP, 700M MAU cap). Gated, so the full card couldn't be read | Unclear (stacked licenses) | — | — | **EXCLUDED** (unclear) |
| Sesame CSM-1B | https://huggingface.co/sesame/csm-1b | Apache-2.0 (gated) | Y | — | No | **Not used.** Passes, but it's larger (1.55B) and English-only. Qwen3-TTS-0.6B is smaller and cleaner |
| Meta MMS-TTS | https://huggingface.co/facebook/mms-tts | CC BY-NC 4.0 | **N** | — | — | **EXCLUDED** |
| Meta MMS-1B-all (ASR) | https://huggingface.co/facebook/mms-1b-all | CC BY-NC 4.0 | **N** | — | — | **EXCLUDED** |
| F5-TTS pretrained | https://huggingface.co/SWivid/F5-TTS | CC BY-NC 4.0 | **N** | — | — | **EXCLUDED** |
| Coqui XTTS-v2 | https://huggingface.co/coqui/XTTS-v2 (LICENSE.txt = CPML 1.0.0) | CPML: "only non-commercial use of a machine learning model and its outputs" | **N** | — | — | **EXCLUDED** |
| ASR for align-check: `keystats/w2v-bert-2.0-lingala` | https://huggingface.co/keystats/w2v-bert-2.0-lingala | Apache-2.0 (base `facebook/w2v-bert-2.0`, MIT) | **Y** | Used only as a filter / metric tool and **never shipped**. Caveat: also trained on `KasuleTrevor/Lingala_100hrs`, whose license is not stated | No | **USE** (tool only) |
| ASR fallback: `noirlab/whisper-large-v3-lingala-asr` | https://huggingface.co/noirlab/whisper-large-v3-lingala-asr | Apache-2.0 (Whisper MIT; trained on FLEURS, CC BY 4.0) | **Y** | Cleanest provenance, but 1.5B params, so slower | No | **USE** (fallback / cross-check) |
| `misterkissi/w2v2-lg-xls-r-300m-lingala` | https://huggingface.co/misterkissi/w2v2-lg-xls-r-300m-lingala | CC BY-NC-SA 4.0 | **N** | — | — | **EXCLUDED** |
| Speaker-similarity encoder: SpeechBrain ECAPA (`speechbrain/spkrec-ecapa-voxceleb`) | https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb | Apache-2.0 | **Y** | Eval tool only, never shipped | No | **USE** (eval) |

## What share-alike means for the shipped model

The main voice (BibleTTS), the init checkpoint (Coqui openbible VITS) and the WAXAL Lingala data are all **CC BY-SA 4.0**. The conservative reading, and the one this repo follows, is that **the fine-tuned weights are adapted material and must be released under CC BY-SA 4.0** with attribution. In practice:

- Shipping the weights inside the iOS app is allowed commercially, but the **weights file** stays CC BY-SA 4.0. Provide attribution (in-app credits plus ATTRIBUTION.md) and a license notice for the weights.
- Your app code is **not** pulled under CC BY-SA. Only the model weights (and any derived audio datasets) are.
- Generated audio is generally treated as output, not adapted material, but this is legally unsettled. Credit the voice source in-app anyway.
- If you ever need non-SA weights, the only route is retraining from CC BY / CC0 / owned data (e.g. recording your own voice talent).

See also the README "License & share-alike" section and ATTRIBUTION.md.
