"""Lingala ASR backends (commercial-OK licenses only; see LICENSES.md).

Used by align_check (filter bad transcripts) and evaluate (ASR round-trip CER).
The ASR weights are a tool and are never shipped with the voice.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def _device(pref: str = "auto") -> str:
    if pref != "auto":
        return pref
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


class ASR:
    def transcribe(self, audios: Sequence[np.ndarray], sr: int = 16000) -> list[str]:
        raise NotImplementedError


class CTCASR(ASR):
    """Wav2Vec2-BERT / wav2vec2 CTC models (e.g. keystats/w2v-bert-2.0-lingala)."""

    def __init__(self, model_id: str, device: str = "auto"):
        import torch
        from transformers import AutoModelForCTC, AutoProcessor

        self.torch = torch
        self.device = _device(device)
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForCTC.from_pretrained(model_id).to(self.device).eval()
        if self.device == "cuda":
            self.model = self.model.half()

    def transcribe(self, audios, sr=16000):
        inputs = self.processor(list(audios), sampling_rate=sr, return_tensors="pt", padding=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        if self.device == "cuda":
            inputs = {k: (v.half() if v.dtype.is_floating_point else v) for k, v in inputs.items()}
        with self.torch.no_grad():
            logits = self.model(**inputs).logits
        ids = logits.argmax(-1)
        return [t.strip() for t in self.processor.batch_decode(ids)]


class WhisperASR(ASR):
    def __init__(self, model_id: str, device: str = "auto"):
        from transformers import pipeline

        dev = _device(device)
        self.pipe = pipeline(
            "automatic-speech-recognition", model=model_id, device=0 if dev == "cuda" else -1
        )

    def transcribe(self, audios, sr=16000):
        outs = self.pipe([{"raw": a, "sampling_rate": sr} for a in audios], batch_size=8)
        return [o["text"].strip() for o in outs]


def load_asr(backend: str, model_id: str, device: str = "auto") -> ASR | None:
    if backend == "none":
        return None
    if backend == "hf_ctc":
        return CTCASR(model_id, device)
    if backend == "whisper":
        return WhisperASR(model_id, device)
    raise ValueError(f"unknown ASR backend {backend!r}")
