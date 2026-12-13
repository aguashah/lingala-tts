"""Inference for the exported VITS model (ONNX Runtime) and a tiny char tokenizer.

The tokenizer reproduces Coqui's VITS tokenizer for this checkpoint:
characters -> ids from tokenizer.json, unknown chars dropped, a blank id
interspersed when add_blank is true. The same tokenizer.json is what the iOS
app uses, so text handling is identical in Python and on device.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .lingala_text import normalize


class CharTokenizer:
    def __init__(self, char_to_id: dict[str, int], blank_id: int | None, add_blank: bool):
        self.char_to_id = char_to_id
        self.blank_id = blank_id
        self.add_blank = add_blank

    @classmethod
    def from_file(cls, path: str | Path) -> CharTokenizer:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(d["char_to_id"], d.get("blank_id"), d.get("add_blank", False))

    def encode(self, text: str) -> list[int]:
        import unicodedata

        # NFC, exactly like Coqui's multilingual_cleaners at training time:
        # "é" is one symbol, "ɛ́" is ɛ + combining acute (no precomposed form).
        ids = []
        for ch in unicodedata.normalize("NFC", text):
            i = self.char_to_id.get(ch)
            if i is not None:
                ids.append(i)
        if self.add_blank and self.blank_id is not None:
            out = [self.blank_id] * (len(ids) * 2 + 1)
            out[1::2] = ids
            return out
        return ids


class OnnxVits:
    def __init__(self, model_dir: str | Path, providers: list[str] | None = None):
        import onnxruntime as ort

        model_dir = Path(model_dir)
        self.sess = ort.InferenceSession(
            str(model_dir / "model.onnx"), providers=providers or ["CPUExecutionProvider"]
        )
        self.tokenizer = CharTokenizer.from_file(model_dir / "tokenizer.json")
        meta = json.loads((model_dir / "meta.json").read_text())
        self.sample_rate = int(meta["sample_rate"])
        self.input_names = [i.name for i in self.sess.get_inputs()]

    def synthesize(
        self, text: str, noise_scale: float = 0.667, length_scale: float = 1.0, noise_scale_w: float = 0.8
    ) -> np.ndarray:
        ids = self.tokenizer.encode(normalize(text))
        if not ids:
            return np.zeros(0, dtype=np.float32)
        feeds = {
            "input": np.array([ids], dtype=np.int64),
            "input_lengths": np.array([len(ids)], dtype=np.int64),
            "scales": np.array([noise_scale, length_scale, noise_scale_w], dtype=np.float32),
            "sid": np.array([0], dtype=np.int64),  # speaker-conditioned exports: id 0 = Bible voice
        }
        feeds = {k: v for k, v in feeds.items() if k in self.input_names}
        wav = self.sess.run(None, feeds)[0]
        return np.asarray(wav, dtype=np.float32).reshape(-1)
