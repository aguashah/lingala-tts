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

    # Short inputs (a single word, or two) come out rushed and garbled: the model only ever
    # saw full Bible sentences. So we say them inside a carrier sentence and cut the carrier
    # off, using the per-token durations the export exposes as a second output.
    CARRIER = "Liloba oyo ezali "  # "this word is ..."
    SHORT_MAX_WORDS = 2
    HOP = 256

    def _run(self, text: str, noise_scale: float, length_scale: float, noise_scale_w: float):
        ids = self.tokenizer.encode(normalize(text))
        if not ids:
            return np.zeros(0, dtype=np.float32), None
        feeds = {
            "input": np.array([ids], dtype=np.int64),
            "input_lengths": np.array([len(ids)], dtype=np.int64),
            "scales": np.array([noise_scale, length_scale, noise_scale_w], dtype=np.float32),
            "sid": np.array([0], dtype=np.int64),  # speaker-conditioned exports: id 0 = Bible voice
        }
        feeds = {k: v for k, v in feeds.items() if k in self.input_names}
        outs = self.sess.run(None, feeds)
        wav = np.asarray(outs[0], dtype=np.float32).reshape(-1)
        dur = np.asarray(outs[1], dtype=np.float32).reshape(-1) if len(outs) > 1 else None
        return wav, dur

    def synthesize(
        self,
        text: str,
        noise_scale: float = 0.6,
        length_scale: float = 1.0,
        noise_scale_w: float = 0.3,
        word_mode: bool | None = None,
    ) -> np.ndarray:
        """Synthesize text. word_mode=None decides automatically (on for 1-2 word inputs)."""
        norm = normalize(text).strip()
        if word_mode is None:
            word_mode = 0 < len(norm.split()) <= self.SHORT_MAX_WORDS
        if word_mode and "durations" in [o.name for o in self.sess.get_outputs()]:
            return self._synthesize_short(norm, noise_scale, length_scale, noise_scale_w)
        return self._run(text, noise_scale, length_scale, noise_scale_w)[0]

    def _synthesize_short(self, norm: str, ns: float, ls: float, nsw: float) -> np.ndarray:
        word = norm.rstrip(".!?,;: ")
        prefix = normalize(self.CARRIER).strip() + " "
        n_prefix = (
            len(self.tokenizer.encode(prefix))
            if not self.tokenizer.add_blank
            else ((len(self.tokenizer.encode(prefix)) - 1) // 2)
        )
        wav, dur = self._run(prefix + word + ".", ns, ls, nsw)
        # with blanks interspersed, char i sits at token 2i+1; the blank before the word is 2n
        cut_tok = 2 * n_prefix if self.tokenizer.add_blank else n_prefix
        start = int(dur[:cut_tok].sum() * self.HOP)
        y = wav[start:]
        return _trim_and_fade(y, self.sample_rate)


def _trim_and_fade(y: np.ndarray, sr: int, thr: float = 0.02, pad_s: float = 0.08) -> np.ndarray:
    if y.size == 0:
        return y
    env = np.abs(y)
    loud = np.where(env > thr * env.max())[0]
    if loud.size:
        end = min(len(y), loud[-1] + int(pad_s * sr))
        y = y[:end]
    y = y.copy()
    fi = min(len(y), int(0.01 * sr))  # 10 ms fade-in so the cut doesn't click
    y[:fi] *= np.linspace(0, 1, fi, dtype=np.float32)
    fo = min(len(y), int(0.03 * sr))
    y[-fo:] *= np.linspace(1, 0, fo, dtype=np.float32)
    pad = np.zeros(int(0.05 * sr), dtype=np.float32)
    return np.concatenate([pad, y, pad])
