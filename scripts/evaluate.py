"""Step 6 - evaluate systems on the everyday-Lingala eval set.

Automatic (on the 50 held-out sentences):
  * ASR round-trip CER: synthesize -> Lingala ASR -> CER vs normalized text (tones stripped)
  * speaker similarity: ECAPA cosine between each system's output and the BibleTTS voice
    (falls back to an MFCC-statistics proxy when the ECAPA model can't be loaded)
  * duration stats (catches truncation / babbling)
Writes eval/results/<system>/*.wav (gitignored) and eval/results/metrics.json.

    python scripts/evaluate.py --systems baseline_openbible vits_5b
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from lingala_tts.config import base_parser, load_config
from lingala_tts.lingala_text import normalize_for_asr
from lingala_tts.metrics import cer, mean_ci95


def load_sentences(path: str, heldout_only: bool) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [r for r in rows if r["heldout_asr"] == "1"] if heldout_only else rows


class System:
    sample_rate = 22050

    def synth(self, text: str) -> np.ndarray:
        raise NotImplementedError


class OnnxSystem(System):
    def __init__(self, model_dir: Path):
        from lingala_tts.synth import OnnxVits

        self.m = OnnxVits(model_dir)
        self.sample_rate = self.m.sample_rate

    def synth(self, text):
        return self.m.synthesize(text)


class CoquiSystem(System):
    def __init__(self, ckpt: Path, cfg_path: Path):
        from TTS.utils.synthesizer import Synthesizer

        from lingala_tts.lingala_text import normalize

        self.normalize = normalize
        self.s = Synthesizer(tts_checkpoint=str(ckpt), tts_config_path=str(cfg_path))
        self.sample_rate = self.s.output_sample_rate

    def synth(self, text):
        return np.asarray(self.s.tts(self.normalize(text), split_sentences=False), dtype=np.float32)


class Qwen3System(System):
    def __init__(self, path: Path, speaker: str):
        import torch
        from qwen_tts import Qwen3TTSModel

        self.m = Qwen3TTSModel.from_pretrained(
            # fp32: in fp16 (T4 has no bf16) the sampler hit NaN probabilities -> CUDA device-side assert
            str(path),
            device_map="cuda:0",
            dtype=torch.float32,
            attn_implementation="sdpa",
        )
        self.speaker = speaker
        self.sample_rate = 24000
        self.capped = 0  # utterances that never emitted end-of-speech and ran into the length cap

    TOKENS_PER_S = 12  # Qwen3-TTS-12Hz codec frames per second

    def synth(self, text):
        from lingala_tts.lingala_text import normalize

        # v21 eval: the first sentence never stopped and ran to the 2048-token default (~170 s,
        # ~28 min on a T4), then the ASR OOM'd on it. Cap at a generous ~2x the expected length.
        cap = int(self.TOKENS_PER_S * (0.12 * len(text) + 3))
        wavs, sr = self.m.generate_custom_voice(
            text=normalize(text), speaker=self.speaker, max_new_tokens=cap
        )
        self.sample_rate = sr
        y = np.asarray(wavs[0], dtype=np.float32)
        if len(y) / sr * self.TOKENS_PER_S >= cap - 2:
            self.capped += 1
        return y


class MmsSystem(System):
    """Meta MMS-TTS (facebook/mms-tts-lin) - comparison only: CC-BY-NC, never shipped."""

    def __init__(self, model_id: str):
        import torch
        from transformers import AutoTokenizer, VitsModel

        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.m = VitsModel.from_pretrained(model_id).eval()
        self.sample_rate = self.m.config.sampling_rate

    def synth(self, text):
        from lingala_tts.lingala_text import normalize

        inputs = self.tok(normalize(text), return_tensors="pt")
        with self.torch.no_grad():
            y = self.m(**inputs).waveform
        return y.detach().cpu().numpy().reshape(-1).astype(np.float32)


def make_system(name: str, spec: dict, cfg: dict) -> System:
    if spec["kind"] == "mms":
        return MmsSystem(spec["model_id"])
    if spec["kind"] == "onnx":
        return OnnxSystem(Path(spec["path"]).parent)
    if spec["kind"] == "coqui":
        if spec.get("path"):
            ck = Path(spec["path"])
            return CoquiSystem(ck, ck.parent / "config.json")
        from train_vits import fetch_base

        ck, cp = fetch_base(cfg["train_vits"]["base_url"], Path(cfg["paths"]["runs"]) / "base_openbible")
        return CoquiSystem(ck, cp)
    if spec["kind"] == "qwen3tts":
        return Qwen3System(Path(spec["path"]), cfg["train_llm"]["speaker_name"])
    raise ValueError(spec["kind"])


class SpeakerEncoder:
    def __init__(self, model_id: str):
        self.kind = "mfcc_proxy"
        try:
            from speechbrain.inference.speaker import EncoderClassifier

            self.enc = EncoderClassifier.from_hparams(model_id)
            self.kind = "ecapa"
        except Exception as e:
            print(f"[eval] ECAPA unavailable ({type(e).__name__}); using MFCC-statistics proxy")

    def embed(self, y: np.ndarray, sr: int) -> np.ndarray:
        import librosa

        y16 = librosa.resample(y, orig_sr=sr, target_sr=16000)
        if self.kind == "ecapa":
            import torch

            v = self.enc.encode_batch(torch.from_numpy(y16).unsqueeze(0)).squeeze().detach().cpu().numpy()
        else:
            m = librosa.feature.mfcc(y=y16, sr=16000, n_mfcc=24)
            v = np.concatenate([m.mean(1), m.std(1)])
        return v / (np.linalg.norm(v) + 1e-9)


def reference_voice(cfg: dict, enc: SpeakerEncoder, n: int = 30) -> np.ndarray | None:
    from lingala_tts.audio import load_mono
    from lingala_tts.manifest import read_manifest

    man = Path(cfg["paths"]["manifests"]) / "val.jsonl"
    if not man.exists():
        return None
    rows = [r for r in read_manifest(man) if r["domain"] == "bible"][:n]
    if not rows:
        return None
    v = np.mean([enc.embed(load_mono(r["audio"], 22050), 22050) for r in rows], axis=0)
    return v / (np.linalg.norm(v) + 1e-9)


def main() -> None:
    p = base_parser(__doc__)
    p.add_argument("--systems", nargs="+", default=None)
    p.add_argument("--no-asr", action="store_true", help="skip ASR CER (e.g. no HF access)")
    p.add_argument("--all-sentences", action="store_true", help="synthesize all 500 (for the MOS pool)")
    a = p.parse_args()
    cfg = load_config(a.config, a.overrides)
    ec = cfg["eval"]
    sents = load_sentences(ec["sentences"], heldout_only=not a.all_sentences)
    heldout = [s for s in sents if s["heldout_asr"] == "1"]
    out_root = Path("eval/results")
    asr = None
    if not a.no_asr:
        from lingala_tts.asr import load_asr

        asr = load_asr("hf_ctc", ec["asr_model"])
    enc = SpeakerEncoder(ec["speaker_model"])
    ref = reference_voice(cfg, enc)

    import soundfile as sf

    metrics = {}
    mpath = out_root / "metrics.json"
    if mpath.exists():
        metrics = json.loads(mpath.read_text())
    for name in a.systems or list(ec["systems"]):
        print(f"[eval] {name}")
        sysm = make_system(name, ec["systems"][name], cfg)
        d = out_root / name
        d.mkdir(parents=True, exist_ok=True)
        cers, sims, durs = [], [], []
        for s in sents:
            y = sysm.synth(s["text"])
            sf.write(d / f"{s['id']}.wav", y, sysm.sample_rate)
            durs.append(len(y) / sysm.sample_rate)
            if s in heldout:
                if ref is not None and len(y) > sysm.sample_rate // 2:
                    sims.append(float(enc.embed(y, sysm.sample_rate) @ ref))
                if asr is not None:
                    import librosa

                    y30 = y[: 30 * sysm.sample_rate]  # ASR memory guard (a runaway clip OOM'd a T4)
                    hyp = asr.transcribe([librosa.resample(y30, orig_sr=sysm.sample_rate, target_sr=16000)])[
                        0
                    ]
                    cers.append(cer(normalize_for_asr(s["text"]), normalize_for_asr(hyp)))
        cm, cci = mean_ci95(cers)
        sm, sci = mean_ci95(sims)
        metrics[name] = {
            "n_heldout": len(heldout),
            "asr_cer_mean": None if not cers else round(cm, 4),
            "asr_cer_ci95": None if not cers else round(cci, 4),
            "speaker_sim_mean": None if not sims else round(sm, 4),
            "speaker_sim_ci95": None if not sims else round(sci, 4),
            "speaker_sim_method": enc.kind if sims else None,
            "mean_duration_s": round(float(np.mean(durs)), 2),
            "asr_model": ec["asr_model"] if cers else None,
            "hit_length_cap": getattr(sysm, "capped", None),
            "n_synthesized": len(sents),
        }
        print(json.dumps(metrics[name], indent=2))
        mpath.write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
