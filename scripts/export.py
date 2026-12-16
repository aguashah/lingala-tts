"""Step 7 - export a Coqui VITS checkpoint to ONNX (+ Core ML if feasible) for iOS.

Output dir (e.g. exports/vits_5b/):
  model.onnx            fp32 ONNX (inputs: input, input_lengths, scales -> output wav)
  model.int8.onnx       dynamic int8 quantized (smaller app bundle; verify by ear)
  tokenizer.json        char -> id map, blank id, add_blank (same for Python + iOS)
  meta.json             sample rate, provenance, license (CC-BY-SA-4.0) + attribution
  export_report.json    sizes, ONNX-vs-PyTorch check, Core ML status

    python scripts/export.py --checkpoint runs/<run>/best_model.pth --out exports/vits_5b
    python scripts/export.py --base --out exports/baseline_openbible
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from lingala_tts.config import base_parser, load_config
from lingala_tts.lingala_text import normalize

PROBE = "mbote, ozali malamu? ntalo ya mampa ezali boni lelo?"


def newest_ckpt(runs: Path) -> Path:
    cks = sorted(runs.rglob("checkpoint_*.pth"), key=lambda p: int(p.stem.split("_")[1]))
    best = sorted(runs.rglob("best_model*.pth"), key=lambda p: p.stat().st_mtime)
    if best:
        return best[-1]
    if cks:
        return cks[-1]
    raise FileNotFoundError(f"no checkpoint under {runs}")


def try_coreml(model, tok_ids: list[int], out: Path) -> str:
    """Best effort. VITS has data-dependent output length and random sampling, which
    makes Core ML conversion fragile; ONNX Runtime for iOS is the supported path."""
    try:
        import coremltools as ct  # noqa: F401
    except ImportError:
        return "skipped: coremltools not installed (pip install coremltools on macOS to try)"
    try:
        import torch

        class Wrap(torch.nn.Module):
            def __init__(self, m):
                super().__init__()
                self.m = m

            def forward(self, x):
                return self.m.inference(x)["model_outputs"]

        x = torch.tensor([tok_ids])
        traced = torch.jit.trace(Wrap(model.eval()), x, check_trace=False)
        import coremltools as ct

        mlm = ct.convert(
            traced,
            inputs=[ct.TensorType(name="input", shape=(1, ct.RangeDim(1, 1024)), dtype=np.int32)],
            convert_to="mlprogram",
        )
        mlm.save(str(out / "model.mlpackage"))
        return "ok (untested on device: verify output length/quality in Xcode)"
    except Exception as e:
        return (
            f"failed: {type(e).__name__}: {str(e)[:200]} -> use ONNX Runtime (onnxruntime-objc / -c) on iOS"
        )


def main() -> None:
    p = base_parser(__doc__)
    p.add_argument("--checkpoint", default=None, help="Coqui .pth (default: newest in runs/)")
    p.add_argument("--model-config", default=None, help="config.json next to the checkpoint by default")
    p.add_argument("--base", action="store_true", help="export the untouched openbible baseline")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    cfg = load_config(a.config, a.overrides)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    from TTS.tts.configs.vits_config import VitsConfig
    from TTS.tts.models.vits import Vits

    if a.base:
        from train_vits import fetch_base

        ckpt, mcfg = fetch_base(cfg["train_vits"]["base_url"], Path(cfg["paths"]["runs"]) / "base_openbible")
    else:
        ckpt = Path(a.checkpoint) if a.checkpoint else newest_ckpt(Path(cfg["paths"]["runs"]))
        mcfg = Path(a.model_config) if a.model_config else ckpt.parent / "config.json"
    c = VitsConfig()
    c.load_json(str(mcfg))
    model = Vits.init_from_config(c)
    model.load_checkpoint(c, str(ckpt), eval=True)

    tk = model.tokenizer
    vocab = tk.characters.vocab
    tokenizer_json = {
        "char_to_id": {
            ch: i for i, ch in enumerate(vocab) if ch not in ("<PAD>", "<EOS>", "<BOS>", "<BLNK>")
        },
        "blank_id": tk.characters.char_to_id(tk.characters.blank) if tk.add_blank else None,
        "pad_id": tk.characters.pad_id,
        "add_blank": bool(tk.add_blank),
        "unicode_form": "NFC",
        "lowercase": True,
    }
    (out / "tokenizer.json").write_text(
        json.dumps(tokenizer_json, ensure_ascii=False, indent=1), encoding="utf-8"
    )

    # sanity: our tokenizer == Coqui's tokenizer on normalized text
    from lingala_tts.synth import CharTokenizer

    probe = normalize(PROBE)
    ours = CharTokenizer(
        tokenizer_json["char_to_id"], tokenizer_json["blank_id"], tokenizer_json["add_blank"]
    ).encode(probe)
    assert ours == tk.text_to_ids(probe), "tokenizer mismatch between lingala_tts.synth and Coqui"

    t = time.time()
    model.export_onnx(output_path=str(out / "model.onnx"), verbose=False)
    add_durations_output(out / "model.onnx")
    export_s = time.time() - t
    meta = {
        "sample_rate": c.audio.sample_rate,
        "source_checkpoint": str(ckpt),
        "architecture": "VITS (Coqui)",
        "license": "CC-BY-SA-4.0",
        "attribution": "Lingala voice derived from BibleTTS / open.bible (Biblica) and Coqui openbible VITS; "
        "see ATTRIBUTION.md. Weights licensed CC BY-SA 4.0.",
        "speaker_id": 0 if model.num_speakers > 1 else None,
        "exported_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))

    # verify ONNX vs PyTorch (deterministic: zero noise)
    import onnxruntime as ort
    import torch

    sess = ort.InferenceSession(str(out / "model.onnx"), providers=["CPUExecutionProvider"])
    ids = np.array([ours], dtype=np.int64)
    scales = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    t = time.time()
    feeds = {"input": ids, "input_lengths": np.array([ids.shape[1]]), "scales": scales}
    if "sid" in [i.name for i in sess.get_inputs()]:
        feeds["sid"] = np.array([0], dtype=np.int64)  # speaker id 0 = the Bible voice
    wav_onnx = sess.run(None, feeds)[0].reshape(-1)
    onnx_s = time.time() - t
    model.inference_noise_scale, model.inference_noise_scale_dp, model.length_scale = 0.0, 0.0, 1.0
    with torch.no_grad():
        aux = {"speaker_ids": torch.tensor([0])} if model.num_speakers > 1 else {}
        wav_pt = (
            model.inference(torch.tensor(ids), aux_input=aux)["model_outputs"]
            .detach()
            .cpu()
            .numpy()
            .reshape(-1)
        )
    n = min(len(wav_onnx), len(wav_pt))
    corr = float(np.corrcoef(wav_onnx[:n], wav_pt[:n])[0, 1]) if n > 100 else float("nan")

    q_status = "skipped"
    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        quantize_dynamic(str(out / "model.onnx"), str(out / "model.int8.onnx"), weight_type=QuantType.QInt8)
        q_status = "ok"
    except Exception as e:
        q_status = f"failed: {e}"

    coreml = try_coreml(model, ours, out) if cfg["export"]["coreml"] == "try" else "skipped by config"
    mb = lambda f: round((out / f).stat().st_size / 2**20, 1) if (out / f).exists() else None  # noqa: E731
    report = {
        "onnx_mb": mb("model.onnx"),
        "onnx_int8_mb": mb("model.int8.onnx"),
        "int8": q_status,
        "export_seconds": round(export_s, 1),
        "probe_audio_seconds": round(len(wav_onnx) / c.audio.sample_rate, 2),
        "onnx_cpu_rtf": round(onnx_s / max(1e-6, len(wav_onnx) / c.audio.sample_rate), 3),
        "onnx_vs_torch_len": [len(wav_onnx), len(wav_pt)],
        "onnx_vs_torch_corr": round(corr, 4),
        "coreml": coreml,
    }
    (out / "export_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


def add_durations_output(onnx_path) -> None:
    """Expose VITS per-token durations (frames; x256 = samples) as a 2nd output, 'durations'.

    Needed for word mode: short inputs are said inside a carrier sentence and the carrier is
    cut off at the exact token boundary. Adds an Identity node, so the waveform is unchanged.
    """
    import onnx

    m = onnx.load(str(onnx_path))
    if "durations" in [o.name for o in m.graph.output]:
        return
    idx, ceil = next((i, n) for i, n in enumerate(m.graph.node) if n.op_type == "Ceil")
    m.graph.node.insert(idx + 1, onnx.helper.make_node("Identity", [ceil.output[0]], ["durations"]))
    m.graph.output.append(onnx.helper.make_tensor_value_info("durations", onnx.TensorProto.FLOAT, None))
    onnx.save(m, str(onnx_path))


if __name__ == "__main__":
    main()
