"""`lingala-tts "Mbote, ozali malamu?" -o out.wav`"""

from __future__ import annotations

import argparse
import os
import sys

DEFAULT_MODEL_DIR = os.environ.get("LINGALA_TTS_MODEL", "exports/vits_5b")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="lingala-tts", description="Lingala text-to-speech (ONNX)")
    p.add_argument("text", nargs="?", help="Lingala text; reads stdin if omitted")
    p.add_argument("-o", "--output", default="out.wav")
    p.add_argument(
        "-m", "--model-dir", default=DEFAULT_MODEL_DIR, help="dir with model.onnx + tokenizer.json"
    )
    p.add_argument("--speed", type=float, default=1.0, help=">1 is faster")
    p.add_argument("--noise", type=float, default=0.6)
    p.add_argument(
        "--noise-w", type=float, default=0.3, help="duration randomness; higher = more random word emphasis"
    )
    p.add_argument(
        "--no-word-mode", action="store_true", help="say 1-2 word inputs bare, without the carrier sentence"
    )
    p.add_argument("--print-normalized", action="store_true")
    a = p.parse_args(argv)

    text = a.text if a.text is not None else sys.stdin.read()
    if not text.strip():
        p.error("no text given")

    from .lingala_text import normalize

    if a.print_normalized:
        print(normalize(text))

    import soundfile as sf

    from .synth import OnnxVits

    tts = OnnxVits(a.model_dir)
    wav = tts.synthesize(
        text,
        noise_scale=a.noise,
        length_scale=1.0 / a.speed,
        noise_scale_w=a.noise_w,
        word_mode=False if a.no_word_mode else None,
    )
    sf.write(a.output, wav, tts.sample_rate)
    print(f"wrote {a.output} ({len(wav) / tts.sample_rate:.2f} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
