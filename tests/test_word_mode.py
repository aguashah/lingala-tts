"""Word mode: 1-2 word inputs are said inside a carrier sentence and cut out."""

from pathlib import Path

import numpy as np
import pytest

MODEL = Path(__file__).resolve().parents[1] / "exports" / "vits_5b"
pytestmark = pytest.mark.skipif(not (MODEL / "model.onnx").exists(), reason="no exported model")


def test_short_input_uses_word_mode_and_long_input_does_not():
    from lingala_tts.synth import OnnxVits

    m = OnnxVits(MODEL)
    assert "durations" in [o.name for o in m.sess.get_outputs()]
    word = m.synthesize("zando")
    carrier_only = m.synthesize("Liloba oyo ezali zando.", word_mode=False)
    # the cut-out word is a short clip, much shorter than the carrier sentence
    assert 0.3 * m.sample_rate < len(word) < 0.6 * len(carrier_only)
    assert np.isfinite(word).all() and np.abs(word).max() > 0.05
    long = m.synthesize("Mbote na bino baninga, bozali malamu?")
    assert len(long) > len(word)
