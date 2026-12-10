"""Audio cleaning primitives: resample, loudness, VAD trim, SNR estimate, fingerprint.

Heavy deps (librosa, pyloudnorm, webrtcvad) are imported lazily so the package
imports fine in CI with only the core dependencies.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np


def load_mono(path: str, sr: int) -> np.ndarray:
    import librosa

    y, _ = librosa.load(path, sr=sr, mono=True)
    return y.astype(np.float32)


def resample(y: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return y.astype(np.float32)
    import librosa

    return librosa.resample(y.astype(np.float32), orig_sr=sr_in, target_sr=sr_out)


def loudness_normalize(
    y: np.ndarray, sr: int, target_lufs: float = -23.0, peak_limit: float = 0.97
) -> np.ndarray:
    """Integrated-loudness normalization (ITU-R BS.1770) with a peak ceiling."""
    import pyloudnorm as pyln

    meter = pyln.Meter(sr, block_size=min(0.4, max(0.1, len(y) / sr / 2)))
    lufs = meter.integrated_loudness(y)
    if not np.isfinite(lufs):
        return y
    out = y * (10 ** ((target_lufs - lufs) / 20.0))
    peak = float(np.max(np.abs(out))) if out.size else 0.0
    if peak > peak_limit:
        out = out * (peak_limit / peak)
    return out.astype(np.float32)


def _frames_16k(y: np.ndarray, sr: int, frame_ms: int = 30) -> tuple[np.ndarray, int]:
    y16 = resample(y, sr, 16000)
    pcm = (np.clip(y16, -1, 1) * 32767).astype(np.int16)
    n = 16000 * frame_ms // 1000
    k = len(pcm) // n
    return pcm[: k * n].reshape(k, n), n


def vad_flags(y: np.ndarray, sr: int, aggressiveness: int = 2, frame_ms: int = 30) -> np.ndarray:
    import webrtcvad

    vad = webrtcvad.Vad(aggressiveness)
    frames, _ = _frames_16k(y, sr, frame_ms)
    return np.array([vad.is_speech(f.tobytes(), 16000) for f in frames], dtype=bool)


def vad_trim(
    y: np.ndarray, sr: int, aggressiveness: int = 2, pad_ms: int = 120, frame_ms: int = 30
) -> np.ndarray:
    """Trim leading/trailing non-speech; keeps internal pauses."""
    flags = vad_flags(y, sr, aggressiveness, frame_ms)
    if not flags.any():
        return y[:0]
    idx = np.flatnonzero(flags)
    start = max(0, idx[0] * frame_ms - pad_ms) * sr // 1000
    end = min(len(y), ((idx[-1] + 1) * frame_ms + pad_ms) * sr // 1000)
    return y[start:end]


def estimate_snr_db(y: np.ndarray, sr: int, flags: np.ndarray | None = None, frame_ms: int = 30) -> float:
    """Rough SNR: speech-frame energy vs non-speech (or quietest 10%) energy."""
    n = sr * frame_ms // 1000
    k = len(y) // n
    if k < 4:
        return float("inf")
    e = (y[: k * n].reshape(k, n) ** 2).mean(axis=1) + 1e-12
    if flags is not None and len(flags) >= k:
        f = flags[:k]
        if f.any() and (~f).sum() >= 3:
            return float(10 * np.log10(e[f].mean() / e[~f].mean()))
    s = np.sort(e)
    noise = s[: max(1, k // 10)].mean()
    speech = s[-max(1, k // 2) :].mean()
    return float(10 * np.log10(speech / noise))


def fingerprint(y: np.ndarray, sr: int) -> str:
    """Coarse content hash: 50 Hz energy envelope, quantized. Catches re-encoded duplicates."""
    hop = max(1, sr // 50)
    k = len(y) // hop
    if k == 0:
        return hashlib.md5(b"").hexdigest()
    env = np.sqrt((y[: k * hop].reshape(k, hop) ** 2).mean(axis=1))
    env = env / (env.max() + 1e-9)
    q = np.round(env * 8).astype(np.uint8)
    return hashlib.md5(q.tobytes()).hexdigest()


@dataclass
class CleanResult:
    audio: np.ndarray | None
    duration: float
    snr_db: float
    voiced_ratio: float
    reason: str | None  # None = kept


def clean_clip(
    y: np.ndarray,
    sr: int,
    *,
    target_lufs: float = -23.0,
    peak_limit: float = 0.97,
    min_sec: float = 1.0,
    max_sec: float = 15.0,
    vad_aggressiveness: int = 2,
    vad_pad_ms: int = 120,
    snr_min_db: float = 15.0,
    max_voiced_ratio: float = 0.995,
) -> CleanResult:
    if y.size == 0:
        return CleanResult(None, 0.0, 0.0, 0.0, "empty")
    flags = vad_flags(y, sr, vad_aggressiveness)
    snr = estimate_snr_db(y, sr, flags)
    voiced = float(flags.mean()) if flags.size else 0.0
    t = vad_trim(y, sr, vad_aggressiveness, vad_pad_ms)
    dur = len(t) / sr
    if dur < min_sec:
        return CleanResult(None, dur, snr, voiced, "too_short")
    if dur > max_sec:
        return CleanResult(None, dur, snr, voiced, "too_long")
    if snr < snr_min_db:
        return CleanResult(None, dur, snr, voiced, "low_snr")
    if dur > 5 and voiced > max_voiced_ratio:
        return CleanResult(None, dur, snr, voiced, "no_pauses_music_suspect")
    out = loudness_normalize(t, sr, target_lufs, peak_limit)
    return CleanResult(out, dur, snr, voiced, None)
