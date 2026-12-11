import json

import numpy as np
import pytest

from lingala_tts.config import apply_overrides
from lingala_tts.metrics import cer, cosine, levenshtein, mean_ci95, wer
from lingala_tts.synth import CharTokenizer


def test_levenshtein_and_cer():
    assert levenshtein("kitten", "sitting") == 3
    assert cer("mbote", "mbote") == 0.0
    assert cer("mbote", "mbota") == pytest.approx(0.2)
    assert cer("", "") == 0.0
    assert wer("nazali malamu", "nazali malamu mingi") == pytest.approx(0.5)


def test_cosine_and_ci():
    assert cosine([1, 0], [1, 0]) == pytest.approx(1.0)
    assert cosine([1, 0], [0, 1]) == pytest.approx(0.0)
    m, ci = mean_ci95([4, 4, 4, 4])
    assert m == 4 and ci == 0


def test_config_overrides():
    cfg = {"clean": {"snr_min_db": 15.0}, "mix": {"speaker_selection": "similar"}}
    out = apply_overrides(cfg, ["clean.snr_min_db=20", "mix.speaker_selection=all", "new.key=true"])
    assert out["clean"]["snr_min_db"] == 20
    assert out["mix"]["speaker_selection"] == "all"
    assert out["new"]["key"] is True
    assert cfg["clean"]["snr_min_db"] == 15.0  # original untouched


def test_char_tokenizer_blank_interspersed(tmp_path):
    p = tmp_path / "tok.json"
    p.write_text(
        json.dumps({"char_to_id": {"a": 1, "b": 2, " ": 3, "é": 4}, "blank_id": 9, "add_blank": True})
    )
    tok = CharTokenizer.from_file(p)
    assert tok.encode("ab") == [9, 1, 9, 2, 9]
    assert tok.encode("aé") == [9, 1, 9, 4, 9]  # NFC: é is one symbol
    assert tok.encode("a?") == [9, 1, 9]  # unknown dropped


def test_align_decision():
    from align_check import decide

    assert decide(0.05, 0.3, 0.15) == "ok"
    assert decide(0.15, 0.3, 0.15) == "borderline"
    assert decide(0.30, 0.3, 0.15) == "borderline"
    assert decide(0.31, 0.3, 0.15) == "drop"


def _row(i, domain, dur, spk="s"):
    return {"id": str(i), "domain": domain, "duration": dur, "speaker": spk, "text": f"t{i}"}


def test_build_mix_fraction():
    from prepare_train import build_mix

    rows = [_row(i, "bible", 5.0) for i in range(300)] + [
        _row(1000 + i, "conversational", 5.0) for i in range(300)
    ]
    mix = build_mix(rows, 0.25, seed=1)
    conv = sum(r["duration"] for r in mix if r["domain"] != "bible")
    total = sum(r["duration"] for r in mix)
    assert 0.23 <= conv / total <= 0.27


def test_build_mix_speaker_filter():
    from prepare_train import build_mix

    rows = [_row(i, "bible", 5.0) for i in range(30)] + [
        _row(100 + i, "conversational", 5.0, spk="good" if i % 2 else "bad") for i in range(30)
    ]
    mix = build_mix(rows, 0.25, seed=1, allowed={"good"})
    assert all(r["speaker"] == "good" for r in mix if r["domain"] != "bible")


def test_dedupe():
    from clean import dedupe

    rows = [
        {"text": "Mbote", "duration": 1.23, "fp": "a"},
        {"text": "mbote ", "duration": 1.21, "fp": "b"},  # same text + length -> dup
        {"text": "Other", "duration": 2.0, "fp": "a"},  # same audio -> dup
        {"text": "Other", "duration": 3.0, "fp": "c"},
    ]
    kept, dropped = dedupe(rows)
    assert dropped == 2 and len(kept) == 2


audio = pytest.importorskip("lingala_tts.audio")


def test_snr_estimate_separates_clean_and_noisy():
    rng = np.random.default_rng(0)
    sr = 16000
    t = np.arange(sr * 3) / sr
    speech = (np.sin(2 * np.pi * 220 * t) * (np.sin(2 * np.pi * 2 * t) > 0)).astype(np.float32)
    clean = speech + 0.001 * rng.standard_normal(len(t)).astype(np.float32)
    noisy = speech + 0.5 * rng.standard_normal(len(t)).astype(np.float32)
    assert audio.estimate_snr_db(clean, sr) > 30
    assert audio.estimate_snr_db(noisy, sr) < 10


def test_fingerprint_stable_under_gain():
    rng = np.random.default_rng(1)
    y = rng.standard_normal(16000).astype(np.float32)
    assert audio.fingerprint(y, 16000) == audio.fingerprint(0.5 * y, 16000)


def test_loudness_normalize_hits_target():
    pytest.importorskip("pyloudnorm")
    import pyloudnorm as pyln

    rng = np.random.default_rng(2)
    sr = 22050
    y = (0.01 * rng.standard_normal(sr * 3)).astype(np.float32)
    out = audio.loudness_normalize(y, sr, -23.0, peak_limit=0.99)
    assert abs(pyln.Meter(sr).integrated_loudness(out) + 23.0) < 0.5


def test_silence_is_dropped():
    pytest.importorskip("webrtcvad")
    res = audio.clean_clip(np.zeros(22050 * 2, dtype=np.float32), 22050)
    assert res.audio is None


def test_newest_checkpoint_picks_highest_step(tmp_path):
    from hub_sync import newest_checkpoint

    for n in (1000, 20000, 3000):
        (tmp_path / f"checkpoint_{n}.pth").write_bytes(b"x")
    (tmp_path / "best_model.pth").write_bytes(b"x")
    assert newest_checkpoint(tmp_path).name == "checkpoint_20000.pth"
    llm = tmp_path / "llm"
    for n in (5, 40):
        (llm / f"checkpoint-step-{n}").mkdir(parents=True)
    assert newest_checkpoint(llm).name == "checkpoint-step-40"


class FakeHub:
    def __init__(self, existing=()):
        self.files = set(existing)
        self.commits = []

    def create_repo(self, *a, **k):
        pass

    def list_repo_files(self, repo, repo_type=None):
        return sorted(self.files)

    def upload_folder(self, repo_id, repo_type, folder_path, commit_message, allow_patterns=None):
        import fnmatch
        from pathlib import Path

        root = Path(folder_path)
        up = [p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()]
        if allow_patterns:
            up = [f for f in up if any(fnmatch.fnmatch(f, pat) for pat in allow_patterns)]
        self.files.update(up)
        self.commits.append((commit_message, len(up)))


def test_data_hub_push_is_chunked_and_resumable(tmp_path):
    from data_hub import push

    for i in range(7):
        f = tmp_path / "clean" / "src" / f"a{i}.flac"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"x")
    (tmp_path / "manifests").mkdir()
    (tmp_path / "manifests" / "train.jsonl").write_text("{}")
    (tmp_path / "raw_should_not_upload.txt").write_text("x")
    hub = FakeHub(existing={"clean/src/a0.flac"})
    assert push(hub, "r", tmp_path, chunk=3) == 6  # a0 already there
    assert [n for _, n in hub.commits] == [3, 3, 1]  # 2 audio chunks + manifests
    assert "manifests/train.jsonl" in hub.files and "raw_should_not_upload.txt" not in hub.files
    assert push(hub, "r", tmp_path, chunk=3) == 0  # resume: nothing left
