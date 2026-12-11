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
    """In-memory stand-in for HfApi + hf_hub_download (counts API calls)."""

    def __init__(self, store):
        self.store = store  # repo path -> local file path
        self.calls = 0

    def create_repo(self, *a, **k):
        self.calls += 1

    def list_repo_files(self, repo, repo_type=None):
        self.calls += 1
        return sorted(self.store)

    def upload_file(self, path_or_fileobj, path_in_repo, repo_id, repo_type, commit_message):
        import shutil
        from pathlib import Path

        self.calls += 1
        dst = Path(self.root) / path_in_repo
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(path_or_fileobj, dst)
        self.store[path_in_repo] = str(dst)

    def upload_folder(self, repo_id, repo_type, folder_path, commit_message, allow_patterns=None):
        import fnmatch
        import shutil
        from pathlib import Path

        self.calls += 1
        root = Path(folder_path)
        for p in root.rglob("*"):
            rel = p.relative_to(root).as_posix()
            if p.is_file() and any(fnmatch.fnmatch(rel, pat) for pat in allow_patterns or ["*"]):
                dst = Path(self.root) / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(p, dst)
                self.store[rel] = str(dst)

    def download(self, repo, name, repo_type=None, token=None):
        self.calls += 1
        return self.store[name]


def test_data_hub_shards_roundtrip_with_few_requests(tmp_path):
    from data_hub import pull, push

    src = tmp_path / "src"
    for i in range(7):
        f = src / "clean" / ("a" if i < 4 else "b") / f"x{i}.flac"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(bytes([i]) * 10)
    (src / "manifests").mkdir()
    (src / "manifests" / "train.jsonl").write_text("{}")
    (src / "raw_should_not_upload.txt").write_text("x")
    hub = FakeHub({})
    hub.root = str(tmp_path / "hub")
    push(hub, "r", src, per_shard=3)
    assert sorted(k for k in hub.store if k.startswith("shards/")) == [
        "shards/clean_000.tar",
        "shards/clean_001.tar",
        "shards/clean_002.tar",
    ]
    assert "manifests/train.jsonl" in hub.store and "raw_should_not_upload.txt" not in hub.store
    hub.calls = 0
    dst = tmp_path / "dst"
    assert pull(hub, "r", dst, download=hub.download) == 3
    assert hub.calls <= 5  # 1 listing + 3 shards + 1 manifest, independent of clip count
    assert (dst / "clean" / "b" / "x6.flac").read_bytes() == bytes([6]) * 10
    assert (dst / "manifests" / "train.jsonl").read_text() == "{}"


def test_data_hub_push_manifests_only_skips_audio(tmp_path):
    from data_hub import push

    src = tmp_path / "src"
    (src / "clean" / "a").mkdir(parents=True)
    (src / "clean" / "a" / "x.flac").write_bytes(b"x")
    (src / "manifests").mkdir()
    (src / "manifests" / "aligned.jsonl").write_text("{}")
    hub = FakeHub({})
    hub.root = str(tmp_path / "hub")
    push(hub, "r", src, audio=False)
    assert sorted(hub.store) == ["manifests/aligned.jsonl"]


def test_data_hub_pull_without_shards_fails_clearly(tmp_path):
    from data_hub import pull

    hub = FakeHub({"clean/a/x.flac": "nowhere"})
    with pytest.raises(SystemExit, match="no shards"):
        pull(hub, "r", tmp_path, download=hub.download)


def test_ingest_folder_pairs_audio_and_text_and_skips_test(tmp_path):
    import soundfile as sf
    from download import ingest_folder

    y = np.zeros(22050, dtype=np.float32)
    for split, stem, text in [
        ("train", "MAT_001_001", "Buku ya libota"),
        ("dev", "MAT_001_002", "Abraham"),
        ("test", "MAT_001_003", "held out"),
        ("train", "NO_TEXT", None),
    ]:
        d = tmp_path / "lingala" / split
        d.mkdir(parents=True, exist_ok=True)
        sf.write(d / f"{stem}.flac", y, 22050)
        if text:
            (d / f"{stem}.txt").write_text(text, encoding="utf-8")
    src = {"domain": "bible", "license": "CC-BY-SA-4.0", "speaker": "bibletts_lin"}
    rows = ingest_folder(tmp_path, "bibletts", src, max_hours=None, seed=1)
    assert sorted(r["text"] for r in rows) == ["Abraham", "Buku ya libota"]
    assert all(r["duration"] == 1.0 and r["domain"] == "bible" for r in rows)


def test_mos_scoring(tmp_path, monkeypatch, capsys):
    import csv

    from make_mos_sheet import score

    monkeypatch.chdir(tmp_path)
    (tmp_path / "eval").mkdir()
    with open("eval/mos_key.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["clip_id", "system", "sentence_id", "category"])
        w.writerows([["c1", "A", "s1", "x"], ["c2", "B", "s1", "x"]])
    with open("r1.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "clip_id",
                "audio_file",
                "text",
                "naturalness_1to5",
                "sounds_foreign_Y_N",
                "tone_errors_count",
                "comment",
            ]
        )
        w.writerows([["c1", "", "", "5", "N", "0", ""], ["c2", "", "", "2", "y", "3", ""]])
    score(["r1.csv"])
    out = capsys.readouterr().out.splitlines()
    assert out[2].startswith("| A | 5.00") and "0%" in out[2]
    assert out[3].startswith("| B | 2.00") and "100%" in out[3] and "3.00" in out[3]


def test_download_hf_streams_parquet(tmp_path, monkeypatch):
    datasets = pytest.importorskip("datasets")
    import io

    import download
    import soundfile as sf

    buf = io.BytesIO()
    sf.write(buf, np.zeros(32000, dtype=np.float32), 16000, format="FLAC")
    rows = {
        "id": ["u1", "u2", "u3"],
        "transcription": ["mbote", "", "ozali malamu"],
        "speaker_id": ["s1", "s1", "s2"],
        "language": ["ln", "ln", "fr"],
        "audio": [{"bytes": buf.getvalue(), "path": f"u{i}.flac"} for i in range(3)],
    }
    pq = tmp_path / "train.parquet"
    datasets.Dataset.from_dict(rows).cast_column("audio", datasets.Audio()).to_parquet(str(pq))
    real = datasets.load_dataset
    monkeypatch.setattr(
        datasets,
        "load_dataset",
        lambda *a, **k: real("parquet", data_files=str(pq), split="train", streaming=True),
    )
    src = {
        "repo": "x/y",
        "config": None,
        "splits": ["train"],
        "text_field": "transcription",
        "license": "CC-BY-4.0",
        "domain": "conversational",
        "language_filter": {"field": "language", "value": "ln"},
    }
    out = download.download_hf("waxal", src, tmp_path / "raw", max_hours=None, seed=1)
    assert [r["text"] for r in out] == ["mbote"]  # empty text and non-ln rows dropped
    assert out[0]["duration"] == 2.0 and out[0]["speaker"] == "waxal_s1"
    assert (tmp_path / "raw" / "waxal" / "u1.flac").exists()


def test_resolve_repo_uses_token_owner(monkeypatch):
    import hub_sync

    class Api:
        def whoami(self):
            return {"name": "junoplans"}

    monkeypatch.setattr(hub_sync, "_api", lambda: Api())
    assert hub_sync.resolve_repo("me/lingala-tts-checkpoints") == "junoplans/lingala-tts-checkpoints"
    assert hub_sync.resolve_repo("org/x") == "org/x"
