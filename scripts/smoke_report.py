"""Collect the per-stage reports into results/smoke_results.{json,md} (README table source)."""

from __future__ import annotations

import json
from pathlib import Path


def load(p: str) -> dict:
    f = Path(p)
    return json.loads(f.read_text()) if f.exists() else {}


def main() -> None:
    man = Path("data/manifests")
    r = {
        "clean": load(man / "clean_report.json"),
        "align": load(man / "align_report.json"),
        "normalize": load(man / "normalize_report.json"),
        "mix": load(man / "mix_report.json"),
        "export_vits_5b": load("exports/vits_5b/export_report.json"),
        "export_baseline": load("exports/baseline_openbible/export_report.json"),
        "eval": load("eval/results/metrics.json"),
    }
    out = Path("results")
    out.mkdir(exist_ok=True)
    (out / "smoke_results.json").write_text(json.dumps(r, indent=2))

    c, m, e = r["clean"], r["mix"], r["eval"]
    fmt = lambda v: "n/a" if v is None else v  # noqa: E731
    lines = [
        "| Stage | Metric | Value |",
        "|---|---|---|",
        f"| clean | input → kept utterances | {c.get('input')} → {c.get('kept')} ({c.get('kept_hours')} h) |",
        f"| clean | dropped by reason | {', '.join(f'{k}: {v}' for k, v in c.get('by_reason', {}).items() if k != 'kept')} |",
        f"| align-check | status | {'skipped (no ASR access in smoke env)' if r['align'].get('skipped') else r['align']} |",
        f"| normalize | utterances / share with tone marks | {r['normalize'].get('kept')} / {r['normalize'].get('share_with_tone_marks')} |",
        f"| mix | train h (bible / conversational) | {m.get('train_hours')} ({m.get('bible_hours')} / {m.get('conversational_hours')}), conv. share {m.get('conversational_fraction')} |",
        f"| export | ONNX fp32 / int8 size (MB) | {r['export_vits_5b'].get('onnx_mb')} / {r['export_vits_5b'].get('onnx_int8_mb')} |",
        f"| export | ONNX CPU real-time factor | {r['export_vits_5b'].get('onnx_cpu_rtf')} |",
        f"| export | ONNX vs PyTorch waveform corr. | {r['export_vits_5b'].get('onnx_vs_torch_corr')} |",
        f"| export | Core ML | {r['export_vits_5b'].get('coreml')} |",
    ]
    for name, v in e.items():
        lines.append(
            f"| eval: {name} | ASR CER / speaker sim ({fmt(v.get('speaker_sim_method'))}) / mean dur | "
            f"{fmt(v.get('asr_cer_mean'))} / {fmt(v.get('speaker_sim_mean'))} / {v.get('mean_duration_s')} s |"
        )
    (out / "smoke_results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
