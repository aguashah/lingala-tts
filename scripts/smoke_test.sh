#!/usr/bin/env bash
# End-to-end smoke test on ~1 h of data, CPU only.
#   bash scripts/smoke_test.sh                 # real data subset (needs huggingface.co + openslr.org)
#   SMOKE_SYNTHETIC=1 bash scripts/smoke_test.sh   # no network to data hosts: synthetic 1 h set
# Outputs: data/manifests/*_report.json, exports/, eval/results/metrics.json,
#          eval/mos_sheet.csv, results/smoke_results.{json,md}
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="src:scripts${PYTHONPATH:+:$PYTHONPATH}"
CFG=(--config config.yaml)
STEPS="${SMOKE_STEPS:-30}"

step() { echo; echo "=== $* ==="; }

step "0. eval set"
python scripts/make_eval_set.py

if [[ "${SMOKE_SYNTHETIC:-0}" == "1" ]]; then
  step "1. data (synthetic, no network to data hosts)"
  [[ -f exports/baseline_openbible/model.onnx ]] || python scripts/export.py "${CFG[@]}" --base --out exports/baseline_openbible
  [[ -f data/manifests/raw_smoke_conv.jsonl ]] || python scripts/make_smoke_data.py "${CFG[@]}" --n-bible 400 --n-conv 160
  ALIGN=(--set align_check.backend=none)
  SEL=(--set mix.speaker_selection=all)
  ASR_FLAG=(--no-asr)
else
  step "1. download (1 h subset: 0.75 h BibleTTS-equivalent cap per source)"
  python scripts/download.py "${CFG[@]}" --set subset.max_hours_per_source=0.4
  ALIGN=()
  SEL=()
  ASR_FLAG=()
fi

step "2. clean"
python scripts/clean.py "${CFG[@]}" --set clean.workers=2

step "3. align-check"
python scripts/align_check.py "${CFG[@]}" "${ALIGN[@]}"

step "4. text normalization"
python scripts/normalize_text.py "${CFG[@]}"

step "5a. training mix"
python scripts/prepare_train.py "${CFG[@]}" "${SEL[@]}"

step "5b. VITS fine-tune (CPU, ${STEPS} steps - plumbing check only)"
rm -rf runs/vits_5b-* 2>/dev/null || true
python scripts/train_vits.py "${CFG[@]}" --smoke --max-steps "$STEPS" --no-hub || [[ $? == 130 ]]

step "5c. LLM data prep (training itself needs a GPU)"
python scripts/train_llm.py "${CFG[@]}" --prepare-only --no-hub

step "7. export"
CKPT=$(ls -t runs/vits_5b-*/checkpoint_*.pth | head -1)
python scripts/export.py "${CFG[@]}" --checkpoint "$CKPT" --out exports/vits_5b
python scripts/export.py "${CFG[@]}" --base --out exports/baseline_openbible

step "6. evaluate + MOS sheet"
python scripts/evaluate.py "${CFG[@]}" "${ASR_FLAG[@]}" --systems baseline_openbible vits_5b
python scripts/evaluate.py "${CFG[@]}" "${ASR_FLAG[@]}" --all-sentences --systems baseline_openbible vits_5b >/dev/null
python scripts/make_mos_sheet.py "${CFG[@]}"

step "CLI"
python -m lingala_tts.cli "Mbote, ozali malamu?" -o exports/cli_test.wav -m exports/vits_5b --print-normalized

step "report"
python scripts/smoke_report.py
