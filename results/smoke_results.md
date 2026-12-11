| Stage | Metric | Value |
|---|---|---|
| clean | input → kept utterances | 565 → 544 (0.795 h) |
| clean | dropped by reason | low_snr: 13, too_short: 3, duplicate: 5 |
| align-check | status | skipped (no ASR access in smoke env) |
| normalize | utterances / share with tone marks | 544 / {'smoke_bible': 0.0, 'smoke_conv': 0.0} |
| mix | train h (bible / conversational) | 0.709 (0.529 / 0.18), conv. share 0.254 |
| export | ONNX fp32 / int8 size (MB) | 108.9 / 36.5 |
| export | ONNX CPU real-time factor | 0.47 |
| export | ONNX vs PyTorch waveform corr. | 1.0 |
| export | Core ML | skipped: coremltools not installed (pip install coremltools on macOS to try) |
| eval: baseline_openbible | ASR CER / speaker sim (mfcc_proxy) / mean dur | n/a / 0.9935 / 3.17 s |
| eval: vits_5b | ASR CER / speaker sim (mfcc_proxy) / mean dur | n/a / 0.9957 / 2.66 s |
