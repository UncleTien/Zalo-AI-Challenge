# Evaluation protocols and evidence

## Task completion

The project technical report records two historical 634-sample submission results, 12.54/100 for Gipformer plus Qwen3.5 and 12.39/100 for the router, duplicate-call feedback, and deadline variant. A separate 589-row submission received 6.86/100 under partial coverage. The subset received a score on a different sample scope and is excluded from the full-run table. The surviving evidence is a project report entry. A leaderboard snapshot and exact checkpoint linkage are unavailable.

The internal scorer replays calls in order and checks the resulting state. Tool-call F1 is computed from one-to-one matches where the scoring protocol permits it. Parameters marked fuzzy use token F1 greater than 0.6 and the implementation uses whitespace tokens. The logger and state hash come from the challenge environment. [`evaluation/scorer.py`](../evaluation/scorer.py) implements the local checks.

The saved submission validation summary reports 634 expected and 634 emitted rows, zero duplicate, missing or unexpected IDs, and zero parse or schema errors. This establishes format and coverage for the archived API submission. External task correctness requires the challenge evaluator. [`scripts/validate_submission.py`](../scripts/validate_submission.py) reproduces the format check with authorized files.

## Speech recognition

Each saved ONNX summary covers the same 146 samples held out from the challenge training split. The benchmark normalizes text with NFC, lowercasing and whitespace normalization, and retains punctuation. Values below are percentages from the aggregate JSON summaries. Separate experiment logs using a punctuation-free protocol are outside this table.

| Model | Search | WER | CER | Local source artifact |
| --- | --- | ---: | ---: | --- |
| Pretrained INT8 | Greedy | 28.1353 | 15.3040 | `gipformer_baseline_onnx_valid_report.json` |
| Fine-tuned INT8 | Greedy | 27.0965 | 15.2534 | `gipformer_finetune_onnx_valid_report.json` |
| Fine-tuned FP32 | Greedy | 25.8350 | 14.3440 | `gipformer_finetune_onnx_fp32_valid_report.json` |

The INT8 model is the documented default. FP32 had the lowest WER and CER in this protocol. A matched end-to-end replay is needed to measure any benefit for tool use. Benchmark code is available in [`scripts/benchmark_manifest_asr.py`](../scripts/benchmark_manifest_asr.py).
