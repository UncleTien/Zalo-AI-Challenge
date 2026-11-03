# Kaggle GPU SLM workflow

Notebook: [`notebooks/kaggle_lifemate_submission.ipynb`](../notebooks/kaggle_lifemate_submission.ipynb)

## Kaggle setup

Attach three inputs:

1. A source-code Dataset containing this repository, including `src/`, `scripts/`,
   `requirements.lock`, and `scripts/kaggle_lifemate_runtime.py`.
2. A Qwen3.5-4B Model/Dataset containing the complete local checkpoint at
   revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`. Both safetensors shards
   must be present beside `model.safetensors.index.json`.
3. A LifeMate data Dataset containing `public_test/`, its audio and environment
   directories, and `public_test/zaic_tools/`.

Enable a GPU accelerator. The notebook discovers input mount names instead of
assuming them. It checks GPU VRAM, shard completeness, and model parameter
limits before loading Qwen.

## Execution order

Run the notebook cell once. It performs:

- GPU/dependency and asset preflight;
- Qwen safetensors parameter verification;
- real Gipformer ASR smoke test;
- real Qwen greedy text-generation smoke test;
- one end-to-end public sample through ASR → Agent → ToolEnv;
- all 634 public samples with resumable JSONL progress;
- independent submission validation.

The model is loaded with `local_files_only=True`; no model download or external
inference API is used by the notebook.

## Output

Artifacts are written to `/kaggle/working/result/`:

```text
submission.jsonl
public_test_report.json
inference_errors.json
submission_validation.json
parameter_report.json
sample_smoke.json
llm_smoke.json
logs/
```

The notebook prints `SUBMISSION_VALID = true` only when all public IDs are
present exactly once, every row has exactly `id`, `tool_calls`, and `state_hash`,
all calls have the expected structure, and each state hash is 64 lowercase hex
characters.

Download `submission.jsonl` and `public_test_report.json` from the Kaggle output
panel. Do not edit the submission manually; if validation fails, inspect
`inference_errors.json` and rerun the notebook with the same mounted inputs.

## Offline release note

Kaggle is used only to prepare and execute inference. The final competition
Docker image must contain the exact source, model shards, Gipformer assets,
`zaic_tools`, and pinned dependencies so it can run with `--network none`.
