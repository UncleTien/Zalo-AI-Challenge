# OpenAI API track

The API runner is isolated from the local Qwen planner and does not alter the
SLM/LLM submission path. It uses the same ASR, `AgentLoop`, ToolEnv adapter,
schema validation, state hash, and submission writer.

## Smoke test

```bash
PYTHONPATH=. python3 scripts/run_openai_smoke.py
```

## One public sample

```bash
PYTHONPATH=. python3 scripts/run_openai_public_test.py --limit 1
```

## Full public test

```bash
PYTHONPATH=. python3 scripts/run_openai_public_test.py \
  --output result/openai_submission.jsonl \
  --report result/openai_public_test_report.json \
  --errors result/openai_inference_errors.json
```

The runner reads `OPENAI_API_KEY` from `.env` (or the process environment).
Never commit `.env`, print the key, or use this API runner for training. Full
execution makes API requests and may incur charges. Confirm the competition's
final-track/offline rules before submitting API-generated results.
