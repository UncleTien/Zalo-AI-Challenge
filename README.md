# Zalo AI Challenge

![LifeMate at Zalo AI Challenge 2026, Topic 1. A Vietnamese voice request moves through transcription, planning, and tool execution.](docs/assets/lifemate-banner.svg)

**LifeMate is a Vietnamese voice agent built for Topic 1 of Zalo AI Challenge 2026.** It combines the transcript with recent dialogue and available tools, then executes the plan step by step across simulated apps.

[How it works](#how-it-works) · [Evaluation](#evaluation) · [Quick start](#quick-start) · [Repository map](#repository-map)

![Technology stack: Python 3.11, Gipformer 1.5, ONNX, and Qwen3.5-4B](docs/assets/lifemate-stack.svg)

## How it works

Topic 1 of the Zalo AI Challenge evaluates whether a voice agent leaves the simulated apps in the expected state. Requests can span calendars, messages, weather, and commerce. They may depend on an earlier turn, the current time, or a previous lookup. [Challenge overview](https://challenge.zalo.ai/)

![LifeMate workflow. Load the request, transcribe the audio, and plan an action. Tool results feed back into planning. When the agent finishes or reaches its budget, it writes the call log and state hash.](docs/assets/end-to-end-workflow.svg)

| Stage | What LifeMate does |
| --- | --- |
| Speech recognition | Converts audio to mono at 16 kHz and transcribes it with Gipformer 1.5 RNN-T through sherpa-onnx. The default configuration uses a fine-tuned INT8 export with greedy decoding. |
| Context and planning | Builds a request from the transcript, recent dialogue, time, available profile fields, and installed tool schemas. The local track runs Qwen via Transformers or Ollama and can retrieve examples from an authorized training split. The API track uses an OpenAI planner. |
| Tool execution | Checks structured calls before execution and feeds observations back to the planner. The loop limits repeated calls, retries, and turns. It can request missing information through a challenge system tool. |
| Submission | Writes each sample ID, call log, and ToolEnv state hash to JSONL. The public-test runner supports resuming, and an independent validator checks schema and coverage. |

<details>
<summary>System architecture and diagram sources</summary>

<img src="docs/assets/system-architecture.svg" width="520" alt="Architecture diagram showing Gipformer, the context builder, planner backends, the agent loop, and ToolEnv validation and execution.">

[Architecture in Mermaid](docs/diagrams/system-architecture.mmd) · [Workflow in Mermaid](docs/diagrams/end-to-end-workflow.mmd)

</details>

## Evaluation

![Gipformer word error rate over the same 146 validation recordings. Pretrained INT8 28.14%, fine-tuned INT8 27.10%, and fine-tuned FP32 25.84%. Lower is better.](docs/assets/asr-validation.svg)

The ASR adaptation used 1,399 training examples and 146 held-out examples from the challenge training split. It froze the encoder and tuned the decoder, joiner, and two projection layers. All rows use greedy ONNX decoding on the same validation set.

| ASR configuration | WER ↓ | CER ↓ |
| --- | ---: | ---: |
| Pretrained INT8 | 28.14% | 15.30% |
| Fine-tuned INT8 | 27.10% | 15.25% |
| Fine-tuned FP32 | **25.84%** | **14.34%** |

**End-to-end checks.** The archived API submission passed JSONL schema and ID coverage validation for all 634 rows. State-replay diagnostics compare the final state and tool calls. [Evaluation protocols and evidence](docs/lifemate-evaluation.md)

## Quick start

Install the pinned dependencies with Python 3.11. Full inference requires an authorized challenge package, a compatible Gipformer ONNX export, and a Qwen3.5-4B snapshot for the Transformers planner.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.lock

python -m scripts.run_public_test \
  --dataset-root /path/to/challenge-package \
  --gipformer-model-dir /path/to/gipformer-onnx \
  --qwen-model-dir /path/to/Qwen3.5-4B \
  --limit 1 --output result/local-smoke.jsonl

python -m scripts.validate_submission \
  --dataset-root /path/to/challenge-package \
  --submission result/local-smoke.jsonl --allow-subset
```

Use a fresh output file for a full run. Omit `--limit` for inference and `--allow-subset` for validation.

<details>
<summary>Data layout, model options, and API track</summary>

- **Challenge package.** The dataset root must include `public_test/public_test.jsonl`, the associated audio and environment files, and `public_test/zaic_tools/`. An authorized `train/` split can supply retrieval examples. For the official ToolEnv tests, put the package under `train+public_test/` and add its `public_test/` directory to `PYTHONPATH`. Keep challenge assets in authorized storage.
- **Models.** The ONNX directory needs the encoder, decoder, and joiner for the selected precision, plus `tokens.txt`. The default bundle path is `artifacts/gipformer-zca-lifemate/`. The default Transformers path is `models/Qwen3.5-4B/` and needs the complete snapshot and tokenizer. Choose the FP32 export with `--asr-quantize fp32`, beam search with `--asr-decoding modified_beam_search`, or an Ollama planner with `--planner ollama --ollama-model qwen3.5:4b`.
- **API planner.** Set `OPENAI_API_KEY` locally. The API runner sends planner messages to an external service. Start with synthetic input and use only data and service settings you are authorized to use. [OpenAI API track guide](docs/openai_api_track.md)

</details>

## Repository map

```text
.
├── src/
│   ├── asr/         Audio preprocessing and recognition
│   ├── agent/       Context, planner backends, and action schemas
│   ├── common/      Runtime configuration and time utilities
│   └── inference/   Agent loop, dataset, and submission adapters
├── evaluation/      Scoring and error analysis
├── scripts/         Inference, adaptation, and validation commands
├── tests/           Component, integration, and submission tests
├── docker/          Local-model container entrypoint
└── docs/            Evaluation evidence, API guide, and diagrams
```

## Strengths, limitations, and next steps

The shared execution contract makes it possible to compare planner backends under the same simulator. Resumable inference and independent validation make interrupted runs easier to inspect. A successful lookup can still leave a multi-step request incomplete. Recognition errors in names, dates, numbers, or negation can also change the outcome. The recorded ASR gains have yet to be confirmed in a matched end-to-end replay.

Next experiments include a controlled comparison of gold and predicted transcripts, targeted tests for compound requests, and a stage-by-stage latency budget.

## Acknowledgements and references

- Challenge task and simulation. [Zalo AI Challenge 2026](https://challenge.zalo.ai/)
- Pretrained speech model and local planner. [Gipformer 1.5 68M RNN-T](https://huggingface.co/g-group-ai-lab/gipformer1.5-68M-rnnt) · [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B)
- Speech inference and training recipe. [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) · [icefall](https://github.com/k2-fsa/icefall)
