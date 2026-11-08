# Hybrid Planner Reliability Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Improve public-test tool-call accuracy without fine-tuning by combining train-set retrieval, deterministic context normalization, and a bounded Ollama planner loop.

**Architecture:** Keep ASR, ToolEnv, result builder, and submission schema unchanged. Add a lightweight lexical retriever over local `train/train.jsonl`; inject only top relevant labeled examples into the planner context. Tighten the planner prompt and loop behavior for multi-step read-before-write actions while retaining validation and deadlines.

**Tech Stack:** Existing Python standard library, pytest, local Ollama, existing Gipformer ASR and ToolEnv.

**Spec:** `docs/superpowers/specs/2026-11-07-hybrid-planner-design.md`

## Global Constraints

- Do not fine-tune or modify model weights.
- Do not use `astra_labels_v41_certified.jsonl` during inference.
- Preserve exact submission rows: `id`, `tool_calls`, `state_hash`.
- Never bypass `SchemaValidator` or invent tool IDs.
- Keep runtime within the existing public-test deadline model.

## Review Focus

- Retrieval must not leak public certified labels: test that only train rows are loaded.
- Low-similarity requests must fall back to Ollama instead of guessing.
- Multi-step history and tool observations must not reset the retrieved example sequence.
- Relative times and profile aliases must remain valid through normal schema validation.
- Existing AgentLoop tests and exact output schema must remain green.

---

### Task 1: Add train-example retrieval

**Files:**
- Create: `src/agent/retrieval.py`
- Test: `tests/test_retrieval.py`

**Interfaces:**
- `ExampleRetriever(dataset_path: Path, limit: int = 2)` loads only rows with `audio_text` from the local train split.
- `retrieve(text: str) -> list[dict]` returns top examples with normalized text and gold tool calls, or an empty list below a confidence threshold.

- [ ] Write failing tests for deterministic ranking, empty/low-similarity fallback, and train-only loading.
- [ ] Run `pytest tests/test_retrieval.py -q` and observe failure.
- [ ] Implement token normalization and bounded overlap scoring using only the standard library.
- [ ] Run the focused tests and verify they pass.

### Task 2: Inject examples and improve planner instructions

**Files:**
- Modify: `src/agent/context_builder.py`
- Modify: `src/agent/prompts.py`
- Modify: `src/common/config.py`
- Test: `tests/test_context_builder.py`

**Interfaces:**
- `ContextBuilder` accepts an optional retriever and adds a bounded `reference_examples` block to the system prompt.
- The prompt explicitly requires one action per turn, continuation after successful observations, `sys.ask_missing_info` for unresolved required fields, and no extra arguments unsupported by the schema.

- [ ] Add failing tests that references are bounded, absent when no retriever matches, and never include public labels.
- [ ] Implement the smallest prompt/context changes and keep the existing 16K budget trimming.
- [ ] Run context-builder tests and verify they pass.

### Task 3: Wire retrieval into public inference and harden Ollama normalization

**Files:**
- Modify: `src/inference/run.py`
- Modify: `src/scripts/run_public_test.py` or `scripts/run_public_test.py` as applicable
- Modify: `src/agent/ollama_planner.py`
- Test: `tests/test_agent_loop.py`, `tests/test_public_inference.py`

- [ ] Add a failing regression test for normalized Ollama schemas and continued multi-step calls after a tool observation.
- [ ] Wire the retriever from `train/train.jsonl` only for public inference; preserve existing callers that do not provide one.
- [ ] Normalize `action`/`parameters`, `name`/`arguments`, and missing-info forms without converting unsupported tools into valid calls.
- [ ] Run focused inference tests and verify they pass.

### Task 4: Verification and public run

**Files:**
- Modify: none unless verification exposes a regression.
- Outputs: `result/public_submission_hybrid_qwen35.jsonl`, report, errors, validation JSON.

- [ ] Run the full existing test suite.
- [ ] Run the validator against the generated smoke output.
- [ ] Run a 20-sample public smoke test with Ollama qwen3.5:4b.
- [ ] Run the complete 634-sample public test without resume and validate all IDs.
- [ ] Compare aggregate diagnostics with the certified file while excluding its five missing IDs.
