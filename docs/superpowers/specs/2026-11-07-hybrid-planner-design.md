# Hybrid Planner Reliability Design

## Intent

Improve the existing offline public-test pipeline without fine-tuning, targeting substantially higher tool-call/state accuracy while preserving the official submission schema and the 30-second per-sample constraint.

## Goals

- Keep `public_submission*.jsonl` format unchanged.
- Reduce avoidable empty/invalid actions.
- Handle deterministic Vietnamese relative time, profile addresses, and read-before-write dependencies locally.
- Allow the planner to continue multi-step tool sequences when the model response is valid.
- Keep certified labels as evaluation evidence only; never use them during inference.

## Non-goals

- Fine-tuning or changing model weights.
- Hard-coding the certified answer for public IDs.
- Replacing the existing ToolEnv or scorer.
- Adding new runtime dependencies.

## Approaches

1. Prompt-only changes: smallest diff, but insufficient for the observed argument and multi-step failures.
2. Hybrid planner: deterministic normalization/routing for high-confidence cases, Ollama for open-ended intent and ambiguous arguments. Chosen because it addresses the measured failure modes without model training.
3. Larger/slower model: may improve reasoning but conflicts with the per-sample deadline and does not guarantee tool-schema correctness.

## Design

The existing `infer` flow remains ASR → context builder → bounded agent loop → ToolEnv. The planner adapter gains a narrow deterministic pre-pass based only on the current transcript, user context, installed tool schemas, and prior tool observations. It may emit one valid action when confidence is high; otherwise it delegates to Ollama.

The shared loop will preserve tool results and continue until `done`, a required missing field, a deadline, or an existing safety limit. Argument normalization will remain centralized in `SchemaValidator`; no caller will bypass validation. Deterministic routing will only select installed tools and will not invent IDs.

## Verification

- Add focused unit tests for deterministic routing, time/address normalization, and fallback behavior.
- Run the existing test suite and submission validator.
- Run a small public smoke set, then the complete 634-sample public test.
- Compare against `astra_labels_v41_certified.jsonl` only for aggregate diagnostics; the five unlabeled public IDs remain outside the certified comparison.

## Risks and limits

- A heuristic router can be wrong on ambiguous speech; it must fall back to Ollama instead of guessing.
- Repeated model calls can hit the deadline; the router should handle only short, high-confidence patterns.
- The certified file is incomplete (629 of 634 IDs), so its comparison cannot represent the full official score.
