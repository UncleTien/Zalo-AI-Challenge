"""Offline Qwen3.5 local planner with deterministic text generation."""

from __future__ import annotations

import logging
import random
from collections.abc import Mapping
from pathlib import Path
from typing import Any


LOGGER = logging.getLogger(__name__)
QWEN_PARAMETER_LIMIT = 5_000_000_000


class QwenPlanner:
    """Load a local Qwen3.5 checkpoint and return raw planner output.

    The planner deliberately does not parse JSON or call tools. Parsing and
    schema validation remain responsibilities of Task 11.
    """

    def __init__(
        self,
        model_dir: str | Path,
        revision: str,
        device: str = "cpu",
        dtype: str = "float32",
        seed: int = 42,
        logger: logging.Logger | None = None,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.revision = revision
        self.device_name = device
        self.dtype_name = dtype
        self.seed = seed
        self.logger = logger or LOGGER
        self._torch = self._import_torch()
        self.device = self._resolve_device(device)
        self.torch_dtype = self._resolve_dtype(dtype)
        self.processor, self.tokenizer, self.model = self._load_local_model()
        self.model.eval()
        self.parameter_count = sum(parameter.numel() for parameter in self.model.parameters())
        if self.parameter_count >= QWEN_PARAMETER_LIMIT:
            raise ValueError(
                f"Qwen parameter count {self.parameter_count:,} exceeds the <5B limit"
            )

    @staticmethod
    def _import_torch() -> Any:
        try:
            import torch
        except ImportError as exc:  # pragma: no cover - dependency installation issue
            raise RuntimeError("torch is required for QwenPlanner") from exc
        return torch

    def _resolve_device(self, requested: str) -> Any:
        torch = self._torch
        if requested.startswith("cuda") and not torch.cuda.is_available():
            self.logger.warning("CUDA unavailable; falling back to CPU")
            return torch.device("cpu")
        if requested == "mps" and not getattr(torch.backends, "mps", None).is_available():
            self.logger.warning("MPS unavailable; falling back to CPU")
            return torch.device("cpu")
        return torch.device(requested)

    def _resolve_dtype(self, dtype: str) -> Any:
        torch = self._torch
        values = {
            "float32": torch.float32,
            "fp32": torch.float32,
            "float16": torch.float16,
            "fp16": torch.float16,
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
        }
        if dtype not in values:
            raise ValueError(f"unsupported Qwen dtype: {dtype}")
        # CPU float16 is not a safe default for this workload.
        if self.device.type == "cpu" and values[dtype] in {torch.float16, torch.bfloat16}:
            self.logger.warning("Unsupported low-precision CPU request; using float32")
            return torch.float32
        return values[dtype]

    def _load_local_model(self) -> tuple[Any | None, Any, Any]:
        if not self.model_dir.is_dir():
            raise FileNotFoundError(f"Qwen model directory not found: {self.model_dir}")
        try:
            from transformers import AutoModelForCausalLM, AutoProcessor
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("transformers is required for QwenPlanner") from exc

        common_kwargs = {
            "revision": self.revision,
            "local_files_only": True,
            "trust_remote_code": False,
        }
        # Qwen3.5 model bundles may expose the chat template only on the
        # tokenizer, while AutoProcessor is still required by multimodal
        # model classes. Load both and prefer the tokenizer for text-only
        # LifeMate prompts.
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(self.model_dir, **common_kwargs)
        # Text-only Qwen checkpoints may not ship processor metadata. The
        # planner only needs the tokenizer for LifeMate text prompts, so make
        # the multimodal processor optional instead of failing during load.
        try:
            processor = AutoProcessor.from_pretrained(self.model_dir, **common_kwargs)
        except (OSError, ValueError, KeyError) as exc:
            self.logger.warning("Qwen processor unavailable; using tokenizer only: %s", exc)
            processor = None

        # Qwen3.5 is multimodal, although LifeMate supplies text only. Newer
        # Transformers exposes AutoModelForImageTextToText; the causal-LM
        # fallback keeps this wrapper usable with text-only converted weights.
        model_cls = getattr(__import__("transformers", fromlist=["AutoModelForImageTextToText"]), "AutoModelForImageTextToText", None)
        if model_cls is None:
            model_cls = AutoModelForCausalLM
        load_kwargs = {
            "torch_dtype": self.torch_dtype,
            **common_kwargs,
        }
        if self.device.type == "cuda":
            # Qwen3.5-4B in fp16 is larger than the available 6 GiB VRAM.
            # Let Transformers/Accelerate keep the largest possible portion
            # on GPU and offload the remainder to host RAM.
            load_kwargs.update({
                "device_map": "auto",
                "max_memory": {0: "5GiB", "cpu": "28GiB"},
            })
        model = model_cls.from_pretrained(self.model_dir, **load_kwargs)
        if self.device.type != "cuda":
            model.to(self.device)
        return processor, tokenizer, model

    def _set_seed(self) -> None:
        random.seed(self.seed)
        self._torch.manual_seed(self.seed)
        if self._torch.cuda.is_available():
            self._torch.cuda.manual_seed_all(self.seed)

    def _apply_chat_template(self, messages: list[dict]) -> Any:
        kwargs = {
            "tokenize": True,
            "add_generation_prompt": True,
            "return_dict": True,
            "return_tensors": "pt",
        }
        template_owner = getattr(self, "tokenizer", None)
        if template_owner is None or not getattr(template_owner, "chat_template", None):
            template_owner = self.processor
        if (
            template_owner is None or not hasattr(template_owner, "apply_chat_template")
        ) and getattr(self.processor, "tokenizer", None) is not None:
            template_owner = getattr(self.processor, "tokenizer", None)
        if template_owner is None or not hasattr(template_owner, "apply_chat_template"):
            raise RuntimeError("Qwen processor has no chat template")

        try:
            return template_owner.apply_chat_template(messages, enable_thinking=False, **kwargs)
        except TypeError:
            # Some Transformers versions pass template options in a nested dict.
            return template_owner.apply_chat_template(
                messages,
                chat_template_kwargs={"enable_thinking": False},
                **kwargs,
            )

    def _move_inputs(self, inputs: Any) -> Any:
        if hasattr(inputs, "to"):
            return inputs.to(self.device)
        if isinstance(inputs, Mapping):
            return {key: value.to(self.device) if hasattr(value, "to") else value for key, value in inputs.items()}
        raise TypeError("chat template must return a tensor or mapping")

    def _decode(self, tokens: Any) -> str:
        tokenizer = getattr(self, "tokenizer", None) or self.processor
        if tokenizer is None:
            raise RuntimeError("Qwen tokenizer is unavailable")
        return tokenizer.batch_decode(tokens, skip_special_tokens=True)[0].strip()

    def next_action(self, messages: list[dict], max_new_tokens: int = 512) -> str:
        """Generate raw text for one planner turn; do not parse or validate it."""

        if max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be positive")
        self._set_seed()
        inputs = self._move_inputs(self._apply_chat_template(messages))
        input_ids = inputs["input_ids"] if isinstance(inputs, Mapping) else inputs
        # A 4.66B-parameter model on a 16-GB T4 can run out of memory on
        # unusually long conversation/tool histories because the KV cache
        # grows with prompt length. Keep the most recent tokens while
        # preserving the configured competition upper bound.
        max_prompt_tokens = 8192
        if input_ids.shape[-1] > max_prompt_tokens:
            start = input_ids.shape[-1] - max_prompt_tokens
            if isinstance(inputs, Mapping):
                inputs = {
                    key: value[..., start:] if hasattr(value, "shape") and value.shape[-1] >= start else value
                    for key, value in inputs.items()
                }
                input_ids = inputs["input_ids"]
            else:
                inputs = input_ids[..., start:]
                input_ids = inputs
            self.logger.warning(
                "Truncated planner prompt from %d to %d tokens to fit GPU memory",
                start + max_prompt_tokens,
                max_prompt_tokens,
            )
        prompt_length = input_ids.shape[-1]
        # Planner JSON actions are short; bounding generation also bounds KV
        # cache growth for long samples without changing the output schema.
        max_new_tokens = min(max_new_tokens, 256)
        with self._torch.inference_mode():
            output = self.model.generate(
                **inputs if isinstance(inputs, Mapping) else {"input_ids": inputs},
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=1.0,
                top_p=1.0,
                num_beams=1,
                use_cache=True,
            )
        generated = output[:, prompt_length:]
        return self._decode(generated)
