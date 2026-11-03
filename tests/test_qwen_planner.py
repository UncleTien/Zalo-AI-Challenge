from types import SimpleNamespace

import torch

from src.agent.qwen_planner import QwenPlanner


class FakeProcessor:
    def apply_chat_template(self, messages, **kwargs):
        assert kwargs["enable_thinking"] is False
        return {"input_ids": torch.tensor([[10, 11]])}

    def batch_decode(self, tokens, skip_special_tokens=True):
        return ['{"action":"done","tool":null,"arguments":{},"reason":"ok"}']


class FakeModel:
    def __init__(self):
        self.kwargs = None

    def generate(self, **kwargs):
        self.kwargs = kwargs
        return torch.tensor([[10, 11, 20, 21]])


class FakeTokenizer(FakeProcessor):
    chat_template = "{{ messages }}"

    def apply_chat_template(self, messages, **kwargs):
        assert kwargs["enable_thinking"] is False
        return {"input_ids": torch.tensor([[1, 2, 3]])}


def test_next_action_is_greedy_raw_text_without_parsing() -> None:
    planner = object.__new__(QwenPlanner)
    planner._torch = torch
    planner.device = torch.device("cpu")
    planner.seed = 42
    planner.processor = FakeProcessor()
    planner.model = FakeModel()
    result = planner.next_action([{"role": "user", "content": "x"}], max_new_tokens=16)
    assert result.startswith('{"action":"done"')
    assert planner.model.kwargs["do_sample"] is False
    assert planner.model.kwargs["num_beams"] == 1
    assert planner.model.kwargs["max_new_tokens"] == 16


def test_tokenizer_chat_template_is_preferred_for_text_only_qwen() -> None:
    planner = object.__new__(QwenPlanner)
    planner._torch = torch
    planner.device = torch.device("cpu")
    planner.seed = 42
    planner.processor = FakeProcessor()
    planner.tokenizer = FakeTokenizer()
    planner.model = FakeModel()
    result = planner.next_action([{"role": "user", "content": "x"}], max_new_tokens=8)
    assert result.startswith('{"action":"done"')
    assert planner.model.kwargs["input_ids"].tolist() == [[1, 2, 3]]
