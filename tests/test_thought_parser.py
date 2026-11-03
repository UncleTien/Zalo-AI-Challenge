from src.agent.thought_parser import ThoughtParser


def test_split_thinking_and_json() -> None:
    result = ThoughtParser().split('<think>need an id</think>{"action":"done"}')
    assert result.thinking == "need an id"
    assert result.json_text == '{"action":"done"}'


def test_backward_compatible_without_thinking() -> None:
    assert ThoughtParser().split('{"action":"done"}') == ("", '{"action":"done"}')


def test_only_first_thinking_block_is_removed() -> None:
    result = ThoughtParser().split('<think>one</think><think>two</think>{"action":"done"}')
    assert result.thinking == "one"
    assert result.json_text == '<think>two</think>{"action":"done"}'


def test_thinking_is_truncated() -> None:
    result = ThoughtParser(max_thinking_tokens=2).split("<think>abcdefghijk</think>{}")
    assert result.thinking == "abcdefgh"
    assert result.json_text == "{}"
