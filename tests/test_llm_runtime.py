from types import SimpleNamespace as NS
from unittest.mock import Mock
import pytest
from llm_runtime import validated_completion

def run(content, finish="stop", model="openai/gpt-oss-20b"):
    client = Mock()
    client.chat.completions.create.return_value = NS(
        choices=[NS(message=NS(content=content), finish_reason=finish)],
        usage=NS(completion_tokens=80))
    result = validated_completion(client, model=model, messages=[],
                                  max_completion_tokens=4096, temperature=0.2)
    return result, client.chat.completions.create.call_args.kwargs

def test_reasoning_options():
    result, args = run("1. main")
    assert result.choices[0].message.content == "1. main"
    assert args["reasoning_effort"] == "low"
    assert args["max_completion_tokens"] == 4096

def test_other_model():
    _, args = run("ok", model="other-model")
    assert "reasoning_effort" not in args

@pytest.mark.parametrize("content,finish", [(None,"stop"), ("","stop"), ("  ","stop"), ("partial","length")])
def test_invalid_output(content, finish):
    with pytest.raises(ValueError):
        run(content, finish)
