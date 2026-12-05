"""Central Groq completion validation, independent of the SDK for testing."""

def validated_completion(client, *, model, messages, max_completion_tokens, temperature, response_format=None):
    options = {}
    if model in ("openai/gpt-oss-20b", "openai/gpt-oss-120b"):
        options["reasoning_effort"] = "low"
    if response_format is not None:
        options['response_format'] = response_format
    response = client.chat.completions.create(
        model=model, messages=messages,
        max_completion_tokens=max_completion_tokens,
        temperature=temperature, **options
    )
    choice = response.choices[0]
    content = choice.message.content
    finish = getattr(choice, "finish_reason", None)
    usage = getattr(response, "usage", None)
    print(f"LLM completion: model={model} finish_reason={finish} "
          f"completion_tokens={getattr(usage, 'completion_tokens', None)} "
          f"content_chars={len(content or '')}", flush=True)
    if finish == "length" or not isinstance(content, str) or not content.strip():
        raise ValueError(f"Invalid LLM completion (finish_reason={finish})")
    return response
