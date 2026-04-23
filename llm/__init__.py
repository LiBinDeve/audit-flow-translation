"""LLM provider package.

Add a new provider by creating llm/<provider>.py that exports:
    create_llm(model: str) -> Callable[[list[dict[str, str]]], str]
"""
from __future__ import annotations


def create_llm(model: str | None = None):
    """Return an LLMCallable inferred from the model string prefix.

    Model string format: "<provider>/<model-name>"
    Example: "openai/gpt-4o"
    """
    if model is None:
        raise ValueError('A model string is required, e.g. "openai/gpt-4o".')

    provider = model.split("/")[0]

    if provider == "openai":
        from llm.openai import create_llm as _factory
    elif provider == "qwen":
        from llm.qwen import create_llm as _factory
    elif provider == "deepseek":
        from llm.deepseek import create_llm as _factory
    else:
        raise ValueError(
            f"Unknown LLM provider {provider!r}. "
            f"To add support, create llm/{provider}.py with a create_llm(model) function."
        )

    return _factory(model)
