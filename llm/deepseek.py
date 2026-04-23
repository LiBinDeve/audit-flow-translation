"""DeepSeek provider — official DeepSeek OpenAI-compatible API.

Model string format: "deepseek/<model-name>"
Example:            "deepseek/deepseek-chat"
                    "deepseek/deepseek-reasoner"

Reads DEEPSEEK_API_KEY from the environment.
"""
from __future__ import annotations

import os


def create_llm(model: str):
    from openai import OpenAI

    model_name = model.removeprefix("deepseek/")
    client = OpenAI(
        api_key=os.environ.get("DEEPSEEK_API_KEY"),
        base_url="https://api.deepseek.com/v1",
    )

    def call(messages: list[dict[str, str]]) -> str:
        resp = client.chat.completions.create(model=model_name, messages=messages)
        return resp.choices[0].message.content or ""

    return call
