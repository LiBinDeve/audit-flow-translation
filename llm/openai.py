"""OpenAI provider — official openai SDK.

Model string format: "openai/<model-name>"
Example:            "openai/gpt-4o"

Reads OPENAI_API_KEY from the environment.
"""
from __future__ import annotations

import os


def create_llm(model: str):
    from openai import OpenAI

    model_name = model.removeprefix("openai/")
    client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

    def call(messages: list[dict[str, str]]) -> str:
        resp = client.chat.completions.create(model=model_name, messages=messages)
        return resp.choices[0].message.content or ""

    return call
