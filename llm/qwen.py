"""Qwen provider — via DashScope OpenAI-compatible API.

Model string format: "qwen/<model-name>"
Example:            "qwen/qwen-plus"
                    "qwen/qwen-turbo"
                    "qwen/qwen-max"

Reads DASHSCOPE_API_KEY from the environment.
"""
from __future__ import annotations

import os


def create_llm(model: str):
    from openai import OpenAI

    model_name = model.removeprefix("qwen/")
    client = OpenAI(
        api_key=os.environ.get("DASHSCOPE_API_KEY"),
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    )

    def call(messages: list[dict[str, str]]) -> str:
        resp = client.chat.completions.create(model=model_name, messages=messages)
        return resp.choices[0].message.content or ""

    return call
